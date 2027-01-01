// Copyright 2025 Stoolap Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use super::*;

impl SegmentManager {
    /// Ensure all volumes have column data before column access.
    /// Reloads cold segments (in map with metadata only, columns missing).
    pub(super) fn ensure_columns(&self) {
        if !self.has_cold.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        let _guard = self.reloading.lock();
        if !self.has_cold.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        let cold_ids: Vec<u64> = {
            let segs = self.segments.read();
            segs.iter()
                .filter(|(_, cs)| cs.volume.is_cold())
                .map(|(&id, _)| id)
                .collect()
        };
        if !cold_ids.is_empty() {
            self.reload_cold_volumes(cold_ids);
        }
    }

    /// Get segments in order, metadata only (no cold volume reload).
    /// Use when callers only need vol.meta (stats, zone maps, row_ids).
    /// Does NOT mark volumes as accessed — metadata reads should not
    /// prevent eviction of column data.
    pub fn get_segments_ordered_meta(&self) -> Vec<Arc<FrozenVolume>> {
        let (seg_ids, segments) = {
            let room = MapRoom::make();
            let manifest = self.manifest.read();
            let seg_ids: Vec<u64> = manifest.segments.iter().map(|m| m.segment_id).collect();
            let segments = self.map(room);
            (seg_ids, segments)
        };
        seg_ids
            .iter()
            .filter_map(|id| segments.get(id).map(|cs| Arc::clone(&cs.volume)))
            .collect()
    }

    /// Get volumes in newest-first order (by segment_id, descending).
    /// Used for building per-volume skip sets in SegmentedTable.scan().
    /// Segments are always appended in ascending order, so reverse gives
    /// newest-first in O(n) instead of O(n log n) sort.
    pub fn get_volumes_newest_first(&self) -> crate::core::Result<Arc<Vec<(u64, ColdSegment)>>> {
        self.ensure_columns();
        let mut result = self.build_volumes_newest_first();
        // Race check: eviction may have created cold volumes between
        // ensure_columns (fast-path has_cold=false) and segments.read().
        // Retry once — eviction runs once per ~30s checkpoint cycle.
        if result.iter().any(|(_, cs)| cs.volume.is_cold()) {
            self.ensure_columns();
            result = self.build_volumes_newest_first();
            // Still cold after retry = persistent reload failure. Serving
            // the surviving subset silently returns short scan results and
            // lets DML skip rows while reporting success; fail closed.
            let cold: Vec<(u64, usize)> = result
                .iter()
                .filter(|(_, cs)| cs.volume.is_cold())
                .map(|(id, cs)| (*id, cs.volume.meta.row_count))
                .collect();
            if !cold.is_empty() {
                return Err(crate::core::Error::Internal {
                    message: format!(
                        "table '{}': cold volume reload failed for segment(s) {:?}; \
                         refusing to serve partial data",
                        self.table_name.read(),
                        cold.iter().map(|(id, _)| *id).collect::<Vec<_>>()
                    ),
                });
            }
        }
        // Mark all volumes accessed. Direct-iteration callers (aggregate
        // pushdown, DML) access column data without zone-map pruning, so
        // they need protection from eviction. Scanner paths that prune
        // first use get_volumes_newest_first_lazy() instead.
        for (_, cs) in &result {
            cs.volume.mark_accessed();
        }
        result.reverse();
        Ok(Arc::new(result))
    }

    /// Build the raw newest-first volume list from manifest + segments.
    fn build_volumes_newest_first(&self) -> Vec<(u64, ColdSegment)> {
        let (seg_ids, segs) = {
            let room = MapRoom::make();
            let manifest = self.manifest.read();
            let seg_ids: Vec<u64> = manifest.segments.iter().map(|m| m.segment_id).collect();
            let segs = self.map(room);
            (seg_ids, segs)
        };
        seg_ids
            .iter()
            .filter_map(|&id| segs.get(&id).map(|cs| (id, cs.clone())))
            .collect()
    }

    /// Same as get_volumes_newest_first but without ensure_columns.
    /// Used by scanner paths that prune by zone maps/bloom filters before
    /// accessing column data. Cold volumes are loaded on demand via
    /// ensure_volume after pruning, avoiding full cold-set reload.
    /// Does NOT mark volumes — only volumes that survive pruning get marked
    /// by the scanner constructor or explicit per-volume mark_accessed.
    pub fn get_volumes_newest_first_lazy(&self) -> Arc<Vec<(u64, ColdSegment)>> {
        let (seg_ids, segs) = {
            let room = MapRoom::make();
            let manifest = self.manifest.read();
            let seg_ids: Vec<u64> = manifest.segments.iter().map(|m| m.segment_id).collect();
            let segs = self.map(room);
            (seg_ids, segs)
        };
        let mut result: Vec<(u64, ColdSegment)> = seg_ids
            .iter()
            .filter_map(|&id| segs.get(&id).map(|cs| (id, cs.clone())))
            .collect();
        result.reverse();
        Arc::new(result)
    }

    /// Reads a captured cold volume through the owner its segment captured,
    /// outside every lock, without publishing it
    pub(crate) fn load_captured(
        &self,
        seg_id: u64,
        cs: &ColdSegment,
    ) -> crate::core::Result<Arc<FrozenVolume>> {
        let volume = self
            .read_volume_for(seg_id, cs.file.as_ref())
            .map_err(|e| self.reload_error(seg_id, e))?;
        debug_assert_eq!(volume.meta.row_count, cs.volume.meta.row_count);
        debug_assert_eq!(volume.meta.row_ids.first(), cs.volume.meta.row_ids.first());
        debug_assert_eq!(volume.meta.row_ids.last(), cs.volume.meta.row_ids.last());
        // The unique indexes and row order the cold entry kept serve the
        // statement's first lookup instead of being built again
        merge_unique_indices(&volume, &cs.volume);
        volume.inherit_row_order(&cs.volume);
        volume.mark_accessed();
        Ok(volume)
    }

    /// Puts the volumes a statement read in the map, with one copy of it: an
    /// entry is replaced only while it still holds the same file owner and
    /// is still cold, so a view published meanwhile stays
    pub(crate) fn publish_loaded(&self, loaded: Vec<LoadedVolume>) {
        if loaded.is_empty() {
            return;
        }
        let mut segments = self.segments.write();
        let replaceable = |map: &KeyMap<u64, ColdSegment>, l: &LoadedVolume| {
            map.get(&l.seg_id).is_some_and(|cs| {
                cs.volume.is_cold()
                    && match (&cs.file, &l.file) {
                        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                        (None, None) => true,
                        _ => false,
                    }
            })
        };
        if !loaded.iter().any(|l| replaceable(&segments, l)) {
            return;
        }
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::volume::segment_map_cloned();
        let mut new_map = (**segments).clone();
        for l in loaded {
            if !replaceable(&new_map, &l) {
                continue;
            }
            if let Some(cs) = new_map.get_mut(&l.seg_id) {
                // Sets the statement built stay; the entry's others join them
                merge_unique_indices(&l.volume, &cs.volume);
                l.volume.inherit_row_order(&cs.volume);
                cs.volume = l.volume;
            }
        }
        let still_cold = new_map.values().any(|cs| cs.volume.is_cold());
        *segments = Arc::new(new_map);
        if !still_cold {
            self.has_cold
                .store(false, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Per-volume statistics for PRAGMA VOLUME_STATS.
    /// Returns (segment_id, tier, row_count, memory_bytes, idle_cycles) for each volume.
    pub fn volume_stats(&self) -> Vec<(u64, &'static str, usize, usize, u64)> {
        let current_epoch = self
            .current_eviction_epoch
            .load(std::sync::atomic::Ordering::Relaxed);
        let manifest = self.manifest.read();
        let segments = self.segments.read();
        let mut stats = Vec::with_capacity(manifest.segments.len());
        for meta in &manifest.segments {
            let seg_id = meta.segment_id;
            if let Some(cs) = segments.get(&seg_id) {
                let vol = &cs.volume;
                let tier = if vol.columns.is_eager() {
                    "hot"
                } else if let Some(store) = vol.columns.compressed_store() {
                    if store.is_file_backed() {
                        "file"
                    } else {
                        "warm"
                    }
                } else {
                    "cold"
                };
                let row_count = vol.meta.row_ids.len();
                let memory_bytes = vol.memory_size();
                let last_epoch = vol
                    .last_access_epoch
                    .load(std::sync::atomic::Ordering::Relaxed);
                let idle_cycles = if last_epoch == u64::MAX || current_epoch == 0 {
                    0
                } else {
                    current_epoch.saturating_sub(last_epoch)
                };
                stats.push((seg_id, tier, row_count, memory_bytes, idle_cycles));
            }
        }
        stats
    }

    /// Evict idle volumes to save memory. Three-tier transitions:
    ///
    /// - Hot → Warm (drop decompressed columns, keep compressed blocks in RAM)
    /// - Warm → Cold (drop compressed blocks, remove from map, track for disk reload)
    ///
    /// Volumes must be idle for MIN_IDLE_CYCLES before each transition.
    /// Metadata is shared via Arc, zero allocation for hot→warm and warm→cold.
    /// A file-backed volume stops at warm unless `file_backed_to_cold`, which
    /// only tests set to reach the reload path.
    ///
    /// Passes over one manager do not overlap and their numbers rise: the
    /// engine sees to it for its own calls, another caller has to.
    pub fn evict_idle_volumes(&self, current_epoch: u64, file_backed_to_cold: bool) {
        const MIN_IDLE_CYCLES: u64 = 3;
        let idle_for_pass = |stamp| current_epoch.saturating_sub(stamp) >= MIN_IDLE_CYCLES;

        // Publish the pass for volume statistics.
        self.current_eviction_epoch
            .store(current_epoch, std::sync::atomic::Ordering::Relaxed);

        // Identify targets under read lock. Reset accessed volumes' epochs
        // so their idle counter starts from this cycle.
        let mut has_targets = false;
        let mut idle_indexes = Vec::new();
        // (segment, to warm, to cold, with its loaded bloom filters let go)
        let targets: Vec<(u64, bool, bool, bool)> = {
            let segs = self.segments.read();
            segs.iter()
                .filter_map(|(&seg_id, cs)| {
                    // Unique indexes no lookup used, through any form of the
                    // volume, go; a lookup builds them again
                    let indexes = &cs.volume.unique_indices;
                    if indexes.idle_for(current_epoch, MIN_IDLE_CYCLES) {
                        idle_indexes.push(Arc::clone(indexes));
                    }
                    // Filters no probe used go with the volume's next form
                    let idle_blooms = cs.volume.blooms.idle_for(current_epoch, MIN_IDLE_CYCLES);
                    let vol_epoch = cs
                        .volume
                        .last_access_epoch
                        .load(std::sync::atomic::Ordering::Relaxed);
                    if vol_epoch == u64::MAX {
                        cs.volume
                            .last_access_epoch
                            .store(current_epoch, std::sync::atomic::Ordering::Relaxed);
                        return None;
                    }
                    if !idle_for_pass(vol_epoch) {
                        return None;
                    }
                    let columns = &cs.volume.columns;
                    let is_hot = columns.is_eager();
                    let file_backed = columns
                        .compressed_store()
                        .is_some_and(|store| store.is_file_backed());
                    // A file-backed store holds no blocks; cold would only force a reload
                    let is_warm = cs.volume.is_warm() && (file_backed_to_cold || !file_backed);
                    // A file-backed volume drops its cached reads and keeps its store
                    let rewarm = !is_hot
                        && !is_warm
                        && file_backed
                        && (columns.holds_reads() || idle_blooms);
                    if is_hot || is_warm || rewarm {
                        has_targets = true;
                        Some((seg_id, is_hot || rewarm, is_warm, idle_blooms))
                    } else {
                        None // already cold
                    }
                })
                .collect()
        };
        for indexes in idle_indexes {
            indexes.release_if_unused(current_epoch, MIN_IDLE_CYCLES);
        }

        if !has_targets {
            return;
        }

        // Hold reloading mutex across the cold-creation writes. This serializes
        // with ensure_columns/segments_snapshot so callers never see a cold
        // volume that ensure_columns' has_cold check just missed.
        let _reload_guard = self.reloading.lock();

        // A newer pass may already have replaced a selected volume.
        let warming: Vec<_> = self.with_map(MapRoom::make(), |segments| {
            targets
                .iter()
                .filter_map(|&(id, hot, _, idle_blooms)| {
                    if !hot {
                        return None;
                    }
                    let cs = segments.get(&id)?;
                    let stamp = cs
                        .volume
                        .last_access_epoch
                        .load(std::sync::atomic::Ordering::Relaxed);
                    idle_for_pass(stamp)
                        .then(|| (id, Arc::clone(&cs.volume), cs.file.clone(), idle_blooms))
                })
                .collect()
        });
        let mut warmed: Vec<_> = warming
            .into_iter()
            .filter_map(|(id, old, file, idle_blooms)| {
                let mut warm = old.to_warm()?;
                warm.last_access_epoch = std::sync::atomic::AtomicU64::new(current_epoch);
                if idle_blooms {
                    warm.blooms = Arc::new(old.blooms.unloaded());
                }
                Some((id, old, Arc::new(warm), file, idle_blooms))
            })
            .collect();
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::volume::volumes_warmed();

        // Apply transitions under write lock. Arc<VolumeMetadata> is shared
        // (zero-copy), only LazyColumns is replaced.
        let mut segments = self.segments.write();
        let mut new_map = (**segments).clone();
        // A volume or filter used since it was picked stays as it is
        warmed.retain(|(id, old, warm, _, idle_blooms)| {
            let stamp = old
                .last_access_epoch
                .load(std::sync::atomic::Ordering::Relaxed);
            let Some(cs) = new_map.get_mut(id).filter(|cs| {
                Arc::ptr_eq(old, &cs.volume)
                    && idle_for_pass(stamp)
                    && (!idle_blooms || old.blooms.still_idle_for(current_epoch, MIN_IDLE_CYCLES))
            }) else {
                return false;
            };
            cs.volume = Arc::clone(warm);
            true
        });
        for &(seg_id, _, is_warm, idle_blooms) in &targets {
            if is_warm {
                // Warm → Cold: drop compressed blocks, keep metadata in map.
                // Zone maps, stats, row_ids stay available for fast paths.
                // Only column access triggers disk reload via ensure_loaded.
                if let Some(cs) = new_map.get_mut(&seg_id)
                    && idle_for_pass(
                        cs.volume
                            .last_access_epoch
                            .load(std::sync::atomic::Ordering::Relaxed),
                    )
                {
                    let mut cold = cs.volume.to_cold();
                    cold.last_access_epoch = std::sync::atomic::AtomicU64::new(current_epoch);
                    if idle_blooms
                        && cs
                            .volume
                            .blooms
                            .still_idle_for(current_epoch, MIN_IDLE_CYCLES)
                    {
                        cold.blooms = Arc::new(cs.volume.blooms.unloaded());
                    }
                    cs.volume = Arc::new(cold);
                    self.has_cold
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
        *segments = Arc::new(new_map);
        drop(segments);
        for (_, _, warm, file, _) in &warmed {
            if let Some(file) = file {
                file.remember(warm);
            }
        }
    }

    /// Reload cold volumes (metadata-only, in segments map) from disk.
    /// Replaces them in-place with full deferred volumes.
    fn reload_cold_volumes(&self, ids: Vec<u64>) {
        if self.volume_dir.is_none() {
            return;
        }
        let mut reloaded = Vec::new();
        let mut failed = Vec::new();
        for &id in &ids {
            match self.read_volume_for(id, None) {
                Ok(volume) => {
                    reloaded.push((id, volume));
                }
                Err(e) => {
                    eprintln!(
                        "Warning: Failed to reload cold volume {} seg={}: {}",
                        self.table_name.read(),
                        id,
                        e
                    );
                    failed.push(id);
                }
            }
        }
        if reloaded.is_empty() {
            // Nothing loaded (all failed or empty list). Leave cold volumes
            // in place — next access retries. Don't remove from manifest
            // (transient I/O errors shouldn't cause permanent data loss).
            return;
        }
        let mut segments = self.segments.write();
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::volume::segment_map_cloned();
        let mut new_map = (**segments).clone();
        for (id, volume) in reloaded {
            if let Some(cs) = new_map.get_mut(&id) {
                if !Arc::ptr_eq(&volume.unique_indices, &cs.volume.unique_indices)
                    && !cs.volume.unique_indices.read().is_empty()
                {
                    *volume.unique_indices.write() =
                        std::mem::take(&mut *cs.volume.unique_indices.write());
                }
                volume.inherit_row_order(&cs.volume);
                volume.mark_accessed();
                cs.volume = volume;
            }
        }
        let still_cold = new_map.values().any(|cs| cs.volume.is_cold());
        *segments = Arc::new(new_map);
        if !still_cold {
            self.has_cold
                .store(false, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// CoW snapshot of the loaded segments map.
    /// Reloads cold volumes first so column data is available.
    /// Does NOT mark volumes as accessed — callers that need eviction
    /// protection should mark the specific volumes they use.
    pub fn segments_snapshot(&self) -> crate::core::Result<Arc<KeyMap<u64, ColdSegment>>> {
        self.ensure_columns();
        let segs = self.map(MapRoom::make());
        if !segs.values().any(|cs| cs.volume.is_cold()) {
            return Ok(segs);
        }
        // Race with eviction: retry once, then fail closed. Filtering the
        // cold segments out would hand callers a silently smaller table.
        self.ensure_columns();
        let segs = self.map(MapRoom::make());
        let cold: Vec<u64> = segs
            .iter()
            .filter(|(_, cs)| cs.volume.is_cold())
            .map(|(&id, _)| id)
            .collect();
        if !cold.is_empty() {
            return Err(crate::core::Error::Internal {
                message: format!(
                    "table '{}': cold volume reload failed for segment(s) {:?}; \
                     refusing to serve partial data",
                    self.table_name.read(),
                    cold
                ),
            });
        }
        Ok(segs)
    }

    /// Raw CoW snapshot without ensure_columns. Callers that only need
    /// metadata (row_ids, zone maps) use this to avoid reloading cold volumes.
    pub fn segments_raw(&self) -> Arc<KeyMap<u64, ColdSegment>> {
        self.map(MapRoom::make())
    }

    /// Whether the live segment map is still `segs`, as a snapshot took it:
    /// no publication replaced it since, at the moment of the call
    pub(crate) fn segments_are(&self, segs: &Arc<KeyMap<u64, ColdSegment>>) -> bool {
        Arc::ptr_eq(&*self.segments.read(), segs)
    }

    /// The smallest of `ids` that no registered volume holds with authority,
    /// whatever its tombstones. It reads no file and sorts nothing: a volume
    /// whose order is not decided and not ascending is walked once for them all.
    /// The look is charged to `by`
    pub(crate) fn first_in_no_volume(
        &self,
        ids: impl ExactSizeIterator<Item = i64>,
        by: (Deadline, DeadlineSite),
    ) -> crate::core::Result<Option<i64>> {
        match by.0.is_none() {
            true => self.first_missing::<false>(ids, by),
            false => self.first_missing::<true>(ids, by),
        }
    }

    /// `first_in_no_volume` over the volumes whose id range meets that of
    /// `ids`; when `TIMED`, each run of ids it takes, compares, searches for
    /// or reads is charged first
    fn first_missing<const TIMED: bool>(
        &self,
        mut ids: impl ExactSizeIterator<Item = i64>,
        (deadline, site): (Deadline, DeadlineSite),
    ) -> crate::core::Result<Option<i64>> {
        let pay = |units: usize| match TIMED {
            true => deadline.charge(site, units),
            false => Ok(()),
        };
        let mut missing = Vec::with_capacity(ids.len());
        let (mut from, mut to) = (i64::MAX, i64::MIN);
        while ids.len() > 0 {
            pay(ids.len().min(CHARGE_BEAT))?;
            for id in ids.by_ref().take(CHARGE_BEAT) {
                count_looked(0, 1);
                (from, to) = (from.min(id), to.max(id));
                missing.push(id);
            }
        }
        // The manifest's lock is never held while room for its volumes is made
        let mut meeting = smallvec::SmallVec::<[u64; 16]>::new();
        let (listed, segments) = loop {
            let room = MapRoom::make();
            let manifest = self.manifest.read();
            let listed = manifest.segments.len();
            if listed <= meeting.capacity() {
                let meets = |m: &&SegmentMeta| m.min_row_id <= to && from <= m.max_row_id;
                let volumes = manifest.segments.iter().filter(meets);
                meeting.extend(volumes.map(|m| m.segment_id));
                break (listed, self.map(room));
            }
            drop(manifest);
            meeting.reserve_exact(listed);
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::volume::many_volumes_room_made();
        };
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::volume::claim_volumes_taken();
        pay(listed)?;
        // The volumes whose ids are in no known order go to the front of
        // `meeting`, to be walked once the others were searched
        let mut walked = 0;
        for at in 0..meeting.len() {
            let Some(cold) = segments.get(&meeting[at]) else {
                continue;
            };
            if missing.is_empty() {
                return Ok(None);
            }
            count_looked(1, 0);
            let meta = &cold.volume.meta;
            let decided = meta.row_order.get().is_some();
            let mut pay_compared = |ids: usize| {
                pay(ids)?;
                count_looked(0, ids);
                Ok(())
            };
            if !decided && !meta.row_ids.ascends_paying(&mut pay_compared)? {
                meeting[walked] = meeting[at];
                walked += 1;
                continue;
            }
            // Asking an undecided volume its order could read its file here
            let holds = |id: i64| match decided {
                true => cold.locate_authoritative(id).is_some(),
                false => {
                    let place = meta.row_ids.search_ascending(id);
                    place.is_some_and(|idx| !cold.is_dead(idx))
                }
            };
            let mut left = 0;
            for start in (0..missing.len()).step_by(CHARGE_BEAT) {
                let end = missing.len().min(start + CHARGE_BEAT);
                pay(end - start)?;
                for asked in start..end {
                    count_looked(0, 1);
                    let id = missing[asked];
                    if !holds(id) {
                        missing[left] = id;
                        left += 1;
                    }
                }
            }
            missing.truncate(left);
        }
        if walked == 0 {
            return Ok(missing.into_iter().min());
        }
        let mut wanted = KeySet::<i64>::default();
        wanted.reserve(missing.len());
        for ids in missing.chunks(CHARGE_BEAT) {
            pay(ids.len())?;
            wanted.extend(ids);
        }
        for cold in meeting[..walked].iter().filter_map(|id| segments.get(id)) {
            let held = &cold.volume.meta.row_ids;
            for start in (0..held.len()).step_by(CHARGE_BEAT) {
                if wanted.is_empty() {
                    return Ok(None);
                }
                let end = held.len().min(start + CHARGE_BEAT);
                pay(end - start)?;
                for (idx, id) in (start..end).zip(held.iter_range(start..end)) {
                    count_looked(0, 1);
                    if wanted.contains(&id) && !cold.is_dead(idx) {
                        wanted.remove(&id);
                    }
                }
            }
        }
        Ok(wanted.into_iter().min())
    }

    /// Reload a single cold volume by segment ID. Returns the loaded volume
    /// if successful. Used by point lookups to avoid reloading all cold volumes.
    /// `Ok(None)` means the segment was removed by concurrent compaction
    /// (the caller may retry with the current manifest or skip it);
    /// `Err` means the cold volume could not be reloaded and the caller
    /// must fail closed rather than serve partial data.
    pub fn ensure_volume(&self, seg_id: u64) -> crate::core::Result<Option<Arc<FrozenVolume>>> {
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::volume::live_volume_load();
        self.ensure_volume_inner(seg_id, None)
    }

    /// The same reload for a reader that pinned the segment's file. The
    /// reader's handle is what reads it, so a segment the manifest has since
    /// dropped still loads; that segment is not put back in the map, and the
    /// next plain reload still finds it gone.
    pub fn ensure_pinned_volume(
        &self,
        seg_id: u64,
        handle: &Arc<super::writer::VolumeFile>,
    ) -> crate::core::Result<Option<Arc<FrozenVolume>>> {
        self.ensure_volume_inner(seg_id, Some(handle))
    }

    /// The volume's bytes: through the reader's handle when it has one, and
    /// from the segment's own path otherwise.
    fn read_volume_for(
        &self,
        seg_id: u64,
        pinned: Option<&Arc<super::writer::VolumeFile>>,
    ) -> crate::core::Result<Arc<FrozenVolume>> {
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::volume::volume_load_requested();
        match pinned {
            Some(handle) => handle.load(),
            None => {
                let owner = self.with_map(MapRoom::make(), |segs| {
                    segs.get(&seg_id).and_then(|cs| cs.file.clone())
                });
                if let Some(owner) = owner {
                    return owner.load();
                }
                let table_dir = self
                    .table_dir()
                    .ok_or_else(|| crate::core::Error::Internal {
                        message: format!(
                            "table '{}': cold segment {} has no volume directory to reload from",
                            self.table_name.read(),
                            seg_id
                        ),
                    })?;
                let filename = format!("vol_{:016x}.vol", seg_id);
                let full_path = table_dir.join(filename);
                super::writer::VolumeFile::shared(&full_path).load()
            }
        }
    }

    fn reload_error(&self, seg_id: u64, e: crate::core::Error) -> crate::core::Error {
        crate::core::Error::Internal {
            message: format!(
                "table '{}': failed to reload cold volume seg={}: {}; \
                 refusing to serve partial data",
                self.table_name.read(),
                seg_id,
                e
            ),
        }
    }

    fn ensure_volume_inner(
        &self,
        seg_id: u64,
        pinned: Option<&Arc<super::writer::VolumeFile>>,
    ) -> crate::core::Result<Option<Arc<FrozenVolume>>> {
        // A segment the manifest has dropped is still readable through a
        // pinned handle, and stays out of the map
        let load_dropped = |this: &Self| -> crate::core::Result<Option<Arc<FrozenVolume>>> {
            let Some(handle) = pinned else {
                return Ok(None);
            };
            let volume = this
                .read_volume_for(seg_id, Some(handle))
                .map_err(|e| this.reload_error(seg_id, e))?;
            volume.mark_accessed();
            Ok(Some(volume))
        };

        // Where the segment stands, read without a guard outliving the look:
        // a file read under the segments lock would hold it across every
        // block of the volume
        enum Stands {
            Loaded(Arc<FrozenVolume>),
            Cold,
            Gone,
        }
        let look = |this: &Self| -> Stands {
            this.with_map(MapRoom::make(), |segs| match segs.get(&seg_id) {
                None => Stands::Gone,
                Some(cs) if !cs.volume.is_cold() => {
                    cs.volume.mark_accessed();
                    Stands::Loaded(Arc::clone(&cs.volume))
                }
                Some(_) => Stands::Cold,
            })
        };

        // Fast path: already loaded (or another thread just loaded it)
        match look(self) {
            Stands::Loaded(volume) => return Ok(Some(volume)),
            Stands::Gone => return load_dropped(self),
            Stands::Cold => {}
        }
        // Serialize reloads to prevent a concurrent stampede on one volume.
        // Second thread re-checks the fast path after acquiring the guard.
        let _guard = self.reloading.lock();
        match look(self) {
            Stands::Loaded(volume) => return Ok(Some(volume)),
            // The reload of a segment no longer in the map touches nothing
            // the guard protects, so it goes without it
            Stands::Gone => {
                drop(_guard);
                return load_dropped(self);
            }
            Stands::Cold => {}
        }
        let volume = self
            .read_volume_for(seg_id, pinned)
            .map_err(|e| self.reload_error(seg_id, e))?;
        volume.mark_accessed();
        let mut segments = self.segments.write();
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::volume::segment_map_cloned();
        let mut new_map = (**segments).clone();
        // A segment that left the manifest while the file was read: a pinned
        // reader keeps what it read, and without one the caller is told, since
        // the rows live in a newer volume now
        let cs = match new_map.get_mut(&seg_id) {
            None if pinned.is_some() => return Ok(Some(volume)),
            None => return Ok(None),
            Some(cs) => cs,
        };
        if !Arc::ptr_eq(&volume.unique_indices, &cs.volume.unique_indices)
            && !cs.volume.unique_indices.read().is_empty()
        {
            *volume.unique_indices.write() = std::mem::take(&mut *cs.volume.unique_indices.write());
        }
        volume.inherit_row_order(&cs.volume);
        // Put it back for everyone: the entry keeps its mapping and its
        // visibility bitmap, and the next read shares this volume instead of
        // reading the file again
        cs.volume = Arc::clone(&volume);
        let still_cold = new_map.values().any(|cs| cs.volume.is_cold());
        *segments = Arc::new(new_map);
        if !still_cold {
            self.has_cold
                .store(false, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(Some(volume))
    }
}
