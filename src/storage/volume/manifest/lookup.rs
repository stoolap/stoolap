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

/// Where the row `row_id` lies in the volume of `cold`, None when a read of
/// `cut` takes no copy from it
#[inline(always)]
fn place_in(
    cold: &ColdSegment,
    row_id: i64,
    cut: &crate::storage::mvcc::registry::CommitCut,
) -> Option<usize> {
    if !cold.born.is_none_or(|seq| cut.sees(seq)) {
        return None;
    }
    cold.locate_authoritative(row_id)
}

impl SegmentManager {
    /// Capture a consistent, statement-scoped view of the cold state:
    /// newest-first segment ids, the segment map, and the committed
    /// tombstone set, all under ONE manifest lock hold, with every volume
    /// verified warm (fail-closed like `segments_snapshot`). DML uses this
    /// for the whole statement and never re-reads live manager state after
    /// mutating the hot buffer: eviction and compaction copy-on-write new
    /// maps/Arcs, so nothing in the snapshot can go cold or disappear.
    /// Statement-snapshot variant of `find_row_id_by_values`: runs entirely
    /// against the statement's captured view, a cold candidate read through
    /// its captured owner, so it neither observes concurrent compaction nor
    /// skips a segment the live map dropped.
    pub fn find_row_id_by_values_in(
        &self,
        snap: &StatementSnapshot,
        col_indices: &[usize],
        values: &[&Value],
        column_defaults: &[Value],
    ) -> crate::core::Result<Option<i64>> {
        self.find_key_holder_in(snap, col_indices, values, column_defaults, &|_| false)
    }

    /// [`Self::find_row_id_by_values_in`], a row whose tombstone's commit
    /// sequence `held` accepts found as if it had none: its commit is not
    /// yet visible, and the row still holds its key
    pub fn find_key_holder_in(
        &self,
        snap: &StatementSnapshot,
        col_indices: &[usize],
        values: &[&Value],
        column_defaults: &[Value],
        held: &dyn Fn(u64) -> bool,
    ) -> crate::core::Result<Option<i64>> {
        self.find_row_id_by_values_impl(
            &snap.seg_ids_newest_first,
            &snap.segs,
            &snap.tombstones,
            col_indices,
            values,
            column_defaults,
            Some(snap as &dyn CapturedVolumes),
            held,
        )
    }

    /// Check if a value exists using a pre-captured snapshot (no lock
    /// acquisition); a cold volume is read through the owner the snapshot
    /// captured and kept in `loads`
    pub fn check_value_exists_with_snapshot(
        &self,
        snapshot: &ColdSnapshot,
        loads: &ColdLoads,
        col_idx: usize,
        value: &crate::core::Value,
    ) -> crate::core::Result<Option<i64>> {
        self.check_value_seen_with_snapshot(snapshot, loads, col_idx, value, None)
    }

    /// `check_value_exists_with_snapshot` that, with `sees`, also finds a
    /// row the reader sees whose tombstone's commit it does not see: one in
    /// a volume whose publishing commit it sees
    pub(crate) fn check_value_seen_with_snapshot(
        &self,
        snapshot: &ColdSnapshot,
        loads: &ColdLoads,
        col_idx: usize,
        value: &crate::core::Value,
        sees: Option<SeesCommit<'_>>,
    ) -> crate::core::Result<Option<i64>> {
        self.check_value_exists_impl(
            &snapshot.seg_ids,
            &snapshot.segs,
            (&snapshot.ts, sees),
            col_idx,
            value,
            Some(loads as &dyn CapturedVolumes),
        )
    }

    /// Statement-snapshot variant of `check_value_exists_in_segments`: a cold
    /// candidate, and the newer copies of its row, read through the
    /// statement's captured owners
    pub fn check_value_exists_in(
        &self,
        snap: &StatementSnapshot,
        col_idx: usize,
        value: &crate::core::Value,
    ) -> crate::core::Result<Option<i64>> {
        self.check_value_exists_impl(
            &snap.seg_ids_newest_first,
            &snap.segs,
            (&snap.tombstones, None),
            col_idx,
            value,
            Some(snap as &dyn CapturedVolumes),
        )
    }

    /// Resolve the current value at a logical column for a given row_id.
    /// Iterates newest-first with per-volume physical mapping. Used by
    /// overlap verification to check the authoritative version after
    /// UPDATE changes a PK value + seal (schema-evolution safe).
    /// Resolve against the CALLER'S segment view (newest-first ids + map)
    /// so statement-snapshot flows never re-read live state here.
    /// With `stmt` a cold volume is read through the owner the statement
    /// captured; without it, through the live map
    fn get_authoritative_value(
        &self,
        seg_ids: &[u64],
        segments: &KeyMap<u64, ColdSegment>,
        row_id: i64,
        col_idx: usize,
        stmt: Option<&dyn CapturedVolumes>,
    ) -> crate::core::Result<Option<crate::core::Value>> {
        for seg_id in seg_ids {
            if let Some(cold) = segments.get(seg_id)
                && let Some(idx) = cold.locate_authoritative(row_id)
            {
                let pi = if cold.mapping.is_identity {
                    col_idx
                } else if col_idx < cold.mapping.sources.len() {
                    match &cold.mapping.sources[col_idx] {
                        super::writer::ColSource::Volume(vi) => *vi,
                        super::writer::ColSource::Default(val) => return Ok(Some(val.clone())),
                    }
                } else {
                    return Ok(None);
                };
                if cold.volume.is_cold() {
                    let vol = match stmt {
                        Some(snap) => snap.volume(self, *seg_id, cold)?,
                        None => match self.ensure_volume(*seg_id)? {
                            Some(vol) => vol,
                            None => return Ok(None),
                        },
                    };
                    return Ok(Some(vol.cell(pi, idx)?));
                }
                cold.volume.mark_accessed();
                return Ok(Some(cold.volume.cell(pi, idx)?));
            }
        }
        Ok(None)
    }

    fn check_value_exists_impl(
        &self,
        seg_ids: &[u64],
        segs: &KeyMap<u64, ColdSegment>,
        (ts, sees): (&TombstoneSet, Option<SeesCommit<'_>>),
        col_idx: usize,
        value: &crate::core::Value,
        stmt: Option<&dyn CapturedVolumes>,
    ) -> crate::core::Result<Option<i64>> {
        let mut seen = KeySet::default();
        let live = |rid: &i64, cold: &ColdSegment| {
            ts.get(rid).is_none_or(|seq| {
                sees.is_some_and(|sees| {
                    !sees(seq) && cold.born.is_none_or(|born| sees(born as u64))
                })
            })
        };

        for &seg_id in seg_ids {
            let Some(cold) = segs.get(&seg_id) else {
                continue;
            };
            let vol = &cold.volume;
            // Resolve logical col_idx to physical index via per-volume mapping.
            // After DROP COLUMN, older volumes may store the column at a
            // different position than the current schema ordinal.
            let pi = if cold.mapping.is_identity {
                if col_idx >= vol.columns.len() {
                    continue;
                }
                col_idx
            } else if col_idx < cold.mapping.sources.len() {
                match &cold.mapping.sources[col_idx] {
                    super::writer::ColSource::Volume(vi) => *vi,
                    super::writer::ColSource::Default(_) => continue,
                }
            } else {
                continue;
            };
            if pi >= vol.meta.zone_maps.len()
                || !vol.meta.zone_maps[pi].may_contain_eq(value, vol.meta.nan_count(pi) != Some(0))
            {
                continue;
            }
            // Zone map passed — need column data. Load cold volumes on demand.
            let loaded: Arc<FrozenVolume>;
            let vol = if vol.is_cold() {
                loaded = match stmt {
                    Some(snap) => snap.volume(self, seg_id, cold)?,
                    None => match self.ensure_volume(seg_id)? {
                        Some(v) => v,
                        None => continue,
                    },
                };
                &*loaded
            } else {
                vol.mark_accessed();
                vol
            };
            let target = match value {
                crate::core::Value::Integer(int_val) => Some(*int_val),
                crate::core::Value::Timestamp(ts_val) => crate::core::value::timestamp_code(ts_val),
                _ => None,
            };
            if let Some(target) = target {
                let row_ids = vol.row_ids()?;
                // The column is read a group at a time; a sorted column
                // from the group its first candidate is in
                let first = if vol.is_sorted(pi) {
                    match vol.first_index_ge(pi, target)? {
                        Some(first) => first,
                        None => continue,
                    }
                } else {
                    0
                };
                let mut found: Option<i64> = None;
                vol.for_each_group_from::<crate::core::Error>(pi, first, |start, col| {
                    let local_first = first.saturating_sub(start);
                    for i in local_first..col.len() {
                        let global = start + i;
                        if vol.is_sorted(pi) && (col.is_null(i) || col.get_i64(i) != target) {
                            return Ok(false);
                        }
                        let rid = row_ids.at(global);
                        if cold.is_dead(global) || !seen.insert(rid) {
                            continue;
                        }
                        if !col.is_null(i) && col.get_i64(i) == target && live(&rid, cold) {
                            if seg_ids.len() > 1
                                && let Some(current_val) =
                                    self.get_authoritative_value(seg_ids, segs, rid, col_idx, stmt)?
                                && &current_val != value
                            {
                                continue;
                            }
                            found = Some(rid);
                            return Ok(false);
                        }
                    }
                    Ok(true)
                })?;
                if found.is_some() {
                    return Ok(found);
                }
            }
        }
        Ok(None)
    }

    /// Find a visible cold row ID matching the given column values.
    /// Uses a three-tier pruning strategy per volume (newest first):
    ///   1. Zone map: skip if value outside [min, max] for any column
    ///   2. Bloom filter: skip if any column says "definitely not"
    ///   3. Per-volume hash index: O(1) lookup (lazily built, never invalidated)
    ///
    /// No global cache. Each volume's hash index is built once on first use
    /// and lives on the immutable FrozenVolume. Zero invalidation cost.
    /// Find row by values using a pre-captured snapshot (no lock acquisition).
    /// With `loads`, a cold candidate is read through the owner `snapshot`
    /// captured and kept in `loads`; without, through the live map
    pub fn find_row_id_by_values_with_snapshot(
        &self,
        snapshot: &ColdSnapshot,
        loads: Option<&ColdLoads>,
        col_indices: &[usize],
        values: &[&Value],
        column_defaults: &[Value],
    ) -> crate::core::Result<Option<i64>> {
        self.find_key_holder_with_snapshot(
            snapshot,
            loads,
            col_indices,
            values,
            column_defaults,
            &|_| false,
        )
    }

    /// [`Self::find_row_id_by_values_with_snapshot`], a row whose
    /// tombstone's commit sequence `held` accepts found as if it had none:
    /// its commit is not yet visible, and the row still holds its key
    pub fn find_key_holder_with_snapshot(
        &self,
        snapshot: &ColdSnapshot,
        loads: Option<&ColdLoads>,
        col_indices: &[usize],
        values: &[&Value],
        column_defaults: &[Value],
        held: &dyn Fn(u64) -> bool,
    ) -> crate::core::Result<Option<i64>> {
        self.find_row_id_by_values_impl(
            &snapshot.seg_ids,
            &snapshot.segs,
            &snapshot.ts,
            col_indices,
            values,
            column_defaults,
            loads.map(|loads| loads as &dyn CapturedVolumes),
            held,
        )
    }

    /// With `stmt` a cold candidate is read through the owner the statement
    /// captured, so none is skipped; without it, through the live map
    #[allow(clippy::too_many_arguments)]
    fn find_row_id_by_values_impl(
        &self,
        seg_ids: &[u64],
        segs: &KeyMap<u64, ColdSegment>,
        ts: &TombstoneSet,
        col_indices: &[usize],
        values: &[&Value],
        column_defaults: &[Value],
        stmt: Option<&dyn CapturedVolumes>,
        held: &dyn Fn(u64) -> bool,
    ) -> crate::core::Result<Option<i64>> {
        // A tombstone frees its row's key once its commit is visible
        let deleted = |rid: i64| ts.get(&rid).is_some_and(|seq| !held(seq));
        if col_indices.is_empty() || col_indices.len() != values.len() {
            return Ok(None);
        }

        if seg_ids.is_empty() {
            return Ok(None);
        }

        let bloom_hashes: smallvec::SmallVec<[Option<u64>; 4]> = values
            .iter()
            .map(|v| super::column::ColumnBloomFilter::probe_hash(v))
            .collect();

        // Track seen row_ids for newest-first dedup across overlapping volumes.
        let mut seen = KeySet::default();

        for &seg_id in seg_ids {
            let Some(cold) = segs.get(&seg_id) else {
                continue;
            };
            let vol = &cold.volume;
            // Derive remap from ColdSegment.mapping (already cached per volume).
            // Maps schema column indices to volume column indices.
            // Missing columns (ColSource::Default) are usize::MAX.
            let mut vol_col_indices: smallvec::SmallVec<[usize; 4]> =
                smallvec::SmallVec::with_capacity(col_indices.len());
            let mut has_missing = false;
            let mut skip_vol = false;
            for (i, &ci) in col_indices.iter().enumerate() {
                if ci < cold.mapping.sources.len() {
                    match &cold.mapping.sources[ci] {
                        super::writer::ColSource::Volume(vi) => {
                            vol_col_indices.push(*vi);
                        }
                        super::writer::ColSource::Default(_) => {
                            has_missing = true;
                            // Column missing from volume. If searched value
                            // doesn't match default, no row can match.
                            if *values[i] != column_defaults[i] {
                                skip_vol = true;
                                break;
                            }
                            vol_col_indices.push(usize::MAX);
                        }
                    }
                } else {
                    // Schema column index out of range for this mapping
                    has_missing = true;
                    if *values[i] != column_defaults[i] {
                        skip_vol = true;
                        break;
                    }
                    vol_col_indices.push(usize::MAX);
                }
            }
            if skip_vol {
                continue;
            }

            // Tier 1: Zone map pruning
            let mut zone_skip = false;
            for (i, &vi) in vol_col_indices.iter().enumerate() {
                if vi < vol.meta.zone_maps.len()
                    && !vol.meta.zone_maps[vi]
                        .may_contain_eq(values[i], vol.meta.nan_count(vi) != Some(0))
                {
                    zone_skip = true;
                    break;
                }
            }
            if zone_skip {
                continue;
            }

            // Tier 2: Bloom filter pruning
            let mut bloom_skip = false;
            for (i, &vi) in vol_col_indices.iter().enumerate() {
                if let Some(h) = bloom_hashes[i]
                    && !vol.blooms.might_contain_hash(vi, h)?
                {
                    bloom_skip = true;
                    break;
                }
            }
            if bloom_skip {
                continue;
            }

            // Zone map + bloom passed — need column data. Load cold on demand.
            let loaded: Arc<FrozenVolume>;
            let vol = if vol.is_cold() {
                loaded = match stmt {
                    Some(snap) => snap.volume(self, seg_id, cold)?,
                    None => match self.ensure_volume(seg_id)? {
                        Some(v) => v,
                        None => continue,
                    },
                };
                &*loaded
            } else {
                vol.mark_accessed();
                vol
            };
            // Tier 3: Per-volume hash index
            let row_ids = vol.row_ids()?;
            let mut vol_result: Option<i64> = None;
            if !has_missing {
                // Common path: no schema evolution, pass values directly (zero alloc)
                vol.unique_lookup_all(&vol_col_indices, values, |row_idx| {
                    let rid = row_ids.at(row_idx as usize);
                    if cold.is_dead(row_idx as usize) || deleted(rid) {
                        false
                    } else if seen.insert(rid) {
                        vol_result = Some(rid);
                        true
                    } else {
                        false
                    }
                })?;
            } else {
                // Schema-evolved volume: some columns missing (default matches).
                // Check only the columns that exist in the volume, cell by
                // cell through the row's group
                let present: Vec<(usize, usize)> = vol_col_indices
                    .iter()
                    .enumerate()
                    .filter(|&(_, &vi)| vi != usize::MAX)
                    .map(|(i, &vi)| (i, vi))
                    .collect();
                for (i, rid) in row_ids.iter().enumerate() {
                    if cold.is_dead(i) || deleted(rid) || !seen.insert(rid) {
                        continue;
                    }
                    let mut matches = true;
                    for &(val_idx, vi) in &present {
                        let v = vol.cell(vi, i)?;
                        if v.is_null() || v != *values[val_idx] {
                            matches = false;
                            break;
                        }
                    }
                    if matches {
                        vol_result = Some(rid);
                        break;
                    }
                }
            }
            if let Some(rid) = vol_result {
                // Verify this is the authoritative version. After UPDATE old→new
                // + seal, overlapping volumes can have the same row_id with
                // different values. The older volume's stale value is not
                // tombstoned (tombstone cleared when row_id appeared in the newer
                // volume). get_cold_row returns the newest version (newest-first).
                // Use column_defaults for columns missing from schema-evolved volumes.
                if seg_ids.len() > 1 {
                    let mut still_matches = true;
                    for (i, &ci) in col_indices.iter().enumerate() {
                        let ok = match self.get_authoritative_value(seg_ids, segs, rid, ci, stmt)? {
                            Some(v) => !v.is_null() && v == *values[i],
                            None => column_defaults[i] == *values[i],
                        };
                        if !ok {
                            still_matches = false;
                            break;
                        }
                    }
                    if !still_matches {
                        continue; // stale value in older volume, skip
                    }
                }
                return Ok(Some(rid));
            }
        }
        Ok(None)
    }

    /// Check if a row_id exists in any segment (not tombstoned).
    ///
    /// Used for constraint checking (PK/UNIQUE).
    pub fn row_exists(&self, row_id: i64) -> Result<bool> {
        let ts = self.tombstones.read().snapshot();
        if ts.contains_key(&row_id) {
            return Ok(false);
        }
        // Metadata-only check (binary search on row_ids). Does not access
        // column data, so no mark_accessed — should not pin volumes.
        let (seg_ids, segments) = {
            let room = MapRoom::make();
            let manifest = self.manifest.read();
            let seg_ids: Vec<(u64, i64, i64)> = manifest
                .segments
                .iter()
                .map(|m| (m.segment_id, m.min_row_id, m.max_row_id))
                .collect();
            let segments = self.map(room);
            (seg_ids, segments)
        };
        for (seg_id, min_id, max_id) in &seg_ids {
            if row_id < *min_id || row_id > *max_id {
                continue;
            }
            if let Some(cold) = segments.get(seg_id)
                && cold.locate_authoritative(row_id).is_some()
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// The cold rows of `row_ids`, normalized to the current schema, added to
    /// `out`. After ALTER TABLE ADD COLUMN, cold volumes may have fewer columns;
    /// the defaults fill them. The tombstones and volumes are taken once, so
    /// every id answers for one state; newest-first, so an overlapping id
    /// gives its newest copy. A volume whose publishing commit `cut` does not
    /// count holds no row yet. Only the target cold volume is reloaded.
    pub fn get_cold_rows_normalized(
        &self,
        row_ids: impl IntoIterator<Item = i64>,
        needed: Option<&[bool]>,
        cut: &crate::storage::mvcc::registry::CommitCut,
        out: &mut crate::core::RowVec,
    ) -> crate::core::Result<()> {
        let ts = self.tombstones.read().snapshot();
        // A tombstone of a commit `cut` does not count hides nothing yet
        let hidden = |id: &i64| ts.get(id).is_some_and(|seq| cut.sees(seq as i64));
        let mut row_ids = row_ids.into_iter();
        let mut one = None;
        if row_ids.size_hint().1 == Some(1) {
            one = row_ids.next();
            let Some(row_id) = one.filter(|id| !hidden(id)) else {
                return Ok(());
            };
            // Searched while the volumes are walked, so none is listed. One
            // that has yet to find its ids' order may read its file for it,
            // which is not done under the lock
            let room = MapRoom::make();
            let manifest = self.manifest.read();
            let segments = self.map(room);
            let (mut copy, mut ordered) = (None, true);
            for volume in manifest.segments.iter().rev() {
                if row_id < volume.min_row_id || row_id > volume.max_row_id {
                    continue;
                }
                if let Some(cold) = segments.get(&volume.segment_id) {
                    ordered = cold.volume.meta.row_order.get().is_some();
                    if !ordered {
                        break;
                    }
                    if let Some(idx) = place_in(cold, row_id, cut) {
                        copy = Some((volume.segment_id, cold, idx));
                        break;
                    }
                }
            }
            drop(manifest);
            if ordered {
                if let Some(copy) = copy
                    && let Some(row) = self.row_of_copy(row_id, copy, needed, cut)?
                {
                    out.push((row_id, row));
                }
                return Ok(());
            }
        }
        // Few volumes are listed in place, more in room made without the lock
        let mut few = [(0, 0, 0); 16];
        let mut many = Vec::new();
        let (seg_ids, segments): (&[(u64, i64, i64)], _) = loop {
            let room = MapRoom::make();
            let manifest = self.manifest.read();
            let oldest_first = manifest.segments.iter();
            let listed = oldest_first.map(|m| (m.segment_id, m.min_row_id, m.max_row_id));
            let count = listed.len();
            if let Some(few) = few.get_mut(..count) {
                for (slot, volume) in few.iter_mut().zip(listed) {
                    *slot = volume;
                }
                break (few, self.map(room));
            }
            if count <= many.capacity() {
                many.extend(listed);
                break (&many, self.map(room));
            }
            drop(manifest);
            many.reserve_exact(count);
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::volume::many_volumes_room_made();
        };
        #[cfg(feature = "test-failpoints")]
        let mut looked_up = false;
        'ids: for row_id in one.into_iter().chain(row_ids) {
            #[cfg(feature = "test-failpoints")]
            if std::mem::replace(&mut looked_up, true) {
                crate::storage::failpoints::volume::cold_row_fetched();
            }
            if hidden(&row_id) {
                continue;
            }
            for &(seg_id, min_id, max_id) in seg_ids.iter().rev() {
                if row_id < min_id || row_id > max_id {
                    continue;
                }
                if let Some(cold) = segments.get(&seg_id)
                    && let Some(idx) = place_in(cold, row_id, cut)
                {
                    let copy = (seg_id, cold, idx);
                    if let Some(row) = self.row_of_copy(row_id, copy, needed, cut)? {
                        out.push((row_id, row));
                    }
                    continue 'ids;
                }
            }
        }
        Ok(())
    }

    /// The row `row_id` read from the copy [`place_in`] found in a volume,
    /// None when the row is gone since
    #[inline(always)]
    fn row_of_copy(
        &self,
        row_id: i64,
        (seg_id, cold, idx): (u64, &ColdSegment, usize),
        needed: Option<&[bool]>,
        cut: &crate::storage::mvcc::registry::CommitCut,
    ) -> crate::core::Result<Option<crate::core::Row>> {
        let loaded;
        let vol = if cold.volume.is_cold() {
            // Through the file this capture pinned, so a segment a
            // compaction dropped since is still the one read
            loaded = match &cold.file {
                Some(handle) => self.ensure_pinned_volume(seg_id, handle)?,
                None => self.ensure_volume(seg_id)?,
            };
            match &loaded {
                Some(v) => v,
                // A segment without a pinned file that compaction removed,
                // which takes no born volume: fresh state
                None => return self.get_cold_row_normalized_retry(row_id, needed, cut),
            }
        } else {
            // The capture keeps the volume, so its shared count is left alone
            cold.volume.mark_accessed();
            &cold.volume
        };
        Ok(Some(row_of(vol, idx, &cold.mapping, needed)?))
    }

    /// Retry get_cold_row_normalized with a fresh consistent snapshot after compaction.
    fn get_cold_row_normalized_retry(
        &self,
        row_id: i64,
        needed: Option<&[bool]>,
        cut: &crate::storage::mvcc::registry::CommitCut,
    ) -> crate::core::Result<Option<crate::core::Row>> {
        self.ensure_columns();
        let (seg_ids, segments) = {
            let room = MapRoom::make();
            let manifest = self.manifest.read();
            let seg_ids: Vec<u64> = manifest
                .segments
                .iter()
                .rev()
                .map(|m| m.segment_id)
                .collect();
            let segments = self.map(room);
            (seg_ids, segments)
        };
        for seg_id in &seg_ids {
            if let Some(cold) = segments.get(seg_id)
                && cold.born.is_none_or(|seq| cut.sees(seq))
                && let Some(idx) = cold.locate_authoritative(row_id)
            {
                if cold.volume.is_cold() {
                    return Err(crate::core::Error::Internal {
                        message: format!(
                            "table '{}': cold volume reload failed for segment {}; \
                                 refusing to serve partial data",
                            self.table_name.read(),
                            seg_id
                        ),
                    });
                }
                cold.volume.mark_accessed();
                return Ok(Some(row_of(&cold.volume, idx, &cold.mapping, needed)?));
            }
        }
        Ok(None)
    }

    /// Check if a row_id actually exists in any loaded volume.
    /// Does NOT check tombstones. Used for idempotent WAL replay.
    /// Uses binary search on the volume's row_ids for O(log n) per segment.
    pub fn is_row_id_in_volume(&self, row_id: i64) -> Result<bool> {
        let (seg_ids, segments) = {
            let room = MapRoom::make();
            let manifest = self.manifest.read();
            let seg_ids: Vec<(u64, i64, i64)> = manifest
                .segments
                .iter()
                .map(|m| (m.segment_id, m.min_row_id, m.max_row_id))
                .collect();
            let segments = self.map(room);
            (seg_ids, segments)
        };
        for (seg_id, min_id, max_id) in &seg_ids {
            if row_id < *min_id || row_id > *max_id {
                continue;
            }
            if let Some(cold) = segments.get(seg_id)
                && cold.locate_authoritative(row_id).is_some()
            {
                return Ok(true);
            }
        }
        Ok(false)
    }
}
