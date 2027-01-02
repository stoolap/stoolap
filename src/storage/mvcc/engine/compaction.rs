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

/// RAII guard that clears an AtomicBool on drop. Used to release the
/// compaction_running flag even on early returns or panics.
pub(super) struct AtomicBoolGuard<'a>(pub(super) &'a AtomicBool);
impl Drop for AtomicBoolGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

impl MVCCEngine {
    /// Run compaction synchronously under the compaction_running flag.
    /// The flag prevents concurrent compaction from background and forced
    /// callers. Clears the flag on exit (including panics via drop guard).
    fn run_compaction_guarded(&self) -> Result<()> {
        let _guard = AtomicBoolGuard(&self.compaction_running);
        self.compact_volumes()?;
        // A log sync that failed before a manifest, in this compaction or the
        // one it waited for, refuses every write
        if let Some(ref pm) = *self.persistence {
            pm.check_wal_writable()?;
        }
        Ok(())
    }

    /// Runs the compaction a checkpoint runs after its seal, without the
    /// checkpoint's cut
    #[cfg(feature = "test-failpoints")]
    pub fn compact_for_test(&self) -> Result<()> {
        self.compact_after_checkpoint_forced()
    }

    /// Spawn compaction on a background thread. If compaction is already
    /// running, this is a no-op (the next checkpoint cycle will retry).
    /// Called from the background cleanup thread which owns Arc<Self>.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn spawn_compaction(self: &Arc<Self>) {
        // Try to claim the compaction slot. If already running, skip
        // compaction but still run eviction on this thread.
        if self
            .compaction_running
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            self.evict_idle_volumes();
            return;
        }
        let engine = Arc::clone(self);
        std::thread::spawn(move || {
            if let Err(e) = engine.run_compaction_guarded() {
                eprintln!("Warning: compact_volumes failed: {}", e);
            }
            engine.evict_idle_volumes();
        });
    }

    /// Run compaction synchronously, waiting for any in-flight background
    /// compaction to finish first. Used by PRAGMA CHECKPOINT, close_engine,
    /// restore, and v0.3.7 migration.
    pub(super) fn compact_after_checkpoint_forced(&self) -> Result<()> {
        // Claim the compaction slot, waiting for any background compaction.
        // CAS loop: if background thread holds the flag, spin until it clears.
        // Once we claim it, no background thread can start a new compaction.
        while self
            .compaction_running
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            #[allow(clippy::disallowed_methods)]
            // only a background thread holds it; wasm32 has none
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        self.run_compaction_guarded()
    }

    /// Whether a compaction planned on `mgr` and `store` at `definition` may
    /// publish over `inputs`; called under the DDL guard every table and
    /// column change takes
    fn compaction_stands(
        &self,
        table_name: &str,
        mgr: &Arc<crate::storage::volume::manifest::SegmentManager>,
        store: &Arc<VersionStore>,
        definition: u64,
        inputs: &[u64],
    ) -> bool {
        self.name_binds(table_name, mgr, store)
            && mgr.definition_epoch() == definition
            && mgr.holds_all(inputs)
    }

    /// Whether `table_name` still names `mgr` and `store`: a rename may
    /// have given the name to another table since they were taken
    pub(super) fn name_binds(
        &self,
        table_name: &str,
        mgr: &Arc<crate::storage::volume::manifest::SegmentManager>,
        store: &Arc<VersionStore>,
    ) -> bool {
        (self.segment_managers.read().get(table_name))
            .is_some_and(|current| Arc::ptr_eq(current, mgr))
            && (self.version_stores.read().get(table_name))
                .is_some_and(|current| Arc::ptr_eq(current, store))
    }

    fn compact_volumes(&self) -> Result<()> {
        if !self
            .persistence
            .as_ref()
            .as_ref()
            .is_some_and(|pm| pm.is_enabled())
        {
            return Ok(());
        }

        let (compact_threshold, target_volume_rows) = {
            let c = self.config.read();
            (
                c.persistence.compact_threshold as usize,
                c.persistence.target_volume_rows,
            )
        };
        let compact_threshold = compact_threshold.max(2);

        let tables_to_compact: Vec<(
            String,
            Arc<crate::storage::volume::manifest::SegmentManager>,
        )> = {
            let mgrs = self.segment_managers.read();
            mgrs.iter()
                .filter(|(_, mgr)| {
                    // Without a listed volume a rewrite cannot see every copy
                    // of a row, so it could drop a tombstone that still hides
                    // one; a read-only table's files are left as they are
                    if mgr.is_restricted() {
                        return false;
                    }
                    // Only count sub-target volumes toward threshold.
                    let sub_target = mgr.sub_target_segment_count(target_volume_rows);
                    if sub_target > compact_threshold {
                        return true;
                    }
                    // Sub-target volumes exist AND tombstones exist: the sub-target
                    // volumes likely contain new versions of tombstoned rows.
                    // Compact to merge new versions back into at-target volumes.
                    if sub_target >= 2 && !mgr.is_tombstone_set_empty() {
                        return true;
                    }
                    // Copies a seal left without authority are dropped by a rewrite
                    if mgr.has_dead_copies() {
                        return true;
                    }
                    if mgr.has_v4_volumes() {
                        return true;
                    }
                    // Tombstones exist even without sub-target volumes (pure DELETE).
                    // At-target volumes with tombstoned rows need cleanup.
                    if sub_target == 0 && !mgr.is_tombstone_set_empty() && mgr.segment_count() >= 1
                    {
                        return true;
                    }
                    // Split oversized volumes that exceed 150% of target.
                    let oversized_threshold = target_volume_rows * 3 / 2;
                    if mgr.max_segment_row_count() > oversized_threshold {
                        return true;
                    }
                    // Volumes not yet checked against a clustering key
                    if mgr.recluster_pending() && mgr.segment_count() >= 1 {
                        return true;
                    }
                    false
                })
                .map(|(name, mgr)| (name.clone(), Arc::clone(mgr)))
                .collect()
        };

        if tables_to_compact.is_empty() {
            return Ok(());
        }
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::compaction_candidates_chosen();

        'tables: for (table_name, chosen) in &tables_to_compact {
            // The manager, schema and store of one table, under the DDL guard
            // a rename takes; the publication checks the name still binds them
            let (mgr, generation, definition, recluster_request, schema, schema_version, store) = {
                let _ddl = self.ddl_guard();
                // The name may since bind a manager the filter above never judged
                let mgr = Arc::clone(chosen);
                if !(self.segment_managers.read().get(table_name))
                    .is_some_and(|current| Arc::ptr_eq(current, &mgr))
                {
                    continue;
                }
                let generation = mgr.schema_generation();
                if generation & 1 != 0 {
                    continue;
                }
                // Taken once: a preparation done again keeps it
                let definition = mgr.definition_epoch();
                // The request is read before the schema: a key set between the
                // two opens a newer request, which this cycle cannot close
                let recluster_request = mgr.recluster_request();
                let Some(store) = self.version_stores.read().get(table_name).cloned() else {
                    continue;
                };
                let schemas = self.schemas.read();
                let Some(schema) = schemas.get(table_name).cloned() else {
                    continue;
                };
                let schema_version = self.ddl.schema_epoch.load(Ordering::Acquire);
                (
                    mgr,
                    generation,
                    definition,
                    recluster_request,
                    schema,
                    schema_version,
                    store,
                )
            };

            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::volume::maintenance_schema_taken();

            // Per-table snapshot and view gating: capture the current reader
            // bound for each table to close the TOCTOU window. A reader starting
            // between tables must not cause earlier compacted tables to lose
            // visible rows.
            let compact_seal_seq_limit = self.registry.min_reader_seq().map(|s| s as u64);
            // Planning's estimate of the tombstones a rewrite applies
            let planned_limit = self.registry.maintenance_limit() as u64;

            // Targeted compaction: only rewrite volumes that need work.
            // At-target volumes are left untouched to minimize disk I/O.
            //
            // Categories:
            // - Sub-target (< target_volume_rows): small volumes to merge together
            // - Oversized (> target * 3/2): large volumes to split
            // - At-target: properly sized, never rewrite
            let (old_ids, volumes, dead, tombstones, outside) = {
                // Planning reads the manifest for metadata only and lets it
                // go before any volume is read: a seal holds the table's
                // fence while it waits for the manifest, and DML waits on
                // the fence
                let ts = mgr.tombstone_set();
                let oversized_threshold = target_volume_rows * 3 / 2;

                // (segment id, row count, whether size or tombstones already
                // call for a rewrite, whether a snapshot defers it) of every
                // volume, in manifest order
                let mut planned: Vec<(u64, usize, bool, bool)> = Vec::new();
                // Per volume, whether its size alone puts it in the batch: a
                // sub-target volume with no tombstones to shed. The rewrite
                // acceptance rule below applies to those only
                let mut size_only: Vec<bool> = Vec::new();
                let mut deferred = false;
                // The one V4 volume a cycle rewrites for its format alone
                let mut v4_position: Option<usize> = None;
                {
                    // The map under the manifest guard: a volume a
                    // registration added is in both, with its birth
                    let manifest = mgr.manifest();
                    let segs = mgr.segments_raw();
                    for seg in manifest.segments.iter() {
                        // Skip volumes sealed after the earliest snapshot began.
                        // seal_seq = cutoff used during extraction. A volume with
                        // seal_seq <= limit contains only pre-snapshot data (safe).
                        // seal_seq > limit means the volume may have post-snapshot data.
                        let unborn = segs
                            .get(&seg.segment_id)
                            .is_some_and(|cs| cs.born.is_some());
                        if unborn
                            || compact_seal_seq_limit
                                .is_some_and(|limit| seg.seal_seq > 0 && seg.seal_seq > limit)
                        {
                            deferred = true;
                            planned.push((seg.segment_id, seg.row_count, false, true));
                            size_only.push(false);
                            continue;
                        }
                        // Tombstoned rows that compaction can actually apply:
                        // only tombstones with commit_seq < limit (the others
                        // will be preserved, so rewriting is pointless).
                        let tombstoned = !ts.is_empty()
                            && segs.get(&seg.segment_id).is_some_and(|cs| {
                                cs.volume.meta.row_ids.iter().any(|rid| {
                                    ts.get(&rid)
                                        .is_some_and(|commit_seq| commit_seq < planned_limit)
                                })
                            });
                        // Copies that never got authority are dropped by a
                        // rewrite whatever the snapshots, since no one sees them
                        let shed_dead = manifest.dead_copies.contains_key(&seg.segment_id);
                        // Sub-target: merge together to reach target size.
                        // Oversized: needs splitting. At-target: only with
                        // tombstones to shed
                        let sub_target = seg.row_count < target_volume_rows;
                        let oversized = seg.row_count > oversized_threshold;
                        let own_reason = oversized || tombstoned || shed_dead;
                        let v4 = v4_position.is_none()
                            && !own_reason
                            && segs.get(&seg.segment_id).is_some_and(|cs| {
                                cs.file.as_ref().is_some_and(|file| file.is_v4())
                            });
                        if v4 {
                            v4_position = Some(planned.len());
                        }
                        // The V4 volume is a selection only, its size work
                        // included, so the limit counts it
                        let rewrite = (sub_target && !v4) || own_reason;
                        planned.push((seg.segment_id, seg.row_count, rewrite, false));
                        size_only.push(sub_target && !own_reason && !v4);
                    }
                }
                // Let go before any volume is loaded, so a commit meanwhile
                // does not copy the map because of this reference
                drop(ts);

                // A table rewrites the volumes not in its key order, row id
                // order without a key, which the metadata answers. A key's
                // verdict is decided once, a cold volume loaded to decide,
                // and a cycle decides at most compact_threshold of
                // them and rewrites at most as many beyond the volumes
                // size or tombstones call for, the ones the closure below
                // pulls in included, so what a cycle loads and rewrites
                // stays bounded. The request closes once a cycle finds
                // every volume in order, none left undecided, unselected
                // or deferred behind a snapshot
                let mut base: Vec<bool> = planned.iter().map(|entry| entry.2).collect();
                let mut selected: Vec<usize> = Vec::new();
                let mut all_checked = !deferred;
                if recluster_request.is_some() {
                    let key = &schema.cluster_key;
                    let mut decided = 0usize;
                    for (position, entry) in planned.iter().enumerate() {
                        if entry.3 {
                            continue;
                        }
                        let in_order = match mgr.known_key_order(entry.0, key) {
                            Some(in_order) => in_order,
                            None if decided < compact_threshold => {
                                decided += 1;
                                mgr.decide_key_order(entry.0, key)?
                            }
                            None => {
                                all_checked = false;
                                continue;
                            }
                        };
                        if in_order {
                            continue;
                        }
                        if selected.len() >= compact_threshold {
                            all_checked = false;
                            continue;
                        }
                        selected.push(position);
                    }
                }
                // The V4 volume joins as the last selection, so the volumes
                // its overlap pulls in count against the limit, one without a
                // recluster: past it, the V4 volume goes alone
                let recluster_selected = !selected.is_empty();
                let selection_limit = if recluster_selected {
                    compact_threshold
                } else {
                    1
                };
                if let Some(position) = v4_position
                    && !selected.contains(&position)
                {
                    selected.push(position);
                }

                // Volumes take precedence by manifest position, newest last,
                // and the rewrite takes the position of the batch's first
                // member. A volume left between two members that shares a
                // row with the batch would then win over a newer copy of it
                // or lose to an older one, so the batch is closed over
                // overlap, within the limit, and one deferred behind a
                // snapshot holds the table for this cycle
                // Rewrite acceptance: a volume that size alone put in the
                // batch is rewritten only for peers of its own order and
                // only when the batch removes a volume with it, so a
                // near-target volume does not go through a rewrite for a
                // volume forty times smaller or for one that ends up as a
                // remainder anyway. A member with tombstones to shed,
                // oversized, or out of key order keeps its own reason.
                // The closure over overlap may pull volumes back in; the
                // size-only members are judged again on the closed batch
                // and the closure taken again, since what the closure adds
                // cannot be left out
                let (held, reduced) = {
                    let segs = mgr.segments_raw();
                    let ids_of = |id: u64| {
                        segs.get(&id)
                            .map(|cs| &*cs.volume.meta.row_ids)
                            .unwrap_or(RowIds::none())
                    };
                    accept_batch(
                        &mut planned,
                        &mut base,
                        &size_only,
                        &mut selected,
                        selection_limit,
                        target_volume_rows,
                        ids_of,
                    )
                };
                let reclustering = selected.iter().any(|&p| Some(p) != v4_position);
                if let Some(request) = recluster_request
                    && all_checked
                    && !reduced
                    && !reclustering
                {
                    mgr.recluster_done(request);
                }
                if held {
                    continue;
                }
                let members: Vec<usize> = planned
                    .iter()
                    .enumerate()
                    .filter(|(_, entry)| entry.2)
                    .map(|(position, _)| position)
                    .collect();
                if members.is_empty() {
                    continue;
                }
                // A lone volume that size alone put in the batch waits for
                // more to accumulate. One with tombstones to shed, an
                // oversized one, or one out of its table's key order is
                // rewritten alone
                if members.len() == 1 && selected.is_empty() && size_only[members[0]] {
                    continue;
                }
                let merge: Vec<(u64, usize)> = planned
                    .into_iter()
                    .filter(|entry| entry.2)
                    .map(|entry| (entry.0, entry.1))
                    .collect();
                #[cfg(feature = "test-failpoints")]
                crate::storage::failpoints::volume::compaction_planned();

                // Load only the merge-candidate volumes (not the entire table).
                // Cold volumes are loaded on demand via ensure_volume.
                let old_ids: Vec<u64> = merge.iter().map(|entry| entry.0).collect();
                let segs = mgr.segments_raw();
                // A volume some reader may not see is left out of every batch
                if old_ids
                    .iter()
                    .any(|id| segs.get(id).is_some_and(|cs| cs.born.is_some()))
                {
                    continue;
                }
                let mut vols: Vec<(u64, Arc<crate::storage::volume::writer::FrozenVolume>)> =
                    old_ids
                        .iter()
                        .filter_map(|id| segs.get(id).map(|cs| (*id, Arc::clone(&cs.volume))))
                        .collect();
                // From the same capture as the volumes, in the same order
                let mut dead: Vec<Option<Arc<[u32]>>> = old_ids
                    .iter()
                    .filter_map(|id| segs.get(id).map(|cs| cs.dead.clone()))
                    .collect();
                drop(segs);

                // Every manifest entry must have a loaded volume.
                if vols.len() != old_ids.len() {
                    continue;
                }
                let mut removed = false;
                for (seg_id, vol) in &mut vols {
                    if vol.is_cold() {
                        match mgr.ensure_volume(*seg_id)? {
                            Some(loaded) => *vol = loaded,
                            None => {
                                removed = true;
                                break;
                            }
                        }
                    }
                }
                if removed {
                    continue;
                }
                // Newest first for the dedup: precedence is manifest
                // position, and old_ids holds the batch in manifest order
                vols.reverse();
                dead.reverse();
                // Under the DDL guard, so no seal's transfer is halfway; the
                // segments with them, to find the copies outside the batch
                let (ts, segs_then) = {
                    let _ddl = self.ddl_guard();
                    let ts = mgr.tombstone_set();
                    #[cfg(feature = "test-failpoints")]
                    crate::storage::failpoints::volume::compaction_tombstones_taken(
                        self.ddl.serial.is_locked(),
                    );
                    (ts, mgr.segments_raw())
                };
                // Each with the id range the manifest records for it, when it
                // still does, so a volume no candidate falls in is not read
                let outside: Vec<OutsideVolume> = {
                    let manifest = mgr.manifest();
                    segs_then
                        .iter()
                        .filter(|(id, _)| !old_ids.contains(id))
                        .map(|(id, cs)| {
                            let bounds = manifest
                                .segments
                                .iter()
                                .find(|m| m.segment_id == *id)
                                .map(|m| (m.min_row_id, m.max_row_id));
                            (Arc::clone(&cs.volume), bounds)
                        })
                        .collect()
                };
                (old_ids, Arc::new(vols), dead, ts, outside)
            };
            // Read after the tombstones were taken: one below it belongs to a
            // complete commit every snapshot and view sees
            let tombstone_limit = self.registry.maintenance_limit() as u64;

            let vol_mappings: Vec<_> = volumes
                .iter()
                .map(|(seg_id, _)| mgr.get_volume_mapping(*seg_id, &schema))
                .collect();
            // Just before the rewrite is visible: a point that has not seen
            // every tombstone it applies would need the rows they hid
            let raise_history_mark = || store.raise_history_mark(tombstone_limit as i64 - 1);
            let unique_columns = store.get_unique_non_pk_index_columns();
            // The identities of the indexes to cover, read under the DDL
            // guard the index DDL runs under
            let identities = {
                let _ddl = self.ddl_guard();
                crate::storage::volume::side_index::schema_entries(&store.side_index_defs())
            };
            if mgr.check_schema_generation(generation).is_err() {
                continue;
            }

            // Streaming compaction: iterate volumes newest-first, dedup by row_id,
            // collect only (row_id, volume_index, row_index) references, then sort
            // and stream into VolumeBuilder. This avoids materializing all Row objects
            // at once (which would be 2-3x the table size for large tables).
            let mut seen = KeySet::default();
            let mut live_refs: Vec<(i64, usize, usize)> = Vec::new(); // (row_id, vol_idx, row_idx)

            // The tombstones this compaction applies, as (row_id, commit_seq):
            // the cleanup removes those whose sequence is still current
            let mut applied_tombstones: Vec<(i64, u64)> = Vec::new();
            // The newest copy in the batch of each tombstoned row, until the
            // copies outside the batch are known
            let mut tombstoned: Vec<(i64, u64, usize, usize)> = Vec::new();

            for (vol_idx, (_seg_id, vol)) in volumes.iter().enumerate() {
                let dead = dead[vol_idx].as_deref().unwrap_or(&[]);
                for (i, row_id) in vol.row_ids()?.iter().enumerate() {
                    // A copy that never got authority is no row at all
                    if !dead.is_empty() && dead.binary_search(&(i as u32)).is_ok() {
                        continue;
                    }
                    // Apply tombstone only if it was committed below the maintenance
                    // limit (safe to physically remove). Tombstones created after
                    // are preserved — the row stays in the merged volume so snapshots
                    // can still see it via versioned tombstone filtering.
                    // A tombstone names the row id, so every copy of it goes and
                    // its pair is taken once
                    if let Some(commit_seq) =
                        applied_commit_seq(&tombstones, row_id, tombstone_limit)
                    {
                        if seen.insert(row_id) {
                            tombstoned.push((row_id, commit_seq, vol_idx, i));
                        }
                        continue;
                    }
                    if seen.insert(row_id) {
                        live_refs.push((row_id, vol_idx, i));
                    }
                }
            }
            // A copy outside the batch would outlive the tombstone: the row
            // stays, newest copy and tombstone, for a batch that holds all
            let candidates: KeySet<i64> = tombstoned.iter().map(|t| t.0).collect();
            let held = held_outside(&outside, &candidates);
            let mut kept: Vec<(i64, usize, usize)> = Vec::new();
            for (row_id, commit_seq, vol_idx, i) in tombstoned {
                if held.contains(&row_id) {
                    kept.push((row_id, vol_idx, i));
                } else {
                    applied_tombstones.push((row_id, commit_seq));
                }
            }
            if !kept.is_empty() {
                // Both lists run by volume and position: merged, each volume
                // stays one run in its physical order, as the key merge reads it
                let mut kept = kept.into_iter().peekable();
                let mut merged = Vec::with_capacity(live_refs.len() + kept.len());
                for entry in live_refs.drain(..) {
                    while let Some(k) = kept.next_if(|k| (k.1, k.2) < (entry.1, entry.2)) {
                        merged.push(k);
                    }
                    merged.push(entry);
                }
                merged.extend(kept);
                live_refs = merged;
            }
            drop(outside);
            // Let go of the full map: from here to the cleanup only the
            // applied pairs are needed
            drop(tombstones);
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::volume::compaction_deduped(applied_tombstones.len());

            if live_refs.is_empty() {
                // Under the DDL guard, so no seal's transfer is halfway
                let _ddl = self.ddl_guard();
                if !self.compaction_stands(table_name, &mgr, &store, definition, &old_ids) {
                    continue;
                }
                raise_history_mark();
                let cleanup = mgr.open_cleanup();
                // All rows in merged volumes are tombstoned. Remove those
                // volumes and their tombstones, but keep unmerged volumes intact.
                mgr.replace_segments_atomic_remove_only(&old_ids)?;
                // Only clear tombstones that were actually applied during compaction.
                // Post-snapshot tombstones are preserved for snapshot visibility.
                mgr.remove_applied_tombstones(&applied_tombstones);
                drop(cleanup);

                // Persist manifest BEFORE deleting files (same safety as non-empty path).
                // Written out under the DDL guard, so the manifest never shows a
                // statement halfway: its schema change, its log record and its
                // manifest record go out together or not at all
                if let Err(e) = mgr.persist_manifest_only(self.persistence.as_ref().as_ref()) {
                    eprintln!(
                        "Warning: Failed to persist manifest after compaction for {}: {}",
                        table_name, e
                    );
                    continue;
                }

                let Some(vol_table_dir) = mgr.table_dir() else {
                    continue;
                };
                // A file read by a volume some reader may still hold is
                // removed when the last holder lets go; the others now
                let old_filenames: KeySet<String> = volumes
                    .iter()
                    .filter(|(_, vol)| !vol.retire_file())
                    .map(|(id, _)| format!("vol_{:016x}.vol", id))
                    .collect();
                if let Ok(entries) = std::fs::read_dir(&vol_table_dir) {
                    for entry in entries.flatten() {
                        let path = entry.path();
                        if let Some(fname) = path.file_name().and_then(|n| n.to_str())
                            && old_filenames.contains(fname)
                        {
                            // Through the registry, so a reader that
                            // pinned this file keeps it until it lets go
                            crate::storage::volume::writer::VolumeFile::shared(&path).retire();
                        }
                    }
                }
                let sides = crate::storage::volume::secondary::SideFiles::in_dir(&vol_table_dir);
                for (id, _) in volumes.iter() {
                    sides.retire_for(&vol_table_dir.join(format!("vol_{:016x}.vol", id)));
                }
                continue;
            }

            // Build compacted volumes, splitting at target_volume_rows boundary.
            // Only one Row is materialized at a time, avoiding O(N) memory.
            let Some(vol_table_dir) = mgr.table_dir() else {
                continue;
            };
            let compress = self.config.read().persistence.volume_compression;

            // The merged volumes hold their rows in row id order, or in key
            // order for a clustered table, read through each volume's mapping
            // Inputs in the key's order merge, one row group of key columns
            // per input at a time, the merge checking the order as it goes;
            // an input known to be out of order sends the batch to the sort,
            // with the key columns loaded whole
            let mut key_held_peak = 0usize;
            // A key column an input stores in another type than the key's
            // now is ordered by its values' casts, which only the sort does
            let retyped_key = schema.cluster_key.iter().any(|&column| {
                let data_type = schema.columns[column].data_type;
                volumes
                    .iter()
                    .zip(&vol_mappings)
                    .any(|((_, vol), mapping)| match mapping.sources.get(column) {
                        _ if mapping.is_identity => vol.columns.data_type(column) != data_type,
                        Some(crate::storage::volume::writer::ColSource::Volume(v)) => {
                            vol.columns.data_type(*v) != data_type
                        }
                        Some(crate::storage::volume::writer::ColSource::Default(value)) => {
                            !value.is_null() && value.data_type() != data_type
                        }
                        None => false,
                    })
            });
            let merged = if schema.cluster_key.is_empty()
                || retyped_key
                || volumes
                    .iter()
                    .any(|(id, _)| mgr.known_key_order(*id, &schema.cluster_key) == Some(false))
            {
                None
            } else {
                crate::storage::volume::merge::merge_key_order(
                    &schema,
                    &volumes,
                    &vol_mappings,
                    &live_refs,
                )?
            };
            if let Some(merged) = merged {
                #[cfg(feature = "test-failpoints")]
                crate::storage::failpoints::volume::key_order_merged();
                key_held_peak = merged.peak_held_bytes;
                live_refs = merged.refs;
            } else if schema.cluster_key.is_empty() {
                live_refs.sort_unstable_by_key(|(id, _, _)| *id);
            } else {
                use crate::storage::volume::writer::ColSource;
                // The key columns are compared in place, cell against cell,
                // through one column handle per key column per volume; a
                // column a volume predates is its default for every row
                use crate::storage::volume::column::ColumnData;
                let mut key_cells: Vec<Vec<Option<&ColumnData>>> = Vec::new();
                let mut key_defaults: Vec<Vec<Option<Value>>> = Vec::new();
                // By key column, by volume: a column stored in another type
                // than the key's now, compared by its values' casts
                let mut key_retyped: Vec<Vec<bool>> = Vec::new();
                for &column in &schema.cluster_key {
                    let data_type = schema.columns[column].data_type;
                    let mut cells = Vec::with_capacity(volumes.len());
                    let mut defaults = Vec::with_capacity(volumes.len());
                    let mut retyped = Vec::with_capacity(volumes.len());
                    for (vol_idx, (_, vol)) in volumes.iter().enumerate() {
                        let mapping = &vol_mappings[vol_idx];
                        let (source, default) = if mapping.is_identity {
                            (Some(column), None)
                        } else {
                            match mapping.sources.get(column) {
                                Some(ColSource::Volume(v)) => (Some(*v), None),
                                Some(ColSource::Default(value)) => {
                                    (None, Some(value.coerce_to_type(data_type)))
                                }
                                None => (None, Some(Value::null_unknown())),
                            }
                        };
                        let cell = source.and_then(|v| vol.columns.get(v).ok());
                        retyped.push(cell.is_some_and(|c| c.data_type() != data_type));
                        cells.push(cell);
                        defaults.push(default);
                    }
                    key_cells.push(cells);
                    key_defaults.push(defaults);
                    key_retyped.push(retyped);
                }
                // A retyped key column's cells, cast once before the sort
                let key_cast: Vec<Vec<Option<Vec<Value>>>> = key_cells
                    .iter()
                    .zip(&key_retyped)
                    .zip(&schema.cluster_key)
                    .map(|((cells, retyped), &column)| {
                        let data_type = schema.columns[column].data_type;
                        cells
                            .iter()
                            .zip(retyped)
                            .map(|(cell, &retyped)| match cell {
                                Some(cell) if retyped => Some(
                                    (0..cell.len())
                                        .map(|i| cell.get_value(i).coerce_to_type(data_type))
                                        .collect(),
                                ),
                                _ => None,
                            })
                            .collect()
                    })
                    .collect();
                let null = Value::null_unknown();
                let default_of =
                    |k: usize, vol_idx: usize| key_defaults[k][vol_idx].as_ref().unwrap_or(&null);
                let cast_of = |k: usize, at: (usize, usize)| {
                    key_cast[k][at.0].as_ref().map(|values| &values[at.1])
                };
                let compare_key = |k: usize, a: (usize, usize), b: (usize, usize)| {
                    match (cast_of(k, a), cast_of(k, b)) {
                        (Some(va), Some(vb)) => {
                            return crate::storage::volume::seal::compare_key_values(va, vb)
                        }
                        (Some(va), None) => {
                            return match key_cells[k][b.0] {
                                Some(cb) => cb.compare_cell_with_value(b.1, va).reverse(),
                                None => crate::storage::volume::seal::compare_key_values(
                                    va,
                                    default_of(k, b.0),
                                ),
                            }
                        }
                        (None, Some(vb)) => {
                            return match key_cells[k][a.0] {
                                Some(ca) => ca.compare_cell_with_value(a.1, vb),
                                None => crate::storage::volume::seal::compare_key_values(
                                    default_of(k, a.0),
                                    vb,
                                ),
                            }
                        }
                        (None, None) => {}
                    }
                    match (key_cells[k][a.0], key_cells[k][b.0]) {
                        (Some(ca), Some(cb)) => ca.compare_cells(a.1, cb, b.1),
                        (Some(ca), None) => ca.compare_cell_with_value(a.1, default_of(k, b.0)),
                        (None, Some(cb)) => cb
                            .compare_cell_with_value(b.1, default_of(k, a.0))
                            .reverse(),
                        (None, None) => crate::storage::volume::seal::compare_key_values(
                            default_of(k, a.0),
                            default_of(k, b.0),
                        ),
                    }
                };
                let mut order: Vec<u32> = (0..live_refs.len() as u32).collect();
                order.sort_unstable_by(|&a, &b| {
                    let (ra, rb) = (live_refs[a as usize], live_refs[b as usize]);
                    (0..schema.cluster_key.len())
                        .map(|k| compare_key(k, (ra.1, ra.2), (rb.1, rb.2)))
                        .find(|o| *o != std::cmp::Ordering::Equal)
                        .unwrap_or_else(|| ra.0.cmp(&rb.0))
                });
                live_refs = order.iter().map(|&i| live_refs[i as usize]).collect();
            }

            // Split live_refs into target-sized chunks and build one volume per chunk.
            // Row-group aligned split: round to 64K boundary so every volume
            // has complete row groups. Optimal for LZ4 compression and zone maps.
            let chunk_size = compaction_chunk_rows(target_volume_rows);
            // The outputs hold rows of the inputs only, so the newest seal
            // among the inputs bounds the commits they hold
            let inputs_seal_seq = mgr
                .manifest()
                .segments
                .iter()
                .filter(|meta| old_ids.contains(&meta.segment_id))
                .map(|meta| meta.seal_seq)
                .max()
                .unwrap_or(0);
            let mut new_volumes: Vec<(
                u64,
                Arc<crate::storage::volume::writer::FrozenVolume>,
                crate::storage::volume::manifest::SegmentMeta,
            )> = Vec::new();
            // Each output's side file, built and opened with it
            let mut new_sides: Vec<Option<Arc<crate::storage::volume::secondary::IndexFile>>> =
                Vec::new();
            let mut prepare_error: Option<Error> = None;

            // The rows move column by column in bounded batches, each
            // input read through its mapping, a warm input one row group
            // at a time
            let mut transfer = crate::storage::volume::transfer::Transfer::new(
                &schema,
                &volumes,
                &vol_mappings,
                &live_refs,
            )?;
            transfer.null_unstorable_casts();
            // Whether a row was written NULL, and whether one is read by some reader
            let (mut nulled, mut nulled_read) = (false, false);
            // Each output goes to its file as the batches arrive: one row
            // group of typed buffers at a time, the unique indexes built
            // from the batches, the volume published over the file
            'prepare: for chunk in live_refs.chunks(chunk_size) {
                let compact_vol_id = crate::storage::volume::io::next_volume_id();
                let mut writer = match crate::storage::volume::output::VolumeFileWriter::new(
                    &vol_table_dir,
                    compact_vol_id,
                    &schema,
                    chunk.len(),
                    compress,
                ) {
                    Ok(writer) => writer,
                    Err(error) => {
                        prepare_error = Some(error);
                        break 'prepare;
                    }
                };
                if !schema.cluster_key.is_empty() {
                    writer.allow_any_row_order();
                }
                writer.index_unique_sets(
                    unique_columns
                        .iter()
                        .map(|(col_indices, _)| col_indices.clone())
                        .collect(),
                );
                transfer.begin_output();
                for batch in chunk.chunks(crate::storage::volume::transfer::TRANSFER_BATCH_ROWS) {
                    if let Err(error) = transfer.append(batch, &mut writer) {
                        prepare_error = Some(error);
                        break 'prepare;
                    }
                    // A time no table stores goes NULL only in a copy a newer one hides from every reader
                    let fresh: Vec<i64> = transfer.nulled_rows().collect();
                    if !fresh.is_empty() {
                        nulled = true;
                        transfer.clear_nulled();
                        let newest = old_ids.last().copied().unwrap_or_default();
                        if !mgr.hidden_after(&fresh, newest) {
                            nulled_read = true;
                            break 'prepare;
                        }
                    }
                }
                let (compacted, compacted_path) = match writer.finish() {
                    Ok(output) => output,
                    Err(error) => {
                        prepare_error = Some(error);
                        break 'prepare;
                    }
                };
                // An output that cannot be read back fails the rewrite
                match crate::storage::volume::secondary::build_side_for(
                    &compacted,
                    &compacted_path,
                    compact_vol_id,
                    &identities,
                ) {
                    Ok(side) => new_sides.push(side),
                    Err(error) => {
                        let _ = std::fs::remove_file(&compacted_path);
                        prepare_error = Some(error.into());
                        break 'prepare;
                    }
                }
                let (min_id, max_id) = compacted.id_bounds().unwrap_or((0, 0));
                new_volumes.push((
                    compact_vol_id,
                    Arc::new(compacted),
                    crate::storage::volume::manifest::SegmentMeta {
                        segment_id: compact_vol_id,
                        file_path: std::path::PathBuf::new(),
                        row_count: chunk.len(),
                        min_row_id: min_id,
                        max_row_id: max_id,
                        creation_lsn: 0,
                        seal_seq: inputs_seal_seq,
                        schema_version,
                    },
                ));
            }

            let _ = key_held_peak;

            if prepare_error.is_some() || nulled_read || new_volumes.is_empty() {
                // Clean up any volumes we did write before failure, and
                // their side files
                drop(new_sides);
                for (vid, _, _) in &new_volumes {
                    let fname = format!("vol_{:016x}.vol", vid);
                    let path = vol_table_dir.join(fname);
                    let _ = std::fs::remove_file(&path);
                    crate::storage::volume::secondary::retire_side_of(&path);
                }
                if let Some(error) = prepare_error {
                    return Err(error);
                }
                continue;
            }

            // Atomically register all new volumes and remove old segments.
            let new_ids: Vec<u64> = new_volumes.iter().map(|entry| entry.0).collect();
            // The publication is prepared outside the DDL guard (owners
            // taken, visibility decided), then decided and committed under
            // it: an output's side file none of whose columns still stands
            // for a current index is taken out and discarded after the
            // guard, since its removal takes the file registry and the disk
            let mut prepared = mgr.prepare_replacement(new_volumes, &old_ids, new_sides);
            let mut stale_sides: Vec<Arc<crate::storage::volume::secondary::IndexFile>> =
                Vec::new();
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::volume::side_files_built();
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::volume::compaction_outputs_built();
            // A preparation the segments moved under (a seal registered
            // between the preparation and the guard) comes back from the
            // commit and is prepared again outside the guard, the
            // identities compared again before the next commit
            let cleanup = mgr.open_cleanup();
            loop {
                let ddl = self.ddl_guard();
                // Written over a table, a column definition or inputs a change
                // has replaced since: the outputs go and the volumes stay
                if !self.compaction_stands(table_name, &mgr, &store, definition, &old_ids) {
                    drop(ddl);
                    let (volumes, _, sides) = prepared.into_parts();
                    drop(sides);
                    for (vid, _, _) in &volumes {
                        let path = vol_table_dir.join(format!("vol_{:016x}.vol", vid));
                        let _ = std::fs::remove_file(&path);
                        crate::storage::volume::secondary::retire_side_of(&path);
                    }
                    for side in stale_sides {
                        crate::storage::volume::secondary::discard_side(side);
                    }
                    #[cfg(feature = "test-failpoints")]
                    crate::storage::failpoints::volume::stale_publication_discarded();
                    continue 'tables;
                }
                let current =
                    crate::storage::volume::side_index::schema_entries(&store.side_index_defs());
                let stale: Vec<u64> = prepared
                    .sides()
                    .filter(|(_, side)| {
                        !crate::storage::volume::secondary::still_covers(side, &current)
                    })
                    .map(|(id, _)| id)
                    .collect();
                for id in stale {
                    stale_sides.extend(prepared.uncover(id));
                }
                #[cfg(feature = "test-failpoints")]
                crate::storage::failpoints::volume::side_files_compared();
                // The outputs' mappings are computed against the schema current
                // now, under the schema cache's read lock held until they are
                // visible, as a seal's registration does: a change completing
                // during the rewrite is then either before this publication,
                // and its propagation covers the outputs, or after it
                let schemas = self.schemas.read();
                let outcome = mgr.commit_replacement_with(
                    prepared,
                    schemas.get(table_name).map(|s| &**s),
                    raise_history_mark,
                );
                drop(schemas);
                drop(ddl);
                match outcome? {
                    Ok(()) => break,
                    Err(stale) => {
                        let (volumes, ids, sides) = (*stale).into_parts();
                        prepared = mgr.prepare_replacement(volumes, &ids, sides);
                    }
                }
            }
            for side in stale_sides {
                crate::storage::volume::secondary::discard_side(side);
            }
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::volume::compaction_published();
            // The volumes just written are in the key's order. They were
            // built in the rewrite schema's column order, so the key's
            // positions in that schema are their physical columns, whatever
            // the schema has become since. A row written NULL was ordered by
            // the time it held: the outputs are checked again, by their data
            if !schema.cluster_key.is_empty() && !nulled {
                for id in new_ids {
                    mgr.record_key_order(id, &schema.cluster_key);
                }
            } else if !schema.cluster_key.is_empty() {
                mgr.request_recluster();
            }

            // Under the DDL guard, so no seal's transfer is halfway
            let _ddl = self.ddl_guard();
            // Clear only tombstones that existed at snapshot time for
            // row_ids in the merged volumes.
            mgr.remove_applied_tombstones(&applied_tombstones);
            drop(cleanup);

            // CRITICAL: Persist manifest BEFORE deleting old files.
            // Written out under the DDL guard, so the manifest never shows a
            // statement halfway: its schema change, its log record and its
            // manifest record go out together or not at all
            if let Err(e) = mgr.persist_manifest_only(self.persistence.as_ref().as_ref()) {
                eprintln!(
                    "Warning: Failed to persist manifest after compaction for {}: {}",
                    table_name, e
                );
                continue;
            }

            // Now safe to delete old volume files + stale .dv files.
            // A file read by a volume some reader may still hold is removed
            // when the last holder lets go; the others now
            let old_filenames: KeySet<String> = volumes
                .iter()
                .filter(|(_, vol)| !vol.retire_file())
                .map(|(id, _)| format!("vol_{:016x}.vol", id))
                .collect();
            if let Ok(entries) = std::fs::read_dir(&vol_table_dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    let ext = path.extension().and_then(|e| e.to_str());
                    if ext == Some("dv") {
                        let _ = std::fs::remove_file(&path);
                    } else if ext == Some("vol")
                        && let Some(fname) = path.file_name().and_then(|n| n.to_str())
                        && old_filenames.contains(fname)
                    {
                        // Through the registry, so a reader that
                        // pinned this file keeps it until it lets go
                        crate::storage::volume::writer::VolumeFile::shared(&path).retire();
                    }
                }
            }
            // The inputs' side files go with them, each once its last
            // holder lets go
            let sides = crate::storage::volume::secondary::SideFiles::in_dir(&vol_table_dir);
            for (id, _) in volumes.iter() {
                sides.retire_for(&vol_table_dir.join(format!("vol_{:016x}.vol", id)));
            }
        }

        Ok(())
    }
}

/// The rewrite acceptance rule for a normal size merge: the largest input
/// holds at most four times the rows of the batch's other inputs together,
/// so a volume is rewritten for peers of its own order and not for a
/// volume forty times smaller. A row ratio, not a memory bound: width,
/// deduplication and tombstones change what a rewrite costs
const REWRITE_ACCEPTANCE_RATIO: usize = 4;

/// Whether the batch's largest member is within the acceptance ratio of
/// the rest; a batch of fewer than two members trivially is
pub(super) fn batch_within_proportion(planned: &[(u64, usize, bool, bool)]) -> bool {
    let rows: Vec<usize> = planned
        .iter()
        .filter(|entry| entry.2)
        .map(|entry| entry.1)
        .collect();
    let largest = rows.iter().copied().max().unwrap_or(0);
    let total: usize = rows.iter().sum();
    rows.len() < 2 || largest <= REWRITE_ACCEPTANCE_RATIO * (total - largest)
}

/// Gives each sealed entry the sorted positions of its copies that get no
/// authority: the dead and deferred rows'. No walk when every row moved
pub(super) fn mark_dead_copies(
    entries: &mut [crate::storage::volume::manifest::SealedEntry],
    outcome: &super::version_store::SealOutcome,
) {
    let unauthorized: KeySet<i64> = outcome
        .dead
        .iter()
        .chain(&outcome.deferred)
        .copied()
        .collect();
    for entry in entries.iter_mut() {
        entry.5 = None;
        if unauthorized.is_empty() {
            continue;
        }
        let dead: Vec<u32> = entry
            .1
            .meta
            .row_ids
            .iter()
            .enumerate()
            .filter(|(_, id)| unauthorized.contains(id))
            .map(|(pos, _)| pos as u32)
            .collect();
        if !dead.is_empty() {
            entry.5 = Some(dead.into());
        }
    }
}

/// The rows a compaction output holds: the target rounded down to whole
/// row groups of 65,536 rows, at least one, so every output has complete
/// row groups
pub(super) fn compaction_chunk_rows(target_volume_rows: usize) -> usize {
    let row_group_size = 65_536usize;
    (target_volume_rows / row_group_size).max(1) * row_group_size
}

/// The commit_seq of a row's tombstone when a compaction may apply it: one
/// committed below the maintenance limit
pub(super) fn applied_commit_seq(
    tombstones: &crate::storage::volume::manifest::TombstoneSet,
    row_id: i64,
    limit: u64,
) -> Option<u64> {
    tombstones
        .get(&row_id)
        .filter(|&commit_seq| commit_seq < limit)
}

/// A volume outside a compaction's batch, with the id range its manifest
/// entry records when it still has one
pub(super) type OutsideVolume = (
    Arc<crate::storage::volume::writer::FrozenVolume>,
    Option<(i64, i64)>,
);

/// The ids of `candidates` of which a volume in `outside` holds a copy,
/// dead copies included. Only candidates in a volume's range are looked
/// for; a volume whose ids ascend is searched, one whose order is not
/// decided and whose ids do not ascend is walked, so no permutation is
/// built for it
pub(super) fn held_outside(outside: &[OutsideVolume], candidates: &KeySet<i64>) -> KeySet<i64> {
    let mut held = KeySet::default();
    for (volume, bounds) in outside {
        if held.len() == candidates.len() {
            break;
        }
        let in_range: KeySet<i64> = candidates
            .iter()
            .copied()
            .filter(|id| !held.contains(id))
            .filter(|id| bounds.is_none_or(|(lo, hi)| (lo..=hi).contains(id)))
            .collect();
        if in_range.is_empty() {
            continue;
        }
        let ids = &volume.meta.row_ids;
        if volume.meta.row_order.get().is_none() && !ids.ascends() {
            held.extend(ids.iter().filter(|id| in_range.contains(id)));
        } else {
            held.extend(
                in_range
                    .into_iter()
                    .filter(|&id| volume.locate(id).is_some()),
            );
        }
    }
    held
}

/// Settles a compaction batch's membership: the members that size alone
/// put in the base are dropped while the batch does not accept them, the
/// batch is closed over overlap, and the size-only members are judged
/// again on the closed batch, the closure taken again after every change
/// until it holds. A volume the closure pulled in is never dropped; if
/// it is the largest member and breaks the ratio, the size-only members
/// leave instead. Returns the closure's outcome, see
/// `close_batch_over_overlap`
pub(super) fn accept_batch<'a>(
    planned: &mut [(u64, usize, bool, bool)],
    base: &mut [bool],
    size_only: &[bool],
    selected: &mut Vec<usize>,
    limit: usize,
    target_volume_rows: usize,
    ids_of: impl Fn(u64) -> &'a RowIds,
) -> (bool, bool) {
    let members: Vec<bool> = (0..planned.len())
        .map(|position| base[position] || selected.contains(&position))
        .collect();
    drop_unaccepted_size_members(
        planned,
        &members,
        base,
        size_only,
        selected,
        target_volume_rows,
    );
    loop {
        let outcome = close_batch_over_overlap(planned, base, selected, limit, &ids_of);
        let largest_from_closure = planned
            .iter()
            .enumerate()
            .filter(|(_, entry)| entry.2)
            .max_by_key(|(_, entry)| entry.1)
            .is_some_and(|(position, _)| !base[position] && !selected.contains(&position));
        let mut changed = false;
        if largest_from_closure && !batch_within_proportion(planned) {
            for (position, only) in size_only.iter().enumerate() {
                if *only && base[position] {
                    base[position] = false;
                    changed = true;
                }
            }
        }
        if !changed {
            let members: Vec<bool> = planned.iter().map(|entry| entry.2).collect();
            changed = drop_unaccepted_size_members(
                planned,
                &members,
                base,
                size_only,
                selected,
                target_volume_rows,
            );
        }
        if !changed {
            return outcome;
        }
    }
}

/// Drops from the base of a batch the members that size alone put there
/// and the batch does not accept, largest first, the batch recomputed
/// after each drop. `members` says which volumes the batch holds. A
/// member is dropped when it is the largest and holds more than the
/// acceptance ratio allows against the rest, or when the batch removes
/// no more volumes with it than without it: the estimated reduction is
/// the member count less the estimated output count, the rows over the
/// output size, an estimate from the manifest's row counts since
/// deduplication and tombstones can shrink the output. A dropped member
/// waits for peers of its own order while the others merge among
/// themselves. Returns whether a member was dropped
pub(super) fn drop_unaccepted_size_members(
    planned: &[(u64, usize, bool, bool)],
    members: &[bool],
    base: &mut [bool],
    size_only: &[bool],
    selected: &[usize],
    target_volume_rows: usize,
) -> bool {
    let output_rows = compaction_chunk_rows(target_volume_rows);
    let reduction =
        |members: usize, rows: usize| members as i64 - rows.div_ceil(output_rows) as i64;
    // Membership and the leave to drop are separate: a member the batch
    // holds on entry counts even when the closure brought it back after
    // an earlier drop, and only what this call drops leaves the count
    let mut dropped_here = vec![false; planned.len()];
    let mut dropped = false;
    'batch: loop {
        let members: Vec<(usize, usize)> = planned
            .iter()
            .enumerate()
            .filter(|(position, _)| members[*position] && !dropped_here[*position])
            .map(|(position, entry)| (position, entry.1))
            .collect();
        if members.len() < 2 {
            return dropped;
        }
        let total: usize = members.iter().map(|(_, rows)| rows).sum();
        let largest = members
            .iter()
            .copied()
            .max_by_key(|(_, rows)| *rows)
            .map(|(position, _)| position);
        let with_all = reduction(members.len(), total);
        let mut candidates: Vec<(usize, usize)> = members
            .iter()
            .copied()
            .filter(|(position, _)| {
                size_only[*position] && base[*position] && !selected.contains(position)
            })
            .collect();
        candidates.sort_by_key(|candidate| std::cmp::Reverse(candidate.1));
        for (position, rows) in candidates {
            let breaks_ratio =
                largest == Some(position) && rows > REWRITE_ACCEPTANCE_RATIO * (total - rows);
            if breaks_ratio || reduction(members.len() - 1, total - rows) >= with_all {
                base[position] = false;
                dropped_here[position] = true;
                dropped = true;
                continue 'batch;
            }
        }
        return dropped;
    }
}

/// Closes a compaction batch over the rows its members share, and keeps
/// the recluster's share of the batch within `limit`.
///
/// `planned` lists the table's volumes in manifest order as (segment id,
/// row count, rewrite, deferred); `base` says which of them size or
/// tombstones already call for, and `selected` the positions the
/// recluster chose, in order. On return the rewrite flag is set for
/// every member: the base, the selection, and every volume between the
/// first and last member that shares a row with the batch. While the
/// members beyond the base exceed `limit`, the selection loses its last
/// position and the closure is taken again; a last selection that still
/// exceeds the limit beside base work goes alone and the base work
/// waits for the next cycle, since a lone member closes over nothing
/// while base work can wait behind the single-volume rule for good.
/// Returns whether a deferred volume shares a row with the batch, which
/// holds the table, and whether the selection was reduced
pub(super) fn close_batch_over_overlap<'a>(
    planned: &mut [(u64, usize, bool, bool)],
    base: &[bool],
    selected: &mut Vec<usize>,
    limit: usize,
    ids_of: impl Fn(u64) -> &'a RowIds,
) -> (bool, bool) {
    let mut reduced = false;
    let mut with_base = true;
    loop {
        for (position, entry) in planned.iter_mut().enumerate() {
            entry.2 = (with_base && base[position]) || selected.contains(&position);
        }
        let mut held = false;
        let first = planned.iter().position(|entry| entry.2);
        let last = planned.iter().rposition(|entry| entry.2);
        if let (Some(first), Some(last)) = (first, last)
            && last > first
        {
            let mut batch_ids: KeySet<i64> = KeySet::default();
            for entry in &planned[first..=last] {
                if entry.2 {
                    batch_ids.extend(ids_of(entry.0).iter());
                }
            }
            loop {
                let mut grew = false;
                for entry in planned[first..=last].iter_mut() {
                    if entry.2 {
                        continue;
                    }
                    let ids = ids_of(entry.0);
                    if !ids.iter().any(|id| batch_ids.contains(&id)) {
                        continue;
                    }
                    if entry.3 {
                        held = true;
                    } else {
                        entry.2 = true;
                        batch_ids.extend(ids.iter());
                        grew = true;
                    }
                }
                if !grew {
                    break;
                }
            }
        }
        let extra = planned
            .iter()
            .enumerate()
            .filter(|(position, entry)| entry.2 && !base[*position])
            .count();
        if extra <= limit || selected.is_empty() || !with_base {
            return (held, reduced);
        }
        if selected.len() > 1 {
            selected.pop();
            reduced = true;
        } else {
            with_base = false;
        }
    }
}
