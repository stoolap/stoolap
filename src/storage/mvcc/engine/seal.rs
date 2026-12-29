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

/// How long a publication holding the DDL guard waits for a table's seal
/// fence before it gives the table up for now
pub(crate) const SEAL_FENCE_WAIT: std::time::Duration = std::time::Duration::from_secs(2);

/// A born volume registered by a commit not completed yet, the table's
/// publication held until it is
#[cfg(feature = "test-failpoints")]
pub struct BornStageForTest {
    txn_id: i64,
    _hold: super::version_store::PublishGuard,
}

impl MVCCEngine {
    /// Seals every hot row as a checkpoint's first steps do, without the
    /// checkpoint's cut, which waits for the commits in flight
    #[cfg(feature = "test-failpoints")]
    pub fn seal_for_test(&self) -> Result<()> {
        self.force_seal_all.store(true, Ordering::Release);
        let sealed = self.seal_hot_buffers(&mut Vec::new());
        self.force_seal_all.store(false, Ordering::Release);
        sealed
    }

    /// Runs the checkpoint cycle the background thread runs on this thread:
    /// a seal by the thresholds, then the stragglers
    #[cfg(feature = "test-failpoints")]
    pub fn background_checkpoint_for_test(&self) -> Result<()> {
        self.checkpoint_cycle_inner(false)
    }

    /// Publishes `rows` of `table` as one volume born by a commit of its
    /// own, the table's publication held: the commit completes, and the
    /// hold goes, when the returned stage is completed
    #[cfg(feature = "test-failpoints")]
    pub fn stage_born_volume_for_test(
        &self,
        table: &str,
        rows: &[(i64, crate::core::Row)],
    ) -> Result<BornStageForTest> {
        let table = table.to_lowercase();
        let store = self.get_version_store(&table)?;
        let schema = self
            .schemas
            .read()
            .get(&table)
            .cloned()
            .ok_or_else(|| Error::TableNotFound(table.clone()))?;
        let volume = Arc::new(crate::storage::volume::seal::seal_rows(&schema, rows)?);
        let (txn_id, _) = self.registry.begin_transaction();
        let commit_seq = self.registry.start_commit(txn_id);
        let hold = store.begin_publish(commit_seq);
        let mgr = self.get_or_create_segment_manager(&table);
        let segment_id = crate::storage::volume::io::next_volume_id();
        let (min_row_id, max_row_id) = volume.id_bounds().unwrap_or((0, 0));
        let meta = crate::storage::volume::manifest::SegmentMeta {
            segment_id,
            file_path: std::path::PathBuf::new(),
            row_count: volume.meta.row_count,
            min_row_id,
            max_row_id,
            creation_lsn: 0,
            seal_seq: commit_seq as u64,
            schema_version: self.ddl.schema_epoch.load(Ordering::Acquire),
        };
        let prepared = mgr.prepare_registration(std::slice::from_ref(&volume));
        let entry = (segment_id, volume, meta, None, None, None);
        let _fence = mgr.acquire_seal_write();
        let schemas = self.schemas.read();
        match mgr.register_sealed(
            vec![entry],
            prepared,
            schemas.get(&table).map(|s| &**s),
            Some(commit_seq),
        )? {
            Ok(_) => Ok(BornStageForTest {
                txn_id,
                _hold: hold,
            }),
            Err(_) => Err(Error::internal("the born volume's registration was stale")),
        }
    }

    /// Completes the commit of a staged born volume
    #[cfg(feature = "test-failpoints")]
    pub fn complete_born_volume_for_test(&self, stage: BornStageForTest) {
        self.registry.complete_commit(stage.txn_id);
    }

    /// Lets the volumes every reader sees be read as a seal's, as a
    /// checkpoint does; whether one some reader may not see remains
    #[cfg(feature = "test-failpoints")]
    pub fn retire_volume_births_for_test(&self, table: &str) -> bool {
        self.retire_volume_births();
        self.segment_managers
            .read()
            .get(&table.to_lowercase())
            .is_some_and(|mgr| mgr.has_unborn())
    }

    /// Whether a seal of the table holds its fence or waits for it
    #[cfg(feature = "test-failpoints")]
    pub fn seal_at_fence_for_test(&self, table: &str) -> bool {
        self.segment_managers
            .read()
            .get(&table.to_lowercase())
            .is_some_and(|mgr| mgr.seal_at_fence())
    }

    /// Marks one table's volumes idle and evicts them to metadata-only, so a
    /// test can read through the reload path. The epochs are local: the
    /// global eviction epoch does not move, and nothing else in the process
    /// sees these volumes as idle. Returns (volumes, cold).
    #[cfg(feature = "test-failpoints")]
    pub fn cold_volumes_for_test(&self, table: &str) -> (usize, usize) {
        let mgr = self
            .segment_managers
            .read()
            .get(&table.to_lowercase())
            .cloned();
        let Some(mgr) = mgr else {
            return (0, 0);
        };
        // A tier falls per call, and a volume has to be idle for three local
        // cycles before it moves, so the epochs step by that much
        for epoch in [0_u64, 3, 6, 9, 12] {
            mgr.evict_idle_volumes(epoch, true);
        }
        let segs = mgr.segments_raw();
        (
            segs.len(),
            segs.values().filter(|cs| cs.volume.is_cold()).count(),
        )
    }

    /// Seal hot buffer rows into frozen volumes and reclaim memory.
    ///
    /// Called automatically in the background. For each table with enough
    /// VISIBLE rows in the hot buffer, extracts them, writes a frozen volume
    /// to disk, then marks the sealed rows as deleted in the VersionStore.
    ///
    /// Uses actual visible row count (not committed_row_count which includes
    /// deleted rows and is never decremented).
    ///
    /// This is safe for concurrent queries because:
    /// - mark_deleted creates a new version (doesn't modify existing data)
    /// - In-flight scans that already read the row see the pre-delete version
    /// - New scans see the delete and skip the row (read from volume instead)
    ///
    /// Threshold: 100K rows (first seal) or 10K rows (subsequent seals).
    /// Output is split into target_volume_rows-sized volumes.
    ///
    /// A table whose fence stayed held past `SEAL_FENCE_WAIT` is added to
    /// `given_up`, and a table already there is not sealed: the next cycle
    /// builds its volumes again, not another pass of this one
    pub(super) fn seal_hot_buffers(&self, given_up: &mut Vec<Arc<VersionStore>>) -> Result<()> {
        const SEAL_ROW_THRESHOLD: usize = 100_000;
        const SEAL_INCREMENTAL_THRESHOLD: usize = 10_000;
        let hot_max_rows = self.hot_limits.max_rows.load(Ordering::Relaxed);
        let bounded = |threshold: usize| {
            if hot_max_rows > 0 {
                threshold.min(hot_max_rows)
            } else {
                threshold
            }
        };
        let seal_row_threshold = bounded(SEAL_ROW_THRESHOLD);
        let seal_incremental_threshold = bounded(SEAL_INCREMENTAL_THRESHOLD);
        let target_volume_rows = self.config.read().persistence.target_volume_rows;

        if !self
            .persistence
            .as_ref()
            .as_ref()
            .is_some_and(|pm| pm.is_enabled())
        {
            return Ok(());
        }

        // Snapshot-safe seal: cutoff is computed per-table (below) to minimize
        // the TOCTOU window between the check and extraction.

        // Collect table names that might need sealing.
        // Acquire each lock separately and drop before the next to avoid
        // holding multiple RwLocks simultaneously (deadlock prevention).
        let force_seal = self.force_seal_all.load(Ordering::Acquire);

        // Step 1: Collect candidates from version_stores (row count check)
        let candidates: Vec<(String, Arc<VersionStore>)> = {
            let stores = self.version_stores.read();
            stores
                .iter()
                .filter_map(|(table_name, store)| {
                    // An unavailable table's rows stay hot until it is repaired:
                    // a seal would weigh its tombstones against loaded volumes
                    // only. A read-only table takes no volume
                    if store.is_cold_restricted()
                        || given_up.iter().any(|gone| Arc::ptr_eq(gone, store))
                    {
                        return None;
                    }
                    let row_count = store.committed_row_count();
                    if force_seal {
                        if row_count == 0 {
                            return None;
                        }
                    } else if row_count == 0 {
                        return None;
                    }
                    Some((table_name.clone(), Arc::clone(store)))
                })
                .collect()
        };

        // Step 2: Filter by threshold using segment_managers.
        // Cache has_segments per table to avoid re-acquiring the lock later.
        let candidates: Vec<(String, Arc<VersionStore>, bool)> = if force_seal {
            let mgrs = self.segment_managers.read();
            candidates
                .into_iter()
                .map(|(table_name, store)| {
                    let has_seg = mgrs
                        .get(&table_name)
                        .map(|m| m.has_segments())
                        .unwrap_or(false);
                    (table_name, store, has_seg)
                })
                .collect()
        } else {
            let mgrs = self.segment_managers.read();
            candidates
                .into_iter()
                .filter_map(|(table_name, store)| {
                    let row_count = store.committed_row_count();
                    let has_seg = mgrs
                        .get(&table_name)
                        .map(|m| m.has_segments())
                        .unwrap_or(false);
                    let threshold = if has_seg {
                        seal_incremental_threshold
                    } else {
                        seal_row_threshold
                    };
                    if row_count >= threshold {
                        Some((table_name, store, has_seg))
                    } else {
                        None
                    }
                })
                .collect()
        };

        // Batch size for hot removal only. Volume is built once per table.
        // Smaller batches = shorter write lock hold time per batch.
        const REMOVE_BATCH_SIZE: usize = 50_000;

        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::seal_candidates_chosen();
        for (table_name, store, has_segments) in candidates {
            // The manager and the schema are the store's table's: taken
            // together under the DDL guard, while the name still names it
            let ddl = self.ddl_guard();
            if !(self.version_stores.read().get(&table_name))
                .is_some_and(|current| Arc::ptr_eq(current, &store))
            {
                continue;
            }
            let mgr = self.get_or_create_segment_manager(&table_name);
            let generation = mgr.schema_generation();
            if generation & 1 != 0 {
                #[cfg(feature = "test-failpoints")]
                crate::storage::failpoints::volume::seal_passed_changing_table();
                continue;
            }
            let definition = mgr.definition_epoch();
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::volume::seal_manager_taken();
            let (schema, sealed_schema_version) = {
                let schemas = self.schemas.read();
                match schemas.get(&table_name) {
                    Some(schema) => (
                        schema.clone(),
                        self.ddl.schema_epoch.load(Ordering::Acquire),
                    ),
                    None => continue,
                }
            };
            drop(ddl);
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::volume::maintenance_schema_taken();

            // Extract rows AND a CowBTree snapshot (O(1) Arc clone).
            // The snapshot records each row's txn_id at extraction time.
            // classify_sealed_rows compares against it to detect concurrent
            // commits that modified a row after extraction.
            // Re-check snapshot and view state per-table to close the TOCTOU
            // window between the top-of-function check and extraction. A reader
            // that starts between those points would otherwise cause phantom reads.
            let per_table_cutoff = self.registry.min_reader_seq();
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::volume::seal_cutoff_read();
            let (mut all_rows, extraction_snapshot) = if let Some(cutoff) = per_table_cutoff {
                store.extract_for_seal_with_cutoff(cutoff)
            } else {
                let read_txn_id = INVALID_TRANSACTION_ID + 1;
                store.extract_for_seal(read_txn_id)
            };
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
            // On close (force_seal_all), seal ALL rows regardless of threshold.
            if !self.force_seal_all.load(Ordering::Acquire) {
                let threshold = if has_segments {
                    seal_incremental_threshold
                } else {
                    seal_row_threshold
                };
                if all_rows.len() < threshold {
                    continue;
                }
            }
            if all_rows.is_empty() {
                continue;
            }

            // Normalize rows to current schema before sealing.
            // After ALTER TABLE ADD COLUMN ... DEFAULT ..., old rows have
            // fewer columns. Without normalization, the default is lost
            // permanently in the cold segment (stored as NULL).
            let schema_cols = schema.columns.len();
            for (_row_id, row) in &mut all_rows {
                if row.len() < schema_cols {
                    for col in &schema.columns[row.len()..schema_cols] {
                        row.push(super::table::absent_cell(col));
                    }
                } else if row.len() > schema_cols {
                    row.truncate(schema_cols);
                }
            }

            // A clustered table's volumes hold their rows in key order, the
            // order of the values they store: a key value written before its
            // column changed type is ordered as its cast
            if !schema.cluster_key.is_empty() {
                for (_row_id, row) in &mut all_rows {
                    for &column in &schema.cluster_key {
                        let data_type = schema.columns[column].data_type;
                        let cast = match row.get(column) {
                            Some(value) if !value.is_null() && value.data_type() != data_type => {
                                value.coerce_to_type(data_type)
                            }
                            _ => continue,
                        };
                        let _ = row.set(column, cast);
                    }
                }
                all_rows.sort_by(|a, b| crate::storage::volume::seal::cluster_order(&schema, a, b));
            }

            let Some(table_dir) = mgr.table_dir() else {
                continue;
            };

            // Build volumes from rows, splitting at target_volume_rows boundary.
            let compress = self.config.read().persistence.volume_compression;
            // Each volume streams to its file a row group at a time, its
            // unique indexes built as the rows pass, so the first INSERT
            // after the seal reads no column whole
            let unique_sets: Vec<Vec<usize>> = unique_columns
                .into_iter()
                .map(|(col_indices, _)| col_indices)
                .collect();
            let sealed_volumes = crate::storage::volume::seal::seal_and_persist_multi(
                &schema,
                &all_rows,
                &table_dir,
                compress,
                target_volume_rows,
                &unique_sets,
            )?;
            // Each sealed volume's owner, before the fence: the registry
            // lock is global and must not be waited on under it
            let mut sealed_files: Vec<Option<Arc<crate::storage::volume::writer::VolumeFile>>> =
                sealed_volumes
                    .iter()
                    .map(|(volume, path, _)| {
                        let file = volume.file_owner().unwrap_or_else(|| {
                            crate::storage::volume::writer::VolumeFile::shared(path)
                        });
                        file.remember(volume);
                        Some(file)
                    })
                    .collect();
            // Each volume's secondary index side file, built and opened
            // before the fence under the builds budget; a refused or
            // failed build leaves its volume uncovered, and a volume that
            // cannot be read back fails the seal as the prebuild does
            let mut sealed_sides: Vec<Option<Arc<crate::storage::volume::secondary::IndexFile>>> =
                Vec::with_capacity(sealed_volumes.len());
            for (volume, path, volume_id) in &sealed_volumes {
                match crate::storage::volume::secondary::build_side_for(
                    volume,
                    path,
                    *volume_id,
                    &identities,
                ) {
                    Ok(side) => sealed_sides.push(side),
                    Err(error) => {
                        drop(sealed_sides);
                        for (_, path, _) in &sealed_volumes {
                            let _ = std::fs::remove_file(path);
                            crate::storage::volume::secondary::retire_side_of(path);
                        }
                        return Err(error.into());
                    }
                }
            }
            // The publication is decided under the DDL guard the index DDL
            // runs under, taken before the fence: a side file none of
            // whose columns still stands for a current index is set aside
            // and discarded after the fence and the guard, since its
            // removal takes the file registry and the disk. The guard is
            // held to the end of the seal's hot cleanup: released earlier,
            // a CREATE INDEX could copy the rows being sealed into its new
            // index after the cleanup took its list of indexes. Index and
            // column DDL wait for the whole fence section meanwhile.
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::volume::side_files_built();
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::volume::seal_volumes_built();
            let ddl = self.ddl_guard();
            // Built before a change of a column's definition, or of the
            // table the name names, since: the volumes go and the rows stay
            // hot for the next cycle
            if !self.name_binds(&table_name, &mgr, &store) || mgr.definition_epoch() != definition {
                drop(ddl);
                for side in sealed_sides.iter_mut().filter_map(Option::take) {
                    crate::storage::volume::secondary::discard_side(side);
                }
                drop(sealed_files);
                for (_, path, _) in &sealed_volumes {
                    let _ = std::fs::remove_file(path);
                    crate::storage::volume::secondary::retire_side_of(path);
                }
                #[cfg(feature = "test-failpoints")]
                crate::storage::failpoints::volume::stale_publication_discarded();
                continue;
            }
            let mut stale_sides: Vec<Arc<crate::storage::volume::secondary::IndexFile>> =
                Vec::with_capacity(sealed_sides.len());
            {
                let current =
                    crate::storage::volume::side_index::schema_entries(&store.side_index_defs());
                for side in sealed_sides.iter_mut() {
                    if side.as_ref().is_some_and(|s| {
                        !crate::storage::volume::secondary::still_covers(s, &current)
                    }) {
                        stale_sides.extend(side.take());
                    }
                }
            }
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::volume::side_files_compared();
            // The rows of older segments the new volumes hold again, and the
            // entries to publish, decided before the fence; under it only the
            // seal sequence is stamped
            let new_volumes: Vec<Arc<crate::storage::volume::writer::FrozenVolume>> =
                sealed_volumes
                    .iter()
                    .map(|(volume, _, _)| Arc::clone(volume))
                    .collect();
            let mut prepared = mgr.prepare_registration(&new_volumes);
            let mut entries: Vec<crate::storage::volume::manifest::SealedEntry> = sealed_volumes
                .iter()
                .zip(sealed_files.iter_mut())
                .zip(sealed_sides.iter_mut())
                .map(|(((volume, _path, volume_id), file), side)| {
                    let (min_row_id, max_row_id) = volume.id_bounds().unwrap_or((0, 0));
                    let meta = crate::storage::volume::manifest::SegmentMeta {
                        segment_id: *volume_id,
                        file_path: std::path::PathBuf::new(),
                        row_count: volume.meta.row_count,
                        min_row_id,
                        max_row_id,
                        creation_lsn: 0,
                        seal_seq: 0,
                        schema_version: sealed_schema_version,
                    };
                    (
                        *volume_id,
                        Arc::clone(volume),
                        meta,
                        file.take(),
                        side.take(),
                        None,
                    )
                })
                .collect();
            let mut all_row_ids: Vec<i64> = all_rows.iter().map(|(id, _)| *id).collect();
            // In id order, so the classification walks both trees once
            if !schema.cluster_key.is_empty() {
                all_row_ids.sort_unstable();
            }
            // Seal critical section under exclusive fence: register cold
            // segments + remove hot rows + remove hot index entries.
            // DML operations hold the shared fence, so they cannot race
            // between cold constraint checks and hot publication.
            let mut cleaners =
                store.seal_index_cleaners(all_row_ids.len().min(REMOVE_BATCH_SIZE), &all_rows);
            let published = {
                // A preparation the segments moved past publishes nothing:
                // the fence is let go before the preparation is, and it is
                // made again outside the fence; after three rounds the table
                // waits for the next cycle with its rows still hot. So does
                // it when a reader keeps the fence: a setter's statement may
                // wait for the DDL guard this seal holds, or be on this thread
                let mut rounds = 0;
                let mut refused = None;
                let Some((_seal_guard, outcome, published)) = (loop {
                    let Some(guard) = mgr.try_seal_write(SEAL_FENCE_WAIT) else {
                        given_up.push(Arc::clone(&store));
                        break None;
                    };
                    // Read after the extraction classified its heads: a snapshot
                    // or view counted since keeps its versions hot
                    let begun_since = self
                        .registry
                        .min_reader_seq()
                        .filter(|&begin| per_table_cutoff.is_none_or(|cutoff| begin < cutoff));
                    // Decided under the fence, before anything is published:
                    // only moved rows get authority and leave the hot store
                    let outcome =
                        store.classify_sealed_rows(&all_row_ids, &extraction_snapshot, begun_since);
                    mark_dead_copies(&mut entries, &outcome);
                    // Counted by both hot and cold until they leave the hot store
                    mgr.set_seal_overlap(outcome.moved.len());

                    // Stamp seal_seq to reflect what data the volume contains:
                    // - With cutoff: volume has rows committed before cutoff, so use cutoff
                    // - Without cutoff: all committed rows, use current sequence
                    // Compaction skips volumes with seal_seq >= min_snap_begin_seq.
                    let current_seal_seq = per_table_cutoff
                        .map(|s| s as u64)
                        .unwrap_or_else(|| self.registry.get_current_sequence() as u64);
                    for entry in entries.iter_mut() {
                        entry.2.seal_seq = current_seal_seq;
                    }
                    // Before the volume is visible: a point that has not seen
                    // every commit up to the cutoff would need the moved chains
                    store.raise_history_mark(current_seal_seq as i64);
                    // The mapping is computed against the schema current now,
                    // under the schema cache's read lock held until the
                    // segments are visible, as a single registration does
                    let schemas = self.schemas.read();
                    let schema = schemas.get(&table_name).map(|s| &**s);
                    match mgr.register_sealed(std::mem::take(&mut entries), prepared, schema, None)
                    {
                        Ok(Ok(published)) => break Some((guard, outcome, published)),
                        Err(error) => {
                            mgr.clear_seal_overlap();
                            refused = Some(error);
                            break None;
                        }
                        Ok(Err((back, stale))) => {
                            entries = back;
                            mgr.clear_seal_overlap();
                            drop(schemas);
                            drop(guard);
                            drop(stale);
                            rounds += 1;
                            if rounds == 3 {
                                break None;
                            }
                            prepared = mgr.prepare_registration(&new_volumes);
                        }
                    }
                }) else {
                    drop(entries);
                    // Never registered: their files go with no DDL waiting
                    drop(ddl);
                    let sides = (sealed_volumes.first())
                        .and_then(|(_, path, _)| path.parent())
                        .map(crate::storage::volume::secondary::SideFiles::in_dir);
                    for (_, path, _) in &sealed_volumes {
                        let _ = std::fs::remove_file(path);
                        if let Some(sides) = &sides {
                            sides.retire_for(path);
                        }
                    }
                    for side in stale_sides {
                        crate::storage::volume::secondary::discard_side(side);
                    }
                    if let Some(error) = refused {
                        return Err(error);
                    }
                    continue;
                };

                let mut index_cleanups = Vec::new();
                for batch in outcome.moved.chunks(REMOVE_BATCH_SIZE) {
                    let (removed, cleanup) = store.remove_moved_rows(batch);
                    debug_assert_eq!(removed, batch.len(), "a moved row left under the fence");
                    store.subtract_committed_row_count(removed);
                    index_cleanups.push(cleanup);
                }
                #[cfg(feature = "test-failpoints")]
                crate::storage::failpoints::volume::seal_rows_removed();

                if let Some(max_id) = all_rows.iter().map(|(id, _)| *id).max() {
                    let current = store.get_auto_increment_counter();
                    if max_id > current {
                        store.set_auto_increment_counter(max_id);
                    }
                }

                mgr.clear_seal_overlap();

                for cleanup in index_cleanups {
                    store.remove_sealed_index_entries(cleanup, &all_rows, &mut cleaners);
                }
                #[cfg(feature = "test-failpoints")]
                crate::storage::failpoints::volume::seal_indexes_cleaned();

                // Clear tombstones for sealed row_ids INSIDE the fence.
                {
                    let skip_set: KeySet<i64> = outcome
                        .dead
                        .iter()
                        .chain(&outcome.deferred)
                        .copied()
                        .collect();
                    // The set is let go before the removal, so this reference
                    // alone never makes it build a new table
                    let sealed_ids = {
                        let ts = mgr.tombstone_set();
                        let mut sealed_ids: KeySet<i64> = KeySet::default();
                        if !ts.is_empty() {
                            for (vol, _, _) in &sealed_volumes {
                                for rid in vol.meta.row_ids.iter() {
                                    if ts.contains_key(&rid) && !skip_set.contains(&rid) {
                                        sealed_ids.insert(rid);
                                    }
                                }
                            }
                        }
                        sealed_ids
                    };
                    if !sealed_ids.is_empty() {
                        mgr.remove_tombstones_for_rows(&sealed_ids);
                    }
                }

                // _seal_guard dropped here — DML unblocked
                published
            };
            drop(ddl);
            // Its buffers go with the fence and the guard let go
            drop(published);
            drop(cleaners);
            for side in stale_sides {
                crate::storage::volume::secondary::discard_side(side);
            }
        }

        Ok(())
    }
}
