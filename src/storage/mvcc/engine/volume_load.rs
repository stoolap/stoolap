// Copyright 2026 Stoolap Contributors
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

//! A bulk load written straight into volume files and published by one
//! commit of its own, its rows in the log as an insert's are: the hot
//! store never holds them, and a recovery finds them as it finds a seal's

use super::{
    MVCCEngine, PersistenceManager, TransactionRegistry, VersionStore, INVALID_TRANSACTION_ID,
};
use crate::common::CompactArc;
use crate::core::{IndexType, Result, Row, Schema};
use crate::storage::mvcc::version_store::RowVersion;
use crate::storage::mvcc::wal_manager::WALOperationType;
use crate::storage::volume::io::next_volume_id;
use crate::storage::volume::manifest::{SealedEntry, SegmentManager, SegmentMeta};
use crate::storage::volume::output::VolumeFileWriter;
use crate::storage::volume::secondary::{build_side_for, retire_side_of};
use crate::storage::volume::side_index::schema_entries;
use crate::storage::volume::writer::{FrozenVolume, VolumeFile};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Rows per row group, the unit a volume splits at
const ROW_GROUP: usize = 65_536;

/// The rows of one table on their way into volume files and the log, each
/// id above every id before it and every id the table held when the load
/// began, under a transaction of its own that commits them
pub struct VolumeLoad {
    table: String,
    store: Arc<VersionStore>,
    mgr: Arc<SegmentManager>,
    schema: CompactArc<Schema>,
    schema_version: u64,
    generation: u64,
    definition: u64,
    destructions: u64,
    persistence: Arc<Option<PersistenceManager>>,
    registry: Arc<TransactionRegistry>,
    txn_id: i64,
    /// Counted from the first log record to the end of the load
    loads: Option<Arc<AtomicUsize>>,
    dir: PathBuf,
    compress: bool,
    volume_rows: usize,
    writer: Option<(VolumeFileWriter, u64)>,
    rows_in_writer: usize,
    written: Vec<(Arc<FrozenVolume>, PathBuf, u64)>,
    last_id: i64,
    published: bool,
    /// The transaction ended without a commit
    aborted: bool,
}

impl VolumeLoad {
    /// Whether row id `row_id` may come next
    #[inline]
    pub(crate) fn accepts(&self, row_id: i64) -> bool {
        row_id > self.last_id
    }

    /// Logs and writes the row `row_id`, which `accepts` took
    pub(crate) fn push(&mut self, row_id: i64, row: Row) -> Result<()> {
        debug_assert!(self.accepts(row_id), "a load's ids rise");
        if self.writer.is_none() {
            let volume_id = next_volume_id();
            let writer = VolumeFileWriter::new(
                &self.dir,
                volume_id,
                &self.schema,
                self.volume_rows,
                self.compress,
            )?;
            self.writer = Some((writer, volume_id));
        }
        let version = RowVersion {
            txn_id: self.txn_id,
            deleted_at_txn_id: 0,
            data: row,
            create_time: 0,
        };
        if let Some(pm) = self.persistence.as_ref() {
            pm.record_dml_operation(
                self.txn_id,
                &self.table,
                row_id,
                WALOperationType::Insert,
                &version,
            )?;
        }
        if let Some((writer, _)) = self.writer.as_mut() {
            writer.add_row(row_id, &version.data)?;
        }
        self.last_id = row_id;
        self.rows_in_writer += 1;
        if self.rows_in_writer == self.volume_rows {
            self.finish_volume()?;
        }
        Ok(())
    }

    /// Hands every row written to `insert` in id order, the order they
    /// came in; the files and the transaction go with the load
    pub(crate) fn drain(mut self, insert: &mut dyn FnMut(Row) -> Result<()>) -> Result<()> {
        self.finish_volume()?;
        for (volume, _, _) in &self.written {
            for at in 0..volume.meta.row_count {
                insert(volume.get_row(at)?)?;
                #[cfg(feature = "test-failpoints")]
                crate::storage::failpoints::mvcc::volume_load_row_drained();
            }
        }
        Ok(())
    }

    /// Closes the volume being written, its file synced
    fn finish_volume(&mut self) -> Result<()> {
        if let Some((writer, volume_id)) = self.writer.take() {
            let (volume, path) = writer.finish()?;
            self.written.push((Arc::new(volume), path, volume_id));
        }
        self.rows_in_writer = 0;
        Ok(())
    }
}

impl Drop for VolumeLoad {
    fn drop(&mut self) {
        if !self.published {
            // Its log records carry no marker, so a recovery drops them
            if !self.aborted {
                self.registry.abort_transaction(self.txn_id);
            }
            // An unfinished writer removes its own file
            self.writer = None;
            for (volume, path, _) in self.written.drain(..) {
                drop(volume);
                let _ = std::fs::remove_file(&path);
                retire_side_of(&path);
            }
        }
        if let Some(loads) = self.loads.take() {
            loads.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// Whether `table` may take a load into volumes: none of its constraints
/// or indexes is checked or kept by the hot store alone
fn takes_volume_load(schema: &Schema, store: &VersionStore) -> bool {
    schema.cluster_key.is_empty()
        && schema.foreign_keys.is_empty()
        && schema.pk_column_index().is_some()
        && !store.is_cold_restricted()
        && store.get_unique_non_pk_index_columns().is_empty()
        && !(store.get_all_indexes().iter()).any(|index| index.index_type() == IndexType::Hnsw)
}

/// Whether a segment `mgr` lists holds ids in `lo..=hi` by its bounds
fn bounds_meet(mgr: &SegmentManager, lo: i64, hi: i64) -> bool {
    (mgr.manifest().segments.iter()).any(|s| s.min_row_id <= hi && s.max_row_id >= lo)
}

impl MVCCEngine {
    /// A load of `table` into volumes, or None when the table takes its
    /// rows through the hot store: an in-memory database, a clustered
    /// table, a table with foreign keys, a unique secondary or HNSW index,
    /// a table whose volumes did not load, or a column change in progress.
    /// `checked` is the schema the caller checked the rows by: a table
    /// dropped and created again under the name since takes no load
    pub(crate) fn begin_volume_load(
        &self,
        table: &str,
        checked: &CompactArc<Schema>,
    ) -> Result<Option<VolumeLoad>> {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::volume_load_beginning();
        if !self
            .persistence
            .as_ref()
            .as_ref()
            .is_some_and(|pm| pm.is_enabled())
        {
            return Ok(None);
        }
        let table = table.to_lowercase();
        let store = self.get_version_store(&table)?;
        // The handle's schema is its store's, so the same schema is the same
        // table at the same definition
        let schema_version = self.ddl.schema_epoch.load(Ordering::Acquire);
        let schema = store.schema();
        // A name a rename the log still holds gave or took: its replay moves
        // directories by name, and a load's file could go with the wrong one.
        // A system-versioned table's rows take the stamp of their commit
        if !CompactArc::ptr_eq(&schema, checked)
            || schema.is_versioned()
            || !takes_volume_load(&schema, &store)
            || self.renamed_since_cut.lock().contains(&table)
        {
            return Ok(None);
        }
        let mgr = self.get_or_create_segment_manager(&table);
        let Some(dir) = mgr.table_dir() else {
            return Ok(None);
        };
        let generation = mgr.schema_generation();
        if generation & 1 != 0 {
            return Ok(None);
        }
        let definition = mgr.definition_epoch();
        let destructions = mgr.destructions_begun();
        let mut floor = store.get_auto_increment_counter();
        floor = floor.max(store.largest_chain_id().unwrap_or(i64::MIN));
        for segment in &mgr.manifest().segments {
            floor = floor.max(segment.max_row_id);
        }
        if let Some(&id) = mgr.tombstone_set_arc().keys().max() {
            floor = floor.max(id);
        }
        let (target, compress) = {
            let config = self.config.read();
            (
                config.persistence.target_volume_rows,
                config.persistence.volume_compression,
            )
        };
        let volume_rows = match target {
            0 => 16 * ROW_GROUP,
            rows => (rows / ROW_GROUP).max(1) * ROW_GROUP,
        };
        // A registry that takes no transaction now, as a restore holds it,
        // leaves the rows to the table's path
        let (txn_id, _) = self.registry.begin_transaction();
        if txn_id == INVALID_TRANSACTION_ID {
            return Ok(None);
        }
        // Counted before any record: a checkpoint that cuts the log after
        // this sees the count, and one that saw none cut before the records
        self.volume_loads.fetch_add(1, Ordering::AcqRel);
        Ok(Some(VolumeLoad {
            table,
            store,
            mgr,
            schema,
            schema_version,
            generation,
            definition,
            destructions,
            persistence: Arc::clone(&self.persistence),
            registry: Arc::clone(&self.registry),
            txn_id,
            loads: Some(Arc::clone(&self.volume_loads)),
            dir,
            compress,
            volume_rows,
            writer: None,
            rows_in_writer: 0,
            written: Vec::new(),
            last_id: floor,
            published: false,
            aborted: false,
        }))
    }

    /// Publishes `load` by the commit of its transaction, unless `deadline`
    /// refuses it first; hands it back, nothing published, when the table
    /// changed since the load began, a row came into its id range, or a
    /// reader kept the table's seal fence
    pub(crate) fn publish_volume_load(
        &self,
        mut load: VolumeLoad,
        deadline: &dyn Fn() -> Result<()>,
    ) -> Result<Option<VolumeLoad>> {
        load.finish_volume()?;
        if load.written.is_empty() {
            return Ok(None);
        }
        if self.publish_written(&load, deadline)? {
            load.published = true;
            return Ok(None);
        }
        // Ended now, before its rows go into the table
        self.registry.abort_transaction(load.txn_id);
        load.aborted = true;
        Ok(Some(load))
    }

    /// The commit of `publish_volume_load`: false when it refused
    fn publish_written(
        &self,
        load: &VolumeLoad,
        deadline: &dyn Fn() -> Result<()>,
    ) -> Result<bool> {
        let pm = match self.persistence.as_ref() {
            Some(pm) if pm.is_enabled() => pm,
            _ => return Ok(false),
        };
        let (store, mgr) = (Arc::clone(&load.store), Arc::clone(&load.mgr));
        // Each volume's side file, built before any fence as a seal builds it
        let identities = {
            let _ddl = self.ddl_guard();
            schema_entries(&store.side_index_defs())
        };
        let mut entries: Vec<SealedEntry> = Vec::with_capacity(load.written.len());
        let (mut lo, mut hi) = (i64::MAX, i64::MIN);
        for (volume, path, volume_id) in &load.written {
            let side = build_side_for(volume, path, *volume_id, &identities)?;
            let file = volume
                .file_owner()
                .unwrap_or_else(|| VolumeFile::shared(path));
            file.remember(volume);
            let (min_row_id, max_row_id) = volume.id_bounds().unwrap_or((0, 0));
            lo = lo.min(min_row_id);
            hi = hi.max(max_row_id);
            let meta = SegmentMeta {
                segment_id: *volume_id,
                file_path: PathBuf::new(),
                row_count: volume.meta.row_count,
                min_row_id,
                max_row_id,
                creation_lsn: 0,
                seal_seq: 0,
                schema_version: load.schema_version,
            };
            entries.push((*volume_id, Arc::clone(volume), meta, Some(file), side, None));
        }
        let volumes: Vec<Arc<FrozenVolume>> = (load.written.iter())
            .map(|(volume, _, _)| Arc::clone(volume))
            .collect();

        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::volume_load_publishing();
        // The last point the statement may still stop at
        deadline()?;
        // The DDL guard is held to the marker: a checkpoint writes its
        // manifests under it, so none lists the volumes before the marker
        let ddl = self.ddl_guard();
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::volume_load_ddl_held();
        let commit_fence = self.seal_fence.read();
        let commit_seq = self.registry.start_commit(load.txn_id);
        let publish = store.begin_publish(commit_seq);
        // The table and schema the load began on, still taking it, under
        // the DDL guard every table, column, constraint and index change takes
        let same_table = (self.version_stores.read().get(&load.table))
            .is_some_and(|current| Arc::ptr_eq(current, &store))
            && (self.segment_managers.read().get(&load.table))
                .is_some_and(|current| Arc::ptr_eq(current, &mgr))
            && CompactArc::ptr_eq(&store.schema(), &load.schema);
        if !same_table
            || !takes_volume_load(&load.schema, &store)
            || mgr.definition_epoch() != load.definition
            || mgr.check_schema_generation(load.generation).is_err()
        {
            return Ok(false);
        }
        let mut prepared = mgr.prepare_registration(&volumes);
        let mut rounds = 0;
        loop {
            // A reader keeping the fence may wait for the DDL guard
            let Some(fence) = mgr.try_seal_write(super::SEAL_FENCE_WAIT) else {
                return Ok(false);
            };
            // A TRUNCATE since may have removed the files
            if mgr.destructions_begun() != load.destructions
                || store.has_chain_in(lo, hi)
                || bounds_meet(&mgr, lo, hi)
            {
                return Ok(false);
            }
            for entry in entries.iter_mut() {
                entry.2.seal_seq = commit_seq as u64;
            }
            let schemas = self.schemas.read();
            let schema = schemas.get(&load.table).map(|s| &**s);
            match mgr.register_sealed(
                std::mem::take(&mut entries),
                prepared,
                schema,
                Some(commit_seq),
            )? {
                Ok(published) => {
                    drop((schemas, fence));
                    drop(published);
                    break;
                }
                Err((back, stale)) => {
                    entries = back;
                    drop((schemas, fence));
                    drop(stale);
                    rounds += 1;
                    if rounds == 3 {
                        return Ok(false);
                    }
                    prepared = mgr.prepare_registration(&volumes);
                }
            }
        }
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::commit_marker_next();
        if let Err(error) = pm.record_commit(load.txn_id) {
            let ids: Vec<u64> = (load.written.iter()).map(|(_, _, id)| *id).collect();
            mgr.remove_segments(&ids);
            return Err(error);
        }
        drop(ddl);
        // A point before the commit cannot tell the volumes' rows apart
        // once the commit completes, so it is refused from then on; raised
        // only now, a failed commit leaves the history as it was
        store.raise_history_mark(commit_seq);
        self.registry.complete_commit(load.txn_id);
        drop((publish, commit_fence));
        Ok(true)
    }
}
