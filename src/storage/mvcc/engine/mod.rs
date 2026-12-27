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

//! MVCC Storage Engine
//!
//! Provides the main MVCC storage engine implementation.
//!

use crate::common::{CompactArc, I64Map, SmartString, StringMap};
use crate::common::{KeyMap, KeySet};
use parking_lot::{Condvar, Mutex, RwLock};
use smallvec::SmallVec;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use std::path::Path;

use crate::common::time_compat::Instant;

use crate::common::names::to_lowercase_cow;

use super::file_lock::FileLock;
use super::{
    persistence, registry, snapshot, table, txn_gate, version_store, RECOVERY_TRANSACTION_ID,
};

use crate::core::{DataType, Error, ForeignKeyConstraint, IsolationLevel, Result, Schema, Value};
use crate::storage::config::Config;
use crate::storage::mvcc::wal_manager::WALOperationType;
#[cfg(test)]
use crate::storage::mvcc::VisibilityChecker;
use crate::storage::mvcc::{
    MVCCTable, MvccTransaction, PersistenceManager, PkIndex, RowVersion, SealFenceGuard,
    TransactionEngineOperations, TransactionRegistry, TransactionVersionStore, TxnTableStore,
    VersionStore, INVALID_TRANSACTION_ID,
};
use crate::storage::traits::table::cold_holder_conflict;
use crate::storage::traits::transaction::TableUse;
use crate::storage::traits::{Engine, Index, NewIndex, Table, Transaction};
use crate::storage::volume::manifest::Pending;
use crate::storage::volume::row_ids::RowIds;

mod backups;
mod catalog;
mod checkpoint;
mod column_pin;
mod compaction;
mod indexes;
mod lifecycle;
mod maintenance;
mod read;
mod recovery;
pub(crate) mod retype;
mod schema_record;
mod seal;
#[cfg(test)]
mod tests;
mod txn_ops;
mod versioning;
mod volume_load;

use backups::{fill_schema_defaults, remove_migration_volumes};
pub(crate) use catalog::ColumnEvent;
pub use catalog::ViewDefinition;
use catalog::{
    begin_column_change, check_name_changeable, close_and_settle, create_table_files, fk_neighbors,
    get_or_create_segment_manager, holds_volume_file, new_table_store, refresh_schema,
    register_pk_index, remove_dropped_table_files, retarget_fk_references, strip_fk_references,
    DdlShared, FkReverseCache,
};
use compaction::{mark_dead_copies, AtomicBoolGuard};
use indexes::populate_hnsw_from_volumes;
pub use indexes::BackfillReport;
pub use maintenance::CleanupHandle;
use recovery::{
    read_catalog_trailer, write_catalog_trailer, CopiedCounters, ReplayLog, Settled,
    ALTER_AUTO_INCREMENT, ALTER_AUTO_INCREMENT_SET, ALTER_MODIFY_COLUMN, ALTER_RENAME_TABLE,
};
pub use retype::{ColumnTypeChange, RowJudge};
use schema_record::default_of_text;
pub(crate) use schema_record::{
    check_index_name, check_new_table, check_path_name, check_stored, check_stored_name,
    check_stored_schema, read_table_checks, read_type_tag, stored_default, type_tag,
    write_table_checks,
};
#[cfg(feature = "test-failpoints")]
pub use seal::BornStageForTest;
pub(crate) use seal::SEAL_FENCE_WAIT;
use txn_ops::{max_volume_row_id, EngineOperations, TxnVersionStoreMap};
use versioning::{history_base, refuse_on_history, refuse_on_versioned};
pub(crate) use versioning::{history_refused, versioned_refused};
pub(crate) use volume_load::VolumeLoad;

/// The most bytes a name or a text the schema keeps may take: the file
/// format writes each with a 16-bit length
pub(crate) const MAX_STORED_LEN: usize = u16::MAX as usize;

/// The bytes `hnsw_{name}-{YYYYMMDD-HHMMSS.mmm}.bin` adds to an HNSW index's
/// name in its graph file's name
pub(crate) const HNSW_FILE_NAME_EXTRA: usize = 29;

/// Helper to get registry as the visibility checker type expected by VersionStore.
/// In production: returns concrete Arc<TransactionRegistry> (zero-cost, inlined).
/// In tests: returns Arc<dyn VisibilityChecker> for TestVisibilityChecker flexibility.
#[cfg(not(test))]
#[inline]
fn registry_as_visibility_checker(registry: &Arc<TransactionRegistry>) -> Arc<TransactionRegistry> {
    Arc::clone(registry)
}

#[cfg(test)]
#[inline]
fn registry_as_visibility_checker(
    registry: &Arc<TransactionRegistry>,
) -> Arc<dyn VisibilityChecker> {
    Arc::clone(registry) as Arc<dyn VisibilityChecker>
}

/// `hot_max_rows` / `hot_max_bytes` mirrored from the config so the commit
/// path reads them without the config lock, the seal request a commit
/// raises when a table passes them, and the wait of commits over the byte
/// limit until a seal cycle brings the table back under
struct HotLimits {
    max_rows: AtomicUsize,
    max_bytes: AtomicUsize,
    seal_requested: AtomicBool,
    /// The cleanup thread, which seals on request, is running
    seal_worker: AtomicBool,
    admission: (Mutex<()>, Condvar),
    admission_waits: AtomicU64,
}

impl HotLimits {
    fn new(config: &crate::storage::config::PersistenceConfig) -> Self {
        Self {
            max_rows: AtomicUsize::new(config.hot_max_rows),
            max_bytes: AtomicUsize::new(config.hot_max_bytes),
            seal_requested: AtomicBool::new(false),
            seal_worker: AtomicBool::new(false),
            admission: (Mutex::new(()), Condvar::new()),
            admission_waits: AtomicU64::new(0),
        }
    }
}

/// One PRAGMA MEMORY_STATS row: a table's hot and cold footprint, or the
/// process totals when `table_name` is `*`
#[derive(Debug, Default, Clone)]
pub struct MemoryStat {
    pub table_name: String,
    pub hot_rows: usize,
    pub hot_bytes: usize,
    pub arena_slots: usize,
    pub arena_capacity_bytes: usize,
    pub chain_entries: usize,
    pub volume_bytes: usize,
    pub admission_waits: u64,
}

/// Index definition identities of an engine without a WAL: a process
/// number, since no side file ever meets them
fn next_memory_index_identity() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// The keys a key read may take its rows by instead of its own: how many,
/// and each by its position as its column and a value that is not NULL,
/// made only when asked
pub(crate) type InsteadKeys<'a> = (usize, &'a dyn Fn(usize) -> Option<(usize, Value)>);

/// The columns a key read of sealed rows reads and the deadline it reads
/// them under, made only when asked
pub(crate) type SealedRead<'a> =
    &'a dyn Fn() -> (Option<&'a [bool]>, crate::common::deadline::Deadline);

/// MVCC Storage Engine
///
/// Provides multi-version concurrency control with snapshot isolation.
pub struct MVCCEngine {
    /// Database path (empty for in-memory)
    path: String,
    /// Configuration
    config: RwLock<Config>,
    /// Table schemas (Arc-wrapped for safe sharing with transactions)
    /// Each schema is also Arc-wrapped to avoid cloning on lookup (critical for PK fast path)
    schemas: Arc<RwLock<KeyMap<String, CompactArc<Schema>>>>,
    /// Version stores for each table (Arc-wrapped for safe sharing with transactions)
    version_stores: Arc<RwLock<KeyMap<String, Arc<VersionStore>>>>,
    /// Transaction registry
    registry: Arc<TransactionRegistry>,
    /// Whether the engine is open
    open: Arc<AtomicBool>,
    /// Whether the open has finished: until then a table's volumes may not
    /// read as its schema does, and no backup is taken or restored
    opened: AtomicBool,
    /// The operations every transaction of the engine shares, built once
    operations: OnceLock<Arc<EngineOperations>>,
    /// Cache of transaction version stores per (txn_id, table_name) for proper commit/rollback
    /// (Arc-wrapped for safe sharing with transactions)
    txn_version_stores: Arc<RwLock<TxnVersionStoreMap>>,
    /// View definitions (Arc for cheap cloning on lookup)
    views: RwLock<KeyMap<String, Arc<ViewDefinition>>>,
    /// Persistence manager for WAL and snapshot operations (Arc-wrapped for safe sharing)
    persistence: Arc<Option<PersistenceManager>>,
    /// Why a file database's persistence could not start: the open fails
    /// with it rather than go on without the WAL
    persistence_error: Option<Error>,
    /// Why an open of this engine failed: it stays closed and every later
    /// open fails the same way, its tables being loaded in part
    open_error: std::sync::OnceLock<Error>,
    /// Flag to indicate we're loading from disk to avoid triggering redundant WAL writes
    /// (Arc-wrapped for safe sharing with transactions)
    loading_from_disk: Arc<AtomicBool>,
    /// Set while replay applies an ALTER a build logged whose TIMESTAMP kept
    /// a leap second: the change reads a text with second 60 as that build did
    replayed_leap_seconds: AtomicBool,
    /// File lock to prevent multiple processes from accessing the same database
    file_lock: Mutex<Option<FileLock>>,
    /// The DDL guard and the schema epoch
    ddl: Arc<DdlShared>,
    /// This engine's number in the process, never given to another engine
    instance: u64,
    /// Statistics epoch counter - increments on ANALYZE. Shared across all
    /// executors on this engine so per-executor stats caches can spot
    /// stats written through another handle.
    stats_epoch: AtomicU64,
    /// Handle for the background cleanup thread (None if not started)
    cleanup_handle: Mutex<Option<CleanupHandle>>,
    /// Cached reverse FK mapping: parent_table → Vec<(child_table, FK constraint)>
    /// Rebuilt lazily on schema_epoch change. Zero cost for non-FK databases.
    fk_reverse_cache: RwLock<FkReverseCache>,
    /// Snapshot timestamps loaded per table — used to pair HNSW graph files with their
    /// matching data snapshots during WAL replay.
    snapshot_timestamps: RwLock<KeyMap<String, String>>,
    /// Per-table segment managers (owns segments, delete vectors, manifest).
    /// Key: lowercase table name. Replaces frozen_volumes + volume_tombstones.
    segment_managers:
        Arc<RwLock<KeyMap<String, Arc<crate::storage::volume::manifest::SegmentManager>>>>,
    /// When true, seal_hot_buffers bypasses thresholds and seals all rows.
    /// Set during close_engine to ensure all data is in volumes before shutdown.
    force_seal_all: AtomicBool,
    /// What the files last held in full, None before any; a close that
    /// finds it unchanged has nothing to checkpoint
    settled: Mutex<Option<Settled>>,
    /// Hot size limits and the seal request they raise, shared with commits
    hot_limits: Arc<HotLimits>,
    /// Prevents concurrent checkpoint cycles (background thread vs PRAGMA SNAPSHOT).
    /// Without this, two concurrent seal+compact runs can each read the same old
    /// segments, produce overlapping compacted volumes, and delete each other's data.
    checkpoint_mutex: Mutex<()>,
    /// Held across a whole open and a whole close: a second caller returns
    /// once the first is done, not once it has begun, and an open never
    /// meets the lock and the log of a close still running
    close_serial: Mutex<()>,
    /// Seal fence: commits acquire READ (shared, ~5ns), micro-seal acquires WRITE
    /// (exclusive, brief ~100ms) to create a quiet moment where all_hot_empty can
    /// be true. This enables WAL truncation under continuous writes.
    seal_fence: Arc<parking_lot::RwLock<()>>,
    /// Volume loads whose rows are in the log ahead of their commit marker:
    /// a checkpoint cuts the log only while there is none
    volume_loads: Arc<AtomicUsize>,
    /// The table names a rename the log still holds gave or took, which
    /// take no volume load; cleared by a cut no rename came during
    renamed_since_cut: Arc<parking_lot::Mutex<KeySet<String>>>,
    /// Renames so far, for a cut to tell whether one came during it
    renames: Arc<AtomicU64>,
    /// The open transactions that created a table, entered before the table
    /// is in `schemas`: the catalog copies wait until they end
    creating_txns: Arc<parking_lot::Mutex<KeySet<i64>>>,
    /// True while a background compaction thread is running.
    /// Background checkpoint skips compaction when set. Forced compaction
    /// (PRAGMA CHECKPOINT, close, restore) waits for it to finish first.
    compaction_running: Arc<AtomicBool>,
    /// Set while a backfill pass runs, so the periodic one and PRAGMA
    /// INDEX_BACKFILL never build side files together
    backfill_running: AtomicBool,
    /// Set when close begins: no pass starts, a running one stops at its
    /// next volume, and close waits for it before letting the files go
    closing: AtomicBool,
    /// The volumes passes examined and did not build, by table and segment,
    /// the longest waiting first: a pass takes every other volume before them
    backfill_deferred: Mutex<Vec<(String, u64)>>,
    /// Global epoch counter for volume eviction. Incremented each checkpoint
    /// cycle. Volumes whose last_access_epoch < eviction_epoch are idle.
    #[cfg(not(target_arch = "wasm32"))]
    eviction_epoch: AtomicU64,
}

impl MVCCEngine {
    /// Current statistics epoch (bumped by ANALYZE on any handle sharing
    /// this engine).
    #[inline]
    pub fn stats_epoch(&self) -> u64 {
        self.stats_epoch.load(Ordering::Acquire)
    }

    /// Bump after publishing new statistics rows, so per-executor stats
    /// caches on other handles reload instead of serving a stale verdict.
    pub fn bump_stats_epoch(&self) {
        self.stats_epoch.fetch_add(1, Ordering::Release);
    }
}

impl Engine for MVCCEngine {
    fn begin_transaction(&self) -> Result<Box<dyn Transaction>> {
        self.begin_transaction_with_level(self.get_isolation_level())
    }

    fn begin_transaction_with_level(&self, level: IsolationLevel) -> Result<Box<dyn Transaction>> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }

        // Begin transaction in registry, a snapshot protected with its sequence
        let (txn_id, begin_seq) = self.registry.begin_transaction_at(level);
        if txn_id == INVALID_TRANSACTION_ID {
            return Err(Error::internal(
                "transaction registry is not accepting new transactions",
            ));
        }

        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::transaction_begun();

        // Create transaction
        let mut txn = MvccTransaction::new(txn_id, begin_seq, Arc::clone(&self.registry));
        txn.begun_at(level);

        // Set engine operations
        let engine_ops = self.create_engine_operations();
        txn.set_engine_operations(engine_ops);

        Ok(Box::new(txn))
    }

    fn table_exists(&self, table_name: &str) -> Result<bool> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }

        let name = to_lowercase_cow(table_name);
        let schemas = self.schemas.read();
        Ok(schemas.contains_key(name.as_ref()))
    }

    fn get_table_schema(&self, table_name: &str) -> Result<CompactArc<Schema>> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }

        let name = to_lowercase_cow(table_name);
        let schemas = self.schemas.read();
        schemas
            .get(name.as_ref())
            .cloned()
            .ok_or_else(|| Error::TableNotFound(name.as_ref().to_string()))
    }

    #[inline]
    fn schema_epoch(&self) -> u64 {
        self.ddl.schema_epoch.load(Ordering::Acquire)
    }

    fn name_epoch(&self, name: &str) -> u64 {
        self.ddl.name_epoch(name)
    }

    fn list_table_indexes(&self, table_name: &str) -> Result<KeyMap<String, String>> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }

        let store = self.get_version_store(table_name)?;
        let mut result = KeyMap::default();
        for index_name in store.list_indexes() {
            result.insert(index_name, "BTree".to_string());
        }
        Ok(result)
    }

    fn get_all_indexes(&self, table_name: &str) -> Result<Vec<std::sync::Arc<dyn Index>>> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }

        let store = self.get_version_store(table_name)?;

        // Get all indexes from the version store (convert SmallVec to Vec for trait compatibility)
        Ok(store.get_all_indexes().into_vec())
    }

    fn get_isolation_level(&self) -> IsolationLevel {
        self.registry.get_global_isolation_level()
    }

    fn force_checkpoint_cycle(&self) -> Result<()> {
        if !self.is_open() || !self.opened.load(Ordering::Acquire) {
            return Err(Error::EngineNotOpen);
        }
        self.refuse_inside_ddl_statement("a checkpoint")?;
        MVCCEngine::checkpoint_cycle_inner(self, true)?;
        self.compact_after_checkpoint_forced()
    }

    fn create_snapshot(&self) -> Result<()> {
        self.refuse_inside_ddl_statement("a snapshot")?;
        MVCCEngine::create_backup_snapshot(self)
    }

    fn restore_snapshot(&self, timestamp: Option<&str>) -> Result<String> {
        self.refuse_inside_ddl_statement("a restore")?;
        MVCCEngine::restore_from_snapshot(self, timestamp)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_create_index(
        &self,
        table_name: &str,
        index_name: &str,
        column_names: &[String],
        is_unique: bool,
        index_type: crate::core::IndexType,
        hnsw_m: Option<u16>,
        hnsw_ef_construction: Option<u16>,
        hnsw_ef_search: Option<u16>,
        hnsw_distance_metric: Option<u8>,
    ) -> Result<()> {
        if self.should_skip_wal() {
            return Ok(());
        }

        // Get table schema to look up column IDs and data types
        let schema = self.get_table_schema(table_name)?;

        // Build column_ids and data_types from schema
        // Use schema's cached column_index_map for O(1) lookup instead of O(n) linear scan
        let col_index_map = schema.column_index_map();
        let mut column_ids = Vec::with_capacity(column_names.len());
        let mut data_types = Vec::with_capacity(column_names.len());

        for col_name in column_names {
            let col_name_lower = col_name.to_lowercase();
            if let Some(&idx) = col_index_map.get(&col_name_lower) {
                column_ids.push(idx as i32);
                data_types.push(schema.columns[idx].data_type);
            } else {
                return Ok(());
            }
        }

        // Create index metadata
        let index_meta = super::persistence::IndexMetadata {
            name: index_name.to_string(),
            table_name: table_name.to_string(),
            column_names: column_names.to_vec(),
            column_ids,
            data_types,
            is_unique,
            index_type,
            hnsw_m,
            hnsw_ef_construction,
            hnsw_ef_search,
            hnsw_distance_metric,
            // The first write carries no identity: the record's own LSN is it
            identity: None,
        };

        // Serialize and record to WAL; the record's LSN becomes the index
        // definition's identity, or a process number without a WAL
        let data = index_meta.serialize();
        let lsn = self.record_ddl_lsn(table_name, WALOperationType::CreateIndex, &data)?;
        let identity = lsn.unwrap_or_else(next_memory_index_identity);
        if let Ok(store) = self.get_version_store(&table_name.to_lowercase()) {
            store.set_index_identity(index_name, identity);
        }
        Ok(())
    }

    fn record_drop_index(&self, table_name: &str, index_name: &str) -> Result<()> {
        if self.should_skip_wal() {
            return Ok(());
        }

        // For drop index, the entry.data is simply the index name as bytes
        self.record_ddl(
            table_name,
            WALOperationType::DropIndex,
            index_name.as_bytes(),
        )
    }

    fn record_alter_table_add_column(
        &self,
        table_name: &str,
        column: &crate::core::SchemaColumn,
        vector_dimensions: u16,
    ) -> Result<()> {
        if self.should_skip_wal() {
            return Ok(());
        }
        let column_name = column.name.as_str();
        let data_type = column.data_type;
        let nullable = column.nullable;
        let default_expr = column.default_expr.as_deref();

        // Serialize: operation_type(1) + table_name_len(2) + table_name + column_name_len(2) + column_name
        //          + data_type(1) + [IF Vector: vec_dims(2)] + nullable(1) + default_expr_len(2) + default_expr
        //          + default_value_len(2) + default_value
        let mut data = Vec::new();
        data.push(1u8); // Operation type: AddColumn = 1

        // Table name
        data.extend_from_slice(&(table_name.len() as u16).to_le_bytes());
        data.extend_from_slice(table_name.as_bytes());

        // Column name
        data.extend_from_slice(&(column_name.len() as u16).to_le_bytes());
        data.extend_from_slice(column_name.as_bytes());

        // Data type (1 byte, + 2 bytes dimension for Vector)
        data.push(data_type.as_u8());
        if data_type == DataType::Vector {
            data.extend_from_slice(&vector_dimensions.to_le_bytes());
        }

        // Nullable, and that the manifest keeps where the column began
        data.push(u8::from(nullable) | 2);

        // Default expression
        if let Some(expr) = default_expr {
            data.extend_from_slice(&(expr.len() as u16).to_le_bytes());
            data.extend_from_slice(expr.as_bytes());
        } else {
            data.extend_from_slice(&0u16.to_le_bytes());
        }

        // The default the existing rows took, last so a record without it
        // reads as before; replay reads its expression again only then
        let default_value = column
            .default_value
            .as_ref()
            .and_then(|value| super::persistence::serialize_value(value).ok());
        match default_value {
            Some(bytes) => {
                data.extend_from_slice(&(bytes.len() as u16).to_le_bytes());
                data.extend_from_slice(&bytes);
            }
            None => data.extend_from_slice(&0u16.to_le_bytes()),
        }

        // If this column was previously dropped, clear it from dropped_columns.
        // Recompute cold mappings with the post-add schema.
        // dropped_columns stays permanent — old volumes have stale data under
        // the dropped name, new volumes get the re-added column at a new position.
        self.refresh_column_mappings(table_name)?;

        // The column's CHECK, last and only when it has one, so a record
        // without it reads as before: its length(4) and text
        if let Some(check) = column.check_expr.as_deref() {
            data.extend_from_slice(&(check.len() as u32).to_le_bytes());
            data.extend_from_slice(check.as_bytes());
        }

        self.record_ddl(table_name, WALOperationType::AlterTable, &data)?;
        let name = to_lowercase_cow(table_name);
        let mgr = self.segment_managers.read().get(name.as_ref()).cloned();
        if let (Some(mgr), Some(lsn)) = (mgr, self.recorded_ddl_lsn()) {
            mgr.note_ddl_lsn(lsn);
        }
        Ok(())
    }

    fn record_alter_table_drop_column(&self, table_name: &str, column_name: &str) -> Result<()> {
        if self.should_skip_wal() {
            return Ok(());
        }

        // Serialize: operation_type(1) + table_name_len(2) + table_name + column_name_len(2) + column_name
        let mut data = Vec::new();
        data.push(2u8); // Operation type: DropColumn = 2

        // Table name
        data.extend_from_slice(&(table_name.len() as u16).to_le_bytes());
        data.extend_from_slice(table_name.as_bytes());

        // Column name
        data.extend_from_slice(&(column_name.len() as u16).to_le_bytes());
        data.extend_from_slice(column_name.as_bytes());

        self.record_ddl(table_name, WALOperationType::AlterTable, &data)
    }

    fn record_alter_table_rename_column(
        &self,
        table_name: &str,
        old_column_name: &str,
        new_column_name: &str,
    ) -> Result<()> {
        if self.should_skip_wal() {
            return Ok(());
        }

        // Serialize: operation_type(1) + table_name_len(2) + table_name
        //          + old_name_len(2) + old_name + new_name_len(2) + new_name
        let mut data = Vec::new();
        data.push(3u8); // Operation type: RenameColumn = 3

        // Table name
        data.extend_from_slice(&(table_name.len() as u16).to_le_bytes());
        data.extend_from_slice(table_name.as_bytes());

        // Old column name
        data.extend_from_slice(&(old_column_name.len() as u16).to_le_bytes());
        data.extend_from_slice(old_column_name.as_bytes());

        // New column name
        data.extend_from_slice(&(new_column_name.len() as u16).to_le_bytes());
        data.extend_from_slice(new_column_name.as_bytes());

        self.record_ddl(table_name, WALOperationType::AlterTable, &data)
    }

    fn record_alter_table_cluster_by(&self, table_name: &str, key: &[usize]) -> Result<()> {
        // Serialize: operation_type(1) + table_name_len(2) + table_name
        //          + column_count(2) + column_index(2) each
        let mut data = Vec::new();
        data.push(6u8); // Operation type: ClusterBy = 6
        data.extend_from_slice(&(table_name.len() as u16).to_le_bytes());
        data.extend_from_slice(table_name.as_bytes());
        data.extend_from_slice(&(key.len() as u16).to_le_bytes());
        for &column in key {
            data.extend_from_slice(&(column as u16).to_le_bytes());
        }
        self.record_ddl(table_name, WALOperationType::AlterTable, &data)
    }

    fn record_alter_table_auto_increment(&self, table_name: &str, next: i64) -> Result<()> {
        // Serialize: operation_type(1) + table_name_len(2) + table_name + next(8)
        let mut data = Vec::with_capacity(11 + table_name.len());
        data.push(ALTER_AUTO_INCREMENT);
        data.extend_from_slice(&(table_name.len() as u16).to_le_bytes());
        data.extend_from_slice(table_name.as_bytes());
        data.extend_from_slice(&next.to_le_bytes());
        self.record_ddl(table_name, WALOperationType::AlterTable, &data)
    }

    fn record_alter_table_rename(&self, old_table_name: &str, new_table_name: &str) -> Result<()> {
        if self.should_skip_wal() {
            return Ok(());
        }

        // Serialize: operation_type(1) + old_name_len(2) + old_name + new_name_len(2) + new_name
        let mut data = Vec::new();
        data.push(ALTER_RENAME_TABLE);

        // Old table name
        data.extend_from_slice(&(old_table_name.len() as u16).to_le_bytes());
        data.extend_from_slice(old_table_name.as_bytes());

        // New table name
        data.extend_from_slice(&(new_table_name.len() as u16).to_le_bytes());
        data.extend_from_slice(new_table_name.as_bytes());

        self.record_ddl(old_table_name, WALOperationType::AlterTable, &data)
    }

    fn record_truncate_table(&self, table_name: &str) -> Result<()> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }
        self.check_table_writable(table_name)?;
        let table_lower = table_name.to_lowercase();

        // WAL FIRST: record the truncate before deleting segment files.
        // If crash happens after WAL but before file deletion, WAL replay
        // will re-execute the truncate. Orphan files are harmless.
        if !self.should_skip_wal() {
            self.record_ddl(table_name, WALOperationType::TruncateTable, &[])?;
        }

        // Clear in-memory segment state
        {
            let mgrs = self.segment_managers.read();
            if let Some(mgr) = mgrs.get(&table_lower) {
                mgr.clear();
            }
        }

        // Delete volume files from disk (standalone volumes + legacy tombstones)
        if let Some(ref pm) = *self.persistence
            && pm.is_enabled()
        {
            let table_dir = self.table_dir(pm, &table_lower);
            let _ = crate::storage::volume::io::delete_all_volumes(&table_dir);
            let snapshot_dir = pm.path().join("snapshots");
            let ts_path = snapshot_dir.join(&table_lower).join("tombstones.dat");
            let _ = std::fs::remove_file(ts_path);
        }

        Ok(())
    }

    fn fetch_rows_by_ids(
        &self,
        table_name: &str,
        row_ids: &[i64],
        token: crate::storage::mvcc::version_store::LayoutToken,
    ) -> Result<crate::core::RowVec> {
        if let Some(rows) = self.fetch_rows_by_ids_settled(table_name, row_ids, token, None)? {
            return Ok(rows);
        }
        // A commit published to the table across the read: the commits
        // complete now, one registered view for the hot rows and the sealed
        use crate::storage::traits::transaction::StatementTable;
        let view = self.registry.capture_view();
        let deadline = crate::common::deadline::Deadline::NONE;
        if let Some(rows) = self.fetch_hot_rows_at(table_name, row_ids, token, &view, deadline)? {
            view.held()?;
            return Ok(rows);
        }
        // Read committed whatever the engine's default: a view narrows no snapshot
        let mut tx = self.begin_transaction_with_level(IsolationLevel::ReadCommitted)?;
        let table = tx.get_read_table_at(table_name, Some(&view), TableUse::Read)?;
        if table.layout_token() != token {
            return Err(Error::SchemaChanged {
                table: table_name.to_string(),
            });
        }
        let every = crate::storage::expression::ConstBoolExpr::true_expr();
        let rows = table.fetch_rows_by_ids(row_ids, &every, deadline)?;
        view.held()?;
        drop(table);
        tx.rollback()?;
        Ok(rows)
    }
}
