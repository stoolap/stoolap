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
use crate::core::{history_base_name, history_table_name, SchemaColumn, VALID_FROM, VALID_TO};
use crate::storage::mvcc::transaction::VersionedWrite;
use crate::storage::volume::manifest::SegmentManager;

/// Type alias for a single table entry in the transaction version store
type TxnTableEntry = (SmartString, Arc<TxnTableStore>);

/// A transaction's store over a table and the table's segment manager
type TouchedTable = (Arc<TxnTableStore>, Option<Arc<SegmentManager>>);

/// Type alias for the transaction version store map
/// Structured as txn_id -> [(table_name, store)] for efficient lookup per transaction
/// Uses SmallVec<[T; 2]> since most transactions access 1-2 tables, avoiding heap allocation
pub(super) type TxnVersionStoreMap = I64Map<SmallVec<[TxnTableEntry; 2]>>;

/// The transaction's store over `store`, or else the one listed under
/// `name`, whose table went and left the name to `store`: admitting a
/// handle to that one refuses it
fn store_named(
    tables: &[TxnTableEntry],
    name: &str,
    store: &VersionStore,
) -> Option<Arc<TxnTableStore>> {
    (tables.iter().find(|(_, local)| local.is_over(store)))
        .or_else(|| tables.iter().find(|(listed, _)| listed == name))
        .map(|(_, local)| Arc::clone(local))
}

/// A commit's unique indexes for its cold recheck: columns, names, defaults
type RecheckIndex = (Vec<usize>, Vec<String>, Vec<crate::core::Value>);

/// One key the cold recheck looks up for a row of the transaction
struct KeyCheck {
    row_id: i64,
    /// An update, whose own sealed row is no conflict
    update: bool,
    /// The unique index in the recheck's list, or None for the primary key
    index: Option<usize>,
    /// Where the key's values start in `RecheckKeys::values`
    start: usize,
}

/// The keys a commit rechecks, copied out of the transaction's store so no
/// lookup holds it; one buffer per commit, reused across its rounds
#[derive(Default)]
struct RecheckKeys {
    checks: Vec<KeyCheck>,
    values: Vec<crate::core::Value>,
}

impl RecheckKeys {
    /// The keys of the rows the recheck covers. Room is taken before the
    /// store is held, so nothing allocates while it is
    fn collect(
        &mut self,
        txn_id: i64,
        txn_store: &TxnTableStore,
        mgr: &crate::storage::volume::manifest::SegmentManager,
        pk_idx: Option<usize>,
        unique_indexes: &[RecheckIndex],
    ) -> Result<()> {
        self.checks.clear();
        self.values.clear();
        let rows = txn_store.read().local_count();
        let columns: usize = unique_indexes.iter().map(|(cols, ..)| cols.len()).sum();
        self.checks.reserve(rows * (1 + unique_indexes.len()));
        self.values.reserve(rows * (1 + columns));
        let store = txn_store.read();
        #[cfg(feature = "test-failpoints")]
        let _held = crate::storage::failpoints::mvcc::RecheckStoreLock::enter();
        for (row_id, versions) in store.local_lists() {
            let Some(version) = versions.last() else {
                continue;
            };
            if version.is_deleted() {
                continue;
            }
            let row = &version.data;
            // A hot update keeps the row it read; a cold one left a tombstone
            let old_row = store
                .write_set_ref()
                .and_then(|ws| ws.get(row_id))
                .and_then(|entry| entry.read_version.as_ref())
                .map(|rv| &rv.data);
            let update = old_row.is_some() || mgr.is_pending_tombstone(Pending::of(txn_id), row_id);
            if let Some(pk_val) = pk_idx.and_then(|pk| row.get(pk)) {
                let old_pk = pk_idx.and_then(|pk| old_row.and_then(|old| old.get(pk)));
                if !pk_val.is_null() && (!update || old_pk != Some(pk_val)) {
                    self.checks.push(KeyCheck {
                        row_id,
                        update,
                        index: None,
                        start: self.values.len(),
                    });
                    self.values.push(pk_val.clone());
                }
            }
            for (index, (col_indices, ..)) in unique_indexes.iter().enumerate() {
                if let Some(old) = old_row
                    && col_indices.iter().all(|&idx| row.get(idx) == old.get(idx))
                {
                    continue;
                }
                if col_indices.iter().any(|&idx| row.get(idx).is_none()) {
                    continue;
                }
                self.checks.push(KeyCheck {
                    row_id,
                    update,
                    index: Some(index),
                    start: self.values.len(),
                });
                self.values
                    .extend(col_indices.iter().filter_map(|&idx| row.get(idx).cloned()));
            }
        }
        Ok(())
    }
}

/// The largest row id any volume of `mgr` holds, its deleted rows included
pub(super) fn max_volume_row_id(
    mgr: &crate::storage::volume::manifest::SegmentManager,
) -> Result<i64> {
    let mut max = 0;
    for vol in mgr.get_segments_ordered_meta() {
        if let Some(last_id) = vol.row_ids()?.max() {
            max = max.max(last_id);
        }
    }
    Ok(max)
}

/// The name of the unique index of `store` over the columns at `positions`
fn unique_index_name(store: &VersionStore, positions: &[usize]) -> Option<String> {
    let mut name = None;
    let _ = store.for_each_unique_index(|index_name, index| {
        let columns = index.column_ids().iter().map(|&id| id as usize);
        if name.is_none() && columns.eq(positions.iter().copied()) {
            name = Some(index_name.to_string());
        }
        Ok(())
    });
    name
}

/// A unique key a statement's write changed: its index's position, its row
/// and its values
type StatementKey = (usize, i64, SmallVec<[Value; 4]>);

/// An error unless every unique key that a write of the statement changed
/// in `txn_store` is held by no other row the transaction sees. The keys
/// are claimed under the store, then volumes read with it let go, as a
/// volume read may load a file
fn check_statement_keys(
    txn_id: i64,
    txn_store: &TxnTableStore,
    mgr: Option<&crate::storage::volume::manifest::SegmentManager>,
    registry: &TransactionRegistry,
) -> Result<()> {
    // Read before the layout: a column change after it fails the volume read
    let generation = mgr.map(|mgr| mgr.schema_generation());
    let mut store = txn_store.write_store();
    let (mut rows, changes_read_at) = store.take_key_changes();
    rows.sort_unstable_by_key(|(row_id, _)| *row_id);
    rows.dedup_by(|later, kept| {
        let same = later.0 == kept.0;
        if same {
            kept.1 |= later.1;
        }
        same
    });
    let (read_at, indexes, schema) = store.unique_indexes_in_layout()?;
    // Positions of another index set leave every key of the row to judge
    let every = changes_read_at != read_at;
    // Each key by its index's position and its row
    let mut keys: SmallVec<[StatementKey; 1]> = SmallVec::new();
    for &(row_id, changed) in &rows {
        let Some(latest) = store.get_latest_local(row_id).filter(|v| !v.is_deleted()) else {
            continue;
        };
        for (at, index) in indexes.iter().enumerate() {
            let bit = 1u64.checked_shl(at as u32).unwrap_or(u64::MAX);
            if !every && changed & bit == 0 {
                continue;
            }
            let values: Option<SmallVec<[Value; 4]>> = (index.column_ids().iter())
                .map(|&id| {
                    latest
                        .data
                        .get(id as usize)
                        .filter(|v| !v.is_null())
                        .cloned()
                })
                .collect();
            if let Some(values) = values {
                keys.push((at, row_id, values));
            }
        }
    }
    for (at, row_id, values) in &keys {
        if let Some(holder) = store.claim_key(&*indexes[*at], values, *row_id)? {
            let key = Some((&*indexes[*at], values.as_slice()));
            return Err((store.open_holder(holder, key)).unwrap_or_else(|| {
                super::version_store::unique_error(&*indexes[*at], values, holder)
            }));
        }
    }
    let Some(mgr) = mgr.filter(|mgr| mgr.has_segments() && !keys.is_empty()) else {
        return Ok(());
    };
    // A committed row only moves from the hot index to a volume, so the
    // volumes are read after it
    drop(store);
    #[cfg(feature = "test-failpoints")]
    crate::storage::failpoints::mvcc::statement_volumes_reading();
    let snapshot = mgr.statement_snapshot();
    let mut sealed: SmallVec<[(usize, i64); 1]> = SmallVec::new();
    let mut look_up = || -> Result<()> {
        for (position, (at, row_id, values)) in keys.iter().enumerate() {
            let columns: SmallVec<[usize; 4]> = (indexes[*at].column_ids().iter())
                .map(|&id| id as usize)
                .collect();
            let coerced: SmallVec<[Value; 4]> = (values.iter().zip(&columns))
                .map(|(value, &at)| value.coerce_to_type(schema.columns[at].data_type))
                .collect();
            let defaults: SmallVec<[Value; 4]> = columns
                .iter()
                .map(|&at| {
                    let column = &schema.columns[at];
                    (column.default_value.clone()).unwrap_or(Value::null(column.data_type))
                })
                .collect();
            let found: SmallVec<[&Value; 4]> = coerced.iter().collect();
            let holder =
                mgr.find_key_holder_in(&snapshot, &columns, &found, &defaults, &|seq| {
                    registry.committing_at(seq as i64).is_some()
                })?;
            if let Some(holder) = holder.filter(|&holder| holder != *row_id) {
                // A row a commit not yet visible deleted holds the key until
                // it is: its writer is the key's holder
                match snapshot.tombstones.get(&holder) {
                    Some(seq) => match registry.committing_at(seq as i64) {
                        Some(writer) => {
                            return Err(cold_holder_conflict(&mgr.table_name(), holder, writer));
                        }
                        // Visible since: the key is free
                        None => continue,
                    },
                    None => sealed.push((position, holder)),
                }
            }
        }
        Ok(())
    };
    // The volumes a failed lookup loaded are published all the same
    let looked_up = look_up();
    mgr.publish_loaded(snapshot.take_loaded());
    looked_up?;
    if let Some(generation) = generation {
        mgr.check_schema_generation(generation)?;
    }
    if sealed.is_empty() {
        return Ok(());
    }
    let store = txn_store.write_store();
    for (position, holder) in sealed {
        let (at, _, values) = &keys[position];
        let columns: SmallVec<[usize; 4]> = (indexes[*at].column_ids().iter())
            .map(|&id| id as usize)
            .collect();
        let found: SmallVec<[&Value; 4]> = values.iter().collect();
        let deleted = || mgr.is_pending_tombstone(Pending::of(txn_id), holder);
        if store.cold_row_holds(holder, &columns, &found, deleted) {
            return Err(super::version_store::unique_error(
                &*indexes[*at],
                values,
                holder,
            ));
        }
    }
    Ok(())
}

/// The snapshot a commit's cold recheck read through, let go after the seal
/// fence: a last owner of a volume takes locks a seal must not wait on, and
/// may remove a retired file
type RecheckRead = Box<crate::storage::volume::manifest::StatementSnapshot>;

impl MVCCEngine {
    /// Get a table handle for an existing transaction by txn_id.
    /// This allows FK enforcement to participate in the caller's transaction,
    /// ensuring CASCADE effects are atomic and uncommitted rows are visible.
    /// It reads as the transaction's isolation does, so a write through it
    /// is checked at commit against the version the transaction saw
    pub(crate) fn get_table_for_txn(
        &self,
        txn_id: i64,
        table_name: &str,
    ) -> Result<Box<dyn crate::storage::traits::Table>> {
        self.operations()
            .get_table_for_transaction(txn_id, table_name, None, None, TableUse::Write)
    }

    /// The table a foreign key check reads: the newest commits, through a
    /// view taken now under snapshot isolation. A transaction that has not
    /// written the table opens no store for it
    pub(crate) fn get_table_to_check(
        &self,
        txn_id: i64,
        table_name: &str,
    ) -> Result<Box<dyn crate::storage::traits::Table>> {
        let view = self
            .reads_snapshot(txn_id)
            .then(|| self.registry.capture_view());
        self.operations().get_table_for_transaction(
            txn_id,
            table_name,
            None,
            view,
            TableUse::KeyCheck,
        )
    }

    /// Whether `txn_id` reads under snapshot isolation
    pub(crate) fn reads_snapshot(&self, txn_id: i64) -> bool {
        self.registry.get_isolation_level(txn_id) == IsolationLevel::SnapshotIsolation
    }

    /// The table as `txn_id`'s own isolation reads it, where
    /// [`Self::get_table_to_check`] reads the newest commits
    pub(crate) fn get_table_as_seen(
        &self,
        txn_id: i64,
        table_name: &str,
    ) -> Result<Box<dyn crate::storage::traits::Table>> {
        self.operations()
            .get_table_for_transaction(txn_id, table_name, None, None, TableUse::Read)
    }

    /// Holds `value` of `table`'s column at position `at`, named `column`,
    /// for `txn_id` until the transaction ends, alone for a delete or a key
    /// change, else shared with the other checks; a conflicting hold of an
    /// open transaction refuses it
    pub(crate) fn hold_key(
        &self,
        txn_id: i64,
        table: &str,
        (column, at): (&str, usize),
        value: &Value,
        alone: bool,
    ) -> Result<()> {
        self.operations()
            .hold_key(txn_id, table, (column, at), value, alone)
    }

    /// Holds every key of `table`, whose version store is `store`, alone for
    /// `txn_id` until the transaction ends; a key an open transaction holds
    /// refuses it. The caller holds the DDL guard
    pub(crate) fn hold_every_key(
        &self,
        txn_id: i64,
        table: &str,
        store: &VersionStore,
    ) -> Result<()> {
        store
            .key_holds()
            .hold_every(table, &store.schema(), txn_id, |holder| {
                self.registry.is_open(holder)
            })
    }

    /// The operations every transaction of the engine shares: their fields
    /// are the engine's own for its whole life
    pub(super) fn operations(&self) -> &Arc<EngineOperations> {
        self.operations
            .get_or_init(|| Arc::new(EngineOperations::new(self)))
    }

    /// Creates an engine operations wrapper for a transaction
    pub(super) fn create_engine_operations(&self) -> Arc<dyn TransactionEngineOperations> {
        Arc::clone(self.operations()) as Arc<dyn TransactionEngineOperations>
    }

    /// Undo one failed statement without changing its transaction or savepoints.
    pub(crate) fn rollback_dml_after(&self, txn_id: i64, timestamp: i64) {
        self.operations().rollback_dml_after(txn_id, timestamp);
    }

    /// Judges the unique keys one statement of a transaction gave its rows,
    /// as the statement leaves them
    pub(crate) fn check_statement_keys(&self, txn_id: i64) -> Result<()> {
        self.operations().check_statement_keys(txn_id)
    }

    /// Has transaction `txn_id` judge its unique keys as it writes them
    pub(crate) fn track_keys(&self, txn_id: i64) {
        self.operations().track_keys(txn_id);
    }
}

/// Engine operations for transaction callbacks
///
/// Holds Arc references to shared engine state, allowing safe access
/// from transactions without raw pointers.
pub(super) struct EngineOperations {
    /// Shared reference to schemas (each schema is Arc-wrapped to avoid cloning on lookup)
    schemas: Arc<RwLock<KeyMap<String, CompactArc<Schema>>>>,
    /// Shared reference to version stores
    version_stores: Arc<RwLock<KeyMap<String, Arc<VersionStore>>>>,
    /// Shared reference to registry
    registry: Arc<TransactionRegistry>,
    /// Shared reference to transaction version stores cache
    txn_version_stores: Arc<RwLock<TxnVersionStoreMap>>,
    /// Shared reference to persistence manager (optional)
    persistence: Arc<Option<PersistenceManager>>,
    /// Shared reference to loading_from_disk flag
    loading_from_disk: Arc<AtomicBool>,
    /// Shared reference to segment managers
    segment_managers:
        Arc<RwLock<KeyMap<String, Arc<crate::storage::volume::manifest::SegmentManager>>>>,
    /// Seal fence for WAL truncation safety
    seal_fence: Arc<parking_lot::RwLock<()>>,
    /// The engine's names a rename the log still holds gave or took
    renamed_since_cut: Arc<parking_lot::Mutex<KeySet<String>>>,
    /// The engine's count of renames
    renames: Arc<AtomicU64>,
    /// The engine's open transactions that created a table
    creating_txns: Arc<parking_lot::Mutex<KeySet<i64>>>,
    /// Hot size limits shared with the engine
    hot_limits: Arc<HotLimits>,
    /// The engine's DDL guard and schema epoch
    ddl: Arc<DdlShared>,
    /// The engine's open flag
    open: Arc<AtomicBool>,
    /// The tables each transaction holds referenced keys of, let go at its end
    key_holders: parking_lot::Mutex<I64Map<SmallVec<[Arc<VersionStore>; 2]>>>,
    /// Whether `key_holders` has an entry, so an end without holds skips its lock
    holding_keys: AtomicBool,
    /// Whether `creating_txns` has an entry, so an end without one skips its lock
    creating: AtomicBool,
    /// The next creation `new_creation` hands out; 0 stands for none
    next_creation: AtomicU64,
    /// The open transactions that judge their unique keys as they write them
    pub(super) tracking_txns: parking_lot::Mutex<KeySet<i64>>,
    /// Whether `tracking_txns` has an entry, so a store or an end skips its lock
    pub(super) tracking_any: AtomicBool,
}

// EngineOperations is Send + Sync because all fields are Arc-wrapped thread-safe types

impl EngineOperations {
    /// Drops the table named `name` for transaction `txn_id`, whose store
    /// over it goes with it; with `creation`, only the table made with it,
    /// false when the name holds another table now
    fn drop_table_of(&self, txn_id: i64, name: &str, creation: Option<u64>) -> Result<bool> {
        let _ddl = self.ddl_guard();
        let table_name_lower = name.to_lowercase();
        check_name_changeable(
            &self.schemas().read(),
            &self.segment_managers.read(),
            &table_name_lower,
            "DROP TABLE",
        )?;
        let going = self.version_stores().read().get(&table_name_lower).cloned();
        let _hold = (going
            .as_deref()
            .map(|store| hold_commits_for_statement(store, name, "DROP TABLE")))
        .transpose()?;
        // A view taken before the rows go, or while they go, is overtaken
        let _destruction = self.registry.begin_destruction();

        // Remove schema and clean up FK references in child tables
        let mut neighbors = {
            let mut schemas = self.schemas().write();
            if let Some(creation) = creation {
                let made = self.version_stores().read();
                if made.get(&table_name_lower).map(|s| s.creation()) != Some(creation) {
                    return Ok(false);
                }
            }
            let Some(removed) = schemas.remove(&table_name_lower) else {
                return Err(Error::TableNotFound(table_name_lower.to_string()));
            };
            let neighbors = fk_neighbors(&schemas, Some(&removed), &table_name_lower);
            let version_stores = self.version_stores().read();
            strip_fk_references(&mut schemas, &version_stores, &table_name_lower);
            neighbors
        };
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::table_unlisted();
        // Close and remove version store
        let (dropped, mgr) = unlist_table(
            &self.ddl,
            self.version_stores(),
            &self.segment_managers,
            &table_name_lower,
        );
        if let Some(store) = dropped {
            store.close();
            self.let_go_of_store_over(txn_id, &store);
        }

        // Record DDL to WAL so the drop survives crash recovery; synced
        // whatever the mode, so a DROP that failed is not replayed
        if !self.should_skip_wal()
            && let Some(ref pm) = *self.persistence()
            && pm.is_enabled()
        {
            pm.record_ddl_operation_synced(name, WALOperationType::DropTable, &[])?;
        }

        // Clear in-memory segment state (prevents phantom rows on re-create)
        if let Some(mgr) = &mgr {
            mgr.clear();
            mgr.persist(self.persistence().as_ref())?;
        }
        // A read still running may have made an empty one under the name
        self.segment_managers.write().remove(&table_name_lower);
        remove_dropped_table_files(self.persistence(), &table_name_lower, mgr.as_deref())?;

        neighbors.push(table_name_lower);
        self.ddl
            .changed(&neighbors.iter().map(String::as_str).collect::<Vec<_>>());
        Ok(true)
    }

    /// Lets go of transaction `txn_id`'s stores over `store`, a table it
    /// dropped, so a table made again under the name gets a store of its own
    fn let_go_of_store_over(&self, txn_id: i64, store: &VersionStore) {
        let mut gone: smallvec::SmallVec<[TxnTableEntry; 1]> = smallvec::SmallVec::new();
        if let Some(txn_tables) = self.txn_version_stores().write().get_mut(txn_id) {
            while let Some(at) = txn_tables.iter().position(|(_, s)| s.is_over(store)) {
                gone.push(txn_tables.remove(at));
            }
        }
        Self::discard_stores(&gone);
    }

    /// Lets the rows and claims of stores a handle handed out may hold past
    /// the transaction's end go now, once its statements are done
    fn discard_stores(tables: &[TxnTableEntry]) {
        for (_, txn_store) in tables {
            // A published or read-only store is empty: its drop lets it go,
            // but its count among the inserters goes now
            let holds = {
                let store = txn_store.read();
                store.stop_inserting();
                store.holds_writes()
            };
            if holds {
                txn_store.write_store().discard();
            }
        }
    }

    /// Moves the schema epoch for a rename of `old` to `new`, both lower
    /// case, done or undone: a cache built meanwhile is rebuilt
    fn renamed(&self, old: &str, new: &str) {
        let schemas = self.schemas().read();
        let mut names = fk_neighbors(&schemas, schemas.get(new).map(|s| &**s), old);
        names.extend(fk_neighbors(&schemas, schemas.get(old).map(|s| &**s), new));
        names.push(old.to_string());
        names.push(new.to_string());
        self.ddl
            .changed(&names.iter().map(String::as_str).collect::<Vec<_>>());
    }

    fn new(engine: &MVCCEngine) -> Self {
        Self {
            schemas: Arc::clone(&engine.schemas),
            version_stores: Arc::clone(&engine.version_stores),
            registry: Arc::clone(&engine.registry),
            txn_version_stores: Arc::clone(&engine.txn_version_stores),
            persistence: Arc::clone(&engine.persistence),
            loading_from_disk: Arc::clone(&engine.loading_from_disk),
            segment_managers: Arc::clone(&engine.segment_managers),
            seal_fence: Arc::clone(&engine.seal_fence),
            renamed_since_cut: Arc::clone(&engine.renamed_since_cut),
            renames: Arc::clone(&engine.renames),
            creating_txns: Arc::clone(&engine.creating_txns),
            hot_limits: Arc::clone(&engine.hot_limits),
            ddl: Arc::clone(&engine.ddl),
            open: Arc::clone(&engine.open),
            key_holders: parking_lot::Mutex::new(crate::common::new_i64_map()),
            holding_keys: AtomicBool::new(false),
            creating: AtomicBool::new(false),
            next_creation: AtomicU64::new(1),
            tracking_txns: parking_lot::Mutex::new(KeySet::default()),
            tracking_any: AtomicBool::new(false),
        }
    }

    /// Whether transaction `txn_id` judges its unique keys as it writes them
    fn tracks_keys(&self, txn_id: i64) -> bool {
        self.tracking_any.load(Ordering::Acquire) && self.tracking_txns.lock().contains(&txn_id)
    }

    /// Lets go of transaction `txn_id`'s tracking at its end
    fn end_tracking(&self, txn_id: i64) {
        if !self.tracking_any.load(Ordering::Acquire) {
            return;
        }
        let mut txns = self.tracking_txns.lock();
        txns.remove(&txn_id);
        self.tracking_any.store(!txns.is_empty(), Ordering::Release);
    }

    /// Holds `value` of `table`'s column at position `at`, named `column`,
    /// for `txn_id` until the transaction ends: alone for a delete or a key
    /// change, else shared with the other checks of the key
    fn hold_key(
        &self,
        txn_id: i64,
        table: &str,
        (column, at): (&str, usize),
        value: &Value,
        alone: bool,
    ) -> Result<()> {
        let name = to_lowercase_cow(table);
        let store = self
            .version_stores
            .read()
            .get(&*name)
            .cloned()
            .ok_or_else(|| Error::TableNotFound(name.to_string()))?;
        let first =
            store
                .key_holds()
                .hold(table, (column, at), value, txn_id, alone, |holder| {
                    self.registry.is_open(holder)
                })?;
        if first {
            let mut holders = self.key_holders.lock();
            holders.entry(txn_id).or_default().push(store);
            self.holding_keys.store(true, Ordering::Release);
        }
        Ok(())
    }

    fn schemas(&self) -> &RwLock<KeyMap<String, CompactArc<Schema>>> {
        &self.schemas
    }

    fn version_stores(&self) -> &RwLock<KeyMap<String, Arc<VersionStore>>> {
        &self.version_stores
    }

    pub(super) fn txn_version_stores(&self) -> &RwLock<TxnVersionStoreMap> {
        &self.txn_version_stores
    }

    fn persistence(&self) -> &Option<PersistenceManager> {
        &self.persistence
    }

    fn should_skip_wal(&self) -> bool {
        self.loading_from_disk.load(Ordering::Acquire)
    }

    /// Rechecks the transaction's keys against `mgr`'s volumes outside the
    /// seal fence, then takes the fence: a round stands only when the schema
    /// generation, then the seal generation, are unchanged under it. Returns
    /// what the round read, to be let go after the fence, and the fence.
    fn cold_recheck_then_fence<'m>(
        &self,
        txn_id: i64,
        txn_store: &Arc<TxnTableStore>,
        version_store: &Arc<VersionStore>,
        mgr: &'m crate::storage::volume::manifest::SegmentManager,
        schema_generation: u64,
        keys: &mut RecheckKeys,
    ) -> Result<(
        Option<RecheckRead>,
        crate::storage::volume::manifest::SealRead<'m>,
    )> {
        // A write records its generation under the seal read fence, so a
        // record equal to the generation now was settled and none came since
        let generation = mgr.seal_generation();
        let recorded = mgr.txn_recorded_generation(txn_id);
        if recorded.is_none_or(|checked| checked == generation) {
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::mvcc::commit_fence_next();
            let guard = mgr.acquire_seal_read();
            #[cfg(feature = "test-failpoints")]
            let decided = crate::storage::failpoints::volume::RecheckFenceSection::enter();
            if !mgr.schema_generation_is(schema_generation) {
                #[cfg(feature = "test-failpoints")]
                drop(decided);
                drop(guard);
                return Err(mgr.schema_changed());
            }
            // With no record, only a table with no volumes needs no recheck;
            // a unique index made since the writes were checked needs one
            if mgr.seal_generation() == generation
                && (recorded.is_some() || !mgr.has_segments())
                && !txn_store.indexes_moved(version_store)
            {
                return Ok((None, guard));
            }
        }
        self.cold_recheck_rounds(
            txn_id,
            txn_store,
            version_store,
            mgr,
            schema_generation,
            keys,
        )
    }

    /// The rounds of `cold_recheck_then_fence`, at most `COLD_READ_RETRIES`,
    /// then a write conflict
    #[inline(never)]
    fn cold_recheck_rounds<'m>(
        &self,
        txn_id: i64,
        txn_store: &Arc<TxnTableStore>,
        version_store: &Arc<VersionStore>,
        mgr: &'m crate::storage::volume::manifest::SegmentManager,
        schema_generation: u64,
        keys: &mut RecheckKeys,
    ) -> Result<(
        Option<RecheckRead>,
        crate::storage::volume::manifest::SealRead<'m>,
    )> {
        for _ in 0..crate::storage::volume::table::COLD_READ_RETRIES {
            let settled = {
                let _fence = mgr.acquire_seal_read();
                mgr.seal_generation()
            };
            let snapshot = mgr.statement_snapshot();
            let found = self.recheck_keys(txn_id, txn_store, version_store, mgr, &snapshot, keys);
            // Residency only, under the segment lock's own owner and cold
            // checks: before the fence, which then decides from memory alone
            mgr.publish_loaded(snapshot.take_loaded());
            let read = Box::new(snapshot);
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::mvcc::commit_fence_next();
            // Declared after the snapshot, so every return lets the fence go first
            let guard = mgr.acquire_seal_read();
            #[cfg(feature = "test-failpoints")]
            let decided = crate::storage::failpoints::volume::RecheckFenceSection::enter();
            if !mgr.schema_generation_is(schema_generation) {
                #[cfg(feature = "test-failpoints")]
                drop(decided);
                drop(guard);
                return Err(mgr.schema_changed());
            }
            if mgr.seal_generation() == settled {
                found?;
                return Ok((Some(read), guard));
            }
            #[cfg(feature = "test-failpoints")]
            drop(decided);
            drop(guard);
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::mvcc::commit_round_moved();
        }
        let table = mgr.table_name();
        Err(Error::write_conflict(
            table.as_str(),
            None,
            None,
            format!(
                "the sealed volumes of table '{table}' kept changing while the commit read them"
            ),
        ))
    }

    /// One round of the cold recheck against `snapshot`: the keys of the
    /// transaction's inserts, and of its updates that changed them, found in
    /// no sealed row but their own. A conflict is the round's error.
    fn recheck_keys(
        &self,
        txn_id: i64,
        txn_store: &Arc<TxnTableStore>,
        version_store: &Arc<VersionStore>,
        mgr: &crate::storage::volume::manifest::SegmentManager,
        snapshot: &crate::storage::volume::manifest::StatementSnapshot,
        keys: &mut RecheckKeys,
    ) -> Result<()> {
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::mvcc::cold_rechecked();
        let schema_arc = version_store.schema();
        let schema = &*schema_arc;
        let pk_idx = schema.pk_column_index();

        // Collect unique index column info + precompute defaults once.
        let unique_indexes: Vec<(Vec<usize>, Vec<String>, Vec<crate::core::Value>)> = version_store
            .get_unique_non_pk_index_columns()
            .into_iter()
            .map(|(col_indices, col_names)| {
                let defaults: Vec<crate::core::Value> = col_indices
                    .iter()
                    .map(|&ci| super::table::absent_cell(&schema.columns[ci]))
                    .collect();
                (col_indices, col_names, defaults)
            })
            .collect();

        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::mvcc::cold_recheck_started();
        keys.collect(txn_id, txn_store, mgr, pk_idx, &unique_indexes)?;

        for check in &keys.checks {
            let Some(index) = check.index else {
                let Some(pk_col) = pk_idx else {
                    continue;
                };
                let pk_val = &keys.values[check.start];
                if let Some(cold_rid) = mgr.check_value_exists_in(snapshot, pk_col, pk_val)?
                    && (!check.update || cold_rid != check.row_id)
                    && !mgr.is_pending_tombstone(Pending::of(txn_id), cold_rid)
                {
                    return Err(crate::core::Error::PrimaryKeyConstraint { row_id: cold_rid });
                }
                continue;
            };
            let (col_indices, col_names, defaults) = &unique_indexes[index];
            let raw = &keys.values[check.start..check.start + col_indices.len()];
            let coerced: smallvec::SmallVec<[crate::core::Value; 4]> = raw
                .iter()
                .zip(col_indices)
                .map(|(val, &idx)| val.coerce_to_type(schema.columns[idx].data_type))
                .collect();
            if coerced.iter().any(|v| v.is_null()) {
                continue;
            }
            let values: smallvec::SmallVec<[&crate::core::Value; 4]> = coerced.iter().collect();
            let found =
                mgr.find_key_holder_in(snapshot, col_indices, &values, defaults, &|seq| {
                    self.registry.committing_at(seq as i64).is_some()
                })?;
            drop(values);
            if let Some(cold_rid) = found
                && (!check.update || cold_rid != check.row_id)
                && !mgr.is_pending_tombstone(Pending::of(txn_id), cold_rid)
            {
                // A row a commit not yet visible deleted holds the key until
                // it is: its writer is the key's holder
                if let Some(seq) = snapshot.tombstones.get(&cold_rid) {
                    match self.registry.committing_at(seq as i64) {
                        Some(writer) => {
                            return Err(cold_holder_conflict(&mgr.table_name(), cold_rid, writer));
                        }
                        // Visible since: the key is free
                        None => continue,
                    }
                }
                return Err(crate::core::Error::UniqueConstraint {
                    index: unique_index_name(version_store, col_indices)
                        .unwrap_or_else(|| col_names.join("_")),
                    column: col_names.join(", "),
                    value: coerced.into_vec().into(),
                    row_id: cold_rid,
                });
            }
        }
        Ok(())
    }

    /// Record pending versions for a table to WAL (helper for commit_all_tables)
    /// Writes the CreateTable record of `name`: committed by transaction
    /// `txn_id`'s marker, or under DDL_TXN_ID as a unit of its own
    fn record_created_table(&self, txn_id: i64, name: &str, schema_data: &[u8]) -> Result<()> {
        let Some(pm) = self.persistence().as_ref() else {
            return Ok(());
        };
        if self.should_skip_wal() || !pm.is_enabled() {
            return Ok(());
        }
        if txn_id == super::persistence::DDL_TXN_ID {
            pm.record_ddl_operation(name, WALOperationType::CreateTable, schema_data)?;
        } else {
            pm.record_transaction_ddl(txn_id, name, WALOperationType::CreateTable, schema_data)?;
        }
        Ok(())
    }

    /// Gives the table named `old` the name `new`: its store, its segment
    /// manager and its name in every open transaction's list as one step, so
    /// a name never finds the hot rows of one table and the sealed rows of
    /// another, and what a transaction wrote before the rename commits to
    /// the table under the name it has then. Without `by_id`, a manager the
    /// open already loaded under `new` stays
    fn move_table(&self, old: &str, new: &str, by_id: bool) {
        let (old_lower, new_lower) = (old.to_lowercase(), new.to_lowercase());
        let mut lists = self.txn_version_stores().write();
        let mut stores = self.version_stores().write();
        self.ddl.name_leaves();
        {
            let mut mgrs = self.segment_managers.write();
            if let Some(mgr) = mgrs.remove(&old_lower) {
                if by_id {
                    mgrs.insert(new_lower.clone(), mgr);
                } else {
                    mgrs.entry(new_lower.clone()).or_insert(mgr);
                }
            }
        }
        let Some(store) = stores.remove(&old_lower) else {
            return;
        };
        {
            let mut schema = store.schema_mut();
            let schema = CompactArc::make_mut(&mut *schema);
            schema.table_name = new.to_string();
            schema.table_name_lower = new_lower.clone();
        }
        let txns: Vec<i64> = lists.keys().collect();
        for txn_id in txns {
            for (name, local) in lists.get_mut(txn_id).into_iter().flatten() {
                if local.is_over(&store) {
                    *name = new_lower.as_str().into();
                }
            }
        }
        stores.insert(new_lower, store);
    }

    /// Each of a transaction's listed stores with its table's segment
    /// manager; called with the list held, so no rename moves the manager
    /// from the name the list gives
    fn managers_of<'a>(
        &self,
        listed: impl IntoIterator<Item = &'a TxnTableEntry>,
    ) -> SmallVec<[TouchedTable; 4]> {
        let mut listed = listed.into_iter().peekable();
        if listed.peek().is_none() {
            return SmallVec::new();
        }
        let mgrs = self.segment_managers.read();
        listed
            .map(|(name, store)| (Arc::clone(store), mgrs.get(name.as_str()).cloned()))
            .collect()
    }

    /// Logs the rename of `old` to `new`, commits still held off the table
    fn record_rename(&self, old: &str, new: &str) -> Result<()> {
        let Some(pm) = self.persistence().as_ref() else {
            return Ok(());
        };
        if self.should_skip_wal() || !pm.is_enabled() {
            return Ok(());
        }
        // operation_type(1), then each name as its length(2) and its bytes
        let mut data = vec![ALTER_RENAME_TABLE];
        for name in [old, new] {
            data.extend_from_slice(&(name.len() as u16).to_le_bytes());
            data.extend_from_slice(name.as_bytes());
        }
        pm.record_ddl_operation(old, WALOperationType::AlterTable, &data)?;
        Ok(())
    }

    /// Logs `table`'s pending versions under `table_name`, its name now: the
    /// store keeps the name it was created with, which a rename does not
    /// change
    fn record_table_to_wal(&self, txn_id: i64, table_name: &str, table: &MVCCTable) -> Result<()> {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::table_wal_record_written();
        if let Some(pm) = self.persistence() {
            let pending = table.get_pending_versions();

            for (row_id, row_data, is_deleted, version_txn_id) in pending {
                let version = RowVersion {
                    txn_id: version_txn_id,
                    deleted_at_txn_id: if is_deleted { version_txn_id } else { 0 },
                    data: row_data,
                    create_time: 0,
                };

                let op = if is_deleted {
                    WALOperationType::Delete
                } else {
                    WALOperationType::Insert
                };

                pm.record_dml_operation(txn_id, table_name, row_id, op, &version)?;
            }
        }
        Ok(())
    }

    #[inline(always)]
    fn cached_txn_table_store(
        &self,
        txn_id: i64,
        name: &str,
        parent: &VersionStore,
    ) -> Option<Arc<TxnTableStore>> {
        let cache = self.txn_version_stores().read();
        if let Some(tables) = cache.get(txn_id) {
            store_named(tables, name, parent)
        } else {
            None
        }
    }

    /// Admits a new local store before it can be shared.
    #[inline(always)]
    fn enlist_txn_table_store(
        &self,
        txn_id: i64,
        name: &str,
        parent: &Arc<VersionStore>,
        names_left: Option<u64>,
    ) -> Result<(Arc<TxnTableStore>, Option<u64>)> {
        #[cfg(feature = "test-failpoints")]
        if names_left.is_some() {
            crate::storage::failpoints::mvcc::txn_store_listing();
        }
        let mut cache = self.txn_version_stores().write();
        // Rename holds this list while the name moves. A missing count always checks the name.
        if names_left.is_none_or(|count| self.ddl.names_left() != count)
            && !self
                .version_stores()
                .read()
                .get(name)
                .is_some_and(|s| Arc::ptr_eq(s, parent))
        {
            return Err(Error::SchemaChanged { table: name.into() });
        }
        let tables = cache.entry(txn_id).or_default();
        if let Some(cached) = store_named(tables, name, parent) {
            return Ok((cached, None));
        }
        let layout = parent.layout();
        let unique_at = parent.unique_generation();
        let store = TransactionVersionStore::new(Arc::clone(parent), txn_id);
        let local = Arc::new(TxnTableStore::admitted_with(store, layout, unique_at));
        if self.tracks_keys(txn_id) {
            local.write_store().track_keys();
        }
        tables.push((name.into(), Arc::clone(&local)));
        Ok((local, Some(layout)))
    }
}

impl TransactionEngineOperations for EngineOperations {
    fn is_open(&self) -> bool {
        self.open.load(Ordering::Acquire)
    }

    fn get_table_for_transaction(
        &self,
        txn_id: i64,
        table_name: &str,
        gate: Option<&super::txn_gate::GateRef>,
        view: Option<super::registry::StatementView>,
        table_use: TableUse,
    ) -> Result<Box<dyn Table>> {
        // Use Cow to avoid allocation when table_name is already lowercase (common case)
        let table_name_lower = to_lowercase_cow(table_name);

        // Read before the name is looked up, asked again once the store is
        // to be listed
        let names_left = self.ddl.names_left();
        // The store and the manager of one table: a rename moves both as one
        // step, so they are read with the stores held
        let (version_store, mgr) = {
            let stores = self.version_stores().read();
            let version_store = stores
                .get(&*table_name_lower)
                .cloned()
                .ok_or_else(|| Error::TableNotFound(table_name_lower.to_string()))?;
            let mgr = if self.persistence.is_some() {
                Some(get_or_create_segment_manager(
                    &self.segment_managers,
                    &self.persistence,
                    &table_name_lower,
                ))
            } else {
                self.segment_managers
                    .read()
                    .get(&*table_name_lower)
                    .cloned()
            };
            (version_store, mgr)
        };
        if !matches!(table_use, TableUse::Ddl | TableUse::Metadata) {
            self.ddl.check_reserved(&version_store)?;
        }

        let found = self.cached_txn_table_store(txn_id, &table_name_lower, &version_store);
        let (txn_versions, admitted) = if let Some(cached) = found {
            (Some(cached), None)
        } else if !matches!(table_use, TableUse::Write | TableUse::Ddl) {
            (None, None)
        } else {
            let (store, layout) = self.enlist_txn_table_store(
                txn_id,
                &table_name_lower,
                &version_store,
                Some(names_left),
            )?;
            (Some(store), layout)
        };
        let cut = match table_use {
            TableUse::ReadAsFound(cut) => cut,
            _ => crate::storage::mvcc::version_store::EVERY_WRITE,
        };
        let history = self.registry.versioned.load(Ordering::Acquire)
            && history_base_name(&table_name_lower).is_some()
            && history_base(&self.schemas().read(), &table_name_lower).is_some();
        let open = |version_store| {
            let table = match txn_versions {
                Some(txn_versions) => {
                    MVCCTable::new_with_shared_store(txn_id, version_store, txn_versions)
                }
                None => MVCCTable::new_for_read(txn_id, version_store),
            };
            table.with_cut(cut).with_history(history)
        };
        #[cfg(feature = "test-failpoints")]
        if admitted.is_some() {
            crate::storage::failpoints::mvcc::txn_store_published();
        }
        // A handle under the admitted layout needs no admission of its own
        let admit = |table: &MVCCTable| match admitted {
            Some(layout) if layout == table.layout() => Ok(()),
            _ => table.admit_local_rows(),
        };

        // A persistent database may seal rows at any moment, so its tables
        // always go through the segment-aware wrapper, even before the first
        // seal. Elsewhere the wrapper is only needed once segments exist.
        // A snapshot transaction's handle counts tombstones and born volumes
        // by the cut it took as it began, the one its hot versions are read by.
        let Some(mgr) = mgr.filter(|mgr| self.persistence.is_some() || mgr.has_segments()) else {
            let table = open(version_store)
                .with_txn_gate(gate.cloned())
                .with_view(view);
            admit(&table)?;
            return Ok(Box::new(table));
        };
        mgr.check_available()?;
        mgr.note_ddl_guard(&self.ddl.serial);
        let schema_generation = mgr.schema_generation();
        let table = open(version_store).with_view(view.clone());
        admit(&table)?;
        mgr.check_schema_generation(schema_generation)?;
        // A read through a statement view is read committed's, whatever the
        // engine's default: the view, not a begin point, decides what it sees
        let snapshot = (table_use != TableUse::KeyCheck && view.is_none())
            .then(|| self.registry.snapshot_cut(txn_id))
            .flatten();
        // The wrapper admits every statement; the hot table it owns does not
        Ok(Box::new(
            crate::storage::volume::table::SegmentedTable::from_captured_schema(
                Box::new(table),
                mgr,
                snapshot,
                schema_generation,
            )
            .with_txn_gate(gate.cloned())
            .with_view(view)
            .with_cut(cut)
            .with_history(history),
        ))
    }

    fn create_table(
        &self,
        name: &str,
        schema: Schema,
        indexes: &[NewIndex],
        txn_id: i64,
        creation: u64,
    ) -> Result<Box<dyn Table>> {
        let _ddl = self.ddl_guard();
        let table_name = name.to_lowercase();

        let version_store = new_table_store(&schema, &self.registry, indexes)?;
        version_store.set_creation(creation);
        let mut schema_data = MVCCEngine::serialize_schema(&schema);
        if self.schemas().read().contains_key(&table_name) {
            return Err(Error::TableAlreadyExists(table_name.to_string()));
        }
        let mgr = create_table_files(self.persistence(), &table_name)?;
        write_catalog_trailer(
            &mut schema_data,
            mgr.as_ref().and_then(|m| m.table_id()),
            None,
        );

        // Atomically check-and-insert under write lock to prevent TOCTOU race
        {
            let mut schemas = self.schemas().write();
            if schemas.contains_key(&table_name) {
                drop(schemas);
                let _ = remove_dropped_table_files(self.persistence(), &table_name, mgr.as_deref());
                return Err(Error::TableAlreadyExists(table_name.to_string()));
            }
            if txn_id != super::persistence::DDL_TXN_ID {
                self.creating_txns.lock().insert(txn_id);
                self.creating.store(true, Ordering::Release);
            }
            if let Some(mgr) = mgr {
                self.segment_managers
                    .write()
                    .insert(table_name.clone(), mgr);
            }
            schemas.insert(table_name.clone(), CompactArc::new(schema));
        }
        {
            let mut stores = self.version_stores().write();
            stores.insert(table_name.clone(), Arc::clone(&version_store));
        }
        if let Err(e) = self.record_created_table(txn_id, name, &schema_data) {
            let _ = self.drop_table(txn_id, name);
            return Err(e);
        }
        // The caches keyed by the schema epoch, the foreign key map among them, see the table
        self.ddl.changed_table(&self.schemas().read(), &table_name);

        // Create transaction version store with txn_id 0 (will be set by caller)
        let txn_versions = TransactionVersionStore::new(Arc::clone(&version_store), 0);

        // Create MVCC table
        let table = MVCCTable::new(0, version_store, txn_versions);

        Ok(Box::new(table))
    }

    fn drop_table(&self, txn_id: i64, name: &str) -> Result<()> {
        self.drop_table_of(txn_id, name, None).map(|_| ())
    }

    fn new_creation(&self) -> u64 {
        self.next_creation.fetch_add(1, Ordering::Relaxed)
    }

    fn table_creation(&self, name: &str) -> u64 {
        self.version_stores()
            .read()
            .get(&*to_lowercase_cow(name))
            .map_or(0, |store| store.creation())
    }

    fn drop_created(&self, txn_id: i64, creation: u64) -> Result<()> {
        loop {
            let name = self
                .version_stores()
                .read()
                .iter()
                .find(|(_, store)| store.creation() == creation)
                .map(|(name, _)| name.clone());
            let Some(name) = name else {
                return Ok(());
            };
            // A rename between the search and the drop searches again
            if self.drop_table_of(txn_id, &name, Some(creation))? {
                return Ok(());
            }
        }
    }

    fn ddl_guard(&self) -> parking_lot::ReentrantMutexGuard<'_, ()> {
        self.ddl.guard()
    }

    fn list_tables(&self) -> Result<Vec<String>> {
        let schemas = self.schemas().read();
        Ok(schemas.keys().cloned().collect())
    }

    fn rename_table(&self, old_name: &str, new_name: &str) -> Result<()> {
        // Taken here too, so a rename called past the SQL path, which holds
        // it already, does not land inside a compaction's publication
        let _ddl = self.ddl_guard();
        let old_name_lower = old_name.to_lowercase();
        let new_name_lower = new_name.to_lowercase();
        check_name_changeable(
            &self.schemas().read(),
            &self.segment_managers.read(),
            &old_name_lower,
            "RENAME TABLE",
        )?;
        let moving = self.version_stores().read().get(&old_name_lower).cloned();
        let _hold = (moving.as_deref())
            .map(|store| hold_commits_for_statement(store, old_name, "RENAME TABLE"))
            .transpose()?;

        // A table with an id keeps its files where they are
        let by_id = (self.segment_managers.read().get(&old_name_lower))
            .is_some_and(|mgr| mgr.table_id().is_some());
        // A table from before ids would move its directory with its name,
        // which a replay cannot always follow: it is renamed once it has an id
        if !by_id
            && !self.loading_from_disk.load(Ordering::Acquire)
            && (self.persistence.as_ref().as_ref()).is_some_and(|pm| pm.is_enabled())
            && self.schemas().read().contains_key(&old_name_lower)
        {
            return Err(Error::NotSupported(format!(
                "renaming table '{}', created before tables had ids: close the database \
                 and open it again, then rename it",
                old_name_lower
            )));
        }
        // Files under the new name are taken over only by a replay whose
        // open loaded them there, from a manager that holds no rows
        let taken = !by_id && {
            let mgrs = self.segment_managers.read();
            let moving = mgrs.get(&old_name_lower);
            match mgrs.get(&new_name_lower) {
                // The open found the files moved and gave them both names
                Some(new) if moving.is_some_and(|old| Arc::ptr_eq(old, new)) => false,
                Some(_) => {
                    moving.is_some_and(|mgr| mgr.has_segments())
                        || !self.loading_from_disk.load(Ordering::Acquire)
                }
                None => false,
            }
        };
        if taken {
            let schemas = self.schemas().read();
            if schemas.contains_key(&old_name_lower) && !schemas.contains_key(&new_name_lower) {
                return Err(Error::internal(format!(
                    "cannot rename table '{}' to '{}': files of a table '{}' remain",
                    old_name_lower, new_name_lower, new_name_lower
                )));
            }
        }

        // Atomically check-and-rename under write lock to prevent TOCTOU race
        {
            let mut schemas = self.schemas().write();
            if !schemas.contains_key(&old_name_lower) {
                return Err(Error::TableNotFound(old_name_lower.to_string()));
            }
            if schemas.contains_key(&new_name_lower) {
                return Err(Error::TableAlreadyExists(new_name_lower.to_string()));
            }
            // No volume load for either name while the log holds this rename,
            // noted before the new name is seen and counted under the cut's lock
            if self
                .persistence
                .as_ref()
                .as_ref()
                .is_some_and(|pm| pm.is_enabled())
            {
                let mut renamed = self.renamed_since_cut.lock();
                renamed.extend([old_name_lower.clone(), new_name_lower.clone()]);
                self.renames.fetch_add(1, Ordering::AcqRel);
            }
            if let Some(mut schema_arc) = schemas.remove(&old_name_lower) {
                let schema = CompactArc::make_mut(&mut schema_arc);
                schema.table_name = new_name.to_string();
                schema.table_name_lower = new_name_lower.clone();
                schemas.insert(new_name_lower.clone(), schema_arc);
            }
        }

        self.move_table(old_name, new_name, by_id);
        {
            let mut schemas = self.schemas().write();
            let stores = self.version_stores().read();
            retarget_fk_references(&mut schemas, &stores, &old_name_lower, &new_name_lower);
        }

        if by_id {
            let mgr = self.segment_managers.read().get(&new_name_lower).cloned();
            if let Some(mgr) = mgr {
                mgr.rename(new_name_lower.as_str());
            }
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::storage::failpoints::volume::rename_directory_moved();
            self.renamed(&old_name_lower, &new_name_lower);
            return self.record_rename(old_name, new_name);
        }

        // The manager takes the new name with the files: a table whose
        // files are not moved takes it here
        let files_to_move = (*self.persistence)
            .as_ref()
            .filter(|pm| pm.is_enabled())
            .map(|pm| pm.path().join("volumes").join(&old_name_lower))
            .is_some_and(|old_dir| old_dir.exists());
        if !files_to_move && let Some(mgr) = self.segment_managers.read().get(&new_name_lower) {
            mgr.rename(new_name_lower.as_str());
        }
        // Rename on-disk volume directory and tombstones
        if let Some(ref pm) = *self.persistence
            && pm.is_enabled()
        {
            let vol_dir = pm.path().join("volumes");
            let old_dir = vol_dir.join(&old_name_lower);
            let new_dir = vol_dir.join(&new_name_lower);
            if old_dir.exists() {
                // The directory moves and every holder of a file in it
                // moves with it, under the manager's reload lock, the
                // name changing only once the move succeeded
                let move_dir = || {
                    crate::storage::volume::writer::VolumeFile::relocate(&old_dir, &new_dir, || {
                        std::fs::rename(&old_dir, &new_dir)
                    })
                };
                #[cfg(any(test, feature = "test-failpoints"))]
                crate::storage::failpoints::mvcc::rename_directory_moving();
                let moved = match self.segment_managers.read().get(&new_name_lower) {
                    Some(mgr) => mgr.rename_with(new_name_lower.as_str(), move_dir),
                    None => move_dir(),
                };
                if let Err(e) = moved {
                    // Revert ALL in-memory renames on disk failure
                    {
                        let mut schemas = self.schemas().write();
                        if let Some(mut schema_arc) = schemas.remove(&new_name_lower) {
                            let schema = CompactArc::make_mut(&mut schema_arc);
                            schema.table_name = old_name.to_string();
                            schema.table_name_lower = old_name_lower.clone();
                            schemas.insert(old_name_lower.clone(), schema_arc);
                        }
                    }
                    self.move_table(new_name, old_name, by_id);
                    {
                        let mut schemas = self.schemas().write();
                        let stores = self.version_stores().read();
                        retarget_fk_references(
                            &mut schemas,
                            &stores,
                            &new_name_lower,
                            &old_name_lower,
                        );
                    }
                    self.renamed(&old_name_lower, &new_name_lower);
                    return Err(Error::Internal {
                        message: format!("Failed to rename volume directory: {}", e),
                    });
                }
            }
            let snap_dir = pm.path().join("snapshots");
            let old_ts = snap_dir.join(&old_name_lower).join("tombstones.dat");
            let new_ts_dir = snap_dir.join(&new_name_lower);
            let new_ts = new_ts_dir.join("tombstones.dat");
            if old_ts.exists() {
                let _ = std::fs::create_dir_all(&new_ts_dir);
                let _ = std::fs::rename(&old_ts, &new_ts);
            }
        }

        self.renamed(&old_name_lower, &new_name_lower);
        Ok(())
    }

    fn rollback_table(&self, _txn_id: i64, table: &dyn Table) {
        // The Table trait now has a rollback method.
        // This callback is for any engine-level rollback actions.
        let _ = table;
    }

    fn record_commit(&self, txn_id: i64) -> Result<()> {
        // Skip WAL writes during recovery replay
        if self.should_skip_wal() {
            return Ok(());
        }

        // Record commit in WAL — propagate errors since missing commit records
        // means crash recovery won't replay this transaction's changes
        if let Some(pm) = self.persistence()
            && pm.is_enabled()
        {
            pm.record_commit(txn_id)?;
        }
        Ok(())
    }

    fn record_rollback(&self, txn_id: i64) -> Result<()> {
        // Skip WAL writes during recovery replay
        if self.should_skip_wal() {
            return Ok(());
        }

        // Record rollback in WAL
        if let Some(pm) = self.persistence()
            && pm.is_enabled()
            && let Err(e) = pm.record_rollback(txn_id)
        {
            eprintln!("Warning: Failed to record rollback in WAL: {}", e);
        }
        Ok(())
    }

    fn has_pending_dml_changes(&self, txn_id: i64) -> bool {
        // Check hot-side DML changes
        let cache = self.txn_version_stores().read();
        let txn_tables = match cache.get(txn_id) {
            Some(tables) if !tables.is_empty() => tables,
            _ => {
                // No txn_version_store entry means this txn never accessed any table
                // for DML, so no pending tombstones can exist either.
                return false;
            }
        };

        // Phase 1: Check hot mutations. Return immediately if any found.
        // Do NOT collect table names here — avoids SmartString clones
        // on the common early-return path.
        for (_, txn_store) in txn_tables.iter() {
            if txn_store.read().has_local_changes() {
                return true;
            }
        }

        // Phase 2: No hot changes found.
        // Check cold-side pending tombstones only for tables this txn touched.
        // Cold DELETE/UPDATE on non-int-pk tables may create tombstones without
        // hot mutations, but they always go through get_table_for_transaction first.
        // The list is held, so no rename moves a manager from the name it gives.
        let mgrs = self.segment_managers.read();
        for (table_name, _) in txn_tables {
            if let Some(mgr) = mgrs.get(table_name.as_str())
                && mgr.has_pending_tombstones(txn_id)
            {
                return true;
            }
        }
        false
    }

    fn versioned_writes(&self, txn_id: i64) -> SmallVec<[VersionedWrite; 2]> {
        let candidates: SmallVec<[_; 2]> = self
            .txn_version_stores()
            .read()
            .get(txn_id)
            .into_iter()
            .flatten()
            .filter_map(|(_, source)| {
                let local = source.read();
                if !local.has_local_changes() {
                    return None;
                }
                let schema = local.parent_store().schema();
                let column = schema.versioning_index()?;
                Some((Arc::clone(source), schema, column))
            })
            .collect();
        candidates
            .into_iter()
            .map(|(source, schema, column)| VersionedWrite {
                source,
                column,
                history_name: history_table_name(&schema.table_name),
            })
            .collect()
    }

    fn bind_versioned_writes(
        &self,
        txn_id: i64,
        writes: &[VersionedWrite],
    ) -> Result<SmallVec<[Arc<VersionStore>; 2]>> {
        let cache = self.txn_version_stores().read();
        let stores = self.version_stores().read();
        let managers = self.segment_managers.read();
        writes
            .iter()
            .map(|write| {
                let local = write.source.read();
                let parent = local.parent_store();
                let (schema, _) = parent.schema_and_layout();
                parent.check_layout(local.layout_bound())?;
                if let Some(manager) = managers.get(&write.history_name) {
                    manager.check_writable()?;
                }
                let history = stores
                    .get(&write.history_name)
                    .filter(|history| {
                        history.is_managed_history()
                            && schema.versioning_index() == Some(write.column)
                    })
                    .ok_or_else(|| Error::SchemaChanged {
                        table: schema.table_name.clone(),
                    })?;
                let cached = cache
                    .get(txn_id)
                    .and_then(|tables| store_named(tables, &write.history_name, history));
                if cached.is_some_and(|cached| !cached.is_over(history)) && local.writes_history() {
                    return Err(Error::SchemaChanged {
                        table: write.history_name.clone(),
                    });
                }
                Ok(Arc::clone(history))
            })
            .collect()
    }

    fn stage_versioned_writes(
        &self,
        txn_id: i64,
        writes: &[VersionedWrite],
        histories: &[Arc<VersionStore>],
        stamp: chrono::DateTime<chrono::Utc>,
    ) -> Result<()> {
        debug_assert_eq!(writes.len(), histories.len());
        for (write, history) in writes.iter().zip(histories) {
            let mut source = write.source.write_store();
            let base = source.parent_store().schema();
            let target = history.schema();
            // The history table is the table with `valid_to` right after
            // `valid_from`; a column added since is at the end of both
            let end = write.column + 1;
            let matches = |from: &[SchemaColumn], to: &[SchemaColumn]| {
                from.iter().zip(to).all(|(from, to)| {
                    !to.hidden
                        && from.name_lower == to.name_lower
                        && from.data_type == to.data_type
                        && from.vector_dimensions == to.vector_dimensions
                })
            };
            if !matches!(base.columns.get(write.column), Some(c)
                if c.hidden && c.name_lower == VALID_FROM && c.data_type == DataType::Timestamp)
                || target.columns.len() != base.columns.len() + 1
                || !matches!(target.columns.get(end), Some(c)
                    if !c.hidden && c.name_lower == VALID_TO && c.data_type == DataType::Timestamp)
                || !matches(&base.columns[..end], &target.columns)
                || !matches(&base.columns[end..], &target.columns[end + 1..])
            {
                return Err(Error::internal(format!(
                    "history table '{}' does not match the layout of '{}'",
                    target.table_name, base.table_name
                )));
            }
            let archived = source.stage_history(write.column, base.columns.len(), stamp)?;
            drop(source);
            if archived.is_empty() {
                continue;
            }
            let local = if let Some(local) =
                self.cached_txn_table_store(txn_id, &write.history_name, history)
            {
                local
            } else {
                self.enlist_txn_table_store(txn_id, &write.history_name, history, None)?
                    .0
            };
            let mut store = local.write_store();
            store.note_inserting();
            for row in archived {
                let id = history.try_next_auto_increment_id().ok_or_else(|| {
                    Error::invalid_argument("history table row id counter exhausted")
                })?;
                store.put_new(id, row)?;
            }
        }
        Ok(())
    }

    fn commit_all_tables(
        &self,
        txn_id: i64,
        handed_out: bool,
    ) -> (bool, Option<crate::core::Error>) {
        // Collect table data under the read lock, then drop the lock before WAL I/O.
        // This prevents blocking concurrent get_table_for_transaction (which needs
        // a write lock on txn_version_stores) during potentially slow WAL writes.
        let tables_to_commit: Vec<(
            crate::common::SmartString,
            Arc<TxnTableStore>,
            Arc<VersionStore>,
        )>;
        {
            let cache = self.txn_version_stores().read();
            tables_to_commit = if let Some(txn_tables) = cache.get(txn_id) {
                let stores = self.version_stores().read();
                txn_tables
                    .iter()
                    .filter(|(_, txn_store)| {
                        let store = txn_store.read();
                        store.has_local_changes()
                    })
                    .filter_map(|(table_name, txn_store)| {
                        // Rows of a dropped table go with it, whatever table
                        // has the name now
                        stores
                            .get(table_name.as_str())
                            .filter(|store| txn_store.is_over(store))
                            .cloned()
                            .map(|vs| (table_name.clone(), Arc::clone(txn_store), vs))
                    })
                    .collect()
            } else {
                Vec::new()
            };
            // cache (read lock) and stores (read lock) dropped here
        }

        let mut commit_error: Option<crate::core::Error> = None;
        let mut any_committed = false;
        let mut recheck_keys = RecheckKeys::default();
        let mut tombstones_wal_recorded: crate::common::KeySet<String> =
            crate::common::KeySet::default();

        // Check if WAL recording is needed (persistence enabled and not in recovery)
        let should_record_wal = !self.should_skip_wal()
            && self
                .persistence()
                .as_ref()
                .is_some_and(|pm| pm.is_enabled());

        // Collect Arc clones of segment managers, then drop the read lock
        // before WAL I/O to avoid blocking seal/compaction writes.
        let commit_mgrs: ahash::AHashMap<
            String,
            Arc<crate::storage::volume::manifest::SegmentManager>,
        > = {
            let mgrs = self.segment_managers.read();
            mgrs.iter()
                .map(|(k, v)| (k.clone(), Arc::clone(v)))
                .collect()
        };

        // WAL I/O and table commits happen here with NO lock on txn_version_stores
        for (table_name, txn_store, version_store) in &tables_to_commit {
            // Record cold tombstone DELETEs to WAL FIRST.
            // These must come before hot INSERTs so that on replay,
            // the tombstone marks the cold row as superseded BEFORE
            // the new hot version is encountered.
            if should_record_wal {
                if let Some(mgr) = commit_mgrs.get(table_name.as_str()) {
                    let pending = mgr.get_pending_tombstones(txn_id);
                    if !pending.is_empty()
                        && let Some(ref pm) = *self.persistence()
                    {
                        for &row_id in &pending {
                            let version = crate::storage::mvcc::version_store::RowVersion {
                                txn_id,
                                deleted_at_txn_id: txn_id,
                                data: crate::core::Row::new(),
                                create_time: 0,
                            };
                            if let Err(e) = pm.record_dml_operation(
                                txn_id,
                                table_name,
                                row_id,
                                crate::storage::mvcc::wal_manager::WALOperationType::Delete,
                                &version,
                            ) {
                                commit_error = Some(e);
                                break;
                            }
                        }
                    }
                }
                if commit_error.is_some() {
                    break;
                }
            }

            // Create table and commit through it (updates indexes)
            let mut table = MVCCTable::new_with_shared_store(
                txn_id,
                Arc::clone(version_store),
                Arc::clone(txn_store),
            );

            // Record hot pending versions to WAL (after tombstone DELETEs)
            if should_record_wal
                && let Err(e) = self.record_table_to_wal(txn_id, table_name, &table)
            {
                commit_error = Some(e);
                break;
            }
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::mvcc::table_wal_recorded();

            // Commit-time seal coordination:
            // 1. Always take fence for tables with segments (prevents concurrent
            //    seal from removing index entries during commit validation).
            // 2. If seal_generation changed since our INSERT, revalidate pending
            //    rows against cold (catches rows sealed before this commit).
            // Fall back to live lookup if the manager was created after our snapshot
            // (first seal on a previously hot-only table).
            let mgr_for_commit = commit_mgrs.get(table_name.as_str()).cloned().or_else(|| {
                self.segment_managers
                    .read()
                    .get(table_name.as_str())
                    .cloned()
            });
            // A column change in progress refuses the commit before the
            // volumes are read through its half-moved layout
            let schema_generation = mgr_for_commit.as_ref().map(|mgr| mgr.schema_generation());
            if let Some((mgr, generation)) = mgr_for_commit.as_ref().zip(schema_generation)
                && let Err(e) = mgr.check_schema_generation(generation)
            {
                commit_error = Some(e);
                break;
            }

            // Always take fence if manager exists — even before first seal
            // completes, the manager may exist without has_segments() being
            // true yet (created before register_volume publishes the flag).
            // The cold recheck reads outside the fence; declared before the
            // fence, what it read is let go after it on every path
            let (_recheck_read, _seal_guard) = match mgr_for_commit.as_ref().zip(schema_generation)
            {
                Some((mgr, generation)) => match self.cold_recheck_then_fence(
                    txn_id,
                    txn_store,
                    version_store,
                    mgr,
                    generation,
                    &mut recheck_keys,
                ) {
                    Ok((read, guard)) => (read, Some(guard)),
                    Err(e) => {
                        commit_error = Some(e);
                        break;
                    }
                },
                None => {
                    #[cfg(feature = "test-failpoints")]
                    crate::storage::failpoints::mvcc::commit_fence_next();
                    (None, None)
                }
            };

            if let Err(e) = table.commit_published() {
                commit_error = Some(e);
                break;
            }

            // txn_seal_gens cleanup handled in the tail loop below

            // Mark tombstones as WAL-recorded ONLY after table.commit() succeeds.
            // Before this fix, the mark was set before commit, so a failed commit
            // would still apply tombstones in the tail loop — hiding cold rows
            // without the update version to replace them.
            if should_record_wal {
                tombstones_wal_recorded.insert(table_name.to_string());
            }

            any_committed = true;
        }

        // Always cleanup txn_version_stores to prevent memory leak,
        // even if commit failed partway through. Handles handed out leave
        // it to the finish or rollback that lets their rows and claims go
        if !handed_out {
            let mut cache = self.txn_version_stores().write();
            cache.remove(txn_id);
            drop(cache);
            self.end_tracking(txn_id);
        }

        drop(tables_to_commit);

        // Commit or rollback pending tombstones on all segment managers.
        // For tables with hot changes, tombstone WAL entries were already
        // recorded in the per-table loop above. For cold-only changes
        // (no hot), record tombstones here.
        //
        // On partial failure: tables whose hot changes were already committed
        // (tracked in tombstones_wal_recorded) must have their tombstones
        // committed too, not rolled back. Rolling back tombstones on an
        // already-committed table would leave stale cold rows visible.
        {
            let should_record_wal = commit_error.is_none()
                && !self.should_skip_wal()
                && self
                    .persistence()
                    .as_ref()
                    .is_some_and(|pm| pm.is_enabled());

            // Reuse the commit_mgrs read lock acquired before the commit loop
            for (table_name, mgr) in commit_mgrs.iter() {
                if commit_error.is_none() {
                    // Record cold-only tombstones to WAL (tables not already handled above)
                    if should_record_wal && !tombstones_wal_recorded.contains(table_name.as_str()) {
                        let pending = mgr.get_pending_tombstones(txn_id);
                        if !pending.is_empty()
                            && let Some(ref pm) = *self.persistence()
                        {
                            for &row_id in &pending {
                                let version = crate::storage::mvcc::version_store::RowVersion {
                                    txn_id,
                                    deleted_at_txn_id: txn_id,
                                    data: crate::core::Row::new(),
                                    create_time: 0,
                                };
                                if let Err(e) = pm.record_dml_operation(
                                    txn_id,
                                    table_name,
                                    row_id,
                                    crate::storage::mvcc::wal_manager::WALOperationType::Delete,
                                    &version,
                                ) {
                                    commit_error = Some(e);
                                    break;
                                }
                            }
                        }
                    }
                    // A recorded tombstone stays pending until the commit
                    // marker is durable; publish_pending_tombstones promotes it
                    if commit_error.is_some() {
                        mgr.rollback_pending_tombstones(txn_id);
                    }
                } else if !tombstones_wal_recorded.contains(table_name.as_str()) {
                    mgr.rollback_pending_tombstones(txn_id);
                }
                mgr.clear_txn_seal_generation(txn_id);
            }
        }

        (any_committed, commit_error)
    }

    fn begin_publish(&self, txn_id: i64, commit_seq: i64) -> super::version_store::PublishHold {
        let mut hold = super::version_store::PublishHold::default();
        let cache = self.txn_version_stores().read();
        if let Some(txn_tables) = cache.get(txn_id) {
            let stores = self.version_stores().read();
            for (table_name, txn_store) in txn_tables.iter() {
                let Some(version_store) =
                    (stores.get(table_name.as_str())).filter(|store| txn_store.is_over(store))
                else {
                    continue;
                };
                {
                    let store = txn_store.read();
                    if !store.has_local_changes() {
                        if store.has_held_claims() {
                            hold.hold_claims(Arc::clone(txn_store));
                        }
                        continue;
                    }
                    store.note_commit_seq(commit_seq);
                }
                hold.add(version_store, Arc::clone(txn_store), commit_seq);
            }
        }
        drop(cache);
        hold.wait_for_index_builds();
        hold
    }

    fn publish_pending_tombstones(&self, txn_id: i64, commit_seq: u64) {
        let mgrs = self.segment_managers.read();
        for mgr in mgrs.values() {
            mgr.commit_pending_tombstones(txn_id, commit_seq);
        }
    }

    fn discard_pending_tombstones(&self, txn_id: i64) {
        let mgrs = self.segment_managers.read();
        for mgr in mgrs.values() {
            mgr.rollback_pending_tombstones(txn_id);
        }
    }

    fn release_keys(&self, txn_id: i64) {
        if !self.holding_keys.load(Ordering::Acquire) {
            return;
        }
        let stores = {
            let mut holders = self.key_holders.lock();
            let stores = holders.remove(txn_id);
            self.holding_keys
                .store(!holders.is_empty(), Ordering::Release);
            stores
        };
        for store in stores.iter().flatten() {
            store.key_holds().release(txn_id);
        }
    }

    fn end_table_creates(&self, txn_id: i64) {
        if !self.creating.load(Ordering::Acquire) {
            return;
        }
        let mut txns = self.creating_txns.lock();
        txns.remove(&txn_id);
        self.creating.store(!txns.is_empty(), Ordering::Release);
    }

    fn finish_all_tables(&self, txn_id: i64) {
        self.end_tracking(txn_id);
        let removed = self.txn_version_stores().write().remove(txn_id);
        if let Some(tables) = removed {
            Self::discard_stores(&tables);
        }
    }

    fn rollback_all_tables(&self, txn_id: i64, handed_out: bool) {
        self.end_tracking(txn_id);
        // A transaction that opened no store of its own touched no table
        {
            let cache = self.txn_version_stores().read();
            if cache.get(txn_id).is_none() {
                return;
            }
        }
        // Collect the touched tables' managers BEFORE removing the cache entry,
        // so we only rollback tombstones on tables this txn actually used
        // instead of iterating every segment manager (O(tables) → O(touched)),
        // and with the list held, so a rename moves none from its name.
        let mut cache = self.txn_version_stores().write();
        let touched: SmallVec<[Arc<SegmentManager>; 4]> = self
            .managers_of(cache.get(txn_id).into_iter().flatten())
            .into_iter()
            .filter_map(|(_, mgr)| mgr)
            .collect();
        let removed = cache.remove(txn_id);
        drop(cache);
        if let (true, Some(tables)) = (handed_out, removed) {
            Self::discard_stores(&tables);
        }

        // Rollback pending tombstones and clean up seal generation records
        // only on tables this transaction touched.
        for mgr in &touched {
            mgr.rollback_pending_tombstones(txn_id);
            mgr.clear_txn_seal_generation(txn_id);
        }
    }

    fn rollback_dml_after(&self, txn_id: i64, timestamp: i64) {
        let cache = self.txn_version_stores().read();
        let touched = self.managers_of(cache.get(txn_id).into_iter().flatten());
        drop(cache);

        for (txn_store, mgr) in &touched {
            let mut pending = if let Some(mgr) = mgr {
                mgr.rollback_pending_tombstones_after(txn_id, timestamp);
                mgr.get_pending_tombstones(txn_id)
            } else {
                Vec::new()
            };
            pending.sort_unstable();
            txn_store
                .write_store()
                .rollback_to_timestamp_with_pending(timestamp, &pending);
        }
    }

    fn track_keys(&self, txn_id: i64) {
        self.tracking_txns.lock().insert(txn_id);
        self.tracking_any.store(true, Ordering::Release);
        let cache = self.txn_version_stores().read();
        for (_, store) in cache.get(txn_id).into_iter().flatten() {
            store.write_store().track_keys();
        }
    }

    fn change_column_type(&self, change: &ColumnTypeChange<'_>) -> Result<()> {
        let _ddl = self.ddl.guard();
        retype::change_column_type(
            &retype::Shared {
                version_stores: &self.version_stores,
                segment_managers: &self.segment_managers,
                persistence: &self.persistence,
                registry: &self.registry,
                schemas: &self.schemas,
                ddl: &self.ddl,
                replaying: self.loading_from_disk.load(Ordering::Acquire),
                leap_seconds: false,
            },
            change,
        )
    }

    fn check_statement_keys(&self, txn_id: i64) -> Result<()> {
        let cache = self.txn_version_stores().read();
        // Only the stores a write changed a key of; the cache, then a store,
        // the order track_keys takes them in
        let changed = |store: &Arc<TxnTableStore>| store.read().has_key_changes();
        let touched = self.managers_of(
            (cache.get(txn_id).into_iter().flatten()).filter(|(_, store)| changed(store)),
        );
        drop(cache);
        for (txn_store, mgr) in &touched {
            check_statement_keys(txn_id, txn_store, mgr.as_deref(), &self.registry)?;
        }
        Ok(())
    }

    fn acquire_seal_fence(&self) -> Option<SealFenceGuard> {
        Some(SealFenceGuard::new(Arc::clone(&self.seal_fence)))
    }

    fn request_seal_if_over(&self, hold: &super::version_store::PublishHold) {
        let max_rows = self.hot_limits.max_rows.load(Ordering::Relaxed);
        let max_bytes = self.hot_limits.max_bytes.load(Ordering::Relaxed);
        if hold.any_table_at(max_rows, max_bytes) {
            self.hot_limits
                .seal_requested
                .store(true, Ordering::Release);
        }
    }

    fn wait_for_hot_admission(&self, txn_id: i64) {
        let limits = &self.hot_limits;
        let limit = limits.max_bytes.load(Ordering::Relaxed);
        if limit == 0
            || !self
                .persistence
                .as_ref()
                .as_ref()
                .is_some_and(|pm| pm.is_enabled())
        {
            return;
        }
        // A table whose existing rows this transaction claimed is left out:
        // the seal skips claimed rows, so the wait could not end
        let history_writes = self
            .registry
            .versioned
            .load(Ordering::Acquire)
            .then(|| self.versioned_writes(txn_id));
        let stores: Vec<Arc<VersionStore>> = {
            let cache = self.txn_version_stores().read();
            let Some(txn_tables) = cache.get(txn_id) else {
                return;
            };
            let stores = self.version_stores().read();
            txn_tables
                .iter()
                .filter(|(_, txn_store)| !txn_store.read().holds_hot_rows())
                .filter_map(|(table_name, _)| stores.get(table_name.as_str()).cloned())
                .chain(history_writes.iter().flatten().filter_map(|write| {
                    write
                        .source
                        .read()
                        .writes_history()
                        .then(|| stores.get(&write.history_name).cloned())
                        .flatten()
                }))
                .collect()
        };
        let over = || stores.iter().any(|store| store.hot_bytes() >= limit);
        if !over() {
            return;
        }
        limits.seal_requested.store(true, Ordering::Release);
        // No seal comes without the cleanup thread: cleanup is off, or wasm32
        if !limits.seal_worker.load(Ordering::Acquire) {
            return;
        }
        limits.admission_waits.fetch_add(1, Ordering::Relaxed);
        let deadline = Instant::now() + std::time::Duration::from_secs(10);
        let mut guard = limits.admission.0.lock();
        while over() && limits.seal_worker.load(Ordering::Acquire) {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            // Only while the cleanup thread runs; wasm32 has none
            #[allow(clippy::disallowed_methods)]
            limits.admission.1.wait_for(&mut guard, deadline - now);
        }
    }
}
