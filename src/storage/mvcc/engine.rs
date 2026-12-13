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

mod column_pin;
pub(crate) mod retype;
mod volume_load;
pub use retype::{ColumnTypeChange, RowJudge};
pub(crate) use volume_load::VolumeLoad;

/// The operation byte of an ALTER TABLE ... MODIFY COLUMN record
const ALTER_MODIFY_COLUMN: u8 = 4;

/// The operation byte of an ALTER TABLE ... RENAME TO record
const ALTER_RENAME_TABLE: u8 = 5;

/// The operation byte of an ALTER TABLE ... AUTO_INCREMENT record that
/// raises the counter, holding the next id
const ALTER_AUTO_INCREMENT: u8 = 7;

/// The operation byte of an ALTER TABLE ... AUTO_INCREMENT record that
/// lowers the counter, holding the counter it set
const ALTER_AUTO_INCREMENT_SET: u8 = 8;

/// The new name a RENAME TO record gives its table: the record holds the
/// operation byte, then the old name and the new one, each after its length
fn renamed_to(data: &[u8]) -> Option<String> {
    let old_len = u16::from_le_bytes(data.get(1..3)?.try_into().ok()?) as usize;
    let at = 3 + old_len;
    let new_len = u16::from_le_bytes(data.get(at..at + 2)?.try_into().ok()?) as usize;
    let new = data.get(at + 2..at + 2 + new_len)?;
    String::from_utf8(new.to_vec()).ok()
}

/// The tag of the section a CreateTable record carries its table's id in,
/// after the schema: the id, then 1 and the id counter or 0 without one.
/// A record without it ends at the schema or after an 8-byte counter
const TABLE_ID_SECTION: u8 = 0xA1;

/// Appends the table id and the id counter a CreateTable record carries
fn write_catalog_trailer(
    buf: &mut Vec<u8>,
    table_id: Option<crate::storage::volume::manifest::TableId>,
    counter: Option<i64>,
) {
    let Some(table_id) = table_id else {
        if let Some(counter) = counter {
            buf.extend_from_slice(&counter.to_le_bytes());
        }
        return;
    };
    buf.push(TABLE_ID_SECTION);
    buf.extend_from_slice(&table_id.to_bits().to_le_bytes());
    match counter {
        Some(counter) => {
            buf.push(1);
            buf.extend_from_slice(&counter.to_le_bytes());
        }
        None => buf.push(0),
    }
}

/// The table id and the id counter after a CreateTable record's schema
fn read_catalog_trailer(
    rest: &[u8],
) -> Result<(
    Option<crate::storage::volume::manifest::TableId>,
    Option<i64>,
)> {
    let malformed = || Error::internal("corrupted schema: unknown data after the table checks");
    let counter = |bytes: &[u8]| {
        let bytes: [u8; 8] = bytes.try_into().map_err(|_| malformed())?;
        Ok::<_, Error>(i64::from_le_bytes(bytes))
    };
    if rest.is_empty() {
        return Ok((None, None));
    }
    if rest.len() == 8 {
        return Ok((None, Some(counter(rest)?)));
    }
    let [TABLE_ID_SECTION, section @ ..] = rest else {
        return Err(malformed());
    };
    let (Some(id), Some(tail)) = (section.get(..16), section.get(16..)) else {
        return Err(malformed());
    };
    let id: [u8; 16] = id.try_into().map_err(|_| malformed())?;
    let table_id = crate::storage::volume::manifest::TableId::from_bits(u128::from_le_bytes(id))
        .ok_or_else(malformed)?;
    let counter = match tail {
        [0] => None,
        [1, bytes @ ..] => Some(counter(bytes)?),
        _ => return Err(malformed()),
    };
    Ok((Some(table_id), counter))
}

/// The error that stops a recovery at a committed record it cannot apply
fn unreplayable(entry: &crate::storage::mvcc::wal_manager::WALEntry, e: Error) -> Error {
    Error::internal(format!(
        "cannot replay the {:?} record of table '{}' at LSN {}: {}",
        entry.operation, entry.table_name, entry.lsn, e
    ))
}

/// What a replay settles once the whole log is read
#[derive(Default)]
struct ReplayLog {
    /// Each table the log dropped, with the manager the open had loaded
    dropped: Vec<(
        String,
        Arc<crate::storage::volume::manifest::SegmentManager>,
    )>,
    /// Each rename that did not apply, by LSN, old name and new name, until
    /// a later catalog record of the new name restates the table
    failed_renames: Vec<(u64, String, String, Error)>,
    /// Whether a record other than a catalog record was applied
    changed: bool,
    /// The table the last data record named, as the record spells it, with
    /// its store and segment manager; let go at any catalog record
    table: Option<ReplayTable>,
    /// The managers the open loaded from directories named by table ids,
    /// until a CreateTable record of the id takes one for its table
    unclaimed: KeyMap<
        crate::storage::volume::manifest::TableId,
        Arc<crate::storage::volume::manifest::SegmentManager>,
    >,
    /// The ids CreateTable records carried whose manifest the open did not
    /// find, though the table's files are made with it before its record
    lost: KeySet<crate::storage::volume::manifest::TableId>,
    /// The LSN of the snapshot of a database from before volumes: its build
    /// replays that record too, and passes by a record of a table it lacks
    snapshot_lsn: Option<u64>,
    /// The tables such a log names that nothing made, each warned of once
    passed_by: KeySet<String>,
}

/// A table's name as a log record spells it, its store and its segment manager
type ReplayTable = (
    String,
    Arc<VersionStore>,
    Arc<crate::storage::volume::manifest::SegmentManager>,
);

/// The WAL LSN and the id counters the files last held in full
struct Settled {
    lsn: u64,
    counters: Vec<(std::sync::Weak<VersionStore>, i64)>,
}

/// Each table's store with the id counter a checkpoint's copy carries
type CopiedCounters = Vec<(Arc<VersionStore>, i64)>;

impl ReplayLog {
    /// A catalog record or a drop of `table_name` settles every rename that
    /// led to it and failed only because the log had not yet named its table
    fn settle_renames_to(&mut self, table_name: &str) {
        let mut renamed = table_name.to_string();
        while let Some(at) = self
            .failed_renames
            .iter()
            .rposition(|(_, _, new, e)| *new == renamed && matches!(e, Error::TableNotFound(_)))
        {
            renamed = self.failed_renames.remove(at).1;
        }
    }
}

/// The change a column DDL makes to a table's history, checked against its
/// volumes before it is recorded
pub(crate) enum ColumnEvent<'a> {
    Added(&'a str),
    Dropped(&'a str),
    Renamed(&'a str, &'a str),
}

/// Type alias for a single table entry in the transaction version store
type TxnTableEntry = (SmartString, Arc<TxnTableStore>);

/// Type alias for the transaction version store map
/// Structured as txn_id -> [(table_name, store)] for efficient lookup per transaction
/// Uses SmallVec<[T; 2]> since most transactions access 1-2 tables, avoiding heap allocation
type TxnVersionStoreMap = I64Map<SmallVec<[TxnTableEntry; 2]>>;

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
        let _held = crate::test_failpoints::RecheckStoreLock::enter();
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
fn max_volume_row_id(mgr: &crate::storage::volume::manifest::SegmentManager) -> Result<i64> {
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
    crate::test_failpoints::statement_volumes_reading();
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
                    Some(&seq) => match registry.committing_at(seq as i64) {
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

/// The tables `schema`, the schema of `table`, references by foreign key and
/// the tables in `schemas` whose foreign keys reference `table`, lower case
fn fk_neighbors(
    schemas: &KeyMap<String, CompactArc<Schema>>,
    schema: Option<&Schema>,
    table: &str,
) -> Vec<String> {
    let parents = schema
        .into_iter()
        .flat_map(|schema| &schema.foreign_keys)
        .map(|fk| fk.referenced_table.to_lowercase());
    let children = schemas
        .iter()
        .filter(|(name, schema)| {
            name.as_str() != table
                && schema
                    .foreign_keys
                    .iter()
                    .any(|fk| fk.referenced_table.eq_ignore_ascii_case(table))
        })
        .map(|(name, _)| name.clone());
    let mut names: Vec<String> = parents.chain(children).collect();
    names.sort_unstable();
    names.dedup();
    names
}

/// An error when `table`, or a table whose foreign key names it, was left
/// read-only: a drop or a rename of `table` rewrites that table's catalog
/// entry too
fn check_name_changeable(
    schemas: &KeyMap<String, CompactArc<Schema>>,
    managers: &KeyMap<String, Arc<crate::storage::volume::manifest::SegmentManager>>,
    table: &str,
) -> Result<()> {
    let touched = schemas.iter().filter(|(name, schema)| {
        name.as_str() == table
            || (schema.foreign_keys.iter()).any(|fk| fk.referenced_table == table)
    });
    for (name, _) in touched {
        if let Some(mgr) = managers.get(name.as_str()) {
            mgr.check_replaceable()?;
        }
    }
    Ok(())
}

/// Remove FK constraints referencing `parent_table_lower` from all child schemas.
/// Updates both the schemas map and each affected VersionStore's schema.
/// Caller must hold schemas as write-locked and version_stores as read-locked.
fn strip_fk_references(
    schemas: &mut KeyMap<String, CompactArc<Schema>>,
    version_stores: &KeyMap<String, Arc<VersionStore>>,
    parent_table_lower: &str,
) {
    let children_to_update: Vec<String> = schemas
        .iter()
        .filter(|(_, schema)| {
            schema
                .foreign_keys
                .iter()
                .any(|fk| fk.referenced_table == parent_table_lower)
        })
        .map(|(name, _)| name.clone())
        .collect();

    for child_name in &children_to_update {
        if let Some(old_schema_arc) = schemas.get(child_name) {
            let old_schema: &Schema = old_schema_arc;
            let mut new_fks: Vec<ForeignKeyConstraint> = old_schema
                .foreign_keys
                .iter()
                .filter(|fk| fk.referenced_table != parent_table_lower)
                .cloned()
                .collect();
            if new_fks.len() < old_schema.foreign_keys.len() {
                let mut new_schema = Schema::with_timestamps_and_foreign_keys(
                    old_schema.table_name.clone(),
                    old_schema.columns.clone(),
                    Vec::new(),
                    old_schema.created_at,
                    old_schema.updated_at,
                );
                std::mem::swap(&mut new_schema.foreign_keys, &mut new_fks);
                new_schema.cluster_key = old_schema.cluster_key.clone();
                new_schema.table_checks = old_schema.table_checks.clone();
                let new_arc = CompactArc::new(new_schema);

                if let Some(vs) = version_stores.get(child_name.as_str()) {
                    *vs.schema_mut() = new_arc.clone();
                }

                schemas.insert(child_name.clone(), new_arc);
            }
        }
    }
}

/// Point every FK constraint referencing `from` at `to`, both lower case, in
/// the schemas map and each affected VersionStore's schema.
/// Caller must hold schemas as write-locked and version_stores as read-locked.
fn retarget_fk_references(
    schemas: &mut KeyMap<String, CompactArc<Schema>>,
    version_stores: &KeyMap<String, Arc<VersionStore>>,
    from: &str,
    to: &str,
) {
    retarget_fks(
        schemas,
        version_stores,
        |fk| fk.referenced_table == from,
        |fk| fk.referenced_table = to.to_string(),
    );
}

/// Apply `retarget` to every FK constraint `matches` in the schemas map and
/// each affected VersionStore's schema; the names of the tables changed.
/// Caller must hold schemas as write-locked and version_stores as read-locked.
fn retarget_fks(
    schemas: &mut KeyMap<String, CompactArc<Schema>>,
    version_stores: &KeyMap<String, Arc<VersionStore>>,
    matches: impl Fn(&ForeignKeyConstraint) -> bool,
    retarget: impl Fn(&mut ForeignKeyConstraint),
) -> Vec<String> {
    let mut changed = Vec::new();
    for (name, schema_arc) in schemas.iter_mut() {
        if !schema_arc.foreign_keys.iter().any(&matches) {
            continue;
        }
        let schema = CompactArc::make_mut(schema_arc);
        schema
            .foreign_keys
            .iter_mut()
            .filter(|fk| matches(fk))
            .for_each(&retarget);
        if let Some(vs) = version_stores.get(name.as_str()) {
            *vs.schema_mut() = schema_arc.clone();
        }
        changed.push(name.clone());
    }
    changed
}

/// The most bytes a name or a text the schema keeps may take: the file
/// format writes each with a 16-bit length
pub(crate) const MAX_STORED_LEN: usize = u16::MAX as usize;

/// `len` bytes the schema keeps as `what`, refused when the file format
/// cannot write them whole
pub(crate) fn check_stored(len: usize, what: impl FnOnce() -> String) -> Result<()> {
    if len <= MAX_STORED_LEN {
        return Ok(());
    }
    Err(Error::invalid_argument(format!(
        "{} takes {len} bytes, more than the {MAX_STORED_LEN} a schema can store",
        what()
    )))
}

/// The most bytes one file or directory name may take on the file systems
/// the engine runs on
const MAX_PATH_COMPONENT: usize = 255;

/// The bytes `hnsw_{name}-{YYYYMMDD-HHMMSS.mmm}.bin` adds to an HNSW index's
/// name in its graph file's name
pub(crate) const HNSW_FILE_NAME_EXTRA: usize = 29;

/// How long a publication holding the DDL guard waits for a table's seal
/// fence before it gives the table up for now
pub(crate) const SEAL_FENCE_WAIT: std::time::Duration = std::time::Duration::from_secs(2);

/// The bytes `name` takes where it is written, as given or lowercased
fn name_len(name: &str) -> usize {
    name.len().max(name.to_lowercase().len())
}

/// `name`, kept as `what`, refused as [`check_stored`] refuses a text
pub(crate) fn check_stored_name(name: &str, what: &str) -> Result<()> {
    check_stored(name_len(name), || what.to_string())
}

/// `name`, which a file or directory of the database is named after with
/// `extra` bytes around it, refused as `what` unless it makes one path
/// component inside its directory
pub(crate) fn check_path_name(name: &str, extra: usize, what: &str) -> Result<()> {
    let len = name_len(name);
    if len + extra > MAX_PATH_COMPONENT {
        return Err(Error::invalid_argument(format!(
            "{what} takes {len} bytes, more than the {} a file name leaves it",
            MAX_PATH_COMPONENT - extra
        )));
    }
    if name == "." || name == ".." || name.contains(['/', '\\', '\0']) {
        return Err(Error::invalid_argument(format!(
            "{what} '{name}' cannot be . or .. or hold /, \\ or NUL, since it names a file"
        )));
    }
    Ok(())
}

/// The name `name` of an index of type `index_type`, refused unless the
/// files can hold it
pub(crate) fn check_index_name(name: &str, index_type: crate::core::IndexType) -> Result<()> {
    check_stored_name(name, "the index name")?;
    if index_type == crate::core::IndexType::Hnsw {
        check_path_name(name, HNSW_FILE_NAME_EXTRA, "an HNSW index name")?;
    }
    Ok(())
}

/// A new table's `schema`, refused unless the files can hold its name and
/// everything it keeps
pub(crate) fn check_new_table(schema: &Schema) -> Result<()> {
    check_path_name(&schema.table_name, 0, "a table name")?;
    check_stored_schema(schema)
}

/// Every name and text `schema` keeps, refused as [`check_stored`] refuses
/// one; a DEFAULT not computed yet counts as the value a reopen reads it as
pub(crate) fn check_stored_schema(schema: &Schema) -> Result<()> {
    use super::persistence::serialize_value;
    for col in &schema.columns {
        check_stored_name(&col.name, "a column name")?;
        crate::core::check_column_name(&col.name)?;
        if let Some(default) = &col.default_expr {
            check_stored(default.len(), || {
                format!("the DEFAULT of column {}", col.name)
            })?;
        }
        if let Some(check) = &col.check_expr {
            check_stored(check.len(), || format!("the CHECK of column {}", col.name))?;
        }
        let read_back = match (&col.default_value, &col.default_expr) {
            (Some(_), _) | (None, None) => None,
            (None, Some(expr)) => default_of_text(expr, &col.name, col.data_type, false),
        };
        if let Some(Ok(bytes)) = col
            .default_value
            .as_ref()
            .or(read_back.as_ref())
            .map(serialize_value)
        {
            check_stored(bytes.len(), || {
                format!("the DEFAULT value of column {}", col.name)
            })?;
        }
    }
    for fk in &schema.foreign_keys {
        check_stored_name(&fk.referenced_table, "a referenced table name")?;
        check_stored_name(&fk.referenced_column, "a referenced column name")?;
    }
    for check in &schema.table_checks {
        check_stored(check.len(), || "a table CHECK".to_string())?;
    }
    Ok(())
}

/// The table CHECK constraints a schema record ends with: a count, then
/// each one's length-prefixed text
pub(crate) fn write_table_checks(buf: &mut Vec<u8>, checks: &[String]) {
    buf.extend_from_slice(&(checks.len() as u16).to_le_bytes());
    for check in checks {
        buf.extend_from_slice(&(check.len() as u16).to_le_bytes());
        buf.extend_from_slice(check.as_bytes());
    }
}

/// `write_table_checks` read back from `data` at `pos`; none in a record
/// written before table CHECK constraints were kept
pub(crate) fn read_table_checks(data: &[u8], pos: &mut usize) -> Result<Vec<String>> {
    let mut checks = Vec::new();
    let Some(count) = data.get(*pos..*pos + 2) else {
        return Ok(checks);
    };
    let count = u16::from_le_bytes([count[0], count[1]]) as usize;
    *pos += 2;
    for _ in 0..count {
        let len = data
            .get(*pos..*pos + 2)
            .map(|len| u16::from_le_bytes([len[0], len[1]]) as usize)
            .ok_or_else(|| Error::internal("corrupted schema: truncated table CHECK"))?;
        *pos += 2;
        let text = data
            .get(*pos..*pos + len)
            .ok_or_else(|| Error::internal("corrupted schema: truncated table CHECK"))?;
        checks.push(
            String::from_utf8(text.to_vec())
                .map_err(|e| Error::internal(format!("invalid table CHECK: {}", e)))?,
        );
        *pos += len;
    }
    Ok(checks)
}

/// A DEFAULT value a schema record or a backup kept, in its column's type:
/// a build that replayed `TRUE` kept a BOOLEAN for a column of another type
pub(crate) fn stored_default(value: Value, data_type: DataType) -> Value {
    match value {
        Value::Boolean(_) if data_type != DataType::Boolean => value.coerce_to_type(data_type),
        value => value,
    }
}

/// The value a DEFAULT text kept without its value gives: a literal as its
/// build read it, else the text evaluated once as ADD COLUMN evaluates it,
/// unless its value depends on when it is evaluated
fn default_of_text(
    expr: &str,
    column: &str,
    data_type: DataType,
    leap_seconds: bool,
) -> Option<Value> {
    try_parse_default_literal(expr, data_type, leap_seconds)
        .or_else(|| crate::executor::Executor::default_of_stored_text(expr, column, data_type))
}

/// Try to parse a default expression as a simple literal value.
/// Handles integers, floats, booleans, strings, and NULL without requiring the full SQL parser.
/// Returns None for complex expressions (function calls, etc.) that can't be precomputed.
/// `leap_seconds` is `Value::coerce_to_type_logged`'s.
fn try_parse_default_literal(expr: &str, data_type: DataType, leap_seconds: bool) -> Option<Value> {
    use crate::core::value::{parse_timestamp_keeping_leap, typed_literal_is_timestamp};
    let expr = expr.trim();

    // NULL
    if expr.eq_ignore_ascii_case("null") {
        return Some(Value::null(data_type));
    }

    // Boolean
    if expr.eq_ignore_ascii_case("true") {
        return Some(Value::Boolean(true).coerce_to_type(data_type));
    }
    if expr.eq_ignore_ascii_case("false") {
        return Some(Value::Boolean(false).coerce_to_type(data_type));
    }

    // A typed literal as a StringLiteral displays one, read as the executor reads it
    if let Some((keyword, quoted)) = expr.split_once(char::is_whitespace) {
        let quoted = quoted.trim_start();
        let typed = crate::core::value::TYPED_LITERAL_KEYWORDS
            .iter()
            .any(|k| keyword.eq_ignore_ascii_case(k));
        let text = quoted
            .strip_prefix('\'')
            .and_then(|rest| rest.strip_suffix('\''))
            .filter(|text| !text.contains('\''));
        if let (true, Some(text)) = (typed, text) {
            let value = match leap_seconds && typed_literal_is_timestamp(keyword) {
                true => parse_timestamp_keeping_leap(text)
                    .ok()
                    .map(Value::Timestamp),
                false => crate::core::value::typed_literal_timestamp(keyword, text),
            };
            let value = value.unwrap_or_else(|| Value::from(text));
            return Some(value.coerce_to_type_logged(data_type, leap_seconds));
        }
    }

    // String literal (single-quoted) — coerce to target data type so that
    // e.g. TIMESTAMP DEFAULT '2024-01-01' is restored as a Timestamp, not Text.
    if expr.len() >= 2 && expr.starts_with('\'') && expr.ends_with('\'') {
        let inner = &expr[1..expr.len() - 1];
        // Unescape doubled single quotes
        let unescaped = inner.replace("''", "'");
        let text_val = Value::from(unescaped.as_str());
        return Some(text_val.coerce_to_type_logged(data_type, leap_seconds));
    }

    // Integer — coerce to target type (e.g. FLOAT DEFAULT 42 should be Float(42.0))
    if let Ok(v) = expr.parse::<i64>() {
        return Some(Value::Integer(v).coerce_to_type(data_type));
    }

    // Float — coerce to target type
    if let Ok(v) = expr.parse::<f64>() {
        return Some(Value::Float(v).coerce_to_type(data_type));
    }

    // Complex expressions (NOW(), CURRENT_TIMESTAMP, etc.) cannot be recovered
    // from old WAL/snapshot formats — they require default_value persistence.
    None
}

/// Register a virtual PkIndex on an INTEGER PRIMARY KEY column.
/// This allows the optimizer to find the PK index via `get_index_by_column()`.
fn register_pk_index(schema: &Schema, version_store: &Arc<VersionStore>) {
    if let Some(pk_idx) = schema.pk_column_index() {
        let pk_col = &schema.columns[pk_idx];
        let index_name = format!("__pk_{}_{}", schema.table_name_lower, pk_col.name);
        let pk_index = Arc::new(PkIndex::new(
            index_name.clone(),
            schema.table_name.clone(),
            pk_col.id as i32,
            pk_col.name.clone(),
        ));
        version_store.add_index(index_name, pk_index);
    }
}

/// The store of a new table `schema`, with its primary key and `indexes`
/// built before anything can reach it
fn new_table_store(
    schema: &Schema,
    registry: &Arc<TransactionRegistry>,
    indexes: &[NewIndex],
    persistence: &Option<PersistenceManager>,
) -> Result<Arc<VersionStore>> {
    let version_store = Arc::new(
        VersionStore::with_visibility_checker(
            schema.table_name.clone(),
            schema.clone(),
            registry_as_visibility_checker(registry),
        )
        .require_raw_seal_fence(
            persistence
                .as_ref()
                .is_some_and(PersistenceManager::is_enabled),
        ),
    );
    register_pk_index(schema, &version_store);
    if !indexes.is_empty() {
        let txn_versions = TransactionVersionStore::new(Arc::clone(&version_store), 0);
        let table = MVCCTable::new(0, Arc::clone(&version_store), txn_versions);
        for index in indexes {
            let columns: Vec<&str> = index.columns.iter().map(String::as_str).collect();
            table.create_index(&index.name, &columns, index.unique)?;
        }
    }
    Ok(version_store)
}

// ============================================================================
// Binary Snapshot Metadata Functions
// ============================================================================
// Format: MAGIC(4) | VERSION(4) | LSN(8) | TIMESTAMP(8) | CRC32(4) = 28 bytes
// Magic bytes: 0x534E4150 ("SNAP" in ASCII)

/// Magic bytes for snapshot metadata ("SNAP" in ASCII)
const SNAPSHOT_META_MAGIC: u32 = 0x50414E53; // "SNAP" in little-endian

/// Current version of the snapshot metadata format
const SNAPSHOT_META_VERSION: u32 = 1;

/// Read binary snapshot metadata, returns the LSN or 0 if invalid/not found
fn read_snapshot_metadata(path: &std::path::Path) -> u64 {
    let data = match std::fs::read(path) {
        Ok(d) => d,
        Err(_) => return 0,
    };

    // Minimum size: 28 bytes
    if data.len() < 28 {
        return 0;
    }

    // Verify magic
    let magic = u32::from_le_bytes(data[0..4].try_into().unwrap());
    if magic != SNAPSHOT_META_MAGIC {
        return 0;
    }

    // Verify version (must be compatible)
    let version = u32::from_le_bytes(data[4..8].try_into().unwrap());
    if version > SNAPSHOT_META_VERSION {
        eprintln!(
            "Warning: Snapshot metadata version {} is newer than supported {}",
            version, SNAPSHOT_META_VERSION
        );
        return 0;
    }

    // Verify CRC32
    let stored_crc = u32::from_le_bytes(data[24..28].try_into().unwrap());
    let computed_crc = crc32fast::hash(&data[0..24]);
    if stored_crc != computed_crc {
        eprintln!("Warning: Snapshot metadata checksum mismatch");
        return 0;
    }

    // Extract LSN
    u64::from_le_bytes(data[8..16].try_into().unwrap())
}

/// Rename a backup snapshot's written temp file into place
fn rename_snapshot(
    temp_path: &std::path::Path,
    final_path: &std::path::Path,
) -> std::io::Result<()> {
    #[cfg(any(test, feature = "test-failpoints"))]
    if crate::test_failpoints::snapshot_rename_fails() {
        return Err(std::io::Error::other("failpoint: snapshot rename"));
    }
    std::fs::rename(temp_path, final_path)
}

/// Write binary snapshot metadata (atomic via temp file + rename)
fn write_snapshot_metadata(path: &std::path::Path, lsn: u64) -> Result<()> {
    use std::io::Write;

    let mut buf = Vec::with_capacity(28);

    // Magic (4 bytes)
    buf.extend_from_slice(&SNAPSHOT_META_MAGIC.to_le_bytes());

    // Version (4 bytes)
    buf.extend_from_slice(&SNAPSHOT_META_VERSION.to_le_bytes());

    // LSN (8 bytes)
    buf.extend_from_slice(&lsn.to_le_bytes());

    // Timestamp in milliseconds since epoch (8 bytes)
    let timestamp = crate::common::time_compat::SystemTime::now()
        .duration_since(crate::common::time_compat::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    buf.extend_from_slice(&timestamp.to_le_bytes());

    // CRC32 of the data portion (magic + version + lsn + timestamp)
    let crc = crc32fast::hash(&buf);
    buf.extend_from_slice(&crc.to_le_bytes());

    // Write atomically using temp file and rename
    let temp_path = path.with_extension("bin.tmp");

    let mut file = std::fs::File::create(&temp_path).map_err(|e| {
        Error::internal(format!(
            "failed to create snapshot metadata temp file: {}",
            e
        ))
    })?;

    file.write_all(&buf)
        .map_err(|e| Error::internal(format!("failed to write snapshot metadata: {}", e)))?;

    file.sync_all()
        .map_err(|e| Error::internal(format!("failed to sync snapshot metadata: {}", e)))?;

    // Atomic rename
    std::fs::rename(&temp_path, path)
        .map_err(|e| Error::internal(format!("failed to rename snapshot metadata: {}", e)))?;

    // Sync directory to ensure rename is durable.
    // Windows does not support opening directories for fsync.
    #[cfg(not(windows))]
    if let Some(parent) = path.parent()
        && let Ok(dir_file) = std::fs::File::open(parent)
    {
        let _ = dir_file.sync_all();
    }

    Ok(())
}

/// Removes the table directories a failed snapshot migration made under
/// `vol_dir`: the migration starts only when it holds none, and one left
/// without a manifest would make the next open skip the snapshots
fn remove_migration_volumes(vol_dir: &std::path::Path) {
    for entry in std::fs::read_dir(vol_dir).into_iter().flatten().flatten() {
        if entry.file_type().is_ok_and(|ft| ft.is_dir()) {
            let _ = std::fs::remove_dir_all(entry.path());
        }
    }
}

/// A table a restore has read from a backup before the live data goes
struct BackupTable {
    schema: Schema,
    store: Arc<VersionStore>,
    /// The volume file beside the snapshot that holds its rows, if any
    volume: Option<std::path::PathBuf>,
    scratch: Option<RestoreScratch>,
    /// The auto-increment counter the snapshot carries, if any
    auto_increment: Option<i64>,
}

/// A volume a restore converted beside a backup, removed with the mark its
/// promotion leaves once the restore is done with it, whatever the outcome
struct RestoreScratch(std::path::PathBuf);

impl Drop for RestoreScratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
        let _ = std::fs::remove_file(self.0.with_extension("vol.promoted"));
    }
}

/// Writes the live rows of the backup snapshot `reader` reads to the volume
/// file `vol_path`, each as a seal writes it, and gives the volume; a row
/// that gives a TIMESTAMP column a time no table stores refuses it
fn convert_backup_snapshot(
    mut reader: super::snapshot::SnapshotReader,
    schema: &Schema,
    vol_path: &Path,
) -> Result<crate::storage::volume::writer::FrozenVolume> {
    // The volume id is assigned when the file is promoted, so the root records none
    let mut writer = crate::storage::volume::output::VolumeFileWriter::at(
        vol_path.to_path_buf(),
        0,
        schema,
        reader.row_count() as usize,
        true,
    )?;
    let mut fed = Ok(());
    reader.for_each(|row_id, version| {
        if !version.is_deleted() {
            let own = version.data.len();
            let row = super::table::normalize_row_to_schema(version.data, schema);
            let mut cells = schema.columns.iter().zip(row.iter()).enumerate();
            let unstored = cells.find_map(|(at, (column, held))| {
                let stamp = column.data_type == DataType::Timestamp;
                let t = stamp.then(|| crate::core::value::unstored_timestamp(held))??;
                // A cell past the row's own reads the column's DEFAULT
                let held = if at < own {
                    held.data_type()
                } else {
                    DataType::Null
                };
                Some((&column.name, held, t))
            });
            fed = match unstored {
                Some((column, held, t)) => {
                    Err(unstored_in_backup(schema, row_id, column, held, &t))
                }
                None => writer.add_row(row_id, &row),
            };
        }
        fed.is_ok()
    })?;
    fed?;
    if writer.rows() == 0 {
        writer.abort();
        return crate::storage::volume::writer::VolumeBuilder::new(schema).finish();
    }
    writer.finish().map(|(volume, _)| volume)
}

/// The error of a backup whose row `row_id` gives TIMESTAMP column `column`
/// of table `schema` the time `t`, held as `held`, which no table stores
fn unstored_in_backup(
    schema: &Schema,
    row_id: i64,
    column: &str,
    held: DataType,
    t: &chrono::DateTime<chrono::Utc>,
) -> Error {
    Error::internal(format!(
        "row {row_id} {}: TIMESTAMP {t}. Open the database the backup was taken from with the \
         version that wrote it, {}, and take a new backup",
        retype::unstored_source(column, held),
        retype::mend_unstored(&schema.table_name, column, held)
    ))
}

/// Gives each column of `schema` with a DEFAULT expression and no value
/// the value of its expression, which `normalize_row_to_schema` reads
fn fill_schema_defaults(schema: &mut Schema) {
    for col in &mut schema.columns {
        if col.default_value.is_none()
            && let Some(ref expr) = col.default_expr
        {
            // A record from before the value was kept, or one whose build
            // could not compute it
            col.default_value = default_of_text(expr, &col.name, col.data_type, false);
        }
    }
}

/// Read snapshot LSN from either binary or JSON format (backward compatibility)
fn read_snapshot_lsn(snapshot_dir: &std::path::Path) -> u64 {
    // First try new binary format
    let bin_path = snapshot_dir.join("snapshot_meta.bin");
    if bin_path.exists() {
        let lsn = read_snapshot_metadata(&bin_path);
        if lsn > 0 {
            return lsn;
        }
    }

    // Fall back to old JSON format for backward compatibility
    let json_path = snapshot_dir.join("snapshot_meta.json");
    if json_path.exists()
        && let Ok(content) = std::fs::read_to_string(&json_path)
    {
        return content
            .trim()
            .strip_prefix("{\"lsn\":")
            .and_then(|s| s.strip_suffix("}"))
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0);
    }

    0
}

/// View definition storing the query that defines the view
#[derive(Debug, Clone)]
pub struct ViewDefinition {
    /// View name (lowercase for case-insensitive lookup)
    pub name: String,
    /// Original view name (preserves case)
    pub original_name: String,
    /// The SQL query string that defines the view
    pub query: String,
    /// The names of its columns, fixed when it was created; a view recorded
    /// without them takes the ones its query first gives
    columns: OnceLock<Vec<String>>,
}

impl ViewDefinition {
    /// Create a new view definition
    pub fn new(name: &str, query: String) -> Self {
        Self {
            name: name.to_lowercase(),
            original_name: name.to_string(),
            query,
            columns: OnceLock::new(),
        }
    }

    /// The names of its columns, None until they are known
    pub fn columns(&self) -> Option<&[String]> {
        self.columns.get().map(Vec::as_slice)
    }

    /// Fix the names of its columns, unless they are fixed already
    pub fn record_columns(&self, columns: Vec<String>) -> &[String] {
        self.columns.get_or_init(|| columns)
    }

    /// Serialize view definition to binary format for WAL
    pub fn serialize(&self) -> Vec<u8> {
        let mut buf = Vec::new();

        // Original name (length-prefixed)
        buf.extend_from_slice(&(self.original_name.len() as u16).to_le_bytes());
        buf.extend_from_slice(self.original_name.as_bytes());

        // Query (length-prefixed, using u32 for longer queries)
        buf.extend_from_slice(&(self.query.len() as u32).to_le_bytes());
        buf.extend_from_slice(self.query.as_bytes());

        // Column names, after the query, where a reader before them stops
        if let Some(columns) = self.columns() {
            buf.extend_from_slice(&(columns.len() as u32).to_le_bytes());
            for column in columns {
                buf.extend_from_slice(&(column.len() as u32).to_le_bytes());
                buf.extend_from_slice(column.as_bytes());
            }
        }

        buf
    }

    /// Deserialize view definition from binary format
    pub fn deserialize(data: &[u8]) -> crate::core::Result<Self> {
        let mut pos = 0;

        // Original name
        if pos + 2 > data.len() {
            return Err(crate::core::Error::internal(
                "invalid view: missing name length",
            ));
        }
        let name_len = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
        pos += 2;

        if pos + name_len > data.len() {
            return Err(crate::core::Error::internal("invalid view: missing name"));
        }
        let original_name = String::from_utf8(data[pos..pos + name_len].to_vec())
            .map_err(|e| crate::core::Error::internal(format!("invalid view name: {}", e)))?;
        pos += name_len;

        // Query
        if pos + 4 > data.len() {
            return Err(crate::core::Error::internal(
                "invalid view: missing query length",
            ));
        }
        let query_len = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;

        if pos + query_len > data.len() {
            return Err(crate::core::Error::internal("invalid view: missing query"));
        }
        let query = String::from_utf8(data[pos..pos + query_len].to_vec())
            .map_err(|e| crate::core::Error::internal(format!("invalid view query: {}", e)))?;
        pos += query_len;

        let view = Self::new(&original_name, query);
        if pos == data.len() {
            return Ok(view);
        }
        let invalid = || crate::core::Error::internal("invalid view: bad column names");
        let read_u32 = |pos: &mut usize| {
            let bytes = data.get(*pos..*pos + 4).ok_or_else(invalid)?;
            *pos += 4;
            let bytes = [bytes[0], bytes[1], bytes[2], bytes[3]];
            Ok::<_, crate::core::Error>(u32::from_le_bytes(bytes) as usize)
        };
        let count = read_u32(&mut pos)?;
        let mut columns = Vec::with_capacity(count.min(data.len()));
        for _ in 0..count {
            let len = read_u32(&mut pos)?;
            let bytes = data.get(pos..pos + len).ok_or_else(invalid)?;
            columns.push(String::from_utf8(bytes.to_vec()).map_err(|_| invalid())?);
            pos += len;
        }
        view.record_columns(columns);
        Ok(view)
    }
}

/// Cached reverse FK mapping: (schema_epoch, parent_table → Arc<Vec<(child_table, constraint)>>)
/// Arc-wrapped so lookups are a ref-count bump (no Vec clone on every FK check).
type FkReverseCache = (u64, StringMap<Arc<Vec<(String, ForeignKeyConstraint)>>>);

/// What a DDL change shares with the transactions that can make one
struct DdlShared {
    /// Held across a DDL statement's schema change and its WAL record, so
    /// the log replays in the order the changes were applied; the thread
    /// holding it takes it again for an undo, never for a DDL statement.
    /// A table handle holds it across an index build
    serial: Arc<parking_lot::ReentrantMutex<()>>,
    /// Schema epoch counter - increments on any CREATE/ALTER/DROP TABLE
    /// Used for fast cache invalidation without HashMap lookup
    schema_epoch: AtomicU64,
    /// The epoch of the last change to each table or view, by lower-case
    /// name; a name absent last changed at or before `name_floor`
    name_epochs: parking_lot::RwLock<KeyMap<String, u64>>,
    /// The epoch at which every name last changed together, by an open or
    /// a restore
    name_floor: AtomicU64,
    /// Whether the open or a restore found a table whose column takes the
    /// row identity's name; a table's reads ask its schema only then
    reserved_names: AtomicBool,
}

impl DdlShared {
    /// The DDL guard, waited for while another thread holds it
    fn guard(&self) -> parking_lot::ReentrantMutexGuard<'_, ()> {
        #[cfg(feature = "test-failpoints")]
        {
            if let Some(guard) = self.serial.try_lock() {
                return guard;
            }
            crate::test_failpoints::ddl_guard_waiting();
        }
        self.serial.lock()
    }

    /// An error when `store`'s table has a column of the row identity's
    /// name, as only an older build let one: it serves DDL alone
    #[inline]
    fn check_reserved(&self, store: &VersionStore) -> Result<()> {
        if self.reserved_names.load(Ordering::Acquire) {
            store.schema().check_column_names()?;
        }
        Ok(())
    }

    /// Moves the schema epoch for a change to the tables or views `names`,
    /// lower case, which take the new epoch as their own
    fn changed(&self, names: &[&str]) {
        let mut epochs = self.name_epochs.write();
        let epoch = self.schema_epoch.fetch_add(1, Ordering::Release) + 1;
        for name in names {
            match epochs.get_mut(*name) {
                Some(at) => *at = epoch,
                None => {
                    epochs.insert(name.to_string(), epoch);
                }
            }
        }
    }

    /// Moves the schema epoch for a change to `table`, lower case, and to the
    /// tables its foreign keys reference or that reference it in `schemas`,
    /// whose constraints the change may alter
    fn changed_table(&self, schemas: &KeyMap<String, CompactArc<Schema>>, table: &str) {
        let mut names = fk_neighbors(schemas, schemas.get(table).map(|s| &**s), table);
        names.push(table.to_string());
        self.changed(&names.iter().map(String::as_str).collect::<Vec<_>>());
    }

    /// Moves the schema epoch to at least `epoch` for a change to every name
    fn changed_all(&self, epoch: u64) {
        let mut epochs = self.name_epochs.write();
        let previous = self.schema_epoch.fetch_max(epoch, Ordering::AcqRel);
        self.name_floor
            .store(previous.max(epoch), Ordering::Release);
        epochs.clear();
    }

    /// The epoch of the last change to the table or view `name`, lower case
    fn name_epoch(&self, name: &str) -> u64 {
        let epochs = self.name_epochs.read();
        let floor = self.name_floor.load(Ordering::Acquire);
        epochs.get(name).map_or(floor, |&at| at.max(floor))
    }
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

/// A born volume registered by a commit not completed yet, the table's
/// publication held until it is
#[cfg(feature = "test-failpoints")]
pub struct BornStageForTest {
    txn_id: i64,
    _hold: super::version_store::PublishGuard,
}

/// What a backfill pass did: volumes examined, side files built and
/// attached, builds the budget refused, files discarded at publication,
/// builds that failed, and candidates left for a later pass
#[derive(Debug, Default, Clone, Copy)]
pub struct BackfillReport {
    pub examined: usize,
    pub built: usize,
    pub refused: usize,
    pub discarded: usize,
    pub failed: usize,
    pub left: usize,
}

/// RAII guard that clears an AtomicBool on drop. Used to release the
/// compaction_running flag even on early returns or panics.
struct AtomicBoolGuard<'a>(&'a AtomicBool);
impl Drop for AtomicBoolGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Parse a volume ID from a `.vol` filename (e.g., `vol_00065f1a2b3c4d5e.vol` -> `0x00065f1a2b3c4d5e`).
fn parse_volume_id(path: &std::path::Path) -> Option<u64> {
    path.file_name()
        .and_then(|name| name.to_str())
        .and_then(|name| name.strip_prefix("vol_"))
        .and_then(|name| name.strip_suffix(".vol"))
        .and_then(|hex| u64::from_str_radix(hex, 16).ok())
}

/// Get or create a segment manager for a table.
fn get_or_create_segment_manager(
    segment_managers: &RwLock<
        KeyMap<String, Arc<crate::storage::volume::manifest::SegmentManager>>,
    >,
    persistence: &Option<PersistenceManager>,
    table_name: &str,
) -> Arc<crate::storage::volume::manifest::SegmentManager> {
    // Fast path: read lock (common case during WAL replay — manager already exists)
    {
        let mgrs = segment_managers.read();
        if let Some(mgr) = mgrs.get(table_name) {
            return Arc::clone(mgr);
        }
    }
    // Slow path: write lock (first access, creates new manager)
    let mut mgrs = segment_managers.write();
    mgrs.entry(table_name.to_string())
        .or_insert_with(|| {
            let vol_dir = persistence.as_ref().map(|pm| pm.path().join("volumes"));
            Arc::new(crate::storage::volume::manifest::SegmentManager::new(
                table_name, vol_dir,
            ))
        })
        .clone()
}

/// Whether the directory of `mgr` holds a volume file, whatever its
/// manifest lists: a dropped table's can list volumes that went with it
fn holds_volume_file(mgr: &crate::storage::volume::manifest::SegmentManager) -> bool {
    mgr.table_dir()
        .is_some_and(|dir| !crate::storage::volume::io::list_volumes(&dir).is_empty())
}

/// Removes a dropped table's files once its emptied manifest is durable:
/// its volumes retire, then its manifest goes, then its directory if
/// nothing a reader still holds is left in it
fn remove_dropped_table_files(
    persistence: &Option<PersistenceManager>,
    table_name: &str,
    mgr: Option<&crate::storage::volume::manifest::SegmentManager>,
) -> Result<()> {
    let Some(pm) = persistence.as_ref().filter(|pm| pm.is_enabled()) else {
        return Ok(());
    };
    let table_dir = mgr
        .and_then(|mgr| mgr.table_dir())
        .unwrap_or_else(|| pm.path().join("volumes").join(table_name));
    let _ = crate::storage::volume::io::delete_all_volumes(&table_dir);
    if let Some(mgr) = mgr {
        mgr.retire()?;
    }
    let _ = std::fs::remove_dir(&table_dir);
    Ok(())
}

/// The manager of table `table_name` created now, with a new id, whose
/// directory and empty manifest are durable before any record names the
/// table; None when the engine keeps no files
fn create_table_files(
    persistence: &Option<PersistenceManager>,
    table_name: &str,
) -> Result<Option<Arc<crate::storage::volume::manifest::SegmentManager>>> {
    let Some(pm) = persistence.as_ref().filter(|pm| pm.is_enabled()) else {
        return Ok(None);
    };
    let mgr = crate::storage::volume::manifest::SegmentManager::with_id(
        table_name,
        crate::storage::volume::manifest::TableId::generate(),
        Some(pm.path().join("volumes")),
    );
    mgr.create_files()?;
    Ok(Some(Arc::new(mgr)))
}

/// The manager a column change of `table_name` moves: created when the
/// engine persists, so a seal starting later carries the change
fn column_change_manager(
    segment_managers: &RwLock<
        KeyMap<String, Arc<crate::storage::volume::manifest::SegmentManager>>,
    >,
    persistence: &Option<PersistenceManager>,
    table_name: &str,
) -> Result<Option<Arc<crate::storage::volume::manifest::SegmentManager>>> {
    if persistence.is_some() {
        return Ok(Some(get_or_create_segment_manager(
            segment_managers,
            persistence,
            table_name,
        )));
    }
    Ok(segment_managers.read().get(table_name).cloned())
}

fn begin_column_change(
    segment_managers: &RwLock<
        KeyMap<String, Arc<crate::storage::volume::manifest::SegmentManager>>,
    >,
    persistence: &Option<PersistenceManager>,
    table_name: &str,
) -> Result<crate::storage::volume::manifest::ColumnSchemaChange> {
    let name = to_lowercase_cow(table_name);
    match column_change_manager(segment_managers, persistence, name.as_ref())? {
        Some(mgr) => mgr.begin_column_change(),
        None => Ok(crate::storage::volume::manifest::ColumnSchemaChange::hot_only()),
    }
}

/// The engine's schema cache takes the version store's schema of
/// `table_name`, the schema epoch moving under the same lock
fn refresh_schema(
    version_stores: &RwLock<KeyMap<String, Arc<VersionStore>>>,
    schemas: &RwLock<KeyMap<String, CompactArc<Schema>>>,
    ddl: &DdlShared,
    table_name: &str,
) -> Result<()> {
    let table_name_lower = table_name.to_lowercase();

    // Get the schema from the version store, then release the lock
    // LOCK ORDERING: Release version_stores(R) before acquiring schemas(W)
    // to maintain consistent ordering with column DDL (schemas(W) -> version_stores(R))
    let vs_schema = {
        let stores = version_stores.read();
        let store = stores
            .get(&table_name_lower)
            .ok_or_else(|| Error::TableNotFound(table_name_lower.to_string()))?;
        store.schema().clone()
    };

    // Update the engine's schema cache
    let mut schemas = schemas.write();
    schemas.insert(table_name_lower.clone(), vs_schema);
    ddl.changed_table(&schemas, &table_name_lower);
    // The epoch moves under the same lock the schema does, so a reader
    // holding it sees the two together
    drop(schemas);

    Ok(())
}

/// The number the next engine created in this process takes
static NEXT_ENGINE_INSTANCE: AtomicU64 = AtomicU64::new(0);

impl MVCCEngine {
    /// This engine's number in the process: results cached on a thread that
    /// several databases share are told apart by it
    pub(crate) fn instance(&self) -> u64 {
        self.instance
    }

    /// Creates a new MVCC engine with the given configuration
    pub fn new(config: Config) -> Self {
        let path = config.path.clone().unwrap_or_default();
        let hot_limits = Arc::new(HotLimits::new(&config.persistence));

        // Initialize persistence manager if path is provided and persistence is enabled
        let mut persistence_error = None;
        let persistence = if !path.is_empty() && config.persistence.enabled {
            match PersistenceManager::new_unread(Some(Path::new(&path)), &config.persistence) {
                Ok(pm) => Some(pm),
                Err(e) => {
                    persistence_error = Some(e);
                    None
                }
            }
        } else {
            None
        };

        Self {
            path: if path.is_empty() {
                "memory://".to_string()
            } else {
                path
            },
            config: RwLock::new(config),
            schemas: Arc::new(RwLock::new(KeyMap::default())),
            version_stores: Arc::new(RwLock::new(KeyMap::default())),
            registry: Arc::new(TransactionRegistry::new()),
            open: Arc::new(AtomicBool::new(false)),
            opened: AtomicBool::new(false),
            operations: OnceLock::new(),
            txn_version_stores: Arc::new(RwLock::new(I64Map::new())),
            views: RwLock::new(KeyMap::default()),
            persistence: Arc::new(persistence),
            persistence_error,
            open_error: std::sync::OnceLock::new(),
            loading_from_disk: Arc::new(AtomicBool::new(false)),
            replayed_leap_seconds: AtomicBool::new(false),
            file_lock: Mutex::new(None),
            ddl: Arc::new(DdlShared {
                serial: Arc::new(parking_lot::ReentrantMutex::new(())),
                schema_epoch: AtomicU64::new(0),
                name_epochs: parking_lot::RwLock::new(KeyMap::default()),
                name_floor: AtomicU64::new(0),
                reserved_names: AtomicBool::new(false),
            }),
            instance: NEXT_ENGINE_INSTANCE.fetch_add(1, Ordering::Relaxed),
            stats_epoch: AtomicU64::new(0),
            cleanup_handle: Mutex::new(None),
            fk_reverse_cache: RwLock::new((u64::MAX, StringMap::default())),
            snapshot_timestamps: RwLock::new(KeyMap::default()),
            segment_managers: Arc::new(RwLock::new(KeyMap::default())),
            force_seal_all: AtomicBool::new(false),
            settled: Mutex::new(None),
            hot_limits,
            checkpoint_mutex: Mutex::new(()),
            close_serial: Mutex::new(()),
            seal_fence: Arc::new(parking_lot::RwLock::new(())),
            volume_loads: Arc::new(AtomicUsize::new(0)),
            renamed_since_cut: Arc::new(parking_lot::Mutex::new(KeySet::default())),
            renames: Arc::new(AtomicU64::new(0)),
            creating_txns: Arc::new(parking_lot::Mutex::new(KeySet::default())),
            compaction_running: Arc::new(AtomicBool::new(false)),
            backfill_running: AtomicBool::new(false),
            closing: AtomicBool::new(false),
            backfill_deferred: Mutex::new(Vec::new()),
            #[cfg(not(target_arch = "wasm32"))]
            eviction_epoch: AtomicU64::new(0),
        }
    }

    /// Creates a new in-memory MVCC engine
    pub fn in_memory() -> Self {
        Self::new(Config::default())
    }

    /// Opens the engine (inherent method). An open that fails leaves the
    /// engine closed for good, with its log and its lock let go: no
    /// transaction begins, nothing is written, and another engine may open
    pub fn open_engine(&self) -> Result<()> {
        let _opening = self.close_serial.lock();
        if let Some(error) = self.open_error.get() {
            return Err(error.clone());
        }
        let opened = self.open_engine_once();
        match &opened {
            Ok(()) => self.opened.store(true, Ordering::Release),
            Err(error) => {
                let _ = self.open_error.set(error.clone());
                self.abandon_open();
            }
        }
        opened
    }

    /// Lets go of what a failed open took, with no checkpoint: the cleanup
    /// thread, new transactions, the log and the database's lock
    fn abandon_open(&self) {
        if let Some(mut cleanup) = self.cleanup_handle.lock().take() {
            cleanup.stop();
        }
        self.registry.stop_accepting_transactions();
        self.open.store(false, Ordering::Release);
        // A lock this engine did not get is another's, and so is the log
        let lock = self.file_lock.lock().take();
        if (lock.is_some() || self.path == "memory://")
            && let Some(ref pm) = *self.persistence
            && pm.is_enabled()
        {
            let _ = pm.stop();
        }
    }

    fn open_engine_once(&self) -> Result<()> {
        // A file database whose WAL could not start would lose every write
        if let Some(error) = &self.persistence_error {
            return Err(error.clone());
        }
        // Use atomic swap to check and set open flag atomically
        if self.open.swap(true, Ordering::AcqRel) {
            return Ok(()); // Already open
        }

        // Acquire file lock for disk-based databases to prevent concurrent access
        if self.path != "memory://" {
            let lock = FileLock::acquire(&self.path)?;
            let mut file_lock = self.file_lock.lock();
            *file_lock = Some(lock);
        }

        // Start accepting transactions
        self.registry.start_accepting_transactions();

        // If persistence is enabled, start it and replay WAL for recovery
        if let Some(ref pm) = *self.persistence
            && pm.is_enabled()
        {
            pm.start()?;

            // Mark that we're loading from disk to prevent WAL writes during recovery
            self.loading_from_disk.store(true, Ordering::Release);

            // Determine recovery mode:
            // 1. If snapshots/ exists with snapshot files -> legacy snapshot recovery
            // 2. If volumes/ exists with manifests -> new checkpoint-to-volume recovery
            // 3. Otherwise -> pure WAL replay from beginning
            let snapshot_dir = pm.path().join("snapshots");

            // Volume recovery takes priority over snapshot backup files.
            let mut log = ReplayLog::default();
            let volume_lsn = self.load_manifests_from_volumes(&mut log.unclaimed)?;
            // New volume ids start above every id an earlier run used, in
            // a file's name or a manifest's count, whatever the clock reads
            {
                let mgrs = self.segment_managers.read();
                let listed = (mgrs.values().chain(log.unclaimed.values()))
                    .map(|mgr| mgr.manifest().next_segment_id.saturating_sub(1))
                    .max();
                let named =
                    crate::storage::volume::io::largest_volume_id_named(&pm.path().join("volumes"));
                crate::storage::volume::io::keep_volume_ids_above(named.max(listed.unwrap_or(0)));
            }
            // The schema epoch restarts above every version the
            // manifests carry, before the log is replayed, so a change
            // replayed or made from now on orders after the seals and
            // changes made before the open
            let persisted = {
                let mgrs = self.segment_managers.read();
                (mgrs.values().chain(log.unclaimed.values()))
                    .map(|mgr| mgr.max_schema_version())
                    .max()
            };
            if let Some(persisted) = persisted {
                self.ddl.changed_all(persisted + 1);
            }

            // Legacy snapshots: a database from before volumes, with no
            // manifest yet. Backups PRAGMA SNAPSHOT wrote are not one
            let has_legacy_snapshots = volume_lsn.is_none()
                && snapshot_dir.exists()
                && !super::snapshot::holds_backups(&snapshot_dir)
                && std::fs::read_dir(&snapshot_dir)
                    .ok()
                    .map(|entries| {
                        entries
                            .flatten()
                            .any(|e| e.file_type().map(|ft| ft.is_dir()).unwrap_or(false))
                    })
                    .unwrap_or(false);

            let mut unreadable = Vec::new();
            let replay_from_lsn = if let Some(lsn) = volume_lsn {
                // New path: load manifests + volumes BEFORE WAL replay.
                // Volumes must be loaded so is_row_id_in_volume() can check
                // row_ids for idempotent INSERT during replay.
                unreadable = self.load_standalone_volumes_no_schema_check(&log.unclaimed);
                lsn
            } else if has_legacy_snapshots {
                // Legacy path: load snapshots (creates schemas + version stores)
                let snapshot_lsn = match self.load_snapshots() {
                    Ok(lsn) => lsn,
                    Err(e) => {
                        remove_migration_volumes(&pm.path().join("volumes"));
                        return Err(e);
                    }
                };
                self.load_standalone_volumes();
                // Its build logged a row before it applied it, so the
                // snapshot may lack the record at its own LSN
                log.snapshot_lsn = Some(snapshot_lsn);
                snapshot_lsn.saturating_sub(1)
            } else {
                0
            };

            // Clean up stale .dv files from previous versions
            self.cleanup_stale_dv_files();

            // Replay WAL entries after the checkpoint/snapshot LSN
            // A log of catalog records only adds nothing the files lack
            let (settled, whole) = self.replay_wal(replay_from_lsn, log)?;
            if settled && !has_legacy_snapshots {
                let counters = (self.version_stores.read().values())
                    .map(|store| (Arc::downgrade(store), store.get_auto_increment_counter()))
                    .collect();
                *self.settled.lock() = Some(Settled {
                    lsn: pm.current_lsn(),
                    counters,
                });
            }
            // A TRUNCATE or DROP replayed above may have retired a segment
            // whose file it removed, so the check follows the replay
            self.mark_unloaded_tables(&unreadable);

            // History opens at the recovered state, above every sequence
            // a volume or a tombstone kept from earlier runs
            self.registry
                .open_history_at(self.persisted_sequence_floor());

            // Populate pre-computed default_value from default_expr for schema evolution.
            // Neither snapshots nor WAL persist the cached default_value, so old rows
            // read via normalize_row_to_schema would get NULL instead of the column default.
            self.populate_schema_defaults();

            self.note_reserved_names();

            // An older build's time no table stores refuses the open before anything is written
            self.refuse_unstored_timestamps()?;
            // A volume an older build left holding a column in another
            // type than the schema's is rewritten before any mapping
            self.repair_retyped_volumes()?;
            // A table an older build renamed a column of, leaving no order,
            // is written again under the names it is read by
            self.pin_column_names();
            for (table, reason) in self.read_only_at_open() {
                self.mark_read_only(&table, reason);
            }

            // Recompute cold volume column mappings now that schemas have
            // default_value populated. Volumes loaded from disk had identity
            // mappings; after ALTER TABLE ADD COLUMN, the schema differs.
            {
                let schemas = self.schemas.read();
                let mgrs = self.segment_managers.read();
                for (table_name, schema) in schemas.iter() {
                    // A table no statement reads keeps the mappings it has:
                    // its volumes were not repaired and may not map
                    let mapped = mgrs.get(table_name.as_str());
                    if let Some(mgr) = mapped.filter(|mgr| !mgr.is_unavailable()) {
                        mgr.invalidate_mappings(schema)?;
                    }
                }
            }

            // HNSW indexes hold the sealed rows too, read through the
            // mappings just recomputed, so a column renamed or dropped
            // before the checkpoint resolves to its volume column
            self.populate_hnsw_from_segments()?;

            // Whether a side file still stands for an index is decided
            // through the same mappings, once the catalog is final
            self.discard_uncovered_side_files_everywhere();

            // Sync auto-increment counters from segment data so the next
            // generated row_id doesn't collide with cold rows.
            self.sync_auto_increment_from_segments()?;

            // Migration: if we loaded from legacy snapshots, seal all data
            // into volumes and remove the old snapshots/ directory.
            if has_legacy_snapshots {
                // A read-only table takes no volume, and its rows are in
                // the snapshots alone: nothing is sealed and nothing removed
                let kept = (self.segment_managers.read().iter())
                    .find(|(_, mgr)| mgr.keeps_its_files())
                    .map(|(table, _)| table.clone());
                if let Some(table) = kept {
                    return Err(Error::internal(format!(
                        "table '{table}' takes no change in this open while the database is \
                         still in the snapshots of an older version: its rows cannot be \
                         moved to volumes (nothing was changed)"
                    )));
                }
                // Clear loading flag temporarily so checkpoint can write WAL
                self.loading_from_disk.store(false, Ordering::Release);

                // Force seal ALL hot rows into volumes
                self.checkpoint_cycle_inner(true)?;
                self.compact_after_checkpoint_forced()?;

                // The snapshots were the database, not backups: they go
                let snapshot_dir = pm.path().join("snapshots");
                if let Err(e) = std::fs::remove_dir_all(&snapshot_dir) {
                    eprintln!("Warning: failed to remove snapshots/: {}", e);
                }

                // Set loading flag back so the code below clears it
                self.loading_from_disk.store(true, Ordering::Release);
            }

            // Tables from before ids take ids when the files hold every
            // row; their directories move once the log restates them
            let assigned = settled
                && whole
                && !has_legacy_snapshots
                && self.give_older_tables_ids(pm, replay_from_lsn)?;
            let awaiting = (self.segment_managers.read().values()).any(|mgr| mgr.awaits_move());
            if awaiting && !(settled && whole) {
                return Err(Error::internal(
                    "tables are being moved to id directories and the log no longer reads \
                     as their catalog alone (refusing to cut it)",
                ));
            }
            if assigned || awaiting {
                self.loading_from_disk.store(false, Ordering::Release);
                self.move_tables_to_id_directories(pm, replay_from_lsn)?;
                self.loading_from_disk.store(true, Ordering::Release);
            }

            // After recovery, seal hot rows immediately before accepting
            // queries. Without this, a dirty shutdown that loads 1M+ rows
            // into hot via WAL replay makes ALL queries O(hot_size) until
            // the first background checkpoint fires (up to 60s later).
            // Sealing here drains the hot buffer while no concurrent reads
            // exist, so there's no seal_overlap performance impact.
            {
                self.loading_from_disk.store(false, Ordering::Release);
                let has_hot_rows = {
                    let stores = self.version_stores.read();
                    stores.values().any(|s| s.committed_row_count() > 0)
                };
                if has_hot_rows {
                    // A checkpoint, so the next recovery starts past the log sealed here
                    self.checkpoint_cycle_inner(true)?;
                }
                self.loading_from_disk.store(true, Ordering::Release);
            }

            // Replay can move a manager between names before the catalog settles.
            let names: Vec<_> = self.version_stores.read().keys().cloned().collect();
            for name in names {
                let store = self.get_version_store(&name)?;
                store.bind_raw_seal_fence(&self.get_or_create_segment_manager(&name));
            }

            // Clear the loading flag
            self.loading_from_disk.store(false, Ordering::Release);
        }

        // Note: Cleanup is started separately via start_cleanup() after Arc wrapping
        // because start_periodic_cleanup requires Arc<Self>

        Ok(())
    }

    /// Starts the background cleanup thread
    ///
    /// This should be called after wrapping the engine in Arc.
    /// The cleanup thread periodically removes:
    /// - Deleted rows older than the retention period
    /// - Old previous versions no longer needed
    /// - Old transaction metadata (in Snapshot Isolation mode only)
    pub fn start_cleanup(self: &Arc<Self>) {
        // A second start would stop the running thread, which clears seal_worker
        let mut cleanup_handle = self.cleanup_handle.lock();
        if cleanup_handle.is_some() {
            return;
        }
        let config = self.config.read();
        if !config.cleanup.enabled {
            return;
        }

        let interval = std::time::Duration::from_secs(config.cleanup.interval_secs);
        let deleted_row_retention =
            std::time::Duration::from_secs(config.cleanup.deleted_row_retention_secs);
        let txn_retention =
            std::time::Duration::from_secs(config.cleanup.transaction_retention_secs);
        drop(config);

        let handle =
            self.start_periodic_cleanup_internal(interval, deleted_row_retention, txn_retention);
        *cleanup_handle = Some(handle);
    }

    /// Internal method to start periodic cleanup with configurable parameters
    #[cfg(not(target_arch = "wasm32"))]
    fn start_periodic_cleanup_internal(
        self: &Arc<Self>,
        interval: std::time::Duration,
        deleted_row_retention: std::time::Duration,
        txn_retention: std::time::Duration,
    ) -> CleanupHandle {
        use std::sync::atomic::AtomicBool;
        use std::thread;

        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_flag_clone = Arc::clone(&stop_flag);
        let engine = Arc::clone(self);
        self.hot_limits.seal_worker.store(true, Ordering::Release);

        let handle = thread::spawn(move || {
            let mut time_since_cleanup = std::time::Duration::ZERO;

            while !stop_flag_clone.load(Ordering::Acquire) {
                // Read config once per outer iteration (not per 100ms tick)
                let current_checkpoint_interval = {
                    let cfg = engine.config.read();
                    if cfg.persistence.checkpoint_interval > 0 {
                        std::time::Duration::from_secs(cfg.persistence.checkpoint_interval as u64)
                    } else {
                        std::time::Duration::ZERO
                    }
                };
                let loop_interval = if !current_checkpoint_interval.is_zero() {
                    interval.min(current_checkpoint_interval)
                } else {
                    interval
                };

                let check_interval = std::time::Duration::from_millis(100);
                let mut elapsed = std::time::Duration::ZERO;
                while elapsed < loop_interval
                    && !stop_flag_clone.load(Ordering::Acquire)
                    && !engine.hot_limits.seal_requested.load(Ordering::Acquire)
                {
                    // `CleanupHandle::stop` unparks the thread, so a close
                    // does not wait out the step
                    let step = std::time::Instant::now();
                    thread::park_timeout(check_interval);
                    elapsed += step.elapsed();
                    // The allocator returns freed memory only as threads
                    // allocate; this keeps it going while the engine waits
                    #[cfg(feature = "jemalloc")]
                    stoolap_jemalloc::decay();
                }

                if stop_flag_clone.load(Ordering::Acquire) {
                    break;
                }
                // No maintenance while the open is still giving the volumes their mappings
                if !engine.opened.load(Ordering::Acquire) {
                    thread::park_timeout(check_interval);
                    continue;
                }

                // Perform cleanup at the original cleanup interval
                time_since_cleanup += elapsed;
                if time_since_cleanup >= interval {
                    time_since_cleanup = std::time::Duration::ZERO;
                    let _txn_count = engine.cleanup_old_transactions(txn_retention);
                    let _row_count = engine.cleanup_deleted_rows(deleted_row_retention);
                    let _prev_version_count = engine.cleanup_old_previous_versions();
                }

                // Auto-checkpoint using the cached interval, or right away
                // when a commit asked for a seal
                let requested = engine
                    .hot_limits
                    .seal_requested
                    .swap(false, Ordering::AcqRel);
                if (requested || !current_checkpoint_interval.is_zero())
                    && let Some(ref pm) = *engine.persistence
                {
                    let last = pm.last_checkpoint_time();
                    let now = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_nanos() as i64)
                        .unwrap_or(0);
                    let elapsed_nanos = now.saturating_sub(last);
                    let interval_nanos = current_checkpoint_interval.as_nanos() as i64;
                    if requested
                        || (!current_checkpoint_interval.is_zero()
                            && elapsed_nanos >= interval_nanos)
                    {
                        // Call checkpoint_cycle_inner directly (not
                        // checkpoint_cycle) so compaction is spawned on
                        // a separate thread instead of running synchronously.
                        match engine.checkpoint_cycle_inner(false) {
                            Ok(()) => {
                                // Eviction runs inside spawn_compaction, AFTER
                                // compaction finishes. Running them in the same
                                // cycle but concurrently causes thrashing:
                                // eviction frees volumes that compaction
                                // immediately reloads via segments_snapshot.
                                engine.spawn_compaction();
                            }
                            Err(e) => {
                                eprintln!("Warning: checkpoint cycle failed: {}", e);
                            }
                        }
                    }
                }
                // One uncovered volume per cycle gets its side file, so an
                // old layout is covered in the background after open
                if engine.persistence.is_some() {
                    engine.spawn_backfill();
                }
            }
            // Commits waiting for a seal stop waiting once no thread will run one
            let limits = &engine.hot_limits;
            limits.seal_worker.store(false, Ordering::Release);
            let _admission = limits.admission.0.lock();
            limits.admission.1.notify_all();
        });

        CleanupHandle {
            stop_flag,
            thread: Some(handle),
        }
    }

    /// No-op cleanup on WASM (no background threads available)
    #[cfg(target_arch = "wasm32")]
    fn start_periodic_cleanup_internal(
        self: &Arc<Self>,
        _interval: std::time::Duration,
        _deleted_row_retention: std::time::Duration,
        _txn_retention: std::time::Duration,
    ) -> CleanupHandle {
        CleanupHandle {
            stop_flag: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Load table snapshots from disk for faster recovery
    ///
    /// Returns the LSN of the snapshot (or 0 if no snapshots found)
    fn load_snapshots(&self) -> Result<u64> {
        let pm = match self.persistence.as_ref() {
            Some(pm) if pm.is_enabled() => pm,
            _ => return Ok(0),
        };

        let snapshot_dir = pm.path().join("snapshots");
        if !snapshot_dir.exists() {
            return Ok(0); // No snapshots directory
        }

        // Read the snapshot LSN from metadata (supports both binary and JSON formats)
        let metadata_lsn = read_snapshot_lsn(&snapshot_dir);

        // Track min source_lsn from snapshot headers for crash-safe replay.
        // We use MIN (not max) because after a crash during snapshot rename,
        // some tables may have new snapshots (high LSN) while others still have
        // old snapshots (low LSN). Using max would skip WAL entries needed by
        // tables with old snapshots.
        let mut min_header_lsn: u64 = u64::MAX;
        let mut any_snapshot_loaded = false;

        // Find and load table snapshots
        let table_dirs = match std::fs::read_dir(&snapshot_dir) {
            Ok(entries) => entries,
            Err(_) => return Ok(0),
        };

        for entry in table_dirs.flatten() {
            if !entry.file_type().map(|ft| ft.is_dir()).unwrap_or(false) {
                continue;
            }

            let table_name = entry.file_name().to_string_lossy().to_string();

            // Find snapshot files newest-first and try each until one loads.
            // This provides fallback: if the latest snapshot is corrupted,
            // we can load the previous one and replay WAL from its LSN.
            let snapshot_paths = Self::find_snapshots_newest_first(&entry.path());
            for snapshot_path in &snapshot_paths {
                // Into the hot buffer whatever its size: the log is replayed
                // over it, and the open seals it
                let load_result = self.load_table_snapshot(&table_name, snapshot_path);
                match load_result {
                    Ok(source_lsn) => {
                        any_snapshot_loaded = true;
                        if source_lsn < min_header_lsn {
                            min_header_lsn = source_lsn;
                        }
                        // Extract timestamp from snapshot filename for HNSW graph pairing.
                        // Format: "snapshot-{timestamp}.bin" → extract "{timestamp}"
                        if let Some(fname) = snapshot_path.file_name().and_then(|n| n.to_str())
                            && let Some(ts) = fname
                                .strip_prefix("snapshot-")
                                .and_then(|s| s.strip_suffix(".bin"))
                        {
                            self.snapshot_timestamps
                                .write()
                                .insert(table_name.clone(), ts.to_string());
                        }
                        break; // Successfully loaded, stop trying older snapshots
                    }
                    Err(e) => {
                        eprintln!("Warning: Failed to load snapshot for {}: {}", table_name, e);
                        // Try the next (older) snapshot
                    }
                }
            }
        }

        // If no snapshot loaded successfully, replay WAL from the beginning.
        // This handles the case where snapshot files are corrupted — we must NOT trust
        // metadata_lsn because those entries are not in any loaded snapshot.
        // Also remove checkpoint.meta, which was created alongside the snapshot —
        // if the snapshot is gone, the checkpoint is invalid and would cause
        // replay_two_phase to skip entries that need to be replayed.
        if !any_snapshot_loaded {
            let checkpoint_path = pm.path().join("wal").join("checkpoint.meta");
            let _ = std::fs::remove_file(checkpoint_path);
            return Ok(0);
        }

        // Use the SMALLER of metadata LSN and min header LSN for safety.
        // - Normal case: metadata_lsn == header_lsn (consistent)
        // - Crash during snapshot rename: metadata_lsn may be old (or 0),
        //   header_lsn reflects the oldest snapshot — use the smaller to ensure
        //   WAL replay covers all tables
        // - If metadata is missing (0), header_lsn provides fallback
        let snapshot_lsn = if metadata_lsn == 0 {
            min_header_lsn
        } else if min_header_lsn == u64::MAX {
            metadata_lsn
        } else {
            std::cmp::min(metadata_lsn, min_header_lsn)
        };

        Ok(snapshot_lsn)
    }

    /// Find snapshot files in a directory, sorted newest-first.
    /// Returns all snapshot-*.bin files so the caller can try fallbacks if the latest is corrupt.
    fn find_snapshots_newest_first(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
        let mut snapshots: Vec<std::path::PathBuf> = match std::fs::read_dir(dir) {
            Ok(entries) => entries
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .map(|n| n.starts_with("snapshot-") && n.ends_with(".bin"))
                        .unwrap_or(false)
                })
                .collect(),
            Err(_) => return Vec::new(),
        };

        // Sort by name (timestamp in filename) then reverse for newest-first
        snapshots.sort();
        snapshots.reverse();

        snapshots
    }

    /// Load a single table's snapshot from disk into the hot buffer.
    /// Returns the source_lsn from the snapshot header (0 if v2 format or not available)
    fn load_table_snapshot(&self, _table_name: &str, snapshot_path: &Path) -> Result<u64> {
        let (schema, version_store, source_lsn, _) =
            self.read_table_snapshot(snapshot_path, false)?;
        self.install_table(schema, version_store, false)?;
        Ok(source_lsn)
    }

    /// Reads a table's snapshot into a version store no map holds: its
    /// schema, with the values of its defaults when `defaults`, the store
    /// with the snapshot's rows, the snapshot's source LSN and the
    /// auto-increment counter it carries
    fn read_table_snapshot(
        &self,
        snapshot_path: &Path,
        defaults: bool,
    ) -> Result<(Schema, Arc<VersionStore>, u64, Option<i64>)> {
        let mut reader = super::snapshot::SnapshotReader::open(snapshot_path)?;

        // Get the source LSN from the snapshot header (v3+ format)
        let source_lsn = reader.source_lsn();
        let auto_increment = reader.auto_increment();

        // Get the schema from the snapshot
        let mut schema = reader.schema().clone();
        if defaults {
            fill_schema_defaults(&mut schema);
        }
        let version_store = self.empty_version_store(&schema);

        // Load all rows from the snapshot
        reader.for_each(|row_id, mut version| {
            // Snapshot versions have txn_id = -1, we need to use the recovery txn_id
            version.txn_id = super::RECOVERY_TRANSACTION_ID;

            // Apply to version store
            version_store.apply_recovered_version(row_id, version);
            true
        })?;
        Ok((schema, version_store, source_lsn, auto_increment))
    }

    /// An empty version store of table `schema`, with its primary key index
    fn empty_version_store(&self, schema: &Schema) -> Arc<VersionStore> {
        let sealable = self
            .persistence
            .as_ref()
            .as_ref()
            .is_some_and(PersistenceManager::is_enabled);
        let version_store = Arc::new(
            VersionStore::with_visibility_checker(
                schema.table_name.clone(),
                schema.clone(),
                registry_as_visibility_checker(&self.registry),
            )
            .require_raw_seal_fence(sealable),
        );
        register_pk_index(schema, &version_store);
        version_store
    }

    /// Puts table `schema` with `version_store` in the engine's maps; with
    /// `new_id`, as a table a restore creates, with a new id and its files
    fn install_table(
        &self,
        schema: Schema,
        version_store: Arc<VersionStore>,
        new_id: bool,
    ) -> Result<()> {
        let table_name_lower = schema.table_name_lower.clone();
        if new_id {
            self.create_restored_table_files(&table_name_lower, &version_store)?;
        }
        (self.schemas.write()).insert(table_name_lower.clone(), CompactArc::new(schema));
        (self.version_stores.write()).insert(table_name_lower, version_store);
        Ok(())
    }

    /// Reads the table a restore takes from the backup snapshot at
    /// `snapshot_path`, changing nothing of the live database: the volume
    /// file beside the snapshot, one converted from a snapshot above 16 MiB
    /// and kept until the restore is done, or else the snapshot's rows. A
    /// row that gives a TIMESTAMP column a time no table stores refuses it
    fn read_backup_table(&self, snapshot_path: &Path) -> Result<BackupTable> {
        let vol_path = snapshot_path.with_extension("vol");
        let file_size = std::fs::metadata(snapshot_path).map_or(0, |m| m.len());
        if !vol_path.exists() && file_size <= 16 * 1024 * 1024 {
            // The rows are judged by the defaults the restore ends with, which a short row reads
            let (schema, store, _, auto_increment) =
                self.read_table_snapshot(snapshot_path, true)?;
            if let Some((row_id, at, held, t)) = store.unstored_timestamp() {
                let column = &schema.columns[at].name;
                return Err(unstored_in_backup(&schema, row_id, column, held, &t));
            }
            return Ok(BackupTable {
                schema,
                store,
                volume: None,
                scratch: None,
                auto_increment,
            });
        }
        let reader = super::snapshot::SnapshotReader::open(snapshot_path)?;
        let auto_increment = reader.auto_increment();
        let mut schema = reader.schema().clone();
        let (volume, vol_path, scratch) = match vol_path.exists() {
            true => {
                // A cell the volume lacks reads the default the restore ends with
                fill_schema_defaults(&mut schema);
                let volume = crate::storage::volume::io::read_volume_from_disk(&vol_path)?;
                (volume, vol_path, None)
            }
            false => {
                let scratch = RestoreScratch(snapshot_path.with_extension("restore.vol"));
                let volume = convert_backup_snapshot(reader, &schema, &scratch.0)?;
                (volume, scratch.0.clone(), Some(scratch))
            }
        };
        if let Some((row_id, column, held, t)) =
            retype::unstored_volume_timestamp(&schema, &volume)?
        {
            return Err(unstored_in_backup(&schema, row_id, &column, held, &t));
        }
        let rows = volume.meta.row_count;
        Ok(BackupTable {
            store: self.empty_version_store(&schema),
            schema,
            volume: (rows > 0).then_some(vol_path),
            scratch,
            auto_increment,
        })
    }

    /// Gives table `table_name`, which a restore loads, a new id, with its
    /// directory and empty manifest
    fn create_restored_table_files(&self, table_name: &str, store: &VersionStore) -> Result<()> {
        if let Some(mgr) = create_table_files(&self.persistence, table_name)? {
            store.bind_raw_seal_fence(&mgr);
            self.segment_managers
                .write()
                .insert(table_name.to_string(), mgr);
        }
        Ok(())
    }

    /// Promotes the volume file beside a snapshot to `volumes/` and
    /// registers the volume read from that copy, under its stable id so
    /// `load_standalone_volumes` skips it: the migration removes the
    /// snapshot's directory, and with it the file beside the snapshot
    fn register_snapshot_volume(&self, table_name: &str, vol_path: &std::path::Path) -> Result<()> {
        let promoted = self
            .persistence
            .as_ref()
            .as_ref()
            .zip(self.promote_snapshot_vol_to_standalone(table_name, vol_path));
        let Some((pm, volume_id)) = promoted else {
            return Err(Error::internal(format!(
                "the snapshot volume of table {table_name} could not be promoted to volumes/"
            )));
        };
        let path = self
            .table_dir(pm, table_name)
            .join(format!("vol_{:016x}.vol", volume_id));
        let volume = crate::storage::volume::io::read_volume_from_disk(&path)?;
        self.register_volume_with_id(table_name, Arc::new(volume), volume_id)
    }

    /// Copy a snapshot-adjacent .vol file into the standalone volumes directory.
    ///
    /// This makes the cold data durable across snapshot rotations: once a newer
    /// snapshot is created and old snapshots are cleaned up, the .vol that was
    /// written next to the old snapshot would be orphaned. By copying it into
    /// `volumes/<table>/`, `load_standalone_volumes` can find it on every future
    /// restart regardless of which snapshot is current.
    ///
    /// The copy is skipped if the standalone directory already contains any .vol
    /// files for this table, to avoid duplicating data on every restart.
    /// Promotes a snapshot .vol to standalone volumes/. Returns the volume_id
    /// used for the standalone file so the caller can register the segment with
    /// the same ID (preventing double-load by load_standalone_volumes).
    fn promote_snapshot_vol_to_standalone(
        &self,
        table_name: &str,
        vol_path: &std::path::Path,
    ) -> Option<u64> {
        let pm = match self.persistence.as_ref() {
            Some(pm) if pm.is_enabled() => pm,
            _ => return None,
        };

        if !vol_path.exists() {
            return None;
        }

        // Marker file stores the volume_id from the previous promotion.
        // On subsequent opens, return that ID so the caller registers with
        // the same segment_id as the standalone copy — preventing double-load.
        // A copy a RESTORE removed since is made again under the same id
        let marker_path = vol_path.with_extension("vol.promoted");
        let marked = std::fs::read_to_string(&marker_path)
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok());

        let table_vol_dir = self.table_dir(pm, table_name);
        if let Some(volume_id) = marked
            && table_vol_dir
                .join(format!("vol_{:016x}.vol", volume_id))
                .exists()
        {
            return Some(volume_id);
        }

        if let Err(e) = std::fs::create_dir_all(&table_vol_dir) {
            eprintln!(
                "Warning: Failed to create standalone volume dir for {}: {}",
                table_name, e
            );
            return None;
        }

        // The id a marker keeps is used again here: no new volume takes it
        if let Some(volume_id) = marked {
            crate::storage::volume::io::keep_volume_ids_above(volume_id);
        }
        let volume_id = marked.unwrap_or_else(crate::storage::volume::io::next_volume_id);
        let dest_name = format!("vol_{:016x}.vol", volume_id);
        let dest_path = table_vol_dir.join(&dest_name);
        let tmp_path = table_vol_dir.join(format!("{}.tmp", dest_name));

        // Use fs::copy for streaming kernel-level copy (no userspace memory spike)
        let copied = std::fs::copy(vol_path, &tmp_path);
        #[cfg(feature = "test-failpoints")]
        let copied = match crate::test_failpoints::SNAPSHOT_VOLUME_COPY_FAIL.load(Ordering::Acquire)
        {
            true => Err(std::io::Error::other("injected copy failure")),
            false => copied,
        };
        if let Err(e) = copied {
            eprintln!(
                "Warning: Failed to copy snapshot vol for {}: {}",
                table_name, e
            );
            return None;
        }
        // Ensure data is durable before rename, preventing zero-length files after crash.
        // Open with write access — Windows requires it for sync_all().
        if let Err(e) = std::fs::OpenOptions::new()
            .write(true)
            .open(&tmp_path)
            .and_then(|f| f.sync_all())
        {
            eprintln!(
                "Warning: Failed to sync standalone volume for {}: {}",
                table_name, e
            );
            let _ = std::fs::remove_file(&tmp_path);
            return None;
        }
        if let Err(e) = std::fs::rename(&tmp_path, &dest_path) {
            eprintln!(
                "Warning: Failed to rename standalone volume for {}: {}",
                table_name, e
            );
            let _ = std::fs::remove_file(&tmp_path);
            return None;
        }

        // Write marker with the volume_id so subsequent opens register
        // with the same segment_id as the standalone copy.
        // Fsync the marker to prevent re-promotion (and duplicate volumes) after crash.
        if std::fs::write(&marker_path, volume_id.to_string()).is_ok() {
            let _ = std::fs::OpenOptions::new()
                .write(true)
                .open(&marker_path)
                .and_then(|f| f.sync_all());
        }
        Some(volume_id)
    }

    /// Replay WAL entries to recover database state starting from a specific LSN
    ///
    /// Uses two-phase recovery to ensure crash consistency:
    /// - Phase 1: Scan WAL to identify committed/aborted transactions
    /// - Phase 2: Apply only entries from committed transactions
    ///
    /// This guarantees that after a crash, only committed transactions are visible.
    /// Returns whether the log held catalog records only, none left unapplied,
    /// and whether it read whole: no record damaged or out of order, no file
    /// left unread or ending in bytes no record holds.
    /// `log` holds the managers the open loaded from directories of table ids
    fn replay_wal(&self, from_lsn: u64, mut log: ReplayLog) -> Result<(bool, bool)> {
        let pm = match self.persistence.as_ref() {
            Some(pm) if pm.is_enabled() => pm,
            _ => return Ok((false, false)),
        };

        // Use two-phase recovery for crash consistency
        // This ensures uncommitted transactions are NOT applied after a crash
        let result = pm.replay_two_phase(from_lsn, |entry| {
            // The snapshot may hold the record at its LSN already
            let in_snapshot = log.snapshot_lsn == Some(entry.lsn);
            match self.apply_wal_entry(entry, &mut log) {
                Err(e) if in_snapshot => {
                    eprintln!("Warning: the record at the snapshot's LSN was passed by: {e}");
                    Ok(())
                }
                applied => applied,
            }
        });

        match result {
            Ok(info) => {
                if let Some((lsn, old, new, e)) = log.failed_renames.into_iter().next() {
                    return Err(Error::internal(format!(
                        "cannot replay the rename of table '{}' to '{}' at LSN {}: {} \
                         (the files are kept as they are)",
                        old, new, lsn, e
                    )));
                }
                let lost = {
                    let schemas = self.schemas.read();
                    let mgrs = self.segment_managers.read();
                    (mgrs.iter())
                        .find(|(name, mgr)| {
                            mgr.table_id().is_some_and(|id| log.lost.contains(&id))
                                && schemas.contains_key(name.as_str())
                        })
                        .map(|(name, mgr)| (name.clone(), mgr.table_dir()))
                };
                if let Some((name, dir)) = lost {
                    let path = dir.map(|dir| dir.join("manifest.bin"));
                    return Err(Error::internal(format!(
                        "table '{}' has no manifest at {}: the rows it sealed are not there \
                         (refusing to open; recover with 'stoolap --reset-volumes --restore' \
                         from a snapshot)",
                        name,
                        path.unwrap_or_default().display()
                    )));
                }
                // A table the log dropped and nothing named again leaves no
                // files; a table of the name keeps the name's directory only
                // when neither has an id, and a live table keeps its manager's
                for (name, mgr) in &log.dropped {
                    let named = self.schemas.read().contains_key(name);
                    let mgrs = self.segment_managers.read();
                    let shared = (mgr.table_id().is_none()
                        && named
                        && mgrs.get(name).is_none_or(|live| live.table_id().is_none()))
                        || mgrs.values().any(|live| Arc::ptr_eq(live, mgr));
                    drop(mgrs);
                    if !shared
                        && let Err(e) =
                            remove_dropped_table_files(&self.persistence, name, Some(mgr))
                    {
                        eprintln!("Warning: Failed to remove dropped table '{}': {}", name, e);
                    }
                }

                if info.skipped_entries > 0 {
                    eprintln!(
                        "Recovery: {} entries skipped (from aborted/uncommitted transactions)",
                        info.skipped_entries
                    );
                }
                // No new transaction takes an id a retained record carries,
                // or its commit would commit that record's writes too
                self.registry.reserve_txn_ids_through(info.max_txn_id);

                // After WAL replay completes, populate all indexes in a single pass
                // This is O(N + M) instead of O(N * M) when populating each index separately
                self.populate_all_indexes();

                let whole = info.damaged_records == 0
                    && info.unread_files == 0
                    && info.inconsistencies == 0;
                if whole {
                    self.remove_directories_no_table_names();
                }
                Ok((!log.changed && info.skipped_entries == 0, whole))
            }
            Err(e) => Err(e),
        }
    }

    /// Populate all indexes across all version stores in a single pass per table
    fn populate_all_indexes(&self) {
        let stores = self.version_stores.read();
        for store in stores.values() {
            store.populate_all_indexes();
        }
    }

    /// Populate HNSW indexes from cold segment data.
    ///
    /// After WAL replay + populate_all_indexes(), HNSW indexes only contain hot rows.
    /// Cold segment rows must also be added because vector similarity search cannot
    /// fall back to zone maps like B-tree/Hash indexes can.
    ///
    /// Uses newest-first volume ordering with row_id dedup so that when the same
    /// row_id exists in multiple overlapping volumes, only the newest version is
    /// added to the HNSW graph. Also skips row_ids that are in the hot buffer
    /// (already indexed by populate_all_indexes).
    fn populate_hnsw_from_segments(&self) -> Result<()> {
        let stores = self.version_stores.read();
        let mgrs = self.segment_managers.read();
        let tables: Vec<_> = stores
            .iter()
            .filter_map(|(name, store)| {
                mgrs.get(name)
                    .map(|mgr| (Arc::clone(store), Arc::clone(mgr)))
            })
            .collect();
        drop(mgrs);
        drop(stores);

        for (store, mgr) in tables {
            // A table no statement reads gets no graph: its volumes may not read
            if mgr.has_segments() && !mgr.is_unavailable() {
                populate_hnsw_from_volumes(&store, &mgr, &store.get_all_indexes())?;
            }
        }
        Ok(())
    }
}

/// Adds the live rows of `mgr`'s volumes that the hot store does not hide
/// to each HNSW index among `indexes`
fn populate_hnsw_from_volumes(
    store: &VersionStore,
    mgr: &crate::storage::volume::manifest::SegmentManager,
    indexes: &[Arc<dyn Index>],
) -> Result<()> {
    let hnsw_infos: Vec<(Vec<String>, std::sync::Arc<dyn Index>)> = indexes
        .iter()
        .filter(|idx| idx.index_type() == crate::core::IndexType::Hnsw)
        .filter_map(|idx| {
            let names = idx.column_names();
            if names.is_empty() {
                return None;
            }
            Some((names.to_vec(), std::sync::Arc::clone(idx)))
        })
        .collect();

    if hnsw_infos.is_empty() {
        return Ok(());
    }

    let tombstones = mgr.tombstone_set_arc();
    // Use newest-first ordering so overlapping row_ids resolve to newest version
    let volumes = mgr.get_volumes_newest_first()?;

    // Seed seen set with hot row_ids (already indexed by populate_all_indexes)
    let mut seen: crate::common::KeySet<i64> = store
        .get_all_visible_row_ids((INVALID_TRANSACTION_ID + 1).into())
        .into_iter()
        .collect();

    // Stream directly from volumes into per-index batches.
    // Pre-allocate a reusable buffer to avoid per-row Vec allocations.
    let max_cols = hnsw_infos
        .iter()
        .map(|(names, _)| names.len())
        .max()
        .unwrap_or(0);
    let mut batches: Vec<Vec<(i64, Vec<crate::core::Value>)>> =
        (0..hnsw_infos.len()).map(|_| Vec::new()).collect();
    let mut values_buf: Vec<crate::core::Value> = Vec::with_capacity(max_cols);

    const HNSW_FLUSH_THRESHOLD: usize = 8192;

    for (_, cs) in volumes.iter() {
        let vol = &cs.volume;
        let row_ids = vol.row_ids()?;
        let Some(start) = (0..vol.meta.row_count).find(|&i| {
            let row_id = row_ids.at(i);
            !cs.is_dead(i) && !tombstones.contains_key(&row_id) && !seen.contains(&row_id)
        }) else {
            continue;
        };
        // Each column through the volume's mapping: a column
        // dropped since the seal shifts the ordinals, not the
        // volume
        let mut columns: smallvec::SmallVec<
            [Option<&crate::storage::volume::column::ColumnData>; 16],
        > = smallvec::smallvec![None; vol.columns.len()];
        let physical: Vec<Vec<Option<usize>>> = hnsw_infos
            .iter()
            .map(|(names, _)| {
                names
                    .iter()
                    .map(|name| cs.mapping.volume_column(vol, name))
                    .collect()
            })
            .collect();
        for ci in physical.iter().flatten().flatten() {
            if *ci < columns.len() {
                columns[*ci] = Some(vol.columns.get(*ci)?);
            }
        }
        for (i, row_id) in row_ids.iter().enumerate().skip(start) {
            if cs.is_dead(i) || tombstones.contains_key(&row_id) || !seen.insert(row_id) {
                continue;
            }
            for (batch_idx, _) in hnsw_infos.iter().enumerate() {
                values_buf.clear();
                let mut has_null = false;
                for ci in &physical[batch_idx] {
                    let v = if let Some(Some(col)) = ci.and_then(|ci| columns.get(ci)) {
                        col.get_value(i)
                    } else {
                        crate::core::Value::Null(crate::core::DataType::Null)
                    };
                    if v.is_null() {
                        has_null = true;
                        break;
                    }
                    values_buf.push(v);
                }
                if !has_null {
                    // Move ownership instead of cloning to avoid per-row allocation
                    let owned = std::mem::replace(&mut values_buf, Vec::with_capacity(max_cols));
                    batches[batch_idx].push((row_id, owned));
                }
            }
        }

        // Flush large batches to limit peak memory
        for (idx, (_, index)) in hnsw_infos.iter().enumerate() {
            if batches[idx].len() >= HNSW_FLUSH_THRESHOLD {
                let entry_refs: Vec<(i64, &[crate::core::Value])> = batches[idx]
                    .iter()
                    .map(|(row_id, values)| (*row_id, values.as_slice()))
                    .collect();
                if let Err(e) = index.add_batch_slice(&entry_refs) {
                    eprintln!(
                        "Warning: HNSW index population failed for {}: {}",
                        store.table_name(),
                        e
                    );
                }
                batches[idx].clear();
            }
        }
    }

    // Flush remaining entries
    for (idx, (_, index)) in hnsw_infos.iter().enumerate() {
        if !batches[idx].is_empty() {
            let entry_refs: Vec<(i64, &[crate::core::Value])> = batches[idx]
                .iter()
                .map(|(row_id, values)| (*row_id, values.as_slice()))
                .collect();
            if let Err(e) = index.add_batch_slice(&entry_refs) {
                eprintln!(
                    "Warning: HNSW index population failed for {}: {}",
                    store.table_name(),
                    e
                );
            }
        }
    }
    Ok(())
}

impl MVCCEngine {
    /// Populate pre-computed `default_value` from `default_expr` on all schema columns.
    ///
    /// Neither snapshot nor WAL serialization persists `default_value` (only the expression
    /// string `default_expr` is stored). After recovery, `normalize_row_to_schema` uses
    /// `default_value` for schema-evolved rows (ALTER TABLE ADD COLUMN). Without this,
    /// old rows would get NULL instead of the configured DEFAULT.
    fn populate_schema_defaults(&self) {
        let stores = self.version_stores.read();
        for store in stores.values() {
            let mut schema_guard = store.schema_mut();
            let needs_update = schema_guard
                .columns
                .iter()
                .any(|col| col.default_value.is_none() && col.default_expr.is_some());
            if !needs_update {
                continue;
            }
            fill_schema_defaults(CompactArc::make_mut(&mut *schema_guard));
        }
        drop(stores);

        // Sync engine schema cache from version stores
        let stores = self.version_stores.read();
        let mut schemas = self.schemas.write();
        for (name, store) in stores.iter() {
            schemas.insert(name.clone(), store.schema().clone());
        }
    }

    /// Apply a single WAL entry during recovery
    fn apply_wal_entry(
        &self,
        entry: crate::storage::mvcc::wal_manager::WALEntry,
        log: &mut ReplayLog,
    ) -> Result<()> {
        use crate::storage::mvcc::persistence::{deserialize_row_version, IndexMetadata};
        use crate::storage::mvcc::wal_manager::WALOperationType;

        let fail = |e| unreplayable(&entry, e);
        log.changed |= entry.txn_id != crate::storage::mvcc::persistence::DDL_TXN_ID
            || !matches!(
                entry.operation,
                WALOperationType::CreateTable
                    | WALOperationType::CreateIndex
                    | WALOperationType::CreateView
                    | WALOperationType::Commit
            );
        if !matches!(
            entry.operation,
            WALOperationType::Insert
                | WALOperationType::Update
                | WALOperationType::Delete
                | WALOperationType::Commit
                | WALOperationType::Rollback
        ) {
            log.table = None;
        }
        if self.names_no_table(&entry, log) {
            return Ok(());
        }
        match entry.operation {
            WALOperationType::CreateTable => {
                let (schema, table_id, auto_increment, before_volumes) =
                    self.deserialize_schema(&entry.data).map_err(fail)?;
                let table_name = schema.table_name_lower.clone();
                log.settle_renames_to(&table_name);
                // A table that has a store is a checkpoint's catalog copy: its rows stay
                if let Ok(store) = self.get_version_store(&table_name) {
                    // A build from before volumes logs no drop made inside a
                    // transaction; a copy of the next two releases reads the same
                    if log.snapshot_lsn.is_some()
                        && before_volumes
                        && store.committed_row_count() > 0
                    {
                        eprintln!(
                            "Warning: table '{}' holds rows and the log creates it again: \
                             if it was dropped inside a transaction before, the rows it \
                             held then are still in it",
                            table_name
                        );
                    }
                    let mgr = self.segment_managers.read().get(&table_name).cloned();
                    let held = mgr.as_ref().and_then(|mgr| mgr.table_id());
                    // A record from before the table took its id, its files not yet moved
                    let older = table_id.is_none() && mgr.is_some_and(|mgr| mgr.awaits_move());
                    if held != table_id && !older {
                        let id = |id: Option<crate::storage::volume::manifest::TableId>| {
                            id.map_or("none".to_string(), |id| id.to_string())
                        };
                        return Err(fail(Error::internal(format!(
                            "the catalog copy of table '{}' carries id {}, the table has id {}",
                            table_name,
                            id(table_id),
                            id(held)
                        ))));
                    }
                    if let Some(counter) = auto_increment {
                        store.set_auto_increment_counter(counter);
                    }
                    return Ok(());
                }

                // Create the table (version store)
                let version_store = self.empty_version_store(&schema);

                if let Some(counter) = auto_increment {
                    version_store.set_auto_increment_counter(counter);
                }
                if let Some(table_id) = table_id {
                    self.claim_table_files(log, &table_name, table_id);
                }

                {
                    let mut schemas = self.schemas.write();
                    schemas.insert(table_name.clone(), CompactArc::new(schema));
                }
                {
                    let mut stores = self.version_stores.write();
                    stores.insert(table_name, version_store);
                }
            }
            WALOperationType::DropTable => {
                let table_name = entry.table_name.to_lowercase();
                log.settle_renames_to(&table_name);

                // Remove schema, strip FK references from child tables, and remove version store.
                // Must strip FK references before removing schema, same as drop_table_internal.
                {
                    let mut schemas = self.schemas.write();
                    schemas.remove(&table_name);
                    let stores = self.version_stores.read();
                    strip_fk_references(&mut schemas, &stores, &table_name);
                }
                {
                    let mut stores = self.version_stores.write();
                    if let Some(store) = stores.remove(&table_name) {
                        store.close();
                    }
                }
                // The segments are set aside: a later rename to this name
                // takes them back, else they go once the log is read
                if let Some(mgr) = self.segment_managers.write().remove(&table_name) {
                    // A name the open gave moved files leaves them to their own
                    if mgr.table_id().is_some() || mgr.table_name().as_str() == table_name {
                        log.dropped.push((table_name, mgr));
                    }
                }
            }
            WALOperationType::CreateIndex => {
                // Deserialize index metadata
                // Use skip_population=true for deferred single-pass population
                let index_meta = IndexMetadata::deserialize(&entry.data).map_err(fail)?;
                let table_name = entry.table_name.to_lowercase();
                // A table created in a transaction that never committed leaves these
                let Ok(store) = self.get_version_store(&table_name) else {
                    return Ok(());
                };
                // For HNSW indexes, try loading saved graph from snapshot dir.
                // Use the timestamped graph file matching the loaded data snapshot
                // to avoid row_id mismatches on fallback recovery.
                let hnsw_graph_path = if index_meta.index_type == crate::core::IndexType::Hnsw {
                    if let Some(ref pm) = *self.persistence {
                        let dir = pm.path().join("snapshots").join(&table_name);
                        if dir.exists() {
                            // Look up the timestamp of the loaded snapshot
                            let ts = self.snapshot_timestamps.read().get(&table_name).cloned();
                            if let Some(ts) = ts {
                                // Try timestamped file first (new format)
                                let timestamped =
                                    dir.join(format!("hnsw_{}-{}.bin", index_meta.name, ts));
                                if timestamped.exists() {
                                    Some(timestamped)
                                } else {
                                    // Backwards compat: try old non-timestamped format
                                    let old = dir.join(format!("hnsw_{}.bin", index_meta.name));
                                    if old.exists() {
                                        Some(old)
                                    } else {
                                        None
                                    }
                                }
                            } else {
                                // No snapshot loaded (pure WAL replay), try old format
                                let old = dir.join(format!("hnsw_{}.bin", index_meta.name));
                                if old.exists() {
                                    Some(old)
                                } else {
                                    None
                                }
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
                store
                    .create_index_from_metadata_with_graph(
                        &index_meta,
                        true,
                        hnsw_graph_path.as_deref(),
                    )
                    .map_err(fail)?;
                // An explicit identity is kept; a record without one
                // means its own LSN
                store
                    .set_index_identity(&index_meta.name, index_meta.identity.unwrap_or(entry.lsn));
            }
            WALOperationType::DropIndex => {
                // Index name is stored in entry.data as simple string
                let index_name = String::from_utf8(entry.data.clone())
                    .map_err(|e| fail(Error::internal(e.to_string())))?;
                let table_name = entry.table_name.to_lowercase();
                // The index or its table may be gone already
                if let Ok(store) = self.get_version_store(&table_name) {
                    let _ = store.drop_index(&index_name);
                }
            }
            WALOperationType::Insert | WALOperationType::Update => {
                // Deserialize row version and apply to version store.
                let row_version = deserialize_row_version(&entry.data).map_err(fail)?;
                let (_, store, mgr) = self.replay_table(log, &entry.table_name).map_err(fail)?;
                let in_volume = mgr.is_row_id_in_volume(entry.row_id)?;

                if in_volume {
                    // Row exists in a cold volume. Two cases:
                    // 1. Sealed INSERT: original data, already in volume → skip
                    // 2. Post-seal UPDATE: new data supersedes cold → apply + tombstone
                    //
                    // Distinguish by checking if the row_id is already tombstoned.
                    // If tombstoned, a previous WAL entry already marked it as
                    // superseded (UPDATE or DELETE), so this entry is a later
                    // version that should be applied. If not tombstoned, this is
                    // the first (original sealed) INSERT → skip.
                    //
                    // ORDERING INVARIANT: commit_all_tables writes tombstone
                    // DELETE entries BEFORE the corresponding INSERT entries.
                    // This guarantees `already_tombstoned` is true for post-seal
                    // UPDATEs (which are recorded as Insert in the WAL).
                    // The `WALOperationType::Update` arm is a safety net for
                    // any future code path that records with the Update op type.
                    let already_tombstoned = mgr.is_tombstoned(entry.row_id);

                    if already_tombstoned || entry.operation == WALOperationType::Update {
                        // Post-seal change: apply to hot. The hot version
                        // shadows the cold version via skip set (hot_row_ids
                        // in the cumulative skip set at scan time). No tombstone
                        // needed here — the hot version IS the dedup mechanism.
                        store.apply_recovered_version(entry.row_id, row_version);
                    }
                    // else: sealed INSERT, volume has authoritative data → skip
                } else {
                    // Row not in any volume: standard hot insert
                    store.apply_recovered_version(entry.row_id, row_version);
                }
            }
            WALOperationType::Delete => {
                // For deletes, mark the row as deleted in the hot store.
                let (_, store, mgr) = self.replay_table(log, &entry.table_name).map_err(fail)?;
                let in_volume = mgr.is_row_id_in_volume(entry.row_id)?;
                store.mark_deleted(entry.row_id, entry.txn_id);
                // If the deleted row_id lives in a cold segment, add a tombstone
                // so it is excluded from scans and point lookups.
                if in_volume {
                    // Recovery tombstones get commit_seq=0, which is always visible
                    // to all new snapshots (any begin_seq > 0). This is correct:
                    // these tombstones were committed before the restart.
                    mgr.add_tombstones(&[entry.row_id], 0);
                }
            }
            WALOperationType::Commit => {
                // Mark transaction as committed in registry for visibility
                // Use the LSN as the commit sequence number
                self.registry
                    .recover_committed_transaction(entry.txn_id, entry.lsn as i64);
            }
            WALOperationType::Rollback => {
                // Rolled back transactions don't need to be marked as committed
                // Their changes should not be visible
            }
            WALOperationType::AlterTable => {
                // A rename to a name the log dropped before it found the
                // directory free: the files under that name are its own. A
                // table with an id takes the name alone
                if entry.data.first() == Some(&ALTER_RENAME_TABLE) {
                    let new = renamed_to(&entry.data).unwrap_or_default().to_lowercase();
                    let old = entry.table_name.to_lowercase();
                    let by_id = (self.segment_managers.read().get(&old))
                        .is_some_and(|mgr| mgr.table_id().is_some());
                    let named = self.schemas.read().contains_key(&new);
                    if by_id && !named {
                        self.set_aside_older_manager(log, &new);
                    } else if !by_id
                        && let Some(at) = (log.dropped.iter())
                            .position(|(name, mgr)| *name == new && mgr.table_id().is_none())
                    {
                        let (_, mgr) = log.dropped.swap_remove(at);
                        let mut mgrs = self.segment_managers.write();
                        mgrs.entry(new).or_insert(mgr);
                    }
                }
                // Schema modification - replay the ALTER TABLE operation, a
                // text read as the build that logged it read one
                let leap_seconds = !entry
                    .flags
                    .contains(crate::storage::mvcc::wal_manager::WalFlags::NO_LEAP_SECOND);
                self.replayed_leap_seconds
                    .store(leap_seconds, Ordering::Release);
                let replayed = self.replay_alter_table(&entry.data, entry.lsn);
                self.replayed_leap_seconds.store(false, Ordering::Release);
                if let Err(e) = replayed {
                    // A type change left half applied holds rows of two types
                    if entry.data.first() == Some(&ALTER_MODIFY_COLUMN) {
                        return Err(Error::internal(format!(
                            "cannot replay a column type change at LSN {}: {}",
                            entry.lsn, e
                        )));
                    }
                    if entry.data.first() == Some(&ALTER_RENAME_TABLE) {
                        let new = renamed_to(&entry.data).unwrap_or_default().to_lowercase();
                        let old = entry.table_name.to_lowercase();
                        // At the snapshot's LSN the snapshot may hold the table renamed
                        if log.snapshot_lsn != Some(entry.lsn) {
                            log.failed_renames.push((entry.lsn, old, new, e));
                        }
                        return Ok(());
                    }
                    eprintln!("Warning: Failed to replay ALTER TABLE: {}", e);
                }
            }
            WALOperationType::CreateView => {
                // Deserialize view definition and recreate the view
                let view_def = ViewDefinition::deserialize(&entry.data).map_err(fail)?;
                let name_lower = view_def.name.clone();
                let mut views = self.views.write();
                views.insert(name_lower, Arc::new(view_def));
            }
            WALOperationType::DropView => {
                // Remove the view
                let view_name = String::from_utf8(entry.data.clone())
                    .map_err(|e| fail(Error::internal(e.to_string())))?;
                let name_lower = view_name.to_lowercase();
                let mut views = self.views.write();
                views.remove(&name_lower);
            }
            WALOperationType::TruncateTable => {
                // Clear all data from the table
                let table_name = entry.table_name.to_lowercase();
                if let Ok(store) = self.get_version_store(&table_name) {
                    store.truncate_all().map_err(fail)?;
                }
                // Clear segments (truncate removes everything)
                let mgr = self.segment_managers.read().get(&table_name).cloned();
                if let Some(mgr) = &mgr {
                    mgr.clear();
                }
                // Delete standalone volume files from disk: a table with an id
                // from its own directory, another from the directory of the
                // record's name, as the manager under that name may be one the
                // open gave to another table's moved files. A table whose
                // manifest the open did not find keeps them: the open refuses it
                let lost = (mgr.as_ref().and_then(|mgr| mgr.table_id()))
                    .is_some_and(|id| log.lost.contains(&id));
                if let Some(ref pm) = *self.persistence
                    && pm.is_enabled()
                    && !lost
                {
                    let table_dir = (mgr.filter(|mgr| mgr.table_id().is_some()))
                        .and_then(|mgr| mgr.table_dir())
                        .unwrap_or_else(|| pm.path().join("volumes").join(&table_name));
                    let _ = crate::storage::volume::io::delete_all_volumes(&table_dir);
                }
            }
        }

        Ok(())
    }

    /// Whether `entry`, in the log of a database from before volumes, is a
    /// row or a column change of a table the catalog lacks: that build wrote
    /// no record for a table a transaction created, and passed these by
    fn names_no_table(
        &self,
        entry: &crate::storage::mvcc::wal_manager::WALEntry,
        log: &mut ReplayLog,
    ) -> bool {
        use crate::storage::mvcc::wal_manager::WALOperationType::{
            AlterTable, Delete, Insert, Update,
        };
        let renames = entry.data.first() == Some(&ALTER_RENAME_TABLE);
        if log.snapshot_lsn.is_none()
            || !matches!(entry.operation, Insert | Update | Delete | AlterTable)
            || (entry.operation == AlterTable && renames)
            || (log.table.as_ref()).is_some_and(|table| table.0 == entry.table_name)
        {
            return false;
        }
        let table = entry.table_name.to_lowercase();
        if self.schemas.read().contains_key(&table) {
            return false;
        }
        if !log.passed_by.contains(&table) {
            eprintln!(
                "Warning: the log names table '{}' from LSN {} and neither the snapshot nor \
                 the log made it: its records are passed by",
                table, entry.lsn
            );
            log.passed_by.insert(table);
        }
        true
    }

    /// The store and segment manager of the table a data record names, kept
    /// in `log` across the records that name the same table
    fn replay_table<'a>(
        &self,
        log: &'a mut ReplayLog,
        table_name: &str,
    ) -> Result<&'a ReplayTable> {
        let table = match log.table.take() {
            Some(table) if table.0 == table_name => table,
            _ => {
                let lower = table_name.to_lowercase();
                let store = self.get_version_store(&lower)?;
                let mgr = self.get_or_create_segment_manager(&lower);
                (table_name.to_string(), store, mgr)
            }
        };
        Ok(log.table.insert(table))
    }

    /// Gives table `table_name`, created with id `table_id` by the record
    /// replayed, the manager the open loaded from the id's directory; one
    /// the open did not find is noted lost, and the table gets an empty one
    fn claim_table_files(
        &self,
        log: &mut ReplayLog,
        table_name: &str,
        table_id: crate::storage::volume::manifest::TableId,
    ) {
        // A table that took this id and awaits its move has its files under its name
        if (self.segment_managers.read().get(table_name))
            .is_some_and(|mgr| mgr.table_id() == Some(table_id))
        {
            return;
        }
        let mgr = log.unclaimed.remove(&table_id).unwrap_or_else(|| {
            log.lost.insert(table_id);
            let vol_dir = (self.persistence.as_ref().as_ref()).map(|pm| pm.path().join("volumes"));
            Arc::new(crate::storage::volume::manifest::SegmentManager::with_id(
                table_name, table_id, vol_dir,
            ))
        });
        if mgr.table_name().as_str() != table_name {
            mgr.rename(table_name);
        }
        self.set_aside_older_manager(log, table_name);
        self.segment_managers
            .write()
            .insert(table_name.to_string(), mgr);
    }

    /// Sets aside the manager of a table from before ids that `name` holds,
    /// as a table with an id takes the name: a later rename to the name
    /// takes it back, else it goes with the dropped tables once the log is
    /// read. One another name still holds stays with it
    fn set_aside_older_manager(&self, log: &mut ReplayLog, name: &str) {
        let mut mgrs = self.segment_managers.write();
        let Some(older) = (mgrs.get(name))
            .filter(|mgr| mgr.table_id().is_none())
            .cloned()
        else {
            return;
        };
        mgrs.remove(name);
        if !mgrs.values().any(|mgr| Arc::ptr_eq(mgr, &older)) {
            log.dropped.push((name.to_string(), older));
        }
    }

    /// Deserialize a schema from binary format (WAL format), with the table
    /// id its record carries, the id counter a checkpoint's catalog copy
    /// ends with, and whether it ends before the clustering key, as every
    /// record of a build from before that section does
    fn deserialize_schema(
        &self,
        data: &[u8],
    ) -> Result<(
        Schema,
        Option<crate::storage::volume::manifest::TableId>,
        Option<i64>,
        bool,
    )> {
        use crate::core::SchemaColumn;

        if data.len() < 4 {
            return Err(Error::internal("schema data too short"));
        }

        let mut pos = 0;

        // Read table name length
        if pos + 2 > data.len() {
            return Err(Error::internal("invalid schema: missing table name length"));
        }
        let name_len = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
        pos += 2;

        if pos + name_len > data.len() {
            return Err(Error::internal("invalid schema: missing table name"));
        }
        let table_name = String::from_utf8(data[pos..pos + name_len].to_vec())
            .map_err(|e| Error::internal(format!("invalid table name: {}", e)))?;
        pos += name_len;

        // Read column count
        if pos + 2 > data.len() {
            return Err(Error::internal("invalid schema: missing column count"));
        }
        let column_count = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
        pos += 2;

        // Read columns
        let mut columns = Vec::with_capacity(column_count);
        for i in 0..column_count {
            // Column name length
            if pos + 2 > data.len() {
                return Err(Error::internal(
                    "invalid schema: missing column name length",
                ));
            }
            let col_name_len = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
            pos += 2;

            if pos + col_name_len > data.len() {
                return Err(Error::internal("invalid schema: missing column name"));
            }
            let col_name = String::from_utf8(data[pos..pos + col_name_len].to_vec())
                .map_err(|e| Error::internal(format!("invalid column name: {}", e)))?;
            pos += col_name_len;

            // Data type (1 byte, + 2 bytes dimension for Vector)
            if pos >= data.len() {
                return Err(Error::internal("invalid schema: missing data type"));
            }
            let dt_tag = data[pos];
            pos += 1;
            let data_type = DataType::from_u8(dt_tag)
                .ok_or_else(|| Error::internal("invalid schema: unknown data type"))?;
            let mut vector_dimensions: u16 = 0;
            if dt_tag == 7 {
                // Vector type: read 2 bytes for dimension
                if pos + 2 <= data.len() {
                    vector_dimensions = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap());
                    pos += 2;
                }
            }

            // Nullable (1 byte)
            if pos >= data.len() {
                return Err(Error::internal("invalid schema: missing nullable flag"));
            }
            let nullable = data[pos] != 0;
            pos += 1;

            // Primary key (1 byte)
            if pos >= data.len() {
                return Err(Error::internal("invalid schema: missing primary key flag"));
            }
            let primary_key = data[pos] != 0;
            pos += 1;

            // Auto-increment (1 byte) - optional for backwards compatibility
            let auto_increment = if pos < data.len() {
                let val = data[pos] != 0;
                pos += 1;
                val
            } else {
                false
            };

            // Default expression (length-prefixed string) - optional for backwards compatibility
            let default_expr = if pos + 2 <= data.len() {
                let expr_len = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
                pos += 2;
                if expr_len > 0 && pos + expr_len <= data.len() {
                    let expr = String::from_utf8(data[pos..pos + expr_len].to_vec())
                        .map_err(|e| Error::internal(format!("invalid default expr: {}", e)))?;
                    pos += expr_len;
                    Some(expr)
                } else {
                    None
                }
            } else {
                None
            };

            // Check expression (length-prefixed string) - optional for backwards compatibility
            let check_expr = if pos + 2 <= data.len() {
                let expr_len = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
                pos += 2;
                if expr_len > 0 && pos + expr_len <= data.len() {
                    let expr = String::from_utf8(data[pos..pos + expr_len].to_vec())
                        .map_err(|e| Error::internal(format!("invalid check expr: {}", e)))?;
                    pos += expr_len;
                    Some(expr)
                } else {
                    None
                }
            } else {
                None
            };

            let mut col = SchemaColumn::with_constraints(
                i,
                &col_name,
                data_type,
                nullable,
                primary_key,
                auto_increment,
                default_expr,
                check_expr,
            );
            col.vector_dimensions = vector_dimensions;
            columns.push(col);
        }

        // Foreign key constraints (optional for backwards compatibility)
        let mut foreign_keys = Vec::new();
        if pos + 2 <= data.len() {
            let fk_count = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
            pos += 2;
            for _ in 0..fk_count {
                // Once fk_count is declared, truncation mid-constraint is corruption
                if pos + 2 > data.len() {
                    return Err(Error::internal(
                        "corrupted schema: truncated foreign key constraint data",
                    ));
                }
                let col_idx = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
                pos += 2;

                if pos + 2 > data.len() {
                    return Err(Error::internal(
                        "corrupted schema: truncated foreign key constraint data",
                    ));
                }
                let col_name_len =
                    u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
                pos += 2;
                if pos + col_name_len > data.len() {
                    return Err(Error::internal(
                        "corrupted schema: truncated foreign key constraint data",
                    ));
                }
                let col_name = String::from_utf8(data[pos..pos + col_name_len].to_vec())
                    .map_err(|_| Error::internal("corrupted schema: invalid foreign key name"))?;
                pos += col_name_len;

                if pos + 2 > data.len() {
                    return Err(Error::internal(
                        "corrupted schema: truncated foreign key constraint data",
                    ));
                }
                let ref_table_len =
                    u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
                pos += 2;
                if pos + ref_table_len > data.len() {
                    return Err(Error::internal(
                        "corrupted schema: truncated foreign key constraint data",
                    ));
                }
                let ref_table = String::from_utf8(data[pos..pos + ref_table_len].to_vec())
                    .map_err(|_| Error::internal("corrupted schema: invalid foreign key name"))?;
                pos += ref_table_len;

                if pos + 2 > data.len() {
                    return Err(Error::internal(
                        "corrupted schema: truncated foreign key constraint data",
                    ));
                }
                let ref_col_len =
                    u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
                pos += 2;
                if pos + ref_col_len > data.len() {
                    return Err(Error::internal(
                        "corrupted schema: truncated foreign key constraint data",
                    ));
                }
                let ref_col = String::from_utf8(data[pos..pos + ref_col_len].to_vec())
                    .map_err(|_| Error::internal("corrupted schema: invalid foreign key name"))?;
                pos += ref_col_len;

                if pos + 2 > data.len() {
                    return Err(Error::internal(
                        "corrupted schema: truncated foreign key constraint data",
                    ));
                }
                let on_delete = crate::core::ForeignKeyAction::from_u8(data[pos])
                    .unwrap_or(crate::core::ForeignKeyAction::Restrict);
                pos += 1;
                let on_update = crate::core::ForeignKeyAction::from_u8(data[pos])
                    .unwrap_or(crate::core::ForeignKeyAction::Restrict);
                pos += 1;

                foreign_keys.push(crate::core::ForeignKeyConstraint {
                    column_index: col_idx,
                    column_name: col_name,
                    referenced_table: ref_table,
                    referenced_column: ref_col,
                    on_delete,
                    on_update,
                });
            }
        }

        // Default values section (after FK constraints, for backward compatibility).
        // Old WAL entries won't have this; populate_schema_defaults() fills from default_expr.
        if pos + 2 <= data.len() {
            let dv_count = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
            pos += 2;
            for i in 0..dv_count.min(columns.len()) {
                if pos + 2 > data.len() {
                    break;
                }
                let val_len = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
                pos += 2;
                if val_len > 0 && pos + val_len <= data.len() {
                    use super::persistence::deserialize_value;
                    columns[i].default_value = deserialize_value(&data[pos..pos + val_len])
                        .ok()
                        .map(|value| stored_default(value, columns[i].data_type));
                    pos += val_len;
                }
            }
        }

        // Clustering key (absent in schemas written before it existed)
        let older = pos + 2 > data.len();
        let mut cluster_key = Vec::new();
        if pos + 2 <= data.len() {
            let count = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
            pos += 2;
            for _ in 0..count {
                if pos + 2 > data.len() {
                    return Err(Error::internal(
                        "corrupted schema: truncated clustering key",
                    ));
                }
                let column = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
                pos += 2;
                if column >= columns.len() {
                    return Err(Error::internal(
                        "corrupted schema: clustering key names a column past the end",
                    ));
                }
                cluster_key.push(column);
            }
        }

        let table_checks = read_table_checks(data, &mut pos)?;
        let (table_id, auto_increment) = read_catalog_trailer(data.get(pos..).unwrap_or_default())?;

        let mut schema = Schema::with_foreign_keys(&table_name, columns, foreign_keys);
        schema.cluster_key = cluster_key;
        schema.table_checks = table_checks;
        Ok((schema, table_id, auto_increment, older))
    }

    /// Closes the engine (inherent method)
    pub fn close_engine(&self) -> Result<()> {
        self.close_engine_holding(|| ())
    }

    /// Closes the engine, holding what `hold` returns for the steps after
    /// the engine reads closed. A DDL statement in flight finishes first,
    /// and a close beside this one returns once this one is done; nothing
    /// is held from `hold` during either wait
    pub(crate) fn close_engine_holding<G>(&self, hold: impl FnOnce() -> G) -> Result<()> {
        self.refuse_inside_ddl_statement("a close")?;
        let _closing = self.close_serial.lock();
        let began = {
            let _ddl = self.ddl.guard();
            // Use CAS to atomically check and set closed
            self.opened.store(false, Ordering::Release);
            self.open
                .compare_exchange(true, false, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        };
        #[cfg(feature = "test-failpoints")]
        if began {
            crate::test_failpoints::close_began();
        }
        let _held = hold();
        match began {
            true => self.finish_close(),
            false => Ok(()), // Already closed
        }
    }

    /// The rest of a close, once the engine reads closed
    fn finish_close(&self) -> Result<()> {
        // Stop the cleanup thread first (before stopping transactions)
        {
            let mut cleanup_handle = self.cleanup_handle.lock();
            if let Some(mut handle) = cleanup_handle.take() {
                handle.stop();
            }
        }

        // Stop accepting new transactions
        self.registry.stop_accepting_transactions();
        // The first failure is returned once every step below has run: the
        // engine is closed already, so a second close would not finish them
        let mut first_error: Option<Error> = None;

        // Run a final checkpoint to seal ALL remaining hot rows into volumes.
        // Use force_seal=true to bypass thresholds — on close, we want all data
        // in volumes so startup is fast and doesn't depend on WAL replay.
        // Skipped when checkpoint_on_close is false (crash simulation in tests).
        let checkpoint_on_close = self.config.read().persistence.checkpoint_on_close;
        if checkpoint_on_close
            && let Some(ref pm) = *self.persistence
            && pm.is_enabled()
            && !self.files_settled(pm)
        {
            // Retry checkpoint until all hot buffers are empty.
            // After stop_accepting_transactions(), no new writes can start,
            // but in-flight commits may still add rows between seal passes.
            // Retry ensures WAL truncation happens and startup is fast.
            for attempt in 0..5 {
                if let Err(e) = self.checkpoint_cycle_inner(true) {
                    first_error.get_or_insert(e);
                    break;
                }
                let all_empty = self
                    .version_stores
                    .read()
                    .values()
                    .all(|s| s.committed_row_count() == 0);
                if all_empty {
                    break;
                }
                if attempt < 4 {
                    #[allow(clippy::disallowed_methods)]
                    // persistence only: never in a browser
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
            }
            if let Err(e) = self.compact_after_checkpoint_forced() {
                first_error.get_or_insert(e);
            }
        } // checkpoint_on_close

        // Wait for any background compaction to finish before releasing
        // resources. Without this, a detached compaction thread could still
        // be rewriting manifests and deleting volume files after close returns.
        while self.compaction_running.load(Ordering::Acquire) {
            #[allow(clippy::disallowed_methods)]
            // only a background thread holds it; wasm32 has none
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        // No backfill starts from here, and one running stops at its next
        // volume; its files are this engine's until it has
        self.closing.store(true, Ordering::Release);
        while self.backfill_running.load(Ordering::Acquire) {
            #[allow(clippy::disallowed_methods)]
            // only a background thread holds it; wasm32 has none
            std::thread::sleep(std::time::Duration::from_millis(10));
        }

        // Close all version stores
        let stores = self.version_stores.read();
        for store in stores.values() {
            store.close();
        }
        drop(stores);

        // Stop persistence manager
        if let Some(ref pm) = *self.persistence
            && pm.is_enabled()
            && let Err(e) = pm.stop()
        {
            first_error.get_or_insert(e);
        }

        // Release file lock (drops the lock, allowing other processes to access)
        {
            let mut file_lock = self.file_lock.lock();
            *file_lock = None;
        }

        first_error.map_or(Ok(()), Err)
    }

    /// Returns whether the engine is open
    pub fn is_open(&self) -> bool {
        self.open.load(Ordering::Acquire)
    }

    /// Every listed volume file read and checked for PRAGMA VERIFY, by table
    /// name and segment id; the segment managers' locks are let go before
    /// the first read
    pub fn verify_volumes(&self) -> Vec<(String, u64, crate::storage::volume::io::VolumeCheck)> {
        let targets: Vec<(String, Option<String>, Vec<_>)> = {
            let mgrs = self.segment_managers.read();
            let mut tables: Vec<(String, Option<String>, Vec<_>)> = mgrs
                .iter()
                .map(|(name, mgr)| (name.clone(), mgr.unsettled_reason(), mgr.verify_targets()))
                .collect();
            tables.sort_by(|a, b| a.0.cmp(&b.0));
            tables
        };
        use crate::storage::volume::io::VolumeCheck;
        let mut checks = Vec::new();
        for (table, unsettled, files) in targets {
            for (segment_id, file, recorded) in files {
                let check =
                    crate::storage::volume::io::verify_volume_file(&file, recorded.as_ref());
                // The files checked may not be the ones the manifest on disk lists
                let check = match (check, &unsettled) {
                    (VolumeCheck::Verified { .. }, Some(reason)) => {
                        VolumeCheck::Failed(reason.clone())
                    }
                    (check, _) => check,
                };
                checks.push((table.clone(), segment_id, check));
            }
        }
        checks
    }

    /// Per-table, per-volume statistics for PRAGMA VOLUME_STATS.
    /// Returns (table_name, segment_id, tier, row_count, memory_bytes, idle_cycles, tombstones).
    pub fn volume_stats(&self) -> Vec<(String, u64, &'static str, usize, usize, u64, usize)> {
        let mgrs = self.segment_managers.read();
        let mut result = Vec::new();
        let mut table_names: Vec<&String> = mgrs.keys().collect();
        table_names.sort();
        for table_name in table_names {
            if let Some(mgr) = mgrs.get(table_name) {
                let tombstone_count = mgr.tombstone_count();
                for (seg_id, tier, row_count, mem, idle) in mgr.volume_stats() {
                    result.push((
                        table_name.clone(),
                        seg_id,
                        tier,
                        row_count,
                        mem,
                        idle,
                        tombstone_count,
                    ));
                }
            }
        }
        result
    }

    /// Returns a copy of the configuration
    pub fn config(&self) -> Config {
        self.config.read().clone()
    }

    /// Updates the engine configuration
    pub fn update_engine_config(&self, config: Config) -> Result<()> {
        let current = self.config.read();
        if config.path != current.path {
            return Err(Error::internal("cannot change database path after opening"));
        }
        drop(current);

        self.hot_limits
            .max_rows
            .store(config.persistence.hot_max_rows, Ordering::Relaxed);
        self.hot_limits
            .max_bytes
            .store(config.persistence.hot_max_bytes, Ordering::Relaxed);
        *self.config.write() = config;
        Ok(())
    }

    /// Per-table memory figures for PRAGMA MEMORY_STATS, plus a final `*`
    /// row with the totals and the number of commits that waited for a seal.
    pub fn memory_stats(&self) -> Vec<MemoryStat> {
        let mut volume_bytes: KeyMap<String, usize> = KeyMap::default();
        for (table, _, _, _, mem, _, _) in self.volume_stats() {
            *volume_bytes.entry(table).or_default() += mem;
        }
        let stores: Vec<(String, Arc<VersionStore>)> = {
            let stores = self.version_stores.read();
            let mut names: Vec<&String> = stores.keys().collect();
            names.sort();
            names
                .into_iter()
                .filter_map(|name| stores.get(name).map(|s| (name.clone(), Arc::clone(s))))
                .collect()
        };
        let mut result = Vec::with_capacity(stores.len() + 1);
        let mut total = MemoryStat {
            table_name: "*".to_string(),
            admission_waits: self.hot_limits.admission_waits.load(Ordering::Relaxed),
            ..Default::default()
        };
        for (name, store) in stores {
            let (arena_slots, arena_capacity_bytes) = store.arena_footprint();
            let stat = MemoryStat {
                hot_rows: store.committed_row_count(),
                hot_bytes: store.hot_bytes(),
                arena_slots,
                arena_capacity_bytes,
                chain_entries: store.chain_entries(),
                volume_bytes: volume_bytes.remove(&name).unwrap_or(0),
                table_name: name,
                admission_waits: 0,
            };
            total.hot_rows += stat.hot_rows;
            total.hot_bytes += stat.hot_bytes;
            total.arena_slots += stat.arena_slots;
            total.arena_capacity_bytes += stat.arena_capacity_bytes;
            total.chain_entries += stat.chain_entries;
            total.volume_bytes += stat.volume_bytes;
            result.push(stat);
        }
        total.volume_bytes += volume_bytes.values().sum::<usize>();
        result.push(total);
        result
    }

    /// Returns the transaction registry
    pub fn registry(&self) -> Arc<TransactionRegistry> {
        Arc::clone(&self.registry)
    }

    /// The registry, borrowed: a statement's view is taken through it
    pub(crate) fn registry_ref(&self) -> &Arc<TransactionRegistry> {
        &self.registry
    }

    /// The transactions holding an entry in the store cache
    #[cfg(feature = "test-failpoints")]
    pub fn txn_store_entries(&self) -> usize {
        self.txn_version_stores.read().len()
    }

    /// Whether a table could be created or dropped now: no one holds the
    /// table map
    #[cfg(feature = "test-failpoints")]
    pub fn table_map_free_for_test(&self) -> bool {
        self.version_stores.try_write().is_some()
    }

    /// Replay an ALTER TABLE operation from WAL
    fn replay_alter_table(&self, data: &[u8], lsn: u64) -> Result<()> {
        if data.is_empty() {
            return Err(Error::internal("empty ALTER TABLE data"));
        }

        let op_type = data[0];
        let mut pos = 1;

        // Read table name
        if pos + 2 > data.len() {
            return Err(Error::internal(
                "invalid ALTER TABLE data: missing table name length",
            ));
        }
        let table_name_len = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
        pos += 2;

        if pos + table_name_len > data.len() {
            return Err(Error::internal(
                "invalid ALTER TABLE data: missing table name",
            ));
        }
        let table_name = String::from_utf8(data[pos..pos + table_name_len].to_vec())
            .map_err(|e| Error::internal(format!("invalid table name: {}", e)))?;
        pos += table_name_len;

        match op_type {
            1 => {
                // AddColumn
                // Read column name
                if pos + 2 > data.len() {
                    return Err(Error::internal(
                        "invalid AddColumn data: missing column name length",
                    ));
                }
                let col_name_len =
                    u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
                pos += 2;

                if pos + col_name_len > data.len() {
                    return Err(Error::internal(
                        "invalid AddColumn data: missing column name",
                    ));
                }
                let column_name = String::from_utf8(data[pos..pos + col_name_len].to_vec())
                    .map_err(|e| Error::internal(format!("invalid column name: {}", e)))?;
                pos += col_name_len;

                // Read data type (1 byte, + 2 bytes dimension for Vector)
                if pos >= data.len() {
                    return Err(Error::internal("invalid AddColumn data: missing data type"));
                }
                let dt_tag = data[pos];
                let data_type = DataType::from_u8(dt_tag)
                    .ok_or_else(|| Error::internal("invalid data type byte"))?;
                pos += 1;
                let mut vector_dimensions: u16 = 0;
                if data_type == DataType::Vector && pos + 2 <= data.len() {
                    vector_dimensions = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap());
                    pos += 2;
                }

                // Read nullable
                if pos >= data.len() {
                    return Err(Error::internal("invalid AddColumn data: missing nullable"));
                }
                // The second bit: its build keeps where the column began
                let (nullable, born) = (data[pos] & 1 != 0, data[pos] & 2 != 0);
                pos += 1;

                // Read default expression
                let default_expr = if pos + 2 <= data.len() {
                    let expr_len =
                        u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
                    pos += 2;
                    if expr_len > 0 && pos + expr_len <= data.len() {
                        let expr = String::from_utf8(data[pos..pos + expr_len].to_vec())
                            .map_err(|e| Error::internal(format!("invalid default expr: {}", e)))?;
                        pos += expr_len;
                        Some(expr)
                    } else {
                        None
                    }
                } else {
                    None
                };

                // The default the existing rows took, in a record that carries it
                let default_bytes = data
                    .get(pos..pos + 2)
                    .map(|len| u16::from_le_bytes([len[0], len[1]]) as usize)
                    .and_then(|len| data.get(pos + 2..pos + 2 + len));
                let default_value = default_bytes
                    .filter(|bytes| !bytes.is_empty())
                    .and_then(|bytes| super::persistence::deserialize_value(bytes).ok());
                pos += default_bytes.map_or(0, |bytes| 2 + bytes.len());

                // The column's CHECK, in a record that carries one
                let check_expr = data
                    .get(pos..pos + 4)
                    .map(|len| u32::from_le_bytes([len[0], len[1], len[2], len[3]]) as usize)
                    .and_then(|len| data.get(pos + 4..pos + 4 + len))
                    .map(|bytes| {
                        String::from_utf8(bytes.to_vec())
                            .map_err(|e| Error::internal(format!("invalid check expr: {e}")))
                    })
                    .transpose()?;

                // Apply the ADD COLUMN using engine method
                self.create_column_with_default(
                    &table_name,
                    &column_name,
                    data_type,
                    nullable,
                    (default_expr, default_value, check_expr),
                    vector_dimensions,
                )?;
                let mgr = (self.segment_managers.read())
                    .get(table_name.to_lowercase().as_str())
                    .cloned();
                if let Some(mgr) = mgr.filter(|mgr| born && lsn > mgr.ddl_recorded_lsn()) {
                    let version = self.ddl.schema_epoch.load(Ordering::Acquire);
                    mgr.record_column_add(&column_name, version, Some(lsn));
                }
            }
            2 => {
                // DropColumn
                // Read column name
                if pos + 2 > data.len() {
                    return Err(Error::internal(
                        "invalid DropColumn data: missing column name length",
                    ));
                }
                let col_name_len =
                    u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
                pos += 2;

                if pos + col_name_len > data.len() {
                    return Err(Error::internal(
                        "invalid DropColumn data: missing column name",
                    ));
                }
                let column_name = String::from_utf8(data[pos..pos + col_name_len].to_vec())
                    .map_err(|e| Error::internal(format!("invalid column name: {}", e)))?;

                // Apply the DROP COLUMN using engine method
                self.drop_column_from_log(&table_name, &column_name, lsn)?;
            }
            3 => {
                // RenameColumn
                // Read old column name
                if pos + 2 > data.len() {
                    return Err(Error::internal(
                        "invalid RenameColumn data: missing old name length",
                    ));
                }
                let old_name_len =
                    u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
                pos += 2;

                if pos + old_name_len > data.len() {
                    return Err(Error::internal(
                        "invalid RenameColumn data: missing old name",
                    ));
                }
                let old_name = String::from_utf8(data[pos..pos + old_name_len].to_vec())
                    .map_err(|e| Error::internal(format!("invalid old column name: {}", e)))?;
                pos += old_name_len;

                // Read new column name
                if pos + 2 > data.len() {
                    return Err(Error::internal(
                        "invalid RenameColumn data: missing new name length",
                    ));
                }
                let new_name_len =
                    u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
                pos += 2;

                if pos + new_name_len > data.len() {
                    return Err(Error::internal(
                        "invalid RenameColumn data: missing new name",
                    ));
                }
                let new_name = String::from_utf8(data[pos..pos + new_name_len].to_vec())
                    .map_err(|e| Error::internal(format!("invalid new column name: {}", e)))?;

                // Apply the RENAME COLUMN using engine method
                self.rename_column_from_log(&table_name, &old_name, &new_name, lsn)?;
            }
            ALTER_MODIFY_COLUMN => {
                // Read column name
                if pos + 2 > data.len() {
                    return Err(Error::internal(
                        "invalid ModifyColumn data: missing column name length",
                    ));
                }
                let col_name_len =
                    u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
                pos += 2;

                if pos + col_name_len > data.len() {
                    return Err(Error::internal(
                        "invalid ModifyColumn data: missing column name",
                    ));
                }
                let column_name = String::from_utf8(data[pos..pos + col_name_len].to_vec())
                    .map_err(|e| Error::internal(format!("invalid column name: {}", e)))?;
                pos += col_name_len;

                // Read data type (1 byte, + 2 bytes dimension for Vector)
                if pos >= data.len() {
                    return Err(Error::internal(
                        "invalid ModifyColumn data: missing data type",
                    ));
                }
                let data_type = DataType::from_u8(data[pos])
                    .ok_or_else(|| Error::internal("invalid data type byte"))?;
                pos += 1;
                let mut vector_dimensions: u16 = 0;
                if data_type == DataType::Vector && pos + 2 <= data.len() {
                    vector_dimensions = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap());
                    pos += 2;
                }

                // Read nullable
                if pos >= data.len() {
                    return Err(Error::internal(
                        "invalid ModifyColumn data: missing nullable",
                    ));
                }
                let nullable = data[pos] != 0;
                pos += 1;
                // A record of a change that took a DEFAULT or a CHECK ends
                // with which it took, then each one's length and text
                let taken = data.get(pos).copied().unwrap_or(0);
                pos += 1;
                let mut text = |is_taken: bool| -> Result<Option<String>> {
                    if !is_taken {
                        return Ok(None);
                    }
                    let truncated = || Error::internal("invalid ModifyColumn data: truncated");
                    let length = data.get(pos..pos + 4).ok_or_else(truncated)?;
                    let length = u32::from_le_bytes(length.try_into().unwrap()) as usize;
                    let bytes = data.get(pos + 4..pos + 4 + length).ok_or_else(truncated)?;
                    pos += 4 + length;
                    String::from_utf8(bytes.to_vec())
                        .map(Some)
                        .map_err(|e| Error::internal(format!("invalid ModifyColumn text: {e}")))
                };
                let default = text(taken & 1 != 0)?;
                let check = text(taken & 2 != 0)?;

                self.apply_column_change(&ColumnTypeChange {
                    table: &table_name,
                    column: &column_name,
                    data_type,
                    nullable,
                    vector_dimensions,
                    default: default.as_deref(),
                    check: check.as_deref(),
                    judge: None,
                })?;
            }
            ALTER_RENAME_TABLE => {
                // The table_name read above is the old name
                let new_table_name = renamed_to(data)
                    .ok_or_else(|| Error::internal("invalid RenameTable data: missing new name"))?;

                // Apply the RENAME TABLE using engine method
                self.rename_table(&table_name, &new_table_name)?;
            }
            6 => {
                // ClusterBy: count (u16) then column indices (u16 each)
                if pos + 2 > data.len() {
                    return Err(Error::internal(
                        "invalid ALTER TABLE data: missing CLUSTER BY column count",
                    ));
                }
                let count = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
                pos += 2;
                let mut key = Vec::with_capacity(count);
                for _ in 0..count {
                    if pos + 2 > data.len() {
                        return Err(Error::internal(
                            "invalid ALTER TABLE data: truncated CLUSTER BY columns",
                        ));
                    }
                    key.push(u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize);
                    pos += 2;
                }
                self.set_cluster_key(&table_name, key)?;
            }
            ALTER_AUTO_INCREMENT | ALTER_AUTO_INCREMENT_SET => {
                let value = data
                    .get(pos..pos + 8)
                    .and_then(|bytes| bytes.try_into().ok())
                    .map(i64::from_le_bytes)
                    .ok_or_else(|| {
                        Error::internal("invalid ALTER TABLE data: missing AUTO_INCREMENT value")
                    })?;
                let store = self.get_version_store(&table_name)?;
                if op_type == ALTER_AUTO_INCREMENT {
                    store.set_auto_increment_counter(value.saturating_sub(1));
                } else {
                    // No transaction is open in replay to hold a row back
                    let largest = self.largest_row_id(&table_name, &store)?;
                    store.store_auto_increment_counter(value.max(largest));
                }
            }
            _ => {
                return Err(Error::internal(format!(
                    "unknown ALTER TABLE operation type: {}",
                    op_type
                )));
            }
        }

        Ok(())
    }

    /// Check if we should skip WAL writes (during recovery replay)
    fn should_skip_wal(&self) -> bool {
        self.loading_from_disk.load(Ordering::Acquire)
    }

    /// Record a DDL operation to WAL
    fn record_ddl(&self, table_name: &str, op: WALOperationType, schema_data: &[u8]) -> Result<()> {
        self.record_ddl_lsn(table_name, op, schema_data).map(|_| ())
    }

    /// Record a DDL operation to WAL and say where: the record's LSN, or
    /// None when nothing was written (loading from disk, no persistence)
    fn record_ddl_lsn(
        &self,
        table_name: &str,
        op: WALOperationType,
        schema_data: &[u8],
    ) -> Result<Option<u64>> {
        if self.should_skip_wal() {
            return Ok(None);
        }
        if let Some(ref pm) = *self.persistence
            && pm.is_enabled()
        {
            return pm.record_ddl_operation(table_name, op, schema_data);
        }
        Ok(None)
    }

    /// Serialize a schema to binary format for WAL
    pub fn serialize_schema(schema: &Schema) -> Vec<u8> {
        let mut buf = Vec::new();

        // Table name
        buf.extend_from_slice(&(schema.table_name.len() as u16).to_le_bytes());
        buf.extend_from_slice(schema.table_name.as_bytes());

        // Column count
        buf.extend_from_slice(&(schema.columns.len() as u16).to_le_bytes());

        // Columns
        for col in &schema.columns {
            // Column name
            buf.extend_from_slice(&(col.name.len() as u16).to_le_bytes());
            buf.extend_from_slice(col.name.as_bytes());

            // Data type (1 byte, + 2 bytes dimension for Vector)
            buf.push(col.data_type.as_u8());
            if col.data_type == DataType::Vector {
                buf.extend_from_slice(&col.vector_dimensions.to_le_bytes());
            }

            // Nullable (1 byte)
            buf.push(if col.nullable { 1 } else { 0 });

            // Primary key (1 byte)
            buf.push(if col.primary_key { 1 } else { 0 });

            // Auto-increment (1 byte)
            buf.push(if col.auto_increment { 1 } else { 0 });

            // Default expression (length-prefixed string, 0 length if None)
            if let Some(ref default_expr) = col.default_expr {
                buf.extend_from_slice(&(default_expr.len() as u16).to_le_bytes());
                buf.extend_from_slice(default_expr.as_bytes());
            } else {
                buf.extend_from_slice(&0u16.to_le_bytes());
            }

            // Check expression (length-prefixed string, 0 length if None)
            if let Some(ref check_expr) = col.check_expr {
                buf.extend_from_slice(&(check_expr.len() as u16).to_le_bytes());
                buf.extend_from_slice(check_expr.as_bytes());
            } else {
                buf.extend_from_slice(&0u16.to_le_bytes());
            }
        }

        // Foreign key constraints
        buf.extend_from_slice(&(schema.foreign_keys.len() as u16).to_le_bytes());
        for fk in &schema.foreign_keys {
            buf.extend_from_slice(&(fk.column_index as u16).to_le_bytes());
            buf.extend_from_slice(&(fk.column_name.len() as u16).to_le_bytes());
            buf.extend_from_slice(fk.column_name.as_bytes());
            buf.extend_from_slice(&(fk.referenced_table.len() as u16).to_le_bytes());
            buf.extend_from_slice(fk.referenced_table.as_bytes());
            buf.extend_from_slice(&(fk.referenced_column.len() as u16).to_le_bytes());
            buf.extend_from_slice(fk.referenced_column.as_bytes());
            buf.push(fk.on_delete.as_u8());
            buf.push(fk.on_update.as_u8());
        }

        // Default values section (after FK constraints for backward compatibility).
        // Old WAL readers stop after FKs; new readers detect this section by
        // checking if data remains.
        {
            use super::persistence::serialize_value;
            buf.extend_from_slice(&(schema.columns.len() as u16).to_le_bytes());
            for col in &schema.columns {
                if let Some(ref default_value) = col.default_value {
                    match serialize_value(default_value) {
                        Ok(val_bytes) => {
                            buf.extend_from_slice(&(val_bytes.len() as u16).to_le_bytes());
                            buf.extend_from_slice(&val_bytes);
                        }
                        _ => {
                            buf.extend_from_slice(&0u16.to_le_bytes());
                        }
                    }
                } else {
                    buf.extend_from_slice(&0u16.to_le_bytes());
                }
            }
        }

        // Clustering key (after the defaults; a reader without it stops there)
        buf.extend_from_slice(&(schema.cluster_key.len() as u16).to_le_bytes());
        for &column in &schema.cluster_key {
            buf.extend_from_slice(&(column as u16).to_le_bytes());
        }

        // Table CHECK constraints (after the clustering key; a reader without them stops there)
        write_table_checks(&mut buf, &schema.table_checks);

        buf
    }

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

    /// Find all FK constraints in other tables that reference the given parent table.
    /// Uses a cached reverse mapping that is rebuilt only when schema_epoch changes.
    /// Returns Arc-wrapped Vec for zero-copy sharing (ref-count bump only).
    /// Zero cost for databases without FK constraints.
    pub fn find_referencing_fks(
        &self,
        parent_table: &str,
    ) -> Arc<Vec<(String, ForeignKeyConstraint)>> {
        static EMPTY: std::sync::LazyLock<Arc<Vec<(String, ForeignKeyConstraint)>>> =
            std::sync::LazyLock::new(|| Arc::new(Vec::new()));

        let current_epoch = self.ddl.schema_epoch.load(Ordering::Acquire);
        // The map is keyed by the lower case names the keys store
        let parent_table = to_lowercase_cow(parent_table);
        let parent_table = parent_table.as_ref();

        // Fast path: check if cache is valid (read lock only)
        {
            let cache = self.fk_reverse_cache.read();
            if cache.0 == current_epoch {
                return cache
                    .1
                    .get(parent_table)
                    .cloned()
                    .unwrap_or_else(|| Arc::clone(&EMPTY));
            }
        }

        // Cache miss: rebuild under write lock
        let mut cache = self.fk_reverse_cache.write();
        // Double-check after acquiring write lock (another thread may have rebuilt)
        if cache.0 == current_epoch {
            return cache
                .1
                .get(parent_table)
                .cloned()
                .unwrap_or_else(|| Arc::clone(&EMPTY));
        }

        // Rebuild the full reverse mapping
        let schemas = self.schemas.read();
        let mut map: StringMap<Vec<(String, ForeignKeyConstraint)>> = StringMap::default();
        for schema in schemas.values() {
            for fk in &schema.foreign_keys {
                map.entry(fk.referenced_table.clone())
                    .or_default()
                    .push((schema.table_name_lower.clone(), fk.clone()));
            }
        }
        // Wrap each Vec in Arc before storing in cache
        let arc_map: StringMap<Arc<Vec<(String, ForeignKeyConstraint)>>> =
            map.into_iter().map(|(k, v)| (k, Arc::new(v))).collect();
        *cache = (current_epoch, arc_map);

        cache
            .1
            .get(parent_table)
            .cloned()
            .unwrap_or_else(|| Arc::clone(&EMPTY))
    }

    /// Creates a new table
    pub fn create_table(&self, schema: Schema) -> Result<Schema> {
        self.create_table_with_indexes(schema, &[])
    }

    /// Creates a new table with `indexes`; when one fails no table is made
    /// and nothing is written to the WAL
    pub fn create_table_with_indexes(
        &self,
        schema: Schema,
        indexes: &[NewIndex],
    ) -> Result<Schema> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }

        let table_name = schema.table_name_lower.clone();

        // Validate schema before acquiring locks
        self.validate_schema(&schema)?;

        let version_store = new_table_store(&schema, &self.registry, indexes, &self.persistence)?;

        // Prepare WAL data before locks (avoids holding lock during serialization)
        let mut schema_data = Self::serialize_schema(&schema);
        if self.schemas.read().contains_key(&table_name) {
            return Err(Error::TableAlreadyExists(table_name.to_string()));
        }
        let mgr = create_table_files(&self.persistence, &table_name)?;
        write_catalog_trailer(
            &mut schema_data,
            mgr.as_ref().and_then(|m| m.table_id()),
            None,
        );

        // Atomically check-and-insert under write lock to prevent TOCTOU race
        let return_schema = schema.clone();
        {
            let mut schemas = self.schemas.write();
            if schemas.contains_key(&table_name) {
                drop(schemas);
                let _ = remove_dropped_table_files(&self.persistence, &table_name, mgr.as_deref());
                return Err(Error::TableAlreadyExists(table_name.to_string()));
            }
            if let Some(mgr) = mgr {
                version_store.bind_raw_seal_fence(&mgr);
                self.segment_managers
                    .write()
                    .insert(table_name.clone(), mgr);
            }
            schemas.insert(table_name.clone(), CompactArc::new(schema));
        }
        {
            let mut stores = self.version_stores.write();
            stores.insert(table_name, version_store);
        }

        // Record DDL to WAL only after successful insertion
        self.record_ddl(
            &return_schema.table_name,
            WALOperationType::CreateTable,
            &schema_data,
        )?;
        self.record_table_indexes(&return_schema.table_name, indexes)?;

        // Increment schema epoch for cache invalidation
        self.ddl.changed_table(
            &self.schemas.read(),
            &return_schema.table_name.to_lowercase(),
        );

        Ok(return_schema)
    }

    /// Writes the CreateIndex records of `indexes`, built with new table
    /// `table_name`, of the type each was built as
    pub(crate) fn record_table_indexes(
        &self,
        table_name: &str,
        indexes: &[NewIndex],
    ) -> Result<()> {
        if indexes.is_empty() {
            return Ok(());
        }
        let store = self.get_version_store(table_name)?;
        for index in indexes {
            let index_type = store
                .get_index(&index.name)
                .map_or(crate::core::IndexType::BTree, |built| built.index_type());
            self.record_create_index(
                table_name,
                &index.name,
                &index.columns,
                index.unique,
                index_type,
                None,
                None,
                None,
                None,
            )?;
        }
        Ok(())
    }

    /// Drops a table
    pub fn drop_table_internal(&self, name: &str) -> Result<()> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }
        let dropped = to_lowercase_cow(name);
        check_name_changeable(
            &self.schemas.read(),
            &self.segment_managers.read(),
            dropped.as_ref(),
        )?;
        // A view taken before the rows go, or while they go, is overtaken
        let _destruction = self.registry.begin_destruction();

        let table_name = name.to_lowercase();

        // Atomically remove schema AND strip FK references under single write lock.
        // This prevents a race where find_referencing_fks reads stale state between
        // schema removal and FK stripping.
        let mut neighbors = {
            let mut schemas = self.schemas.write();
            if !schemas.contains_key(&table_name) {
                return Err(Error::TableNotFound(table_name.to_string()));
            }
            let removed = schemas.remove(&table_name);
            let neighbors = fk_neighbors(&schemas, removed.as_deref(), &table_name);

            // Strip FK constraints from child tables that referenced the dropped table.
            // Done under the same schemas write lock for atomicity.
            let version_stores = self.version_stores.read();
            strip_fk_references(&mut schemas, &version_stores, &table_name);
            neighbors
        };

        // Close and remove version store
        {
            let mut stores = self.version_stores.write();
            if let Some(store) = stores.remove(&table_name) {
                store.close();
            }
        }

        // WAL FIRST: record the drop before deleting segment files.
        // If crash happens after WAL but before file deletion, WAL replay
        // will re-execute the drop. Orphan files are harmless.
        self.record_ddl(name, WALOperationType::DropTable, &[])?;

        // Clear in-memory segment state
        let mgr = self.segment_managers.read().get(&table_name).cloned();
        if let Some(mgr) = &mgr {
            mgr.clear();
            mgr.persist()?;
        }
        self.segment_managers.write().remove(&table_name);
        remove_dropped_table_files(&self.persistence, &table_name, mgr.as_deref())?;

        // Increment schema epoch for cache invalidation
        neighbors.push(table_name);
        self.ddl
            .changed(&neighbors.iter().map(String::as_str).collect::<Vec<_>>());

        Ok(())
    }

    /// Gets a version store for a table
    pub fn get_version_store(&self, name: &str) -> Result<Arc<VersionStore>> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }

        let table_name = to_lowercase_cow(name);

        let stores = self.version_stores.read();
        stores
            .get(table_name.as_ref())
            .cloned()
            .ok_or_else(|| Error::TableNotFound(table_name.as_ref().to_string()))
    }

    /// About how many committed rows table `name` holds, hot and sealed,
    /// read without a transaction or a table; None for a table it does not hold
    pub(crate) fn row_count_hint(&self, name: &str) -> Option<usize> {
        let store = self.get_version_store(name).ok()?;
        Some(self.rows_with_volumes(name, &store)?.0)
    }

    /// `row_count_hint` of table `name`, whose hot rows `store` holds, with
    /// the volumes it has sealed when it has any
    pub(crate) fn rows_with_volumes(
        &self,
        name: &str,
        store: &VersionStore,
    ) -> Option<(
        usize,
        Option<Arc<crate::storage::volume::manifest::SegmentManager>>,
    )> {
        let hot = store.committed_row_count();
        let sealed = self.segment_managers.read().get(name).cloned();
        Some(match sealed.filter(|mgr| mgr.has_segments()) {
            Some(mgr) => (
                mgr.total_row_count() + hot.saturating_sub(mgr.seal_overlap()),
                Some(mgr),
            ),
            None => (hot, None),
        })
    }

    /// Whether the volumes of `table_name` still map once `column_name` is
    /// added to `schema`; WAL replay leaves the check to the open
    fn check_added_column(
        &self,
        table_name: &str,
        schema: &Schema,
        column_name: &str,
        data_type: DataType,
        nullable: bool,
    ) -> Result<()> {
        if self.loading_from_disk.load(Ordering::Acquire) {
            return Ok(());
        }
        let mut added = Schema::clone(schema);
        added.add_column(crate::core::SchemaColumn::new(
            schema.columns.len(),
            column_name,
            data_type,
            nullable,
            false,
        ))?;
        self.check_column_change(table_name, &added, ColumnEvent::Added(column_name))
    }

    /// Creates a column in a table with an optional default expression, the
    /// value the existing rows take, read from the expression when absent,
    /// and an optional CHECK
    pub fn create_column_with_default(
        &self,
        table_name: &str,
        column_name: &str,
        data_type: DataType,
        nullable: bool,
        (default_expr, default_value, check_expr): (Option<String>, Option<Value>, Option<String>),
        vector_dimensions: u16,
    ) -> Result<()> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }

        let table_name_lower = table_name.to_lowercase();
        let mut change = self.begin_column_change(table_name)?;

        // Validate under read lock first
        {
            let schemas = self.schemas.read();
            let schema_arc = schemas
                .get(&table_name_lower)
                .ok_or_else(|| Error::TableNotFound(table_name_lower.to_string()))?;
            if schema_arc.has_column(column_name) {
                return Err(Error::DuplicateColumn);
            }
            self.check_added_column(
                &table_name_lower,
                schema_arc,
                column_name,
                data_type,
                nullable,
            )?;
        }

        // Update version store schema first (source of truth) — if this fails,
        // engine schema is still consistent
        {
            let stores = self.version_stores.read();
            if let Some(store) = stores.get(&table_name_lower) {
                let mut col = crate::core::SchemaColumn::new(
                    store.schema().columns.len(),
                    column_name,
                    data_type,
                    nullable,
                    false,
                );
                // The rows the column is added to take its default now; a
                // record that carries none has its text read as its build did
                let leap_seconds = self.replayed_leap_seconds.load(Ordering::Acquire);
                col.default_value = default_value.or_else(|| {
                    default_expr.as_deref().and_then(|expr| {
                        default_of_text(expr, column_name, data_type, leap_seconds)
                    })
                });
                // A change the log replays was taken when it was made; one
                // made now gives the rows what a write of it would store
                if let (false, Some(Value::Timestamp(t))) = (
                    self.loading_from_disk.load(Ordering::Acquire),
                    &mut col.default_value,
                ) {
                    use crate::core::value::{timestamp_in_range, without_leap_second};
                    *t = timestamp_in_range(without_leap_second(*t))?;
                }
                col.default_expr = default_expr;
                col.check_expr = check_expr;
                col.vector_dimensions = vector_dimensions;
                self.check_added_default(&col)?;
                store.add_column(col)?;
                store.lay_out_rows();
            }
        }
        change.mark_changed();

        // Sync engine schema cache from version store
        {
            let vs_schema = {
                let stores = self.version_stores.read();
                stores
                    .get(&table_name_lower)
                    .map(|store| store.schema().clone())
            };
            if let Some(schema) = vs_schema {
                let mut schemas = self.schemas.write();
                schemas.insert(table_name_lower.clone(), schema);
                self.ddl.changed_table(&schemas, &table_name_lower);
            }
        }

        self.refresh_column_mappings(table_name)?;
        change.finish();
        Ok(())
    }

    /// Refresh the engine's schema cache for a table from the version store
    /// This is used after DDL operations that modify the table's schema directly
    pub fn refresh_schema_cache(&self, table_name: &str) -> Result<()> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }
        refresh_schema(&self.version_stores, &self.schemas, &self.ddl, table_name)
    }

    /// Notes whether a table's column takes the row identity's name, as only
    /// an older build let one, and warns of each: such a table serves DDL alone
    fn note_reserved_names(&self) {
        for schema in self.schemas.read().values() {
            if let Err(e) = schema.check_column_names() {
                self.ddl.reserved_names.store(true, Ordering::Release);
                eprintln!("Warning: {e}");
            }
        }
    }

    /// Get or create a segment manager for a table.
    fn get_or_create_segment_manager(
        &self,
        table_name: &str,
    ) -> Arc<crate::storage::volume::manifest::SegmentManager> {
        get_or_create_segment_manager(&self.segment_managers, &self.persistence, table_name)
    }

    /// The directory of `table_name`'s files: its manager's, or the one
    /// named after the table when it has none
    fn table_dir(&self, pm: &PersistenceManager, table_name: &str) -> std::path::PathBuf {
        let mgr = self.segment_managers.read().get(table_name).cloned();
        mgr.and_then(|mgr| mgr.table_dir())
            .unwrap_or_else(|| pm.path().join("volumes").join(table_name))
    }

    /// Clean up stale .dv files from disk left over by previous versions.
    /// In the new design, delete vectors are no longer used. Hot versions
    /// shadow cold versions via skip sets at scan time.
    fn cleanup_stale_dv_files(&self) {
        if !self
            .persistence
            .as_ref()
            .as_ref()
            .is_some_and(|pm| pm.is_enabled())
        {
            return;
        }

        // Collect table directories under read lock, then process without holding it
        let table_dirs: Vec<std::path::PathBuf> = {
            let mgrs = self.segment_managers.read();
            mgrs.values().filter_map(|mgr| mgr.table_dir()).collect()
        };

        for table_dir in &table_dirs {
            if let Ok(entries) = std::fs::read_dir(table_dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.extension().and_then(|e| e.to_str()) == Some("dv") {
                        let _ = std::fs::remove_file(&path);
                    }
                }
            }
        }
    }

    /// Register a frozen volume into a table's segment manager.
    /// Uses a fresh auto-assigned segment ID.
    #[cfg(test)]
    fn register_volume(
        &self,
        table_name: &str,
        volume: Arc<crate::storage::volume::writer::FrozenVolume>,
    ) -> Result<()> {
        let mgr = self.get_or_create_segment_manager(table_name);
        let seg_id = mgr.manifest_mut().allocate_segment_id();
        self.register_volume_with_id(table_name, volume, seg_id)
    }

    /// Register a frozen volume with a specific segment ID.
    /// Used during startup to restore stable IDs from volume filenames,
    /// ensuring .dv files match their segments across restarts.
    fn register_volume_with_id(
        &self,
        table_name: &str,
        volume: Arc<crate::storage::volume::writer::FrozenVolume>,
        seg_id: u64,
    ) -> Result<()> {
        // A file-backed volume carries the handle it was opened with; only
        // a memory-backed one has to resolve a path here
        let file = volume.file_owner().or_else(|| {
            self.get_or_create_segment_manager(table_name)
                .file_of(seg_id)
        });
        if let Some(file) = &file {
            file.remember(&volume);
        }
        self.register_volume_with_id_and_seal_seq(
            table_name,
            volume,
            seg_id,
            0,
            self.ddl.schema_epoch.load(Ordering::Acquire),
            file,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn register_volume_with_id_and_seal_seq(
        &self,
        table_name: &str,
        volume: Arc<crate::storage::volume::writer::FrozenVolume>,
        seg_id: u64,
        seal_seq: u64,
        schema_version: u64,
        file: Option<Arc<crate::storage::volume::writer::VolumeFile>>,
        side: Option<Arc<crate::storage::volume::secondary::IndexFile>>,
    ) -> Result<()> {
        use crate::storage::volume::manifest::SegmentMeta;
        let mgr = self.get_or_create_segment_manager(table_name);
        let (min_id, max_id) = volume.id_bounds().unwrap_or((0, 0));
        let row_count = volume.meta.row_count;
        // The mapping is computed against the schema current now, under
        // the schema cache's read lock held until the segment is visible:
        // a change replaces the schema under that lock's write side and
        // propagates its history after, so this publication is wholly
        // before the change, whose propagation then covers it, or wholly
        // after it
        let schemas = self.schemas.read();
        let schema = schemas.get(&table_name.to_lowercase()).map(|s| &**s);
        mgr.register_segment_with_owner(
            seg_id,
            volume,
            SegmentMeta {
                segment_id: seg_id,
                file_path: std::path::PathBuf::new(),
                row_count,
                min_row_id: min_id,
                max_row_id: max_id,
                creation_lsn: 0,
                seal_seq,
                schema_version,
            },
            schema,
            file,
            side,
        )
    }

    /// Discover volume table directories and load their manifests before WAL replay.
    /// None selects legacy recovery when there are no volume table directories.
    /// Some selects volume recovery with its manifest-derived replay LSN.
    /// A directory named by a table id gives its manager to `unclaimed`
    fn load_manifests_from_volumes(
        &self,
        unclaimed: &mut KeyMap<
            crate::storage::volume::manifest::TableId,
            Arc<crate::storage::volume::manifest::SegmentManager>,
        >,
    ) -> Result<Option<u64>> {
        let pm = match self.persistence.as_ref() {
            Some(pm) if pm.is_enabled() => pm,
            _ => return Ok(None),
        };

        let vol_dir = pm.path().join("volumes");
        let entries = match std::fs::read_dir(&vol_dir) {
            Ok(e) => e,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => {
                return Err(Error::internal(format!(
                    "failed to read volume directory '{}': {}",
                    vol_dir.display(),
                    e
                )));
            }
        };

        let mut min_checkpoint_lsn: u64 = u64::MAX;
        let mut has_table_dirs = false;
        let mut any_loaded = false;
        // A table directory whose manifest holds no boundary, or has none
        let mut unbounded = false;

        for entry in entries {
            let entry = entry?;
            if !entry.file_type()?.is_dir() {
                continue;
            }
            has_table_dirs = true;

            let table_name = entry.file_name().to_string_lossy().to_lowercase();

            // Try to load manifest from this table directory
            match crate::storage::volume::manifest::SegmentManager::load_from_disk(
                &table_name,
                &vol_dir,
            ) {
                Ok(Some(mgr)) => {
                    let lsn = mgr.manifest().checkpoint_lsn;
                    if lsn > 0 && lsn < min_checkpoint_lsn {
                        min_checkpoint_lsn = lsn;
                    }
                    unbounded |= lsn == 0;
                    any_loaded = true;
                    // The replay of the record that created it names its table
                    if let Some(table_id) = mgr.table_id() {
                        if *entry.file_name() == *table_id.to_string() {
                            unclaimed.insert(table_id, Arc::new(mgr));
                            continue;
                        }
                        if mgr.table_name().as_str() != table_name {
                            return Err(Error::internal(format!(
                                "the manifest in volume directory '{}' is of table id {} \
                                 (refusing to open with a misplaced table)",
                                entry.path().display(),
                                table_id
                            )));
                        }
                        // The table took the id and its directory has not moved yet
                        mgr.loaded_under_name();
                    }
                    // A rename moves the directory before its manifest is
                    // written again: the directory holds the table's name,
                    // and the log's records before the rename the written one
                    let written = mgr.table_name();
                    if written.as_str() != table_name {
                        mgr.rename(&table_name);
                    }

                    // Store the segment manager so WAL replay can use
                    // is_row_id_in_volume_range() for tombstone creation.
                    let mgr = Arc::new(mgr);
                    let mut mgrs = self.segment_managers.write();
                    if written.as_str() != table_name {
                        // A directory of that name keeps its own manager
                        mgrs.entry(written.to_string())
                            .or_insert_with(|| Arc::clone(&mgr));
                    }
                    mgrs.insert(table_name, mgr);
                }
                Ok(None) => {
                    // No manifest.bin in this directory, skip
                    unbounded = true;
                }
                Err(e) => {
                    return Err(Error::Internal {
                        message: format!(
                            "failed to load manifest {}: {} (refusing to open \
                             with a partially visible catalog; if the manifest is damaged, \
                             recover with 'stoolap --reset-volumes --restore' from a snapshot)",
                            entry.path().join("manifest.bin").display(),
                            e
                        ),
                    });
                }
            }
        }

        if !has_table_dirs {
            return Ok(None);
        }
        if !any_loaded {
            // No manifests found, remove checkpoint.meta if present
            // to ensure full WAL replay
            let checkpoint_path = pm.path().join("wal").join("checkpoint.meta");
            let _ = std::fs::remove_file(checkpoint_path);
            return Ok(Some(0));
        }

        if !unbounded {
            return Ok(Some(min_checkpoint_lsn));
        }
        // A table without a boundary has its rows past the published one: a
        // checkpoint publishes it once every manifest is written, so a crash
        // between two manifests leaves a new boundary beside one at 0. With
        // none to read, the whole log if it is all there, else as before
        let wal_dir = pm.path().join("wal");
        use crate::storage::mvcc::wal_manager::{CheckpointMetadata, WALManager};
        let published = match CheckpointMetadata::read_from_file(&wal_dir.join("checkpoint.meta")) {
            Ok(checkpoint) => checkpoint.lsn,
            Err(_) if WALManager::holds_log_from_start(&wal_dir) => 0,
            Err(_) => u64::MAX,
        };
        Ok(Some(match min_checkpoint_lsn.min(published) {
            u64::MAX => 0,
            lsn => lsn,
        }))
    }

    /// Load standalone volumes from the volumes/ directory.
    ///
    /// These are created by seal_hot_buffers and compact_volumes during runtime.
    /// They supplement the snapshot-adjacent .vol files loaded during load_snapshots.
    fn load_standalone_volumes(&self) {
        let pm = match self.persistence.as_ref() {
            Some(pm) if pm.is_enabled() => pm,
            _ => return,
        };

        let vol_dir = pm.path().join("volumes");
        if !vol_dir.exists() {
            return;
        }

        let entries = match std::fs::read_dir(&vol_dir) {
            Ok(e) => e,
            Err(_) => return,
        };

        for entry in entries.flatten() {
            if !entry.file_type().map(|ft| ft.is_dir()).unwrap_or(false) {
                continue;
            }

            let table_name = entry.file_name().to_string_lossy().to_lowercase();

            {
                let schemas = self.schemas.read();
                if !schemas.contains_key(&table_name) {
                    continue;
                }
            }

            let table_dir = vol_dir.join(&table_name);
            let paths = crate::storage::volume::io::list_volumes(&table_dir);
            if paths.is_empty() {
                continue;
            }

            // Each volume with its side file, opened with it
            #[allow(clippy::type_complexity)]
            let mut standalone: Vec<(
                u64,
                Arc<crate::storage::volume::writer::FrozenVolume>,
                Option<Arc<crate::storage::volume::secondary::IndexFile>>,
            )> = Vec::new();

            // The table's side files, read once for every volume
            let sides = crate::storage::volume::secondary::SideFiles::in_dir(&table_dir);
            for path in paths {
                let volume_id = parse_volume_id(&path);
                let volume = match crate::storage::volume::io::read_volume_from_disk(&path) {
                    Ok(volume) => Arc::new(volume),
                    Err(e) => {
                        eprintln!(
                            "Warning: Failed to read volume {:?}: {}. Skipping file.",
                            path, e
                        );
                        continue;
                    }
                };

                let stable_id = volume_id.unwrap_or(0);
                let side = sides.open_for(&path, stable_id);
                standalone.push((stable_id, volume, side));
            }

            if standalone.is_empty() {
                continue;
            }

            // Load volumes that are listed in the manifest. Orphan files
            // (not in manifest) are cleaned up.
            let mgr = self.get_or_create_segment_manager(&table_name);
            for (stable_id, vol, side) in standalone {
                if stable_id > 0 {
                    if mgr.has_segment(stable_id) {
                        continue;
                    }
                    if !mgr.is_recorded_file(stable_id, &vol) {
                        eprintln!(
                            "Warning: volume segment {} is not the file the manifest recorded. Skipping file.",
                            stable_id
                        );
                        continue;
                    }
                    // Only load if manifest lists this segment_id.
                    if !mgr.load_volume_for_existing_segment(stable_id, Arc::clone(&vol), side) {
                        // Orphan — not in manifest. Skip (file cleanup handled elsewhere).
                    }
                }
                // Volumes without parseable IDs are orphans — skip.
            }
            // Recompute visibility bitmaps after all volumes for this table are loaded.
            mgr.recompute_visibility();
        }
    }

    /// Load standalone volumes without requiring schemas to exist.
    ///
    /// Used during the new volume-only recovery path where volumes are loaded
    /// BEFORE WAL replay (which creates schemas). Volumes carry their own schema
    /// in the file format, so no external schema lookup is needed.
    /// Returns each listed volume file that did not read, with its table's
    /// directory. A directory of a table id loads into its manager in
    /// `unclaimed`
    fn load_standalone_volumes_no_schema_check(
        &self,
        unclaimed: &KeyMap<
            crate::storage::volume::manifest::TableId,
            Arc<crate::storage::volume::manifest::SegmentManager>,
        >,
    ) -> Vec<(std::path::PathBuf, String)> {
        let mut unreadable = Vec::new();
        let pm = match self.persistence.as_ref() {
            Some(pm) if pm.is_enabled() => pm,
            _ => return unreadable,
        };

        let vol_dir = pm.path().join("volumes");
        if !vol_dir.exists() {
            return unreadable;
        }

        let entries = match std::fs::read_dir(&vol_dir) {
            Ok(e) => e,
            Err(_) => return unreadable,
        };

        for entry in entries.flatten() {
            if !entry.file_type().map(|ft| ft.is_dir()).unwrap_or(false) {
                continue;
            }

            let table_name = entry.file_name().to_string_lossy().to_lowercase();

            // .vol files with no manifest.bin: either a crash before the
            // first manifest write (WAL replay covers the data) or a lost
            // manifest (these files may be the only copy). An empty manager
            // would treat every segment as an orphan and delete it, so leave
            // the files untouched instead.
            let table_dir = vol_dir.join(&table_name);
            if !table_dir.join("manifest.bin").exists() {
                continue;
            }

            // A manifest whose every file is gone still lists their segments
            let paths = crate::storage::volume::io::list_volumes(&table_dir);

            let by_id = crate::storage::volume::manifest::TableId::parse(&table_name)
                .and_then(|table_id| unclaimed.get(&table_id))
                .filter(|mgr| mgr.table_dir().as_ref() == Some(&table_dir));
            let mgr = match by_id {
                Some(mgr) => Arc::clone(mgr),
                None => self.get_or_create_segment_manager(&table_name),
            };
            let sides = crate::storage::volume::secondary::SideFiles::in_dir(&table_dir);
            for path in paths {
                let volume_id = parse_volume_id(&path);
                let stable_id = volume_id.unwrap_or(0);

                // Check manifest membership BEFORE expensive disk I/O.
                // Orphan .vol files (from compaction or crash) are cleaned up
                // without being deserialized.
                if stable_id == 0 {
                    let _ = std::fs::remove_file(&path);
                    sides.retire_for(&path);
                    continue;
                }
                if mgr.has_segment(stable_id) {
                    continue;
                }
                if !mgr.manifest_has_segment(stable_id) {
                    let _ = std::fs::remove_file(&path);
                    sides.retire_for(&path);
                    continue;
                }

                // Segment is in manifest but not yet loaded: read from disk.
                let volume = match crate::storage::volume::io::read_volume_from_disk(&path) {
                    Ok(volume) => Arc::new(volume),
                    Err(e) => {
                        let detail = format!("volume {:?} does not read: {}", path, e);
                        unreadable.push((table_dir.clone(), detail));
                        continue;
                    }
                };
                if !mgr.is_recorded_file(stable_id, &volume) {
                    let detail = format!("volume {:?} is not the file the manifest recorded", path);
                    unreadable.push((table_dir.clone(), detail));
                    continue;
                }
                let side = sides.open_for(&path, stable_id);
                mgr.load_volume_for_existing_segment(stable_id, volume, side);
            }
            // Recompute visibility bitmaps after all volumes for this table are loaded.
            mgr.recompute_visibility();
        }
        unreadable
    }

    /// Once the log is replayed, a segment a manifest still lists without a
    /// loaded volume has its rows nowhere else, so its table refuses every
    /// statement; `unreadable` names the files that did not read
    fn mark_unloaded_tables(&self, unreadable: &[(std::path::PathBuf, String)]) {
        let mgrs: Vec<_> = (self.segment_managers.read().iter())
            .map(|(table, mgr)| (table.clone(), Arc::clone(mgr)))
            .collect();
        for (table, mgr) in mgrs {
            let listed: Vec<u64> = (mgr.manifest().segments.iter())
                .map(|segment| segment.segment_id)
                .collect();
            let missing: Vec<u64> = listed
                .into_iter()
                .filter(|&id| !mgr.has_segment(id))
                .collect();
            if missing.is_empty() {
                continue;
            }
            let mut reason = format!("listed volume segments {:?} did not load", missing);
            let dir = mgr.table_dir();
            for (_, detail) in unreadable.iter().filter(|(of, _)| dir.as_ref() == Some(of)) {
                reason.push_str("; ");
                reason.push_str(detail);
            }
            self.mark_unread(&table, reason);
        }
    }

    /// Sync auto-increment counters from segment data.
    ///
    /// After WAL replay, ensure auto-increment counters account for
    /// the max row_id in segments (which may be higher than hot buffer).
    /// Normal secondary indexes are NOT populated from cold data.
    /// HNSW is the one cold index that needs explicit graph rebuild.
    /// The largest sequence the volumes and tombstones loaded from disk carry
    fn persisted_sequence_floor(&self) -> i64 {
        let mgrs = self.segment_managers.read();
        let mut floor = 0u64;
        for mgr in mgrs.values() {
            for seg in &mgr.manifest().segments {
                floor = floor.max(seg.seal_seq);
            }
            for &seq in mgr.tombstone_set_arc().values() {
                floor = floor.max(seq);
            }
        }
        floor as i64
    }

    fn sync_auto_increment_from_segments(&self) -> Result<()> {
        let mut segment_data: Vec<_> = {
            let mgrs = self.segment_managers.read();
            if mgrs.is_empty() {
                return Ok(());
            }
            mgrs.iter()
                .map(|(table_name, mgr)| (table_name.clone(), Arc::clone(mgr), 0i64))
                .collect()
        };

        for (_, mgr, max_vol_row_id) in &mut segment_data {
            *max_vol_row_id = max_volume_row_id(mgr)?;
        }

        let stores = self.version_stores.read();
        for (table_name, _, max_vol_row_id) in &segment_data {
            if *max_vol_row_id > 0
                && let Some(store) = stores.get(table_name)
            {
                store.set_auto_increment_counter(*max_vol_row_id);
            }
        }
        Ok(())
    }

    /// Drops a column from a table
    pub fn drop_column(&self, table_name: &str, column_name: &str) -> Result<()> {
        self.drop_column_inner(table_name, column_name, None)
    }

    /// A DROP COLUMN replayed from the log at `lsn`: the manifest records
    /// the drop only if it does not hold it already
    fn drop_column_from_log(&self, table_name: &str, column_name: &str, lsn: u64) -> Result<()> {
        self.drop_column_inner(table_name, column_name, Some(lsn))
    }

    fn drop_column_inner(
        &self,
        table_name: &str,
        column_name: &str,
        replayed_lsn: Option<u64>,
    ) -> Result<()> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }

        let table_name_lower = table_name.to_lowercase();
        let mut change = self.begin_column_change(table_name)?;

        // Validate under read lock first
        {
            let schemas = self.schemas.read();
            let schema_arc = schemas
                .get(&table_name_lower)
                .ok_or_else(|| Error::TableNotFound(table_name_lower.to_string()))?;
            if schema_arc.find_column(column_name).is_none() {
                return Err(Error::ColumnNotFound(column_name.to_string()));
            }
        }

        change.mark_changed();
        let dropped = self.drop_column_transition(table_name, column_name, |_| Ok(replayed_lsn));
        change.finish();
        dropped
    }

    /// Drops a column from the hot store, the indexes and the cold mappings
    /// together. The table closes; `record` logs the change and returns the
    /// log position the manifest takes it at, and a refused record opens
    /// the table as it was. Then the indexes are rebound, the hot rows and
    /// schema published, the cold mappings moved, and the table opens
    pub(crate) fn drop_column_transition(
        &self,
        table_name: &str,
        column_name: &str,
        record: impl FnOnce(&Self) -> Result<Option<u64>>,
    ) -> Result<()> {
        let store = self.get_version_store(table_name)?;
        let without = store.close_for_drop(column_name)?;
        if !self.should_skip_wal() {
            let dropped = ColumnEvent::Dropped(column_name);
            if let Err(error) = self.check_column_change(table_name, &without, dropped) {
                store.reopen_after_refused_drop();
                return Err(error);
            }
        }
        let ddl_lsn = match record(self) {
            Ok(lsn) => lsn,
            Err(error) => {
                store.reopen_after_refused_drop();
                return Err(error);
            }
        };
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::drop_column_recorded();
        store.rebind_indexes_for_drop();
        store.publish_drop(without);
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::drop_hot_published();
        // The cold mappings follow while the table is closed, outside the
        // row, arena and schema locks
        let refreshed = self.refresh_schema_cache(table_name);
        let propagated = self.propagate_column_drop_inner(table_name, column_name, ddl_lsn);
        store.open_after_drop();
        refreshed?;
        propagated?;
        // On replay the catalog is not final yet; the open discards then
        if !self.should_skip_wal() {
            self.discard_uncovered_side_files(table_name);
        }
        Ok(())
    }

    /// A RENAME COLUMN replayed from the log at `lsn`: the manifest records
    /// the rename only if it does not hold it already
    fn rename_column_from_log(
        &self,
        table_name: &str,
        old_name: &str,
        new_name: &str,
        lsn: u64,
    ) -> Result<()> {
        self.rename_column_inner(table_name, old_name, new_name, Some(lsn))
    }

    fn rename_column_inner(
        &self,
        table_name: &str,
        old_name: &str,
        new_name: &str,
        replayed_lsn: Option<u64>,
    ) -> Result<()> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }

        let table_name_lower = table_name.to_lowercase();
        self.check_referrers_writable(&table_name_lower, old_name)?;
        let mut change = self.begin_column_change(table_name)?;

        // Validate under read lock first
        {
            let schemas = self.schemas.read();
            let schema_arc = schemas
                .get(&table_name_lower)
                .ok_or_else(|| Error::TableNotFound(table_name_lower.to_string()))?;
            if !schema_arc.has_column(old_name) {
                return Err(Error::ColumnNotFound(old_name.to_string()));
            }
            if schema_arc.has_column(new_name) {
                return Err(Error::DuplicateColumn);
            }
            // Replay leaves the check to the open
            if replayed_lsn.is_none() && !self.should_skip_wal() {
                let mut renamed = Schema::clone(schema_arc);
                renamed.rename_column(old_name, new_name)?;
                let event = ColumnEvent::Renamed(old_name, new_name);
                self.check_column_change(&table_name_lower, &renamed, event)?;
            }
        }

        // Update version store schema first (source of truth)
        {
            let stores = self.version_stores.read();
            if let Some(store) = stores.get(&table_name_lower) {
                {
                    let mut vs_schema_guard = store.schema_mut();
                    CompactArc::make_mut(&mut *vs_schema_guard)
                        .rename_column(old_name, new_name)?;
                }
                store.rename_index_column(old_name, new_name);
            }
        }
        change.mark_changed();

        // Sync engine schema cache from version store
        {
            let vs_schema = {
                let stores = self.version_stores.read();
                stores
                    .get(&table_name_lower)
                    .map(|store| store.schema().clone())
            };
            if let Some(schema) = vs_schema {
                let mut schemas = self.schemas.write();
                schemas.insert(table_name_lower.clone(), schema);
                self.ddl.changed_table(&schemas, &table_name_lower);
            }
        }

        // Increment schema epoch for cache invalidation, before the rename
        // is recorded under it, as the SQL path does
        // Propagate rename to cold volumes (persists in manifest) and recompute mappings
        {
            let schema = self.schemas.read().get(&table_name_lower).cloned();
            if let Some(mgr) = self.segment_managers.read().get(&table_name_lower) {
                let held_already = replayed_lsn.is_some_and(|lsn| lsn <= mgr.ddl_recorded_lsn());
                if !held_already {
                    mgr.record_column_rename(
                        old_name,
                        new_name,
                        self.ddl.schema_epoch.load(Ordering::Acquire),
                        replayed_lsn,
                    );
                }
                if let Some(ref s) =
                    schema.filter(|_| !self.loading_from_disk.load(Ordering::Acquire))
                {
                    mgr.invalidate_mappings(s)?;
                }
            }
        }
        self.rename_referenced_column(table_name, old_name, new_name);

        change.finish();
        Ok(())
    }

    /// Serializes a DDL statement's schema change with its WAL record
    /// against other DDL and against a checkpoint's re-recording of the
    /// catalog, so replay applies the changes in the order they were made
    pub fn ddl_guard(&self) -> parking_lot::ReentrantMutexGuard<'_, ()> {
        self.ddl.guard()
    }

    /// The DDL guard for a DDL statement, refused on a thread that holds it:
    /// a function a DDL statement calls runs no DDL statement of its own,
    /// which would land between that statement's checks and its change.
    /// Refused too once a close has begun, which waits for no statement after
    pub fn ddl_statement_guard(&self) -> Result<parking_lot::ReentrantMutexGuard<'_, ()>> {
        self.refuse_inside_ddl_statement("a DDL statement")?;
        let ddl = self.ddl.guard();
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }
        Ok(ddl)
    }

    /// An error on a thread that holds the DDL guard: a function a DDL
    /// statement calls starts no `what`, which would write the catalog as
    /// that statement has it before its record
    pub(crate) fn refuse_inside_ddl_statement(&self, what: &str) -> Result<()> {
        if self.ddl.serial.is_owned_by_current_thread() {
            return Err(Error::NotSupported(format!(
                "{what} inside a function another DDL statement calls"
            )));
        }
        Ok(())
    }

    /// After an index of `table_name` is dropped: the side file of every
    /// volume none of whose columns still stands for a current index is
    /// taken out of its segment and discarded, its disk space with it. A
    /// file that still serves another index stays whole until the
    /// volume's next compaction builds it anew
    pub(crate) fn discard_uncovered_side_files(&self, table_name: &str) {
        let name = to_lowercase_cow(table_name);
        let mgr = self.segment_managers.read().get(name.as_ref()).cloned();
        let Some(mgr) = mgr else {
            return;
        };
        let Ok(store) = self.get_version_store(name.as_ref()) else {
            return;
        };
        let current = store.side_index_defs();
        // A segment's file covers a column at the position the volume
        // holds it, through the segment's mapping, not the schema's
        for side in mgr.uncover_where(|segment| {
            !current.iter().any(|def| {
                segment
                    .side_for(
                        def,
                        crate::storage::volume::side_index::Capability::Equality,
                    )
                    .is_some()
            })
        }) {
            crate::storage::volume::secondary::discard_side(side);
        }
    }

    /// The side files no current index stands for, in every table: what
    /// a reopen removes once the log is replayed, the catalog is final and
    /// the volumes' column mappings follow it, since a file a replayed
    /// DROP leaves may be a later CREATE's, and a column dropped before
    /// the checkpoint moves the indexed column's schema position
    fn discard_uncovered_side_files_everywhere(&self) {
        let tables: Vec<String> = (self.segment_managers.read().iter())
            .filter(|(_, mgr)| !mgr.is_restricted())
            .map(|(table, _)| table.clone())
            .collect();
        for table in tables {
            self.discard_uncovered_side_files(&table);
        }
    }

    /// An error when a read-only table's foreign key names `column` of
    /// `table`: renaming the column writes that key again
    pub(crate) fn check_referrers_writable(&self, table: &str, column: &str) -> Result<()> {
        let (table, column) = (table.to_lowercase(), column.to_lowercase());
        let schemas = self.schemas.read();
        let managers = self.segment_managers.read();
        let referrers = schemas.iter().filter(|(_, schema)| {
            (schema.foreign_keys.iter())
                .any(|fk| fk.referenced_table == table && fk.referenced_column == column)
        });
        for (name, _) in referrers {
            if let Some(mgr) = managers.get(name.as_str()) {
                mgr.check_replaceable()?;
            }
        }
        Ok(())
    }

    /// An error when `table_name` takes no change for the rest of this
    /// open; a statement that changes its schema or indexes asks first
    pub(crate) fn check_table_writable(&self, table_name: &str) -> Result<()> {
        let name = to_lowercase_cow(table_name);
        match self.segment_managers.read().get(name.as_ref()) {
            Some(mgr) => mgr.check_writable(),
            None => Ok(()),
        }
    }

    /// An error when `table_name` was left read-only or unsettled
    pub(crate) fn check_table_replaceable(&self, table_name: &str) -> Result<()> {
        let name = to_lowercase_cow(table_name);
        match self.segment_managers.read().get(name.as_ref()) {
            Some(mgr) => mgr.check_replaceable(),
            None => Ok(()),
        }
    }

    /// Whether `table_name` was left unavailable or read-only
    pub(crate) fn table_is_restricted(&self, table_name: &str) -> bool {
        let name = to_lowercase_cow(table_name);
        (self.segment_managers.read().get(name.as_ref())).is_some_and(|mgr| mgr.is_restricted())
    }

    /// Leaves `table` read-only for the rest of the process, for `reason`
    fn mark_read_only(&self, table: &str, reason: String) {
        eprintln!("Warning: table '{table}' is read-only: {reason}");
        // A table with no volume yet has no manager until its first handle
        self.get_or_create_segment_manager(table)
            .mark_read_only(reason.clone());
        if let Some(store) = self.version_stores.read().get(table) {
            store.mark_cold_read_only(reason);
        }
    }

    /// Leaves `table` unread for the rest of the process: a volume its
    /// manifest lists did not load or does not read. Its files are kept too
    /// when what reads them is a rename recorded without its order
    fn mark_unread(&self, table: &str, reason: String) {
        let mgr = self.get_or_create_segment_manager(table);
        if mgr.has_unversioned_renames() {
            let kept = "its column renames were recorded by an older version without their \
                        order, so no file of it is removed";
            return self.mark_unsettled(table, format!("{reason}; {kept}"));
        }
        mgr.mark_unavailable(reason);
        if let Some(store) = self.version_stores.read().get(table) {
            store.mark_cold_unavailable();
        }
    }

    /// Leaves `table` unread and unwritten for the rest of the process,
    /// with every file it has: what its manifest lists is not known
    fn mark_unsettled(&self, table: &str, reason: String) {
        eprintln!("Warning: table '{table}' is unavailable: {reason}");
        self.get_or_create_segment_manager(table)
            .mark_unsettled(reason.clone());
        if let Some(store) = self.version_stores.read().get(table) {
            store.mark_cold_unsettled(reason);
        }
    }

    /// The tables this open leaves read-only, each with its reason
    fn read_only_at_open(&self) -> Vec<(String, String)> {
        #[cfg(feature = "test-failpoints")]
        return crate::test_failpoints::read_only_at_open();
        #[cfg(not(feature = "test-failpoints"))]
        Vec::new()
    }

    pub(crate) fn begin_column_change(
        &self,
        table_name: &str,
    ) -> Result<crate::storage::volume::manifest::ColumnSchemaChange> {
        begin_column_change(&self.segment_managers, &self.persistence, table_name)
    }

    /// Whether every volume of `table_name` still maps under `schema` once
    /// `event` is in its history; a column change asks before it records
    /// or changes anything, and is refused when a volume would not
    pub(crate) fn check_column_change(
        &self,
        table_name: &str,
        schema: &Schema,
        event: ColumnEvent<'_>,
    ) -> Result<()> {
        check_stored_schema(schema)?;
        if let ColumnEvent::Added(column) = &event {
            let mark = crate::storage::volume::writer::add_marker(column).len();
            check_stored(mark, || {
                "an added column's name with its history mark".into()
            })?;
        }
        let name = to_lowercase_cow(table_name);
        let Some(mgr) = self.segment_managers.read().get(name.as_ref()).cloned() else {
            return Ok(());
        };
        // Above every version a volume or the history holds
        let version = self.ddl.schema_epoch.load(Ordering::Acquire) + 1;
        mgr.mappings_hold_after(schema, |history| match event {
            ColumnEvent::Added(column) => history.add_column(column, version),
            ColumnEvent::Dropped(column) => history.drop_column(column, version),
            ColumnEvent::Renamed(old, new) => history.rename_column(old, new, version),
        })
    }

    /// Replay leaves the mappings to the open, which remaps under the final
    /// schema once the volumes are repaired
    pub(crate) fn refresh_column_mappings(&self, table_name: &str) -> Result<()> {
        if self.loading_from_disk.load(Ordering::Acquire) {
            return Ok(());
        }
        let name = to_lowercase_cow(table_name);
        let schema = self.schemas.read().get(name.as_ref()).cloned();
        if let Some(schema) = schema
            && let Some(mgr) = self.segment_managers.read().get(name.as_ref())
        {
            mgr.invalidate_mappings(&schema)?;
        }
        Ok(())
    }

    /// Binds a table's indexes on column `old` to its new name, once the
    /// rename is recorded
    pub(crate) fn rename_index_column(&self, table_name: &str, old: &str, new: &str) -> Result<()> {
        self.get_version_store(table_name)?
            .rename_index_column(old, new);
        Ok(())
    }

    /// Points every foreign key referencing column `old` of `table_name` at
    /// its new name, once the rename is recorded
    pub(crate) fn rename_referenced_column(&self, table_name: &str, old: &str, new: &str) {
        let (table, old, new) = (
            table_name.to_lowercase(),
            old.to_lowercase(),
            new.to_lowercase(),
        );
        let changed = {
            let mut schemas = self.schemas.write();
            let stores = self.version_stores.read();
            retarget_fks(
                &mut schemas,
                &stores,
                |fk| fk.referenced_table == table && fk.referenced_column == old,
                |fk| fk.referenced_column = new.clone(),
            )
        };
        if !changed.is_empty() {
            self.ddl
                .changed(&changed.iter().map(String::as_str).collect::<Vec<_>>());
        }
    }

    pub(crate) fn restore_column_schema(
        &self,
        table_name: &str,
        schema: CompactArc<Schema>,
    ) -> Result<()> {
        let store = self.get_version_store(table_name)?;
        *store.schema_mut() = schema;
        self.refresh_schema_cache(table_name)?;
        self.refresh_column_mappings(table_name)
    }

    /// Records in the table's history that a column was just added as
    /// `column`, before the statement's log record: its checks read the
    /// rows already there through it
    pub(crate) fn note_column_added(&self, table_name: &str, column: &str) -> Result<()> {
        let name = to_lowercase_cow(table_name);
        let mgr = self.segment_managers.read().get(name.as_ref()).cloned();
        if let Some(mgr) = mgr {
            let version = self.ddl.schema_epoch.load(Ordering::Acquire);
            mgr.record_column_add(column, version, None);
        }
        self.refresh_column_mappings(table_name)
    }

    /// Puts `schema` back and opens the table after an added column that
    /// was refused; the history forgets the column
    pub(crate) fn reopen_after_refused_add(
        &self,
        table_name: &str,
        schema: CompactArc<Schema>,
    ) -> Result<()> {
        let store = self.get_version_store(table_name)?;
        let name = to_lowercase_cow(table_name);
        let mgr = self.segment_managers.read().get(name.as_ref()).cloned();
        if let (Some(mgr), Some(added)) = (mgr, store.schema().columns.last()) {
            mgr.forget_column_add(&added.name);
        }
        store.reopen_after_refused_add(schema);
        self.refresh_schema_cache(table_name)?;
        self.refresh_column_mappings(table_name)
    }

    /// Whether `table_name`, closed by an added column, holds a committed
    /// row once every commit that began publishing before the close is done
    pub(crate) fn added_column_finds_rows(&self, table_name: &str) -> Result<bool> {
        const SETTLE_WAIT: std::time::Duration = std::time::Duration::from_secs(2);
        let name = to_lowercase_cow(table_name);
        let store = self.get_version_store(&name)?;
        if !store.wait_until_quiet(Instant::now() + SETTLE_WAIT) {
            return Err(Error::TableHasOpenTransactionRows {
                table: name.to_string(),
            });
        }
        let mgr = self.segment_managers.read().get(name.as_ref()).cloned();
        let Some(mgr) = mgr else {
            return Ok(store.committed_row_count() > 0);
        };
        let _seal = mgr.acquire_seal_read();
        let hot = store
            .committed_row_count()
            .saturating_sub(mgr.seal_overlap());
        Ok(hot + mgr.deduped_row_count()? > 0)
    }

    /// Moves a table's hot rows to its schema's layout, once a column
    /// added or dropped is recorded
    pub(crate) fn lay_out_rows(&self, table_name: &str) -> Result<()> {
        self.get_version_store(table_name)?.lay_out_rows();
        Ok(())
    }

    /// Adds `column` to a table's schema, the rows to follow at
    /// `lay_out_rows` once the change is recorded
    pub(crate) fn add_column_schema(
        &self,
        table_name: &str,
        column: crate::core::SchemaColumn,
    ) -> Result<()> {
        self.check_added_default(&column)?;
        self.get_version_store(table_name)?.add_column(column)
    }

    /// Whether an added column's default, which the table's rows take past
    /// its write checks, is a value the column holds: a VECTOR default's
    /// dimension count and finite components. A change the log replays was
    /// taken when it was made
    fn check_added_default(&self, column: &crate::core::SchemaColumn) -> Result<()> {
        if self.loading_from_disk.load(Ordering::Acquire) {
            return Ok(());
        }
        match (&column.default_value, column.data_type) {
            (Some(value), DataType::Vector) => {
                value.check_vector_column(&column.name, column.vector_dimensions, true)
            }
            _ => Ok(()),
        }
    }

    /// Runs `judge` over each committed row of `table_name`, closed by an
    /// added column, once every commit that began publishing before the
    /// close is done: the hot rows before the column, the sealed with it
    pub(crate) fn judge_added_column_rows(
        &self,
        table_name: &str,
        judge: RowJudge<'_>,
    ) -> Result<()> {
        const SETTLE_WAIT: std::time::Duration = std::time::Duration::from_secs(2);
        let name = to_lowercase_cow(table_name);
        let store = self.get_version_store(&name)?;
        if !store.wait_until_quiet(Instant::now() + SETTLE_WAIT) {
            return Err(Error::TableHasOpenTransactionRows {
                table: name.to_string(),
            });
        }
        let mgr = self.segment_managers.read().get(name.as_ref()).cloned();
        let _seal = mgr.as_ref().map(|mgr| mgr.acquire_seal_read());
        retype::judge_rows(&store, mgr.as_deref(), judge)
    }

    /// Sets `table_name`'s id counter so its next generated id is `next`,
    /// or the one after the largest id a row holds when that is higher.
    /// Lowering is refused while a transaction holds rows of the table it
    /// has not committed. The change is logged before an insert can take an
    /// id under it
    pub fn set_auto_increment(&self, table_name: &str, next: i64) -> Result<()> {
        self.check_table_writable(table_name)?;
        let store = self.get_version_store(table_name)?;
        let wanted = next.saturating_sub(1);
        if store.get_auto_increment_counter() <= wanted {
            store.set_auto_increment_counter(wanted);
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::auto_increment_logging();
            return self.record_alter_table_auto_increment(table_name, next);
        }
        store
            .with_inserters_closed(|| {
                let counter = wanted.max(self.largest_row_id(table_name, &store)?);
                #[cfg(feature = "test-failpoints")]
                crate::test_failpoints::auto_increment_logging();
                self.record_auto_increment_set(table_name, counter)?;
                store.store_auto_increment_counter(counter);
                Ok(())
            })
            .unwrap_or_else(|| {
                Err(Error::invalid_argument(format!(
                    "AUTO_INCREMENT of table '{}' cannot be lowered while a transaction holds uncommitted rows of it",
                    table_name
                )))
            })
    }

    /// The largest id a row of `table_name` holds, hot or in a volume; a
    /// deletion not yet committed keeps its row
    fn largest_row_id(&self, table_name: &str, store: &VersionStore) -> Result<i64> {
        // Hot first: a seal publishes its volume before the rows leave
        let hot = store.max_live_row_id(|txn_id| self.registry.is_open(txn_id));
        let mgr = self
            .segment_managers
            .read()
            .get(to_lowercase_cow(table_name).as_ref())
            .cloned();
        let cold = match mgr {
            Some(mgr) => max_volume_row_id(&mgr)?,
            None => 0,
        };
        Ok(hot.max(cold))
    }

    /// Logs a lowering of `table_name`'s id counter to `counter`
    fn record_auto_increment_set(&self, table_name: &str, counter: i64) -> Result<()> {
        // Serialize: operation_type(1) + table_name_len(2) + table_name + counter(8)
        let mut data = Vec::with_capacity(11 + table_name.len());
        data.push(ALTER_AUTO_INCREMENT_SET);
        data.extend_from_slice(&(table_name.len() as u16).to_le_bytes());
        data.extend_from_slice(table_name.as_bytes());
        data.extend_from_slice(&counter.to_le_bytes());
        self.record_ddl(table_name, WALOperationType::AlterTable, &data)
    }

    /// Order a table's sealed rows by `key` from the next seal on; the
    /// volumes already sealed keep their order and are read all the same
    pub fn set_cluster_key(&self, table_name: &str, key: Vec<usize>) -> Result<()> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }
        self.check_table_writable(table_name)?;
        let table_name_lower = table_name.to_lowercase();

        // The version store schema is the source of truth; it validates the key
        {
            let stores = self.version_stores.read();
            let store = stores
                .get(&table_name_lower)
                .ok_or_else(|| Error::TableNotFound(table_name_lower.to_string()))?;
            let mut vs_schema_guard = store.schema_mut();
            CompactArc::make_mut(&mut *vs_schema_guard).set_cluster_key(key)?;
        }

        // Sync engine schema cache from version store
        {
            let vs_schema = {
                let stores = self.version_stores.read();
                stores
                    .get(&table_name_lower)
                    .map(|store| store.schema().clone())
            };
            if let Some(schema) = vs_schema {
                let mut schemas = self.schemas.write();
                schemas.insert(table_name_lower.clone(), schema);
                self.ddl.changed_table(&schemas, &table_name_lower);
            }
        }

        // The volumes already sealed are checked against the new key by
        // the next compaction, which rewrites the ones out of order
        if let Some(mgr) = self.segment_managers.read().get(&table_name_lower) {
            mgr.request_recluster();
        }

        Ok(())
    }

    /// `ddl_lsn` is the log position of the change's record: a statement's
    /// own, just written, or a replayed one, which the manifest may hold
    /// already and then records nothing for
    fn propagate_column_drop_inner(
        &self,
        table_name: &str,
        col_name: &str,
        ddl_lsn: Option<u64>,
    ) -> Result<()> {
        let table_name_lower = table_name.to_lowercase();
        let schema = self.schemas.read().get(&table_name_lower).cloned();
        let current_epoch = self.ddl.schema_epoch.load(Ordering::Acquire);
        if let Some(mgr) = self.segment_managers.read().get(&table_name_lower) {
            let held_already = ddl_lsn.is_some_and(|lsn| lsn <= mgr.ddl_recorded_lsn());
            if !held_already {
                mgr.record_column_drop(col_name, current_epoch, ddl_lsn);
            }
            if let Some(ref s) = schema {
                mgr.invalidate_mappings(s)?;
            }
        }
        Ok(())
    }

    /// The log position the last record took, when the log is on: a
    /// statement records itself before it propagates, so the manifest
    /// takes the change and the position it reaches in one write
    pub(crate) fn recorded_ddl_lsn(&self) -> Option<u64> {
        match self.persistence.as_ref() {
            Some(pm) if pm.is_enabled() => Some(pm.current_lsn()),
            _ => None,
        }
    }

    /// Record a column rename and propagate alias to all cold volumes.
    /// Persists in the manifest so aliases survive restart.
    pub fn propagate_column_alias(
        &self,
        table_name: &str,
        new_name: &str,
        old_name: &str,
    ) -> Result<()> {
        let ddl_lsn = self.recorded_ddl_lsn();
        let table_name_lower = table_name.to_lowercase();
        let schema = self.schemas.read().get(&table_name_lower).cloned();
        if let Some(mgr) = self.segment_managers.read().get(&table_name_lower) {
            let held_already = ddl_lsn.is_some_and(|lsn| lsn <= mgr.ddl_recorded_lsn());
            if !held_already {
                mgr.record_column_rename(
                    old_name,
                    new_name,
                    self.ddl.schema_epoch.load(Ordering::Acquire),
                    ddl_lsn,
                );
            }
            if let Some(ref s) = schema {
                mgr.invalidate_mappings(s)?;
            }
        }
        Ok(())
    }

    /// Changes a column's type and nullability, a vector column keeping its
    /// dimension, with no log record
    pub fn modify_column(
        &self,
        table_name: &str,
        column_name: &str,
        data_type: DataType,
        nullable: bool,
    ) -> Result<()> {
        let schema = self.get_table_schema(table_name)?;
        let vector_dimensions = schema
            .find_column(column_name)
            .filter(|(_, column)| {
                column.data_type == DataType::Vector && data_type == DataType::Vector
            })
            .map_or(0, |(_, column)| column.vector_dimensions);
        self.modify_column_with_dimensions(
            table_name,
            column_name,
            data_type,
            nullable,
            vector_dimensions,
        )
    }

    /// Changes a column's type, nullability and vector dimension, recorded
    /// as the SQL statement records it; WAL replay applies it unrecorded
    pub fn modify_column_with_dimensions(
        &self,
        table_name: &str,
        column_name: &str,
        data_type: DataType,
        nullable: bool,
        vector_dimensions: u16,
    ) -> Result<()> {
        self.apply_column_change(&ColumnTypeChange {
            table: table_name,
            column: column_name,
            data_type,
            nullable,
            vector_dimensions,
            default: None,
            check: None,
            judge: None,
        })
    }

    /// `change` under the DDL guard; WAL replay applies it unrecorded
    fn apply_column_change(&self, change: &ColumnTypeChange<'_>) -> Result<()> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }
        let _ddl = self.ddl_guard();
        self.change_column_type(change)
    }

    /// Changes a column's definition in every layer and records it, except
    /// in replay; the caller holds the DDL guard
    pub(crate) fn change_column_type(&self, change: &ColumnTypeChange<'_>) -> Result<()> {
        retype::change_column_type(
            &retype::Shared {
                version_stores: &self.version_stores,
                segment_managers: &self.segment_managers,
                persistence: &self.persistence,
                registry: &self.registry,
                schemas: &self.schemas,
                ddl: &self.ddl,
                replaying: self.loading_from_disk.load(Ordering::Acquire),
                leap_seconds: self.replayed_leap_seconds.load(Ordering::Acquire),
            },
            change,
        )
    }

    /// Renames a table
    pub fn rename_table(&self, old_name: &str, new_name: &str) -> Result<()> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }
        self.operations().rename_table(old_name, new_name)
    }

    /// Validates a schema
    fn validate_schema(&self, schema: &Schema) -> Result<()> {
        if schema.table_name.is_empty() {
            return Err(Error::internal("schema missing table name"));
        }

        // Check for duplicate column names
        let mut seen_names = KeySet::default();
        for col in &schema.columns {
            if col.name.is_empty() {
                return Err(Error::internal("column name cannot be empty"));
            }

            if col.primary_key && col.data_type != DataType::Integer {
                return Err(Error::internal(format!(
                    "primary key column {} must be of type INTEGER",
                    col.name
                )));
            }

            if !seen_names.insert(col.name_lower.clone()) {
                return Err(Error::DuplicateColumn);
            }
        }
        check_new_table(schema)?;

        schema.validate_cluster_key()
    }

    /// The operations every transaction of the engine shares: their fields
    /// are the engine's own for its whole life
    fn operations(&self) -> &Arc<EngineOperations> {
        self.operations
            .get_or_init(|| Arc::new(EngineOperations::new(self)))
    }

    /// Creates an engine operations wrapper for a transaction
    fn create_engine_operations(&self) -> Arc<dyn TransactionEngineOperations> {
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

    // --- View Management Methods ---

    /// Create a new view with the names of its columns, None when they are
    /// to be taken from the rows its query first gives
    pub fn create_view(
        &self,
        name: &str,
        query: String,
        columns: Option<Vec<String>>,
        if_not_exists: bool,
    ) -> Result<()> {
        use crate::storage::mvcc::wal_manager::WALOperationType;

        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }
        check_stored_name(name, "the view name")?;

        let name_lower = name.to_lowercase();

        // Check if a table with the same name exists (acquire schemas before views
        // to maintain consistent lock ordering and prevent deadlock)
        {
            let schemas = self.schemas.read();
            if schemas.contains_key(&name_lower) {
                return Err(Error::internal(format!(
                    "cannot create view '{}': a table with the same name exists",
                    name
                )));
            }
        }

        let mut views = self.views.write();

        // Check if view already exists
        if views.contains_key(&name_lower) {
            if if_not_exists {
                return Ok(());
            }
            return Err(Error::ViewAlreadyExists(name.to_string()));
        }

        // Create the view definition wrapped in Arc for cheap cloning
        let view_def = Arc::new(ViewDefinition::new(name, query));
        if let Some(columns) = columns {
            view_def.record_columns(columns);
        }
        views.insert(name_lower.clone(), Arc::clone(&view_def));
        // A plan reading a view of this name prepares again
        self.ddl.changed(&[&name_lower]);

        // Release the lock before recording to WAL
        drop(views);

        // Record to WAL for persistence
        let data = view_def.serialize();
        self.record_ddl(&name_lower, WALOperationType::CreateView, &data)?;

        Ok(())
    }

    /// Moves the schema epoch for an index created on or dropped from
    /// `table_name`: a plan reads the table by the indexes it had
    pub(crate) fn index_changed(&self, table_name: &str) {
        self.ddl.changed(&[&table_name.to_lowercase()]);
    }

    /// Drop a view
    pub fn drop_view(&self, name: &str, if_exists: bool) -> Result<()> {
        use crate::storage::mvcc::wal_manager::WALOperationType;

        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }

        let name_lower = name.to_lowercase();
        let mut views = self.views.write();

        if views.remove(&name_lower).is_none() {
            if if_exists {
                return Ok(());
            }
            return Err(Error::ViewNotFound(name.to_string()));
        }
        self.ddl.changed(&[&name_lower]);

        // Release the lock before recording to WAL
        drop(views);

        // Record to WAL for persistence (just the view name)
        self.record_ddl(&name_lower, WALOperationType::DropView, name.as_bytes())?;

        Ok(())
    }

    /// Check if a view exists
    pub fn view_exists(&self, name: &str) -> Result<bool> {
        self.view_exists_lowercase(&name.to_lowercase())
    }

    /// Check if a view exists (assumes name is already lowercase)
    /// Use this when you already have a lowercase name to avoid allocation
    #[inline]
    pub fn view_exists_lowercase(&self, name_lower: &str) -> Result<bool> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }

        let views = self.views.read();
        Ok(views.contains_key(name_lower))
    }

    /// Get a view definition
    pub fn get_view(&self, name: &str) -> Result<Option<Arc<ViewDefinition>>> {
        self.get_view_lowercase(&name.to_lowercase())
    }

    /// Get a view definition (assumes name is already lowercase)
    /// Use this when you already have a lowercase name to avoid allocation.
    /// Returns Arc clone (cheap pointer copy, no data clone).
    #[inline]
    pub fn get_view_lowercase(&self, name_lower: &str) -> Result<Option<Arc<ViewDefinition>>> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }

        let views = self.views.read();
        Ok(views.get(name_lower).cloned()) // Arc::clone is cheap
    }

    /// List all view names
    pub fn list_views(&self) -> Result<Vec<String>> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }

        let views = self.views.read();
        Ok(views.values().map(|v| v.original_name.clone()).collect())
    }

    /// Creates a full backup snapshot of all tables to .bin files.
    ///
    /// Writes all committed data (hot buffer + cold volumes) to snapshot .bin files
    /// in the snapshots/ directory. Each table gets its own subdirectory with
    /// timestamped snapshot files. The keep_snapshots config limits how many backup
    /// files are retained per table.
    fn create_backup_snapshot(&self) -> Result<()> {
        if !self.is_open() || !self.opened.load(Ordering::Acquire) {
            return Err(Error::EngineNotOpen);
        }

        let pm = match self.persistence.as_ref() {
            Some(pm) if pm.is_enabled() => pm,
            _ => return Ok(()),
        };

        // A table missing a listed volume has no whole copy to back up, and a
        // published partial one would retire the last good backup
        for mgr in self.segment_managers.read().values() {
            mgr.check_available()?;
        }

        let snapshot_dir = pm.path().join("snapshots");
        if let Err(e) = std::fs::create_dir_all(&snapshot_dir) {
            return Err(Error::internal(format!(
                "failed to create snapshot directory: {}",
                e
            )));
        }

        // Block background compaction for the duration of the snapshot.
        // Compaction can swap segments and clear tombstones concurrently,
        // yielding a backup that mixes old tombstones with new volumes.
        while self
            .compaction_running
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            #[allow(clippy::disallowed_methods)]
            // only a background thread holds it; wasm32 has none
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let _compaction_guard = AtomicBoolGuard(&self.compaction_running);

        // Hold checkpoint_mutex for the entire snapshot operation.
        // This prevents concurrent seal from mutating cold state
        // (volumes, tombstones) while we read it, ensuring the backup is
        // a true point-in-time snapshot consistent with snapshot_commit_seq.
        let _checkpoint_guard = self.checkpoint_mutex.lock();
        // No column, index or view change starts until ddl.bin is written
        let _ddl = self.ddl_guard();

        // Wait for all in-flight commits to complete before capturing state.
        // The commit path is: start_commit (alloc seq) → commit_all_tables
        // (apply versions + tombstones) → complete_commit (make visible).
        // Between start_commit and complete_commit, tombstones can be in the
        // shared set while hot versions are invisible. If we capture state in
        // that window, a cold row can be hidden by a tombstone whose txn is
        // excluded from the hot export. By waiting, we guarantee the tombstone
        // set and registry are fully consistent: every tombstone corresponds
        // to a visible commit, and the cutoff includes all of them.
        {
            let deadline = Instant::now() + std::time::Duration::from_secs(5);
            loop {
                if self.registry.safe_snapshot_cutoff() == self.registry.current_commit_sequence() {
                    break;
                }
                if Instant::now() >= deadline {
                    return Err(crate::core::Error::internal(
                        "PRAGMA SNAPSHOT timed out waiting for in-flight commits to complete",
                    ));
                }
                #[allow(clippy::disallowed_methods)] // persistence only: never in a browser
                std::thread::sleep(std::time::Duration::from_micros(100));
            }
        }

        // No in-flight commits at this point. Capture tombstones FIRST, then
        // cutoff. The commit path ordering is: start_commit (alloc seq) →
        // commit_all_tables (apply tombstones). So any tombstone in the shared
        // set was placed by a txn whose seq was already incremented. Our
        // subsequent current_commit_sequence() read will be ≥ that seq,
        // guaranteeing every frozen tombstone is within the cutoff.
        //
        // A new commit starting after our tombstone read but before our cutoff
        // read can only ADD to the cutoff (making it higher), never subtract.
        // Its tombstones won't be in our frozen set (captured before it started).
        let frozen_tombstones: ahash::AHashMap<String, Arc<KeyMap<i64, u64>>> = {
            let mgrs = self.segment_managers.read();
            mgrs.iter()
                .map(|(name, mgr)| (name.clone(), mgr.tombstone_set_arc()))
                .collect()
        };

        let snapshot_commit_seq = self.registry.current_commit_sequence();
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::snapshot_cutoff_taken();

        let schemas = self.schemas.read();
        let stores = self.version_stores.read();

        // Read after the cutoff: an id any commit it takes in gave out, kept or deleted, is below.
        // Read from the stores the rows come from, so a counter goes with its own table's rows
        let counters: ahash::AHashMap<String, i64> = stores
            .iter()
            .map(|(name, store)| (name.clone(), store.get_auto_increment_counter()))
            .collect();
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::snapshot_counters_read();

        // Generate consistent timestamp for all snapshots in this batch
        let timestamp = chrono::Utc::now().format("%Y%m%d-%H%M%S%.3f").to_string();

        // Phase 1: Write all snapshots to temp files
        let mut pending_snapshots: Vec<(std::path::PathBuf, std::path::PathBuf, String)> =
            Vec::new();
        let mut all_succeeded = true;

        for (table_name, schema) in schemas.iter() {
            let table_snapshot_dir = snapshot_dir.join(table_name);
            if let Err(e) = std::fs::create_dir_all(&table_snapshot_dir) {
                eprintln!(
                    "Warning: Failed to create snapshot directory for {}: {}",
                    table_name, e
                );
                all_succeeded = false;
                break;
            }

            let final_path = table_snapshot_dir.join(format!("snapshot-{}.bin", timestamp));
            let temp_path = table_snapshot_dir.join(format!("snapshot-{}.bin.tmp", timestamp));

            let mut writer = match super::snapshot::SnapshotWriter::new(&temp_path) {
                Ok(w) => w,
                Err(e) => {
                    eprintln!(
                        "Warning: Failed to create snapshot writer for {}: {}",
                        table_name, e
                    );
                    all_succeeded = false;
                    break;
                }
            };

            // The rows written below must be in the layout of this schema
            let token = stores
                .get(table_name)
                .map(|store| store.token_for(store.layout()));
            let generation = self
                .segment_managers
                .read()
                .get(table_name)
                .map(|mgr| mgr.schema_generation());
            if let Err(e) = writer.write_schema(schema) {
                eprintln!("Warning: Failed to write schema for {}: {}", table_name, e);
                writer.fail();
                all_succeeded = false;
                break;
            }
            if let Some(&counter) = counters.get(table_name) {
                writer.set_auto_increment(counter);
            }
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::snapshot_schema_written();

            let mut write_error = false;

            // Snapshot-consistent skip set: hot row_ids committed at or before
            // snapshot_commit_seq. Built during the hot-row write pass below to
            // avoid a redundant second B-tree traversal.
            let mut seen = KeySet::default();

            // Write hot committed rows (single pass: write + collect row_ids)
            if let Some(store) = stores.get(table_name) {
                seen.reserve(store.committed_row_count());
                store.for_each_committed_version_with_cutoff(
                    |row_id, version| {
                        seen.insert(row_id);
                        let mut snapshot_version = version.clone();
                        snapshot_version.txn_id = -1;
                        if let Err(e) = writer.append_row(row_id, &snapshot_version) {
                            eprintln!(
                                "Warning: Failed to write hot row {} to snapshot: {}",
                                row_id, e
                            );
                            write_error = true;
                            return false;
                        }
                        true
                    },
                    snapshot_commit_seq,
                );
            }

            if write_error {
                writer.fail();
                all_succeeded = false;
                break;
            }

            // Write cold volume rows (skip rows already written from hot buffer)
            let mgr = {
                let mgrs = self.segment_managers.read();
                mgrs.get(table_name).cloned()
            };

            if let Some(mgr) = mgr {
                let volumes = match mgr.get_volumes_newest_first() {
                    Ok(v) => v,
                    Err(_) => {
                        // Same protocol as any other snapshot failure:
                        // mark the writer failed so Phase 3 removes every
                        // pending temp file instead of leaking them.
                        writer.fail();
                        all_succeeded = false;
                        break;
                    }
                };

                // Use the frozen tombstone snapshot captured immediately after
                // commit_seq. The commit path increments seq BEFORE applying
                // tombstones, so every tombstone in this set was committed at
                // seq ≤ snapshot_commit_seq. No post-cutoff tombstones can leak.
                let tombstones = frozen_tombstones
                    .get(table_name)
                    .cloned()
                    .unwrap_or_default();

                let schema_cols = schema.columns.len();

                for (_, cs) in volumes.iter() {
                    let vol = &cs.volume;
                    let mapping = &cs.mapping;

                    let row_ids = match vol.row_ids() {
                        Ok(ids) => ids,
                        Err(_) => {
                            write_error = true;
                            break;
                        }
                    };
                    for (i, row_id) in row_ids.iter().enumerate() {
                        // A copy that never got authority is not backed up
                        if cs.is_dead(i) {
                            continue;
                        }
                        // Skip tombstoned rows not already in hot snapshot.
                        // For int-PK tables, pre-cutoff deletes are in `seen`.
                        // For non-int-PK tables, tombstones are the only signal.
                        if tombstones.contains_key(&row_id) && !seen.contains(&row_id) {
                            continue;
                        }
                        // Skip rows already written from hot (cutoff-consistent)
                        // or already seen from a newer volume (dedup).
                        if !seen.insert(row_id) {
                            continue;
                        }

                        let row = if mapping.is_identity {
                            vol.get_row(i)
                        } else {
                            vol.get_row_mapped(i, mapping)
                        };
                        let mut row = match row {
                            Ok(row) => row,
                            Err(e) => {
                                eprintln!(
                                    "Warning: Failed to read cold row {} for snapshot: {}",
                                    row_id, e
                                );
                                write_error = true;
                                break;
                            }
                        };

                        if row.len() < schema_cols {
                            for col in &schema.columns[row.len()..schema_cols] {
                                if let Some(ref default_val) = col.default_value {
                                    row.push(default_val.clone());
                                } else {
                                    row.push(crate::core::Value::null(col.data_type));
                                }
                            }
                        }

                        let snapshot_version = super::version_store::RowVersion {
                            txn_id: -1,
                            deleted_at_txn_id: 0,
                            data: row,
                            create_time: 0,
                        };

                        if let Err(e) = writer.append_row(row_id, &snapshot_version) {
                            eprintln!(
                                "Warning: Failed to write cold row {} to snapshot: {}",
                                row_id, e
                            );
                            write_error = true;
                            break;
                        }
                    }

                    if write_error {
                        break;
                    }
                }
            }

            let moved = token.is_some_and(|token| {
                stores
                    .get(table_name)
                    .is_some_and(|store| store.check_token(token).is_err())
            }) || generation.is_some_and(|generation| {
                self.segment_managers
                    .read()
                    .get(table_name)
                    .is_some_and(|mgr| mgr.check_schema_generation(generation).is_err())
            });
            if moved {
                eprintln!(
                    "Warning: table {} changed its columns during the snapshot",
                    table_name
                );
                write_error = true;
            }

            if write_error {
                writer.fail();
                all_succeeded = false;
                break;
            }

            if let Err(e) = writer.finalize() {
                eprintln!(
                    "Warning: Failed to finalize snapshot for {}: {}",
                    table_name, e
                );
                writer.fail();
                all_succeeded = false;
                break;
            }

            pending_snapshots.push((temp_path, final_path, table_name.clone()));
        }

        // Phase 2: Atomic rename of all temp files
        let mut renamed_successfully: Vec<(std::path::PathBuf, std::path::PathBuf)> = Vec::new();

        if all_succeeded {
            let mut dirs_to_sync: KeySet<std::path::PathBuf> = KeySet::default();

            for (temp_path, final_path, table_name) in &pending_snapshots {
                if let Err(e) = rename_snapshot(temp_path, final_path) {
                    eprintln!(
                        "Warning: Failed to rename snapshot for {}: {}",
                        table_name, e
                    );
                    for (orig_temp, renamed_final) in renamed_successfully.iter().rev() {
                        if let Err(rollback_err) = std::fs::rename(renamed_final, orig_temp) {
                            eprintln!(
                                "Critical: Failed to rollback snapshot rename {:?} -> {:?}: {}",
                                renamed_final, orig_temp, rollback_err
                            );
                        }
                    }
                    all_succeeded = false;
                    break;
                }
                renamed_successfully.push((temp_path.clone(), final_path.clone()));
                if let Some(parent) = final_path.parent() {
                    dirs_to_sync.insert(parent.to_path_buf());
                }
            }

            #[cfg(not(windows))]
            if all_succeeded {
                for dir in &dirs_to_sync {
                    if let Ok(dir_file) = std::fs::File::open(dir) {
                        let _ = dir_file.sync_all();
                    }
                }
            }
        }

        // Phase 3: Cleanup on failure
        if !all_succeeded {
            for (temp_path, _, _) in &pending_snapshots {
                let _ = std::fs::remove_file(temp_path);
            }
            return Err(Error::internal(
                "snapshot creation failed, all temp files cleaned up",
            ));
        }

        // Phase 4: Write snapshot metadata
        let meta_path = snapshot_dir.join("snapshot_meta.bin");
        if let Err(e) = write_snapshot_metadata(&meta_path, 0) {
            eprintln!("Warning: Failed to write snapshot metadata: {}", e);
        }

        // Phase 4b: Save index and view definitions so --restore can recreate them.
        // Snapshot .bin files only contain row data + schema, not DDL objects.
        {
            let mut ddl_buf: Vec<u8> = Vec::new();
            // Magic + version
            ddl_buf.extend_from_slice(b"SDDL");
            ddl_buf.push(1); // version

            // Collect indexes
            let mut index_entries: Vec<Vec<u8>> = Vec::new();
            for (table_name, store) in stores.iter() {
                let _ = store.for_each_index(|index, identity| {
                    if index.index_type() == crate::core::IndexType::PrimaryKey {
                        return Ok(());
                    }
                    let meta = super::persistence::IndexMetadata {
                        name: index.name().to_string(),
                        table_name: table_name.clone(),
                        column_names: index.column_names().to_vec(),
                        column_ids: index.column_ids().to_vec(),
                        data_types: index.data_types().to_vec(),
                        is_unique: index.is_unique(),
                        index_type: index.index_type(),
                        hnsw_m: index.hnsw_m(),
                        hnsw_ef_construction: index.hnsw_ef_construction(),
                        hnsw_ef_search: index.default_ef_search().map(|v| v as u16),
                        hnsw_distance_metric: index.hnsw_distance_metric(),
                        identity,
                    };
                    index_entries.push(meta.serialize());
                    Ok(())
                });
            }
            ddl_buf.extend_from_slice(&(index_entries.len() as u32).to_le_bytes());
            for entry in &index_entries {
                ddl_buf.extend_from_slice(&(entry.len() as u32).to_le_bytes());
                ddl_buf.extend_from_slice(entry);
            }

            // Collect views
            let view_entries: Vec<Vec<u8>> = {
                let views = self.views.read();
                views.values().map(|v| v.serialize()).collect()
            };
            ddl_buf.extend_from_slice(&(view_entries.len() as u32).to_le_bytes());
            for entry in &view_entries {
                ddl_buf.extend_from_slice(&(entry.len() as u32).to_le_bytes());
                ddl_buf.extend_from_slice(entry);
            }

            // Append CRC32 checksum of the entire buffer
            let crc = crc32fast::hash(&ddl_buf);
            ddl_buf.extend_from_slice(&crc.to_le_bytes());

            // Write per-timestamp DDL file so timestamped restores get the correct
            // indexes/views that existed at that snapshot point.
            let ddl_path = snapshot_dir.join(format!("ddl-{}.bin", timestamp));
            let ddl_tmp = snapshot_dir.join(format!("ddl-{}.bin.tmp", timestamp));
            let ddl_result = (|| -> std::io::Result<()> {
                let f = std::fs::File::create(&ddl_tmp)?;
                std::io::Write::write_all(&mut &f, &ddl_buf)?;
                f.sync_all()?;
                std::fs::rename(&ddl_tmp, &ddl_path)?;
                #[cfg(not(windows))]
                if let Ok(dir) = std::fs::File::open(&snapshot_dir) {
                    let _ = dir.sync_all();
                }
                Ok(())
            })();
            if let Err(e) = ddl_result {
                eprintln!("Warning: Failed to write DDL metadata: {}", e);
                let _ = std::fs::remove_file(&ddl_tmp);
            }

            // Write per-batch manifest listing all tables in this snapshot.
            // Used by CLI restore to select a complete, coherent snapshot set
            // instead of guessing from individual table directories.
            let manifest_path = snapshot_dir.join(format!("manifest-{}.json", timestamp));
            let manifest_tmp = snapshot_dir.join(format!("manifest-{}.json.tmp", timestamp));
            let table_list: Vec<&str> = pending_snapshots
                .iter()
                .map(|(_, _, name)| name.as_str())
                .collect();
            let manifest_json = format!(
                "{{\"timestamp\":\"{}\",\"tables\":[{}]}}",
                timestamp,
                table_list
                    .iter()
                    .map(|t| {
                        // Escape JSON-special characters in table names
                        let escaped = t.replace('\\', "\\\\").replace('"', "\\\"");
                        format!("\"{}\"", escaped)
                    })
                    .collect::<Vec<_>>()
                    .join(",")
            );
            let manifest_result = (|| -> std::io::Result<()> {
                let f = std::fs::File::create(&manifest_tmp)?;
                std::io::Write::write_all(&mut &f, manifest_json.as_bytes())?;
                f.sync_all()?;
                std::fs::rename(&manifest_tmp, &manifest_path)?;
                Ok(())
            })();
            if let Err(e) = manifest_result {
                eprintln!("Warning: Failed to write snapshot manifest: {}", e);
                let _ = std::fs::remove_file(&manifest_tmp);
            }
        }

        // Phase 5: Cleanup old snapshots (read from live config, not immutable PM)
        let keep_snapshots = self.config.read().persistence.keep_snapshots.max(1) as usize;
        for (_, _, table_name) in &pending_snapshots {
            if schemas.contains_key(table_name) {
                let disk_store = super::snapshot::DiskVersionStore::new(&snapshot_dir, table_name);
                if let Ok(disk_store) = disk_store
                    && let Err(e) = disk_store.cleanup_old_snapshots(keep_snapshots)
                {
                    eprintln!(
                        "Warning: Failed to cleanup old snapshots for {}: {}",
                        table_name, e
                    );
                }
            }
        }

        // Snapshot directories for dropped tables are intentionally preserved.
        // Deleting them would make point-in-time restore unable to reconstruct
        // the database state from before the table was dropped.

        // Phase 6: Cleanup old ddl-*.bin files to match keep_snapshots limit.
        // Each snapshot writes a ddl-{timestamp}.bin; without cleanup these grow unbounded.
        {
            let mut ddl_files: Vec<std::path::PathBuf> = std::fs::read_dir(&snapshot_dir)
                .ok()
                .map(|entries| {
                    entries
                        .filter_map(|e| e.ok())
                        .map(|e| e.path())
                        .filter(|p| {
                            p.file_name()
                                .and_then(|n| n.to_str())
                                .is_some_and(|n| n.starts_with("ddl-") && n.ends_with(".bin"))
                        })
                        .collect()
                })
                .unwrap_or_default();
            if ddl_files.len() > keep_snapshots {
                ddl_files.sort();
                for old_ddl in &ddl_files[..ddl_files.len() - keep_snapshots] {
                    let _ = std::fs::remove_file(old_ddl);
                }
            }
        }

        // Cleanup old manifest-*.json files to match keep_snapshots limit.
        {
            let mut manifest_files: Vec<std::path::PathBuf> = std::fs::read_dir(&snapshot_dir)
                .ok()
                .map(|entries| {
                    entries
                        .filter_map(|e| e.ok())
                        .map(|e| e.path())
                        .filter(|p| {
                            p.file_name()
                                .and_then(|n| n.to_str())
                                .is_some_and(|n| n.starts_with("manifest-") && n.ends_with(".json"))
                        })
                        .collect()
                })
                .unwrap_or_default();
            if manifest_files.len() > keep_snapshots {
                manifest_files.sort();
                for old_m in &manifest_files[..manifest_files.len() - keep_snapshots] {
                    let _ = std::fs::remove_file(old_m);
                }
            }
        }

        Ok(())
    }

    /// Restore the database state from backup snapshots.
    /// If timestamp is None, restores from the latest valid snapshot per table.
    /// If timestamp is Some("YYYYMMDD-HHMMSS.fff"), restores from that specific snapshot.
    ///
    /// This is a destructive operation: all current data (hot buffer + volumes) is
    /// Restore indexes and views from a ddl.bin file saved by PRAGMA SNAPSHOT.
    /// Format: "SDDL" (4) + version (1) + index_count (u32) + entries + view_count (u32) + entries
    fn restore_ddl_from_bin(&self, data: &[u8]) {
        // Minimum: magic(4) + version(1) + crc(4)
        if data.len() < 9 || &data[0..4] != b"SDDL" {
            return;
        }

        // Verify CRC32: last 4 bytes are checksum of everything before
        let payload = &data[..data.len() - 4];
        let stored_crc = u32::from_le_bytes(data[data.len() - 4..].try_into().unwrap());
        let computed_crc = crc32fast::hash(payload);
        if stored_crc != computed_crc {
            eprintln!("Warning: ddl.bin CRC mismatch, skipping DDL restore");
            return;
        }

        let mut pos = 5; // skip magic + version

        // Read indexes
        if pos + 4 > data.len() {
            return;
        }
        let index_count = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;

        let stores = self.version_stores.read();
        for _ in 0..index_count {
            if pos + 4 > data.len() {
                break;
            }
            let entry_len = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            if pos + entry_len > data.len() {
                break;
            }
            let entry_data = &data[pos..pos + entry_len];
            pos += entry_len;

            if let Ok(meta) = super::persistence::IndexMetadata::deserialize(entry_data) {
                let table_lower = meta.table_name.to_lowercase();
                if let Some(store) = stores.get(&table_lower) {
                    match store.create_index_from_metadata_with_graph(&meta, false, None) {
                        Err(e) => eprintln!(
                            "Warning: Failed to recreate index '{}' on '{}': {}",
                            meta.name, meta.table_name, e
                        ),
                        // The resolved identity is kept; one from before
                        // identities is issued by the catalog copy that follows
                        Ok(()) => {
                            if let Some(identity) = meta.identity {
                                store.set_index_identity(&meta.name, identity);
                            }
                        }
                    }
                }
            }
        }
        drop(stores);

        // Read views
        if pos + 4 > data.len() {
            return;
        }
        let view_count = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;

        for _ in 0..view_count {
            if pos + 4 > data.len() {
                break;
            }
            let entry_len = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            if pos + entry_len > data.len() {
                break;
            }
            let entry_data = &data[pos..pos + entry_len];
            pos += entry_len;

            let Ok(view_def) = ViewDefinition::deserialize(entry_data) else {
                continue;
            };
            self.views
                .write()
                .insert(view_def.name.clone(), Arc::new(view_def));
        }
    }

    /// Restore the database from a backup snapshot, replacing all current data.
    fn restore_from_snapshot(&self, timestamp: Option<&str>) -> Result<String> {
        if !self.is_open() || !self.opened.load(Ordering::Acquire) {
            return Err(Error::EngineNotOpen);
        }
        // A restore replaces every table, and a read-only one takes no change
        for mgr in self.segment_managers.read().values() {
            mgr.check_replaceable()?;
        }

        let pm = match self.persistence.as_ref() {
            Some(pm) if pm.is_enabled() => pm,
            _ => {
                return Err(Error::internal(
                    "PRAGMA RESTORE requires a persistent database",
                ))
            }
        };

        let snapshot_dir = pm.path().join("snapshots");
        if !snapshot_dir.exists() {
            return Err(Error::internal("No snapshots directory found"));
        }

        // Claim the compaction slot so no background compaction can start
        // during restore. A detached compaction thread holds old
        // SegmentManager Arcs and could persist pre-restore segments
        // after we clear the segment manager map.
        while self
            .compaction_running
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            #[allow(clippy::disallowed_methods)]
            // only a background thread holds it; wasm32 has none
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        // Drop guard: release the compaction slot on any early return.
        let _compaction_guard = AtomicBoolGuard(&self.compaction_running);

        // Acquire checkpoint_mutex to prevent concurrent seal/compact/snapshot
        let _checkpoint_guard = self.checkpoint_mutex.lock();

        // Stop accepting new transactions and wait for active ones to drain
        self.registry.stop_accepting_transactions();
        let remaining = self
            .registry
            .wait_for_active_transactions(std::time::Duration::from_secs(5));
        if remaining > 0 {
            self.registry.start_accepting_transactions();
            return Err(Error::internal(format!(
                "Cannot restore: {} active transactions still running",
                remaining
            )));
        }

        // Find matching snapshot files per table
        let mut snapshot_files: Vec<(String, std::path::PathBuf)> = Vec::new();
        let table_dirs = match std::fs::read_dir(&snapshot_dir) {
            Ok(entries) => entries,
            Err(e) => {
                self.registry.start_accepting_transactions();
                return Err(Error::internal(format!(
                    "Cannot read snapshots directory: {}",
                    e
                )));
            }
        };

        // When no timestamp is given, find the latest manifest-*.json to get the
        // coherent table list from that snapshot batch. This prevents resurrecting
        // tables that were dropped between snapshots.
        let effective_tables: Option<Vec<String>> = if timestamp.is_none() {
            let mut manifests: Vec<std::path::PathBuf> = std::fs::read_dir(&snapshot_dir)
                .ok()
                .into_iter()
                .flatten()
                .flatten()
                .filter_map(|e| {
                    let p = e.path();
                    if p.extension().and_then(|e| e.to_str()) == Some("json")
                        && p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| n.starts_with("manifest-"))
                    {
                        Some(p)
                    } else {
                        None
                    }
                })
                .collect();
            manifests.sort();
            if let Some(latest) = manifests.last() {
                if let Ok(data) = std::fs::read_to_string(latest) {
                    // manifest-*.json is {"timestamp":"...","tables":["t1","t2"]}
                    let parsed: serde_json::Value = serde_json::from_str(&data).unwrap_or_default();
                    let tables: Vec<String> = parsed
                        .get("tables")
                        .and_then(|v| v.as_array())
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|v| v.as_str().map(String::from))
                                .collect()
                        })
                        .unwrap_or_default();
                    if !tables.is_empty() {
                        Some(tables)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        for entry in table_dirs.flatten() {
            if !entry.file_type().map(|ft| ft.is_dir()).unwrap_or(false) {
                continue;
            }
            let table_name = entry.file_name().to_string_lossy().to_string();

            // Skip tables not in the manifest (prevents resurrecting dropped tables)
            if let Some(ref tables) = effective_tables
                && !tables.iter().any(|t| t.eq_ignore_ascii_case(&table_name))
            {
                continue;
            }

            let paths = Self::find_snapshots_newest_first(&entry.path());

            if let Some(ts) = timestamp {
                let target = format!("snapshot-{}.bin", ts);
                if let Some(path) = paths
                    .iter()
                    .find(|p| p.file_name().and_then(|n| n.to_str()) == Some(target.as_str()))
                {
                    snapshot_files.push((table_name, path.clone()));
                }
            } else if let Some(path) = paths.first() {
                snapshot_files.push((table_name, path.clone()));
            }
        }

        if snapshot_files.is_empty() {
            self.registry.start_accepting_transactions();
            return Err(Error::internal("No matching snapshots found"));
        }

        // Every table is read before the destructive step, so a snapshot or
        // volume that cannot be read, or a row no table stores, fails the
        // restore while the WAL and volumes are still there
        let mut restored = Vec::with_capacity(snapshot_files.len());
        for (table_name, path) in &snapshot_files {
            match self.read_backup_table(path) {
                Ok(table) => {
                    // A table of the row identity's name serves DDL alone from the
                    // moment it loads, should the restore stop after it
                    if table.schema.check_column_names().is_err() {
                        self.ddl.reserved_names.store(true, Ordering::Release);
                    }
                    restored.push(table);
                }
                Err(e) => {
                    self.registry.start_accepting_transactions();
                    return Err(Error::internal(format!(
                        "Snapshot validation failed for table {}: {}",
                        table_name, e
                    )));
                }
            }
        }

        // === Load DDL metadata (indexes + views) ===
        // Use per-timestamp DDL file (ddl-{ts}.bin) matching the snapshot data.
        // For timestamped restore: use exact match. For latest restore: extract the
        // oldest timestamp from the selected snapshot files (conservative — ensures
        // DDL is never newer than any table data being restored).
        let ddl_data = {
            let effective_ts = if timestamp.is_some() {
                timestamp.map(|s| s.to_string())
            } else {
                // Extract oldest timestamp from selected snapshot filenames.
                // Format: "snapshot-YYYYMMDD-HHMMSS.fff.bin"
                snapshot_files
                    .iter()
                    .filter_map(|(_, path)| {
                        path.file_name()
                            .and_then(|n| n.to_str())
                            .and_then(|n| n.strip_prefix("snapshot-"))
                            .and_then(|n| n.strip_suffix(".bin"))
                            .map(|ts| ts.to_string())
                    })
                    .min()
            };
            let ddl_path = match &effective_ts {
                Some(ts) => snapshot_dir.join(format!("ddl-{}.bin", ts)),
                None => snapshot_dir.join("ddl.bin"),
            };
            if ddl_path.exists() {
                std::fs::read(&ddl_path).ok()
            } else if timestamp.is_some() {
                // Timestamped restore with missing DDL: fail rather than silently
                // using current indexes/views which may not match the snapshot data.
                self.registry.start_accepting_transactions();
                return Err(Error::internal(format!(
                    "DDL metadata file not found for timestamp '{}'. Cannot restore indexes/views accurately.",
                    timestamp.unwrap()
                )));
            } else {
                None
            }
        };

        // Fallback: if no DDL file (latest restore only), save current indexes from memory
        let saved_indexes: Vec<(String, super::persistence::IndexMetadata)> = if ddl_data.is_some()
        {
            Vec::new() // Will use DDL file instead
        } else {
            let stores = self.version_stores.read();
            let mut indexes = Vec::new();
            for (table_name, store) in stores.iter() {
                let _ = store.for_each_index(|index, identity| {
                    if index.index_type() == crate::core::IndexType::PrimaryKey {
                        return Ok(());
                    }
                    indexes.push((
                        table_name.clone(),
                        super::persistence::IndexMetadata {
                            name: index.name().to_string(),
                            table_name: table_name.clone(),
                            column_names: index.column_names().to_vec(),
                            column_ids: index.column_ids().to_vec(),
                            data_types: index.data_types().to_vec(),
                            is_unique: index.is_unique(),
                            index_type: index.index_type(),
                            hnsw_m: index.hnsw_m(),
                            hnsw_ef_construction: index.hnsw_ef_construction(),
                            hnsw_ef_search: index.default_ef_search().map(|v| v as u16),
                            hnsw_distance_metric: index.hnsw_distance_metric(),
                            identity,
                        },
                    ));
                    Ok(())
                });
            }
            indexes
        };

        // Save current views as fallback (if no ddl.bin)
        let saved_views: Vec<Arc<ViewDefinition>> = if ddl_data.is_some() {
            Vec::new()
        } else {
            let views = self.views.read();
            views.values().cloned().collect()
        };

        // === Destructive step: clear current state ===

        // Close all version stores
        {
            let stores = self.version_stores.read();
            for store in stores.values() {
                store.close();
            }
        }

        // Clear segment managers and delete volume files on disk
        {
            let mut mgrs = self.segment_managers.write();
            for mgr in mgrs.values() {
                mgr.clear();
            }
            mgrs.clear();
        }

        // Delete all volume directories on disk
        let vol_dir = pm.path().join("volumes");
        if vol_dir.exists()
            && let Ok(entries) = std::fs::read_dir(&vol_dir)
        {
            for entry in entries.flatten() {
                if entry.file_type().map(|ft| ft.is_dir()).unwrap_or(false) {
                    let _ = std::fs::remove_dir_all(entry.path());
                }
            }
        }

        // Reset WAL: old entries contain post-snapshot DML that would
        // overwrite restored data if replayed on next open.
        // Truncate with LSN=1 to create a fresh WAL starting from the beginning.
        // The post-restore checkpoint will re-record DDL with correct LSNs.
        if let Err(e) = pm.truncate_wal(1) {
            eprintln!("Warning: WAL reset during restore: {}", e);
        }

        // Clear all in-memory state
        self.schemas.write().clear();
        self.version_stores.write().clear();
        self.views.write().clear();
        self.txn_version_stores.write().clear();
        self.snapshot_timestamps.write().clear();
        {
            let mut fk_cache = self.fk_reverse_cache.write();
            *fk_cache = (u64::MAX, crate::common::StringMap::default());
        }

        // === Load snapshot data ===
        let mut total_tables = 0u32;
        let mut total_rows = 0u64;

        for ((table_name, _), table) in snapshot_files.iter().zip(restored) {
            let BackupTable {
                schema,
                store,
                volume,
                scratch: _scratch,
                auto_increment,
            } = table;
            // Raises only: the ids the rows hold, synced below, keep the counter above them
            if let Some(counter) = auto_increment {
                store.set_auto_increment_counter(counter);
            }
            let name = schema.table_name_lower.clone();
            let load_result = self
                .install_table(schema, store, true)
                .and_then(|()| match volume {
                    Some(vol_path) => self.register_snapshot_volume(&name, &vol_path),
                    None => Ok(()),
                });
            #[cfg(feature = "test-failpoints")]
            let load_result = match crate::test_failpoints::restore_load_fails() {
                true => Err(Error::internal("injected restore load failure")),
                false => load_result,
            };

            match load_result {
                Ok(()) => {
                    total_tables += 1;
                    if let Some(store) = self.version_stores.read().get(table_name.as_str()) {
                        total_rows += store.committed_row_count() as u64;
                    }
                    // Also count rows in segment managers (loaded as volume)
                    if let Some(mgr) = self.segment_managers.read().get(table_name.as_str()) {
                        total_rows += mgr.total_row_count() as u64;
                    }
                }
                Err(e) => {
                    // Partial restore failure: some tables loaded, others not.
                    // Persist what we have so a crash doesn't lose everything.
                    if total_tables > 0 {
                        eprintln!(
                            "Warning: partial restore ({} tables loaded), persisting before error return",
                            total_tables
                        );
                        // Drop checkpoint_mutex before calling checkpoint_cycle_inner
                        // to avoid deadlock (it acquires the same mutex internally).
                        drop(_checkpoint_guard);
                        let _ = self.checkpoint_cycle_inner(true);
                    } else {
                        drop(_checkpoint_guard);
                    }
                    self.registry.start_accepting_transactions();
                    return Err(Error::internal(format!(
                        "Failed to restore table {}: {}",
                        table_name, e
                    )));
                }
            }
        }

        // === Post-restore ===

        // Recreate indexes and views from ddl.bin or fallback saved state.
        if let Some(ref data) = ddl_data {
            self.restore_ddl_from_bin(data);
        } else {
            // Fallback: recreate indexes from in-memory saved state
            let stores = self.version_stores.read();
            for (table_name, index_meta) in &saved_indexes {
                if let Some(store) = stores.get(table_name.as_str()) {
                    match store.create_index_from_metadata_with_graph(index_meta, false, None) {
                        Err(e) => eprintln!(
                            "Warning: Failed to recreate index '{}' on '{}': {}",
                            index_meta.name, table_name, e
                        ),
                        Ok(()) => {
                            if let Some(identity) = index_meta.identity {
                                store.set_index_identity(&index_meta.name, identity);
                            }
                        }
                    }
                }
            }
            drop(stores);

            // Fallback: recreate views from in-memory saved state
            for view_def in saved_views {
                self.views.write().insert(view_def.name.clone(), view_def);
            }
        }

        // Populate default values from DEFAULT expressions
        self.populate_schema_defaults();
        self.note_reserved_names();

        // Sync auto-increment counters from segment managers.
        // Without this, tables loaded as volumes would have stale counters
        // and new INSERTs could collide with existing row IDs.
        if let Err(error) = self.sync_auto_increment_from_segments() {
            self.registry.start_accepting_transactions();
            return Err(error);
        }

        // Increment schema epoch to invalidate all caches
        self.ddl
            .changed_all(self.ddl.schema_epoch.load(Ordering::Acquire) + 1);

        // Re-record DDL to WAL so table schemas survive WAL truncation
        if let Err(e) = self.rerecord_ddl_to_wal() {
            eprintln!(
                "Warning: Failed to re-record DDL to WAL after restore: {}",
                e
            );
        }

        // Drop the checkpoint guard BEFORE calling checkpoint_cycle_inner
        // since it acquires the same mutex internally
        drop(_checkpoint_guard);

        // Release the compaction slot before the forced compaction call.
        // The destructive restore phase is complete — segment managers are
        // repopulated, so a compaction here is safe.
        drop(_compaction_guard);

        // Force checkpoint to persist restored data to volumes BEFORE accepting
        // transactions. WAL was truncated, so data is only in memory until this
        // checkpoint. If this fails, the restored data is non-durable — return
        // an error so the caller knows the restore did not complete safely.
        self.checkpoint_cycle_inner(true).map_err(|e| {
            // Resume transactions so the database is usable even if non-durable
            self.registry.start_accepting_transactions();
            Error::Internal {
                message: format!("Restore data not persisted (crash may lose it): {}", e),
            }
        })?;
        let compaction_result = self.compact_after_checkpoint_forced();

        // Resume accepting transactions only after data is persisted
        self.registry.start_accepting_transactions();
        compaction_result?;

        Ok(format!(
            "Restored {} tables ({} rows) from snapshot",
            total_tables, total_rows
        ))
    }

    /// Checkpoint-to-volume cycle: seals committed hot rows into frozen
    /// volumes, re-records all DDL to WAL, persists manifests, and optionally
    /// truncates the WAL. When `force` is true, seals ALL hot rows
    /// regardless of threshold (used by PRAGMA CHECKPOINT and close_engine).
    /// When false, respects the normal seal thresholds (used by background thread).
    /// Lets the volumes whose publishing commit every reader sees be read as
    /// a seal's are: at or below the commits all complete and every live
    /// snapshot and view counts
    fn retire_volume_births(&self) {
        let mgrs: Vec<Arc<crate::storage::volume::manifest::SegmentManager>> = self
            .segment_managers
            .read()
            .values()
            .filter(|mgr| mgr.has_unborn())
            .cloned()
            .collect();
        if mgrs.is_empty() {
            return;
        }
        let complete = self.registry.safe_snapshot_cutoff();
        let floor = self
            .registry
            .min_reader_seq()
            .map_or(complete, |reader| reader.min(complete));
        for mgr in mgrs {
            mgr.retire_births(floor);
        }
    }

    fn checkpoint_cycle_inner(&self, force: bool) -> Result<()> {
        let Some(pm) = self
            .persistence
            .as_ref()
            .as_ref()
            .filter(|pm| pm.is_enabled())
        else {
            return Ok(());
        };

        // Serialize the entire cycle: prevent concurrent seal+compact from
        // the background thread and explicit PRAGMA CHECKPOINT.
        let _checkpoint_guard = self.checkpoint_mutex.lock();
        self.retire_volume_births();

        // Step 1: Seal hot rows into frozen volumes (the actual checkpoint).
        // Sealed rows are written to .vol files and removed from the hot buffer.
        // When force=true, bypass thresholds so ALL hot rows are sealed.
        if force {
            self.force_seal_all.store(true, Ordering::Release);
        }
        // Tables whose seal gave up waiting for the fence wait for the next
        // cycle, not for the second pass below
        let mut given_up = Vec::new();
        let mut seal_result = self.seal_hot_buffers(&mut given_up);
        if force {
            self.force_seal_all.store(false, Ordering::Release);
        }
        // Step 2: Force-seal any remaining small tables so all hot buffers
        // are empty. The first seal pass (Step 1) uses incremental thresholds
        // and may leave small tables (metrics, logs, etc.) unsealed. Without
        // draining them, all_hot_empty is never true and WAL never truncates.
        let all_hot_empty = {
            let stores = self.version_stores.read();
            stores
                .values()
                .all(|store| store.committed_row_count() == 0)
        };

        if seal_result.is_ok() && !all_hot_empty && !force {
            // Force-seal the stragglers (small tables below threshold)
            self.force_seal_all.store(true, Ordering::Release);
            seal_result = self.seal_hot_buffers(&mut given_up);
            self.force_seal_all.store(false, Ordering::Release);
        }

        {
            // Under the mutex, so a writer between its check and its wait
            // cannot miss this wakeup
            let _admission = self.hot_limits.admission.0.lock();
            self.hot_limits.admission.1.notify_all();
        }
        seal_result?;

        // Step 3: the catalog copies go into the WAL, one sync making them
        // and every record before them durable. The boundary is the LSN just
        // before them, so a recovery knows every table before any record
        // that names it. A failure leaves the boundary where it was.
        // The renames are counted under the DDL guard a rename holds through
        // its record, so every one counted lies before the boundary
        let renames_before = {
            let _ddl = self.ddl_guard();
            self.renames.load(Ordering::Acquire)
        };
        let copied = if self.may_cut() {
            self.rerecord_ddl_to_wal()?
        } else {
            // A table left hot, by a seal given up or rows committed since,
            // is durable by the log alone, which no sync mode has synced yet
            pm.sync_wal()?;
            None
        };
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::catalog_copies_written();

        // Then a brief fence: block commits just long enough to check that
        // all hot buffers are still empty. NO disk I/O inside the fence.
        // If they aren't, we skip WAL truncation this cycle and let the next
        // cycle's bulk seal drain them.
        let (checkpoint_lsn, settled_at) = match copied {
            None => (0, None),
            Some((boundary, written, counters)) => match self
                .seal_fence
                .try_write_for(std::time::Duration::from_secs(15))
            {
                // In-flight commits finished (they held the read lock)
                Some(_fence) if self.may_cut() => (boundary, Some((written, counters))),
                Some(_fence) => (0, None),
                None => {
                    eprintln!("Warning: seal_fence timeout, skipping WAL truncation");
                    (0, None)
                }
            },
        };

        #[cfg(feature = "test-failpoints")]
        if checkpoint_lsn > 0 {
            crate::test_failpoints::checkpoint_cut_taken();
        }

        // Step 4: Persist manifests (includes tombstones + checkpoint_lsn).
        // checkpoint_lsn is > 0 only when all hot buffers are empty (fully sealed).
        // Track success: WAL truncation is only safe if ALL manifests are durable.
        let mut manifest_error = None;
        {
            // Collect Arc clones under the read lock, then drop the lock
            // before doing file I/O to avoid blocking writers.
            let mgr_arcs: Vec<_> = {
                let mgrs = self.segment_managers.read();
                mgrs.values().cloned().collect()
            };
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::checkpoint_managers_taken();
            for mgr in mgr_arcs.iter() {
                // Written out under the DDL guard, so the manifest never shows a
                // statement halfway: its schema change, its log record and its
                // manifest record go out together or not at all
                let _ddl = self.ddl_guard();
                // A read-only or unsettled table's manifest stays the file it
                // is; asked under the guard the open leaves a table so under
                if mgr.keeps_its_files() {
                    continue;
                }
                if checkpoint_lsn > 0 {
                    mgr.manifest_mut().checkpoint_lsn = checkpoint_lsn;
                }
                if let Err(e) = mgr.persist_manifest_only() {
                    eprintln!(
                        "Warning: Failed to persist manifest for {}: {}",
                        mgr.table_name(),
                        e
                    );
                    manifest_error.get_or_insert(e);
                }
            }
        }
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::checkpoint_manifests_persisted();

        // The boundary is published once every manifest holds it: an open
        // that finds a manifest at 0 replays from the published boundary, so
        // one published before the manifests skipped rows only they listed
        if checkpoint_lsn > 0
            && manifest_error.is_none()
            && let Some(ref pm) = *self.persistence
        {
            pm.publish_checkpoint(checkpoint_lsn)?;
        }

        // Step 5: Truncate WAL BEFORE compaction.
        // WAL truncation only depends on seal + manifest persist, not compaction.
        // Running compaction first (30+ seconds) delays truncation and extends
        // the checkpoint window unnecessarily.
        // checkpoint_lsn > 0 already guarantees all_hot_empty was true inside
        // the fence. Don't re-check the outer all_hot_empty (stale, checked
        // before fence when continuous inserts make it always false).
        if checkpoint_lsn > 0 && manifest_error.is_none() {
            match pm.truncate_wal(checkpoint_lsn) {
                // The log holds no rename counted before the boundary now; the
                // count is compared under the lock a rename counts under
                Ok(()) => {
                    *self.settled.lock() = settled_at.map(|(lsn, counters)| Settled {
                        lsn,
                        counters: (counters.iter())
                            .map(|(store, counter)| (Arc::downgrade(store), *counter))
                            .collect(),
                    });
                    let mut renamed = self.renamed_since_cut.lock();
                    if self.renames.load(Ordering::Acquire) == renames_before {
                        renamed.clear();
                    }
                }
                Err(e) => eprintln!("Warning: Failed to truncate WAL: {}", e),
            }
        }

        // A WAL any step above poisoned, its error swallowed or not, refuses every write
        if let Some(ref pm) = *self.persistence {
            pm.check_wal_writable()?;
        }
        // A manifest left behind keeps the boundary, and the caller learns why
        manifest_error.map_or(Ok(()), Err)
    }

    /// Refuses the open when a table holds a TIMESTAMP an older build stored
    /// that this build does not (`retype::refuse_unstored_timestamps`);
    /// called once the log is replayed, before anything is written
    fn refuse_unstored_timestamps(&self) -> Result<()> {
        // A table missing a listed volume is read at the open that has it
        let tables: Vec<String> = {
            let mgrs = self.segment_managers.read();
            let unavailable = |table: &String| mgrs.get(table).is_some_and(|m| m.is_unavailable());
            let stores = self.version_stores.read();
            stores.keys().filter(|t| !unavailable(t)).cloned().collect()
        };
        let shared = retype::Shared {
            version_stores: &self.version_stores,
            segment_managers: &self.segment_managers,
            persistence: &self.persistence,
            registry: &self.registry,
            schemas: &self.schemas,
            ddl: &self.ddl,
            replaying: false,
            leap_seconds: false,
        };
        for table in &tables {
            if let Some(unread) = retype::refuse_unstored_timestamps(&shared, table)? {
                self.mark_unread(table, format!("a volume does not read: {unread}"));
            }
        }
        Ok(())
    }

    /// Rewrites every table's volumes that hold a column in another type
    /// than its schema's, the table validated first; called at open once the
    /// log is replayed
    fn repair_retyped_volumes(&self) -> Result<()> {
        // A table missing a listed volume is repaired at the open that has it
        let tables: Vec<String> = self
            .segment_managers
            .read()
            .iter()
            .filter(|(_, mgr)| !mgr.is_unavailable())
            .map(|(table, _)| table.clone())
            .collect();
        let _ddl = self.ddl_guard();
        let shared = retype::Shared {
            version_stores: &self.version_stores,
            segment_managers: &self.segment_managers,
            persistence: &self.persistence,
            registry: &self.registry,
            schemas: &self.schemas,
            ddl: &self.ddl,
            replaying: false,
            leap_seconds: false,
        };
        for table in tables {
            retype::repair_retyped_volumes(&shared, &table)?;
        }
        Ok(())
    }

    /// Pins the column names of every table whose manifest holds a rename
    /// with no version (`column_pin`); called at open once the volumes are
    /// repaired. A table whose outputs could not be written is left
    /// read-only, one that cannot be settled unavailable
    fn pin_column_names(&self) {
        let tables: Vec<String> = (self.segment_managers.read().iter())
            .filter(|(_, mgr)| !mgr.is_restricted())
            .map(|(table, _)| table.clone())
            .collect();
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::column_pins_next();
        let _ddl = self.ddl_guard();
        let shared = retype::Shared {
            version_stores: &self.version_stores,
            segment_managers: &self.segment_managers,
            persistence: &self.persistence,
            registry: &self.registry,
            schemas: &self.schemas,
            ddl: &self.ddl,
            replaying: false,
            leap_seconds: false,
        };
        for table in tables {
            match column_pin::pin_column_names(&shared, &table) {
                Ok(_) => {}
                Err(failure @ column_pin::PinFailure::OutputNotWritten(_)) => {
                    self.mark_read_only(&table, failure.reason());
                }
                Err(failure @ column_pin::PinFailure::Unsettled(_)) => {
                    self.mark_unsettled(&table, failure.reason());
                }
            }
        }
    }

    /// Whether the files hold every change: no commit in flight, and the
    /// log, every table's id counter and nothing to seal as last settled
    fn files_settled(&self, pm: &PersistenceManager) -> bool {
        let Some(_fence) = (self.seal_fence).try_write_for(std::time::Duration::from_secs(15))
        else {
            return false;
        };
        let settled = self.settled.lock();
        let Some(settled) = settled.as_ref() else {
            return false;
        };
        if pm.current_lsn() != settled.lsn || !self.may_cut() {
            return false;
        }
        let stores = self.version_stores.read().len();
        stores == settled.counters.len()
            && (settled.counters.iter()).all(|(store, counter)| {
                store
                    .upgrade()
                    .is_some_and(|store| store.get_auto_increment_counter() == *counter)
            })
    }

    /// Whether the log up to now may go once the manifests are written:
    /// every committed row is in a volume, no table misses a listed volume
    /// (a DELETE of a row only it holds is recorded nowhere else), no
    /// column type change is left without its manifest, and no volume load
    /// has rows in the log ahead of its commit marker
    fn may_cut(&self) -> bool {
        let sealed = {
            let stores = self.version_stores.read();
            stores
                .values()
                .all(|store| store.committed_row_count() == 0 && !store.is_cold_restricted())
        };
        sealed && !self.has_incomplete_change() && self.volume_loads.load(Ordering::Acquire) == 0
    }

    /// Whether a table holds a column type change durable in the log whose
    /// manifest is not written
    fn has_incomplete_change(&self) -> bool {
        self.segment_managers
            .read()
            .values()
            .any(|mgr| mgr.has_incomplete_change())
    }

    /// Removes each directory from before ids that no table names and that
    /// holds no volume file: a build that kept a dropped table's manifest
    /// left it. The caller has read the whole log, so the catalog is whole
    fn remove_directories_no_table_names(&self) {
        let left: Vec<_> = {
            let stores = self.version_stores.read();
            let mgrs = self.segment_managers.read();
            let named = |mgr: &Arc<crate::storage::volume::manifest::SegmentManager>| {
                (mgrs.iter()).any(|(name, live)| {
                    Arc::ptr_eq(live, mgr) && stores.contains_key(name.as_str())
                })
            };
            (mgrs.iter())
                .filter(|(_, mgr)| {
                    mgr.table_id().is_none() && !named(mgr) && !holds_volume_file(mgr)
                })
                .map(|(name, mgr)| (name.to_string(), Arc::clone(mgr)))
                .collect()
        };
        for (name, mgr) in left {
            self.segment_managers.write().remove(name.as_str());
            if let Err(e) = remove_dropped_table_files(&self.persistence, &name, Some(&mgr)) {
                eprintln!(
                    "Warning: Failed to remove the directory of '{}': {}",
                    name, e
                );
            }
        }
    }

    /// Gives every table created before ids an id, written into its manifest
    /// where it lies, when the log may be cut and each one's manifest holds
    /// the boundary `from_lsn` the open replayed from; whether any took one.
    /// A directory that holds a volume file and has no table, or has a table,
    /// no manifest and any file but an unfinished manifest, leaves all as it is
    fn give_older_tables_ids(&self, pm: &PersistenceManager, from_lsn: u64) -> Result<bool> {
        if !self.may_cut() {
            return Ok(false);
        }
        let _ddl = self.ddl_guard();
        let mut older: Vec<String> = Vec::new();
        {
            let stores = self.version_stores.read();
            let mgrs = self.segment_managers.read();
            for (name, mgr) in mgrs.iter().filter(|(_, mgr)| mgr.table_id().is_none()) {
                if !stores.contains_key(name.as_str()) {
                    if holds_volume_file(mgr) {
                        return Ok(false);
                    }
                    continue;
                }
                if from_lsn == 0
                    || mgr.table_name().as_str() != name
                    || mgr.manifest().checkpoint_lsn != from_lsn
                {
                    return Ok(false);
                }
                older.push(name.clone());
            }
            let volumes = pm.path().join("volumes");
            for name in stores
                .keys()
                .filter(|name| !mgrs.contains_key(name.as_str()))
            {
                // A stopped write of the first manifest left its directory, at most with this
                let unfinished = std::fs::read_dir(volumes.join(name)).map(|mut entries| {
                    entries.all(|e| e.is_ok_and(|e| e.file_name() == "manifest.manifest.tmp"))
                });
                match unfinished {
                    Ok(true) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    _ => return Ok(false),
                }
                older.push(name.clone());
            }
        }
        older.sort();
        for name in &older {
            self.get_or_create_segment_manager(name)
                .take_id(crate::storage::volume::manifest::TableId::generate())?;
        }
        Ok(!older.is_empty())
    }

    /// Makes durable the manifests of the tables that took ids and their
    /// directories, checkpoints so that the log restates every table with its
    /// id, fails unless the boundary passed `from_lsn`, the records up to which
    /// may name a table without its id, then moves each directory that awaits it
    fn move_tables_to_id_directories(&self, pm: &PersistenceManager, from_lsn: u64) -> Result<()> {
        let mut awaiting: Vec<_> = (self.segment_managers.read().values())
            .filter(|mgr| mgr.awaits_move())
            .cloned()
            .collect();
        // A read-only table's manifest takes no boundary, so the log is not cut
        let kept = (self.segment_managers.read().values())
            .find(|mgr| mgr.keeps_its_files())
            .cloned();
        if let Some(kept) = kept {
            return Err(Error::internal(format!(
                "cannot record the ids of the tables that took one: table '{}' takes no \
                 change in this open (the next open tries again)",
                kept.table_name()
            )));
        }
        let dirs: Vec<_> = awaiting.iter().filter_map(|mgr| mgr.table_dir()).collect();
        crate::storage::volume::manifest::sync_table_directories(
            &pm.path().join("volumes"),
            &dirs,
        )?;
        self.checkpoint_cycle_inner(true)?;
        let cut = (self.segment_managers.read().values())
            .map(|mgr| mgr.manifest().checkpoint_lsn)
            .min();
        if !cut.is_some_and(|cut| cut > from_lsn) {
            return Err(Error::internal(
                "cannot record the ids of the tables that took one: the checkpoint did \
                 not cut the log (the next open tries again)",
            ));
        }
        awaiting.sort_by_key(|mgr| mgr.table_name());
        let _ddl = self.ddl_guard();
        for mgr in &awaiting {
            mgr.move_to_id_directory()?;
        }
        Ok(())
    }

    /// Run compaction synchronously under the compaction_running flag.
    /// The flag prevents concurrent compaction from background and forced
    /// callers. Clears the flag on exit (including panics via drop guard).
    fn run_compaction_guarded(&self) -> Result<()> {
        let _guard = AtomicBoolGuard(&self.compaction_running);
        self.compact_volumes()
    }

    /// Builds side files for up to `limit` volumes the query path cannot
    /// serve although the catalog indexes one of their columns: sealed
    /// before the index existed, refused or failed at seal, written in an
    /// earlier format, which a pass rebuilds in the current one, or built
    /// for an index recreated since. One volume at a time, each table's
    /// candidates oldest first from where the last pass left off, each
    /// admitted into half the builds budget when the ledger is idle,
    /// staged beside its volume, and published under the DDL guard once
    /// it covers every current identity and its segment is still
    /// registered, at the path the segment's file has then. A volume with
    /// no side file at all is built before one whose side file is of an
    /// earlier format. A pass already running, or an engine closing,
    /// makes this one a no-op.
    pub fn backfill_side_files(&self, limit: usize) -> Result<BackfillReport> {
        use crate::storage::volume::secondary::{
            advances, serves_all, side_path_for, stage_side_for, SideBuild, INDEX_BUILDS,
        };
        let mut report = BackfillReport::default();
        if self.closing.load(Ordering::Acquire)
            || self
                .backfill_running
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
        {
            return Ok(report);
        }
        let _guard = AtomicBoolGuard(&self.backfill_running);
        let mut tables: Vec<_> = {
            let stores = self.version_stores.read();
            let mgrs = self.segment_managers.read();
            stores
                .iter()
                .filter_map(|(name, store)| {
                    mgrs.get(name)
                        .filter(|mgr| !mgr.is_restricted())
                        .map(|mgr| (name.clone(), Arc::clone(store), Arc::clone(mgr)))
                })
                .collect()
        };
        tables.sort_by(|a, b| a.0.cmp(&b.0));
        // The physical columns of `defs` a segment holds in their domain,
        // through its captured mapping: an added column the volume has none
        // of, and a dropped one, are no business of its side file
        let wanted_of = |cs: &crate::storage::volume::manifest::ColdSegment,
                         defs: &[crate::storage::volume::side_index::SideIndexDef]|
         -> Vec<crate::storage::volume::side_index::SideTarget> {
            defs.iter()
                .filter_map(|def| {
                    let components = def
                        .components
                        .iter()
                        .map(|component| {
                            let physical = cs.physical_column(component.column as usize)?;
                            let stored = *cs.volume.meta.column_types.get(physical)?;
                            // A side file `side_for` would not read is not built
                            let read = !cs.volume.meta.legacy_timestamps.contains(&physical);
                            (read
                                && crate::storage::volume::side_index::Domain::of(stored)
                                    == Some(component.domain))
                            .then_some((physical, component.domain))
                        })
                        .collect::<Option<_>>()?;
                    Some(crate::storage::volume::side_index::SideTarget {
                        identity: def.identity,
                        kind: def.kind,
                        components,
                    })
                })
                .collect()
        };
        // Every candidate of every table first, so what is left is counted
        // whole: the volumes with no side file, then those with one, each
        // in table then segment order, then the volumes earlier passes
        // could not build, longest waiting first
        let mut work: Vec<(usize, u64, bool)> = Vec::new();
        let mut identities_of: Vec<(Vec<crate::storage::volume::side_index::SideIndexDef>, u64)> =
            Vec::with_capacity(tables.len());
        for (index, (_, store, mgr)) in tables.iter().enumerate() {
            // The identities and the definition they belong to, together
            let (identities, definition) = {
                let _ddl = self.ddl_guard();
                (store.side_index_defs(), mgr.definition_epoch())
            };
            let snapshot = mgr.cold_snapshot();
            let candidates: Vec<(u64, bool)> = if identities.is_empty() {
                Vec::new()
            } else {
                snapshot
                    .seg_ids
                    .iter()
                    .copied()
                    .filter_map(|seg_id| {
                        let cs = snapshot.segs.get(&seg_id)?;
                        let wanted = wanted_of(cs, &identities);
                        // A file of an earlier format is rewritten even when it records every entry
                        let has_side = cs.side.is_some();
                        let served = cs
                            .side
                            .as_ref()
                            .is_some_and(|side| serves_all(side, &wanted));
                        (!wanted.is_empty() && !served).then_some((seg_id, has_side))
                    })
                    .collect()
            };
            work.extend(
                candidates
                    .into_iter()
                    .map(|(id, has_side)| (index, id, has_side)),
            );
            identities_of.push((identities, definition));
        }
        let mut deferred = self.backfill_deferred.lock();
        let candidates: KeySet<(&str, u64)> = work
            .iter()
            .map(|&(index, id, _)| (tables[index].0.as_str(), id))
            .collect();
        deferred.retain(|(table, segment)| candidates.contains(&(table.as_str(), *segment)));
        // A volume's place in the queue, one past it; 0 for one not queued
        let waiting: KeyMap<(&str, u64), usize> = deferred
            .iter()
            .enumerate()
            .map(|(at, (table, segment))| ((table.as_str(), *segment), at + 1))
            .collect();
        work.sort_by_cached_key(|&(index, id, has_side)| {
            let at = waiting.get(&(tables[index].0.as_str(), id));
            (at.copied().unwrap_or(0), has_side, index, id)
        });
        drop(waiting);
        drop(deferred);
        let pending = work.len();
        for (index, seg_id, _) in work {
            if report.examined >= limit || self.closing.load(Ordering::Acquire) {
                break;
            }
            let (name, store, mgr) = &tables[index];
            let (identities, definition) = &identities_of[index];
            // Only into an idle ledger, and only into half of it: the seal
            // keeps the other half. A busy ledger ends the pass; the
            // volumes wait for the next one
            let ledger = INDEX_BUILDS.stats();
            if ledger.charged_bytes != 0 {
                break;
            }
            report.examined += 1;
            // Waits behind the rest until it is built and leaves the candidates
            let mut deferred = self.backfill_deferred.lock();
            deferred.retain(|(table, segment)| !(*segment == seg_id && table == name));
            deferred.push((name.clone(), seg_id));
            drop(deferred);
            let snapshot = mgr.cold_snapshot();
            let Some(cs) = snapshot.segs.get(&seg_id) else {
                report.discarded += 1;
                continue;
            };
            let wanted = wanted_of(cs, identities);
            let volume = match mgr.ensure_volume(seg_id) {
                Ok(Some(volume)) => volume,
                Ok(None) => {
                    report.discarded += 1;
                    continue;
                }
                Err(error) => {
                    eprintln!(
                        "Warning: backfill of volume {seg_id} of {} could not load it: {error}",
                        store.table_name()
                    );
                    report.failed += 1;
                    continue;
                }
            };
            let Some(file) = mgr.file_of(seg_id) else {
                report.discarded += 1;
                continue;
            };
            let path = file.path();
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::backfill_volume_loaded();
            let cap = (ledger.budget_bytes / 2) as usize;
            // The captured side file is held through the build: the entries
            // it already holds are copied from it
            let earlier = cs.side.as_deref();
            let mut staged =
                match stage_side_for(&volume, &path, seg_id, &wanted, Some(cap), earlier) {
                    Ok(SideBuild::Built(staged)) => staged,
                    Ok(SideBuild::Refused) => {
                        report.refused += 1;
                        continue;
                    }
                    Ok(SideBuild::Failed) => {
                        report.failed += 1;
                        continue;
                    }
                    Err(error) => {
                        eprintln!(
                            "Warning: backfill of volume {seg_id} of {} could not read it: {error}",
                            store.table_name()
                        );
                        report.failed += 1;
                        continue;
                    }
                };
            drop(volume);
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::side_backfilled();
            // Published under the DDL guard: the staged file followed to
            // where the volume's directory is now, a rename included; the
            // identities compared again through the segment's mapping as it
            // is now; the segment must still be registered; the file takes
            // the name of its generation beside the volume, and the file
            // attached before goes once its last holder lets go. Else the
            // staged file goes with its directory
            let _ddl = self.ddl_guard();
            // The volume's file owner knows where a rename moved it, whether
            // or not the segment is still registered, so a discard finds
            // the build directory too
            staged.relocate(&file.path());
            // Built for a definition a column change has since replaced
            if mgr.definition_epoch() != *definition {
                report.discarded += 1;
                #[cfg(feature = "test-failpoints")]
                crate::test_failpoints::stale_publication_discarded();
                continue;
            }
            let now = mgr.cold_snapshot();
            let current_path = now
                .segs
                .get(&seg_id)
                .and_then(|cs| cs.file.as_ref())
                .map(|f| f.path());
            if self.closing.load(Ordering::Acquire) {
                report.discarded += 1;
                break;
            }
            let Some(cs) = now.segs.get(&seg_id) else {
                report.discarded += 1;
                continue;
            };
            let Some(current_path) = current_path else {
                report.discarded += 1;
                continue;
            };
            let current = store.side_index_defs();
            let still_wanted = wanted_of(cs, &current);
            let covers = match staged.open() {
                Ok(built) => advances(&built, cs.side.as_deref(), &still_wanted),
                Err(_) => false,
            };
            if !covers {
                report.discarded += 1;
                continue;
            }
            let destination = side_path_for(&current_path, staged.generation());
            let side = match staged.publish(&destination, seg_id) {
                Ok(side) => side,
                Err(error) => {
                    eprintln!(
                        "Warning: backfill of volume {seg_id} of {} could not publish: {error}",
                        store.table_name()
                    );
                    report.failed += 1;
                    continue;
                }
            };
            match mgr.attach_side(seg_id, side) {
                Some(before) => {
                    report.built += 1;
                    let mut deferred = self.backfill_deferred.lock();
                    deferred.retain(|(table, segment)| !(*segment == seg_id && table == name));
                    drop(deferred);
                    if let Some(before) = before {
                        before.handle().retire();
                    }
                }
                None => {
                    // The segment left meanwhile, and its volume's handle
                    // takes the side file with it
                    report.discarded += 1;
                }
            }
        }
        report.left = pending - report.examined;
        Ok(report)
    }

    /// One volume of backfill on its own thread, when no pass is running
    /// and the engine is not closing
    #[cfg(not(target_arch = "wasm32"))]
    fn spawn_backfill(self: &Arc<Self>) {
        if self.backfill_running.load(Ordering::Acquire) || self.closing.load(Ordering::Acquire) {
            return;
        }
        let engine = Arc::clone(self);
        std::thread::spawn(move || {
            if let Err(e) = engine.backfill_side_files(1) {
                eprintln!("Warning: side index backfill failed: {}", e);
            }
        });
    }

    /// The identity the catalog issued to `index` on `table`, None when
    /// the table or the index is unknown or the index has none yet
    pub fn index_identity(&self, table: &str, index: &str) -> Option<u64> {
        self.get_version_store(&table.to_lowercase())
            .ok()
            .and_then(|store| store.index_identity(index))
    }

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

    /// Runs the compaction a checkpoint runs after its seal, without the
    /// checkpoint's cut
    #[cfg(feature = "test-failpoints")]
    pub fn compact_for_test(&self) -> Result<()> {
        self.compact_after_checkpoint_forced()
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

    /// Evict idle volume data to save memory. Volumes not accessed since the
    /// last epoch transition: hot → warm (drop decompressed) → cold (drop compressed).
    #[cfg(not(target_arch = "wasm32"))]
    fn evict_idle_volumes(&self) {
        let epoch = self.eviction_epoch.fetch_add(1, Ordering::Relaxed) + 1;
        // Publish to global so scanners stamp volumes with the correct epoch.
        // Use fetch_max so multiple engines only move the global forward.
        crate::storage::volume::writer::GLOBAL_EVICTION_EPOCH.fetch_max(epoch, Ordering::Relaxed);
        let mgrs = self.segment_managers.read();
        for mgr in mgrs.values() {
            mgr.evict_idle_volumes(epoch, false);
        }
    }

    /// Spawn compaction on a background thread. If compaction is already
    /// running, this is a no-op (the next checkpoint cycle will retry).
    /// Called from the background cleanup thread which owns Arc<Self>.
    #[cfg(not(target_arch = "wasm32"))]
    fn spawn_compaction(self: &Arc<Self>) {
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
    fn compact_after_checkpoint_forced(&self) -> Result<()> {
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

    /// Re-record all DDL entries to WAL after checkpoint.
    ///
    /// After WAL truncation, any CreateTable/CreateIndex/CreateView entries before
    /// the checkpoint LSN are lost. Re-recording them places fresh entries at
    /// the WAL head so they survive truncation and are replayed on recovery.
    /// Recovery also skips records below the boundary it starts from, so the
    /// copies are durable, with one sync for the batch, when this returns.
    ///
    /// Order matters: CreateTable must come before CreateIndex for the same table,
    /// because index replay needs the version store to exist.
    ///
    /// Returns the LSN just before the copies, from which a recovery replays
    /// them ahead of every later record, the LSN once they are written, and
    /// the id counters they carry. None, with nothing written, while an open
    /// transaction has created a table: a copy of it would commit it. None
    /// too when an id counter moved while the copies were written.
    fn rerecord_ddl_to_wal(&self) -> Result<Option<(u64, u64, CopiedCounters)>> {
        // One DDL statement at a time between the read of the catalog and
        // the records written from it: a statement landing in between
        // would replay before the records that carry the state it changed
        let ddl = self.ddl_guard();
        let mut counters: Vec<(Arc<VersionStore>, i64)> = Vec::new();
        // Collect CreateTable entries and table names in a single schemas lock
        let (table_entries, table_names_for_indexes): (Vec<(String, Vec<u8>)>, Vec<String>) = {
            let schemas = self.schemas.read();
            if !self.creating_txns.lock().is_empty() {
                return Ok(None);
            }
            // Each copy ends with the table's id and its id counter: the
            // rows that raised it may be deleted, and the log before the
            // cut goes
            let stores = self.version_stores.read();
            let mgrs = self.segment_managers.read();
            let entries = schemas
                .iter()
                .map(|(name, schema)| {
                    let mut data = Self::serialize_schema(schema);
                    let table_id = mgrs.get(name).and_then(|mgr| mgr.table_id());
                    let counter = stores.get(name).map(|store| {
                        let counter = store.get_auto_increment_counter();
                        counters.push((Arc::clone(store), counter));
                        counter
                    });
                    write_catalog_trailer(&mut data, table_id, counter);
                    (schema.table_name.clone(), data)
                })
                .collect();
            let names = schemas.keys().cloned().collect();
            (entries, names)
        };

        // Collect CreateIndex entries under version_stores lock, then drop
        let index_entries: Vec<(String, String, Vec<u8>)> = {
            let stores = self.version_stores.read();
            let mut entries = Vec::new();
            for table_name in &table_names_for_indexes {
                if let Some(store) = stores.get(table_name) {
                    let _ = store.for_each_index(|index, identity| {
                        // Skip PK indexes, they are auto-created from schema
                        if index.index_type() == crate::core::IndexType::PrimaryKey {
                            return Ok(());
                        }
                        let index_meta = super::persistence::IndexMetadata {
                            name: index.name().to_string(),
                            table_name: table_name.clone(),
                            column_names: index.column_names().to_vec(),
                            column_ids: index.column_ids().to_vec(),
                            data_types: index.data_types().to_vec(),
                            is_unique: index.is_unique(),
                            index_type: index.index_type(),
                            hnsw_m: index.hnsw_m(),
                            hnsw_ef_construction: index.hnsw_ef_construction(),
                            hnsw_ef_search: index.default_ef_search().map(|v| v as u16),
                            hnsw_distance_metric: index.hnsw_distance_metric(),
                            identity,
                        };
                        entries.push((
                            table_name.clone(),
                            index.name().to_string(),
                            index_meta.serialize(),
                        ));
                        Ok(())
                    });
                }
            }
            entries
        };

        // Collect CreateView entries under views lock, then drop
        let view_entries: Vec<(String, Vec<u8>)> = {
            let views = self.views.read();
            views
                .iter()
                .map(|(name, view_def)| (name.clone(), view_def.serialize()))
                .collect()
        };
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::catalog_copies_taken();

        if self.should_skip_wal() {
            return Ok(None);
        }
        let Some(pm) = self
            .persistence
            .as_ref()
            .as_ref()
            .filter(|pm| pm.is_enabled())
        else {
            return Ok(None);
        };

        // Tables first (schemas must exist before indexes), then indexes,
        // then views: one unit, one sync
        let tables = table_entries.len();
        let mut copies: Vec<(String, WALOperationType, Vec<u8>)> =
            Vec::with_capacity(tables + index_entries.len() + view_entries.len());
        copies.extend(
            table_entries
                .into_iter()
                .map(|(name, data)| (name, WALOperationType::CreateTable, data)),
        );
        let mut indexes = Vec::with_capacity(index_entries.len());
        for (table, index, data) in index_entries {
            copies.push((table.clone(), WALOperationType::CreateIndex, data));
            indexes.push((table, index));
        }
        copies.extend(
            view_entries
                .into_iter()
                .map(|(name, data)| (name, WALOperationType::CreateView, data)),
        );
        // The copies open a file of their own: the one before them holds
        // only records this checkpoint covers, and its truncation removes it
        pm.start_file_for_checkpoint()?;
        let before = pm.checkpoint_cut()?;
        let lsns = pm.record_catalog_copies(copies)?;
        let boundary = lsns.first().map_or(before, |&lsn| lsn.saturating_sub(1));
        let written = pm.current_lsn();

        // An index that reached here without an identity (a record or a
        // restore from before identities) takes its copy's LSN, the copy
        // being the first record that stands for it
        for ((table_name, index_name), &lsn) in indexes.iter().zip(lsns.iter().skip(tables)) {
            if let Ok(store) = self.get_version_store(table_name)
                && store.index_identity(index_name).is_none()
            {
                store.set_index_identity(index_name, lsn);
            }
        }
        // An id taken after its counter was read may belong to a write
        // recorded before the copies, whose counter is then below it
        let moved = counters
            .iter()
            .any(|(store, counter)| store.get_auto_increment_counter() != *counter);
        drop(ddl);
        Ok((!moved).then_some((boundary, written, counters)))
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
    fn name_binds(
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
        crate::test_failpoints::compaction_candidates_chosen();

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
            crate::test_failpoints::maintenance_schema_taken();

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
                let ts = mgr.tombstone_set_arc();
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
                                        .is_some_and(|&commit_seq| commit_seq < planned_limit)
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
                crate::test_failpoints::compaction_planned();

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
                    let ts = mgr.tombstone_set_arc();
                    #[cfg(feature = "test-failpoints")]
                    crate::test_failpoints::compaction_tombstones_taken(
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
            crate::test_failpoints::compaction_deduped(applied_tombstones.len());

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
                if let Err(e) = mgr.persist_manifest_only() {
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
                crate::test_failpoints::key_order_merged();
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
            crate::test_failpoints::side_files_built();
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::compaction_outputs_built();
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
                    crate::test_failpoints::stale_publication_discarded();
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
                crate::test_failpoints::side_files_compared();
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
            crate::test_failpoints::compaction_published();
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
            if let Err(e) = mgr.persist_manifest_only() {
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
    fn seal_hot_buffers(&self, given_up: &mut Vec<Arc<VersionStore>>) -> Result<()> {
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
        crate::test_failpoints::seal_candidates_chosen();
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
            #[cfg(debug_assertions)]
            debug_assert!(store.matches_raw_seal_fence(&mgr));
            let generation = mgr.schema_generation();
            if generation & 1 != 0 {
                #[cfg(feature = "test-failpoints")]
                crate::test_failpoints::seal_passed_changing_table();
                continue;
            }
            let definition = mgr.definition_epoch();
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::seal_manager_taken();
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
            crate::test_failpoints::maintenance_schema_taken();

            // Extract rows AND a CowBTree snapshot (O(1) Arc clone).
            // The snapshot records each row's txn_id at extraction time.
            // classify_sealed_rows compares against it to detect concurrent
            // commits that modified a row after extraction.
            // Re-check snapshot and view state per-table to close the TOCTOU
            // window between the top-of-function check and extraction. A reader
            // that starts between those points would otherwise cause phantom reads.
            let per_table_cutoff = self.registry.min_reader_seq();
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::seal_cutoff_read();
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
            crate::test_failpoints::side_files_built();
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::seal_volumes_built();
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
                crate::test_failpoints::stale_publication_discarded();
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
            crate::test_failpoints::side_files_compared();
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
                    #[cfg(feature = "test-failpoints")]
                    crate::test_failpoints::seal_rows_classified();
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
                crate::test_failpoints::seal_rows_removed();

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
                crate::test_failpoints::seal_indexes_cleaned();

                // Clear tombstones for sealed row_ids INSIDE the fence.
                {
                    let skip_set: KeySet<i64> = outcome
                        .dead
                        .iter()
                        .chain(&outcome.deferred)
                        .copied()
                        .collect();
                    // The map is let go before the removal, so this reference
                    // alone never makes it copy the map
                    let sealed_ids = {
                        let ts = mgr.tombstone_set_arc();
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
        crate::test_failpoints::transaction_begun();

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

impl MVCCEngine {
    /// The rows `row_ids` name in the latest committed state, None unless no
    /// commit published to the table across the read: a commit that has
    /// published its rows or tombstones and is not visible yet would leave a
    /// row half read. A sealed row reads only the columns `needed` marks,
    /// the others null
    pub(crate) fn fetch_rows_by_ids_settled(
        &self,
        table_name: &str,
        row_ids: &[i64],
        token: crate::storage::mvcc::version_store::LayoutToken,
        needed: Option<&[bool]>,
    ) -> Result<Option<crate::core::RowVec>> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }
        let store = self.get_version_store(table_name)?;
        self.check_cold_available(table_name, &store)?;
        let epoch = store.publish_epoch_if_quiet();
        self.fetch_rows_by_ids_in(table_name, &store, row_ids, token, epoch, needed)
    }

    /// [`Self::fetch_rows_by_ids_settled`] from `store`, found by
    /// `table_name`, whose publish epoch the caller read as `epoch`
    #[inline(always)]
    fn fetch_rows_by_ids_in(
        &self,
        table_name: &str,
        store: &Arc<VersionStore>,
        row_ids: &[i64],
        token: crate::storage::mvcc::version_store::LayoutToken,
        epoch: Option<u64>,
        needed: Option<&[bool]>,
    ) -> Result<Option<crate::core::RowVec>> {
        if epoch.is_none() {
            return Ok(None);
        }
        let read_txn_id = INVALID_TRANSACTION_ID + 1;
        let mut result = store.get_visible_versions_batch(row_ids, read_txn_id.into());

        // Fall back to cold segments for rows not found in hot
        if result.len() < row_ids.len() {
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::pk_hot_rows_fetched();
            let mgr = self.get_or_create_segment_manager(table_name);
            // Hot rows found before the truncate count are read again after
            // it, and a truncate around the cold read is waited out and retried,
            // as is a seal around it, which removes the hot rows before it
            // clears their tombstones
            let mut stale = !result.is_empty();
            loop {
                let begun = mgr.destructions_begun();
                if mgr.is_destruction_in_progress() {
                    while mgr.is_destruction_in_progress() {
                        #[cfg(feature = "test-failpoints")]
                        crate::test_failpoints::destruction_waited();
                        std::thread::yield_now();
                    }
                    stale = true;
                    continue;
                }
                let generation = mgr.settled_seal_generation();
                if stale {
                    result = store.get_visible_versions_batch(row_ids, read_txn_id.into());
                }
                stale = true;
                if mgr.has_segments() {
                    let found_ids: crate::common::KeySet<i64> =
                        result.iter().map(|(id, _)| *id).collect();
                    // Only the volumes of complete commits hold committed rows
                    let cut = self.registry.commit_cut();
                    let cold_ids = row_ids.iter().copied().filter(|id| !found_ids.contains(id));
                    mgr.get_cold_rows_normalized(cold_ids, needed, &cut, &mut result)?;
                }
                if !mgr.is_destruction_in_progress()
                    && mgr.destructions_begun() == begun
                    && mgr.seal_generation() == generation
                {
                    break;
                }
            }
            // The manager was found by name: the table under it must still
            // be the store the schema came from
            if !Arc::ptr_eq(&self.get_version_store(table_name)?, store) {
                return Err(Error::SchemaChanged {
                    table: table_name.to_string(),
                });
            }
        }
        // The rows were captured in the layout the caller resolved for
        store.check_token(token)?;
        if store.publish_epoch_if_quiet() != epoch {
            return Ok(None);
        }
        Ok(Some(result))
    }

    /// An error when the open left one of `store`'s listed volumes unloaded:
    /// a read without a table handle refuses the table as a statement does
    #[inline]
    fn check_cold_available(&self, table_name: &str, store: &VersionStore) -> Result<()> {
        if store.is_cold_unavailable() {
            self.get_or_create_segment_manager(table_name)
                .check_available()?;
        }
        self.ddl.check_reserved(store)
    }

    /// Row `row_id` in the latest committed state: its hot version as the
    /// chain holds it whatever publishes, one row being read whole; a row
    /// not hot is read settled with the volumes, only its columns `needed`
    /// marks. None sends the caller to a view
    pub(crate) fn fetch_latest_row(
        &self,
        table_name: &str,
        row_id: i64,
        token: crate::storage::mvcc::version_store::LayoutToken,
        needed: Option<&[bool]>,
    ) -> Result<Option<crate::core::KeyRows>> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }
        let store = self.get_version_store(table_name)?;
        self.fetch_latest_row_in(table_name, &store, row_id, token, needed)
    }

    /// [`Self::fetch_latest_row`] from `store`, the table `table_name` names
    pub(crate) fn fetch_latest_row_in(
        &self,
        table_name: &str,
        store: &Arc<VersionStore>,
        row_id: i64,
        token: crate::storage::mvcc::version_store::LayoutToken,
        needed: Option<&[bool]>,
    ) -> Result<Option<crate::core::KeyRows>> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }
        self.check_cold_available(table_name, store)?;
        if let Some(hot) = store.get_visible_version(row_id, (INVALID_TRANSACTION_ID + 1).into()) {
            store.check_token(token)?;
            return Ok(Some(crate::core::KeyRows::One(row_id, hot.data)));
        }
        let epoch = store.publish_epoch_if_quiet();
        if epoch.is_none() {
            return Ok(None);
        }
        let rows = self.fetch_rows_by_ids_in(table_name, store, &[row_id], token, epoch, needed)?;
        Ok(rows.map(crate::core::KeyRows::Many))
    }

    /// The latest committed row whose `column` the unique index of that
    /// column alone holds `value` in: the hot index and the row's version,
    /// else the volumes as one snapshot holds them, all read between two
    /// equal publish epochs, since a commit changes the index before its
    /// versions. None when the index is gone or a commit published around
    /// the read. The caller asks the row its WHERE again
    pub(crate) fn fetch_latest_unique_in(
        &self,
        table_name: &str,
        store: &Arc<VersionStore>,
        (column, value): (usize, &Value),
        token: crate::storage::mvcc::version_store::LayoutToken,
        needed: Option<&[bool]>,
    ) -> Result<Option<crate::core::KeyRows>> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }
        self.check_cold_available(table_name, store)?;
        let Some(epoch) = store.publish_epoch_if_quiet() else {
            return Ok(None);
        };
        let Some(hot_row) = store.unique_row_id(column, value) else {
            return Ok(None);
        };
        let latest = (INVALID_TRANSACTION_ID + 1).into();
        let hot = hot_row.and_then(|row_id| {
            store
                .get_visible_version(row_id, latest)
                .map(|version| crate::core::KeyRows::One(row_id, version.data))
        });
        let rows = match hot {
            Some(rows) => Some(rows),
            None => {
                self.cold_unique_row(table_name, store, (column, value), token, epoch, needed)?
            }
        };
        if store.publish_epoch_if_quiet() != Some(epoch) {
            return Ok(None);
        }
        store.check_token(token)?;
        Ok(rows)
    }

    /// The rows holding `value` at `column` by the column's own index, or,
    /// `INSTEAD`, a key of the `instead` keys, each taken by its position
    /// when asked, whose index holds fewer ids, the fewest, in the latest
    /// committed state of one quiet publish epoch, in row id order while the
    /// table has no sealed rows; None when it has and `INSTEAD`, more than
    /// `cap` rows may hold every key, an index cannot answer or the table
    /// publishes or seals meanwhile. A sealed row is read as `sealed` asks
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fetch_latest_equal_in<const INSTEAD: bool>(
        &self,
        table_name: &str,
        store: &Arc<VersionStore>,
        (column, value): (usize, &Value),
        instead: InsteadKeys<'_>,
        cap: usize,
        token: crate::storage::mvcc::version_store::LayoutToken,
        sealed: SealedRead<'_>,
    ) -> Result<Option<crate::core::RowVec>> {
        use crate::storage::traits::CappedEqual;
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }
        // An unloaded volume is the normal path's to report; no manager is made by name
        if store.is_cold_unavailable() {
            return Ok(None);
        }
        self.ddl.check_reserved(store)?;
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::before_index_get_manager();
        // Taken before the name is checked, so a write the table takes under
        // another name after the check ends the read
        let Some(epoch) = store.publish_epoch_if_quiet() else {
            return Ok(None);
        };
        // Taken by name, none made; a rename after the check below moves this one
        let renames = self.renames.load(Ordering::Acquire);
        let mgrs = self.segment_managers.read();
        let mgr = mgrs.get(table_name).cloned();
        drop(mgrs);
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::index_get_manager_taken();
        if !self
            .get_version_store(table_name)
            .is_ok_and(|named| Arc::ptr_eq(&named, store))
        {
            return Ok(None);
        }
        // The manager is the store's while no rename ran across taking them
        // both, whether it holds volumes or not
        if self.renames.load(Ordering::Acquire) != renames {
            return Ok(None);
        }
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::index_get_name_checked();
        // Ids taken in a settled state; only a persisting database seals
        let generation = match &mgr {
            Some(mgr) => {
                let generation = mgr.settled_seal_generation();
                if mgr.has_segments() {
                    if INSTEAD {
                        return Ok(None);
                    }
                    let (key, held) = ((column, value), (cap, token, epoch));
                    return self.fetch_sealed_equal(store, mgr, key, held, sealed());
                }
                Some(generation)
            }
            None if self.persistence.is_some() => return Ok(None),
            None => None,
        };
        let schema = store.schema();
        let (Some(index), Some(name)) = (
            store.index_on(column),
            schema.columns.get(column).map(|c| c.name.as_str()),
        ) else {
            return Ok(None);
        };
        let mut ids = crate::core::RowIdVec::new();
        let found = crate::storage::mvcc::table::index_equality_candidates(
            &*index, &schema, name, value, cap, &mut ids,
        )?;
        // A first key holding more than one id leaves the others asked
        let taken = match found {
            Some(CappedEqual::Copied) if !INSTEAD || ids.len() <= 1 => true,
            Some(CappedEqual::Copied) => {
                let held = ids.len();
                Self::read_fewer_ids(store, &schema, instead, held, &mut ids)?.is_some()
            }
            Some(CappedEqual::OverCap) if INSTEAD => {
                Self::read_fewer_ids(store, &schema, instead, cap + 1, &mut ids)?.unwrap_or(false)
            }
            _ => false,
        };
        if !taken {
            return Ok(None);
        }
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::index_get_ids_taken();
        // The rows are hot as their ids were; one gone, sealed or deleted, ends the read
        let rows = store.get_visible_versions_batch(&ids, (INVALID_TRANSACTION_ID + 1).into());
        if rows.len() < ids.len()
            || store.publish_epoch_if_quiet() != Some(epoch)
            || mgr.map(|mgr| mgr.seal_generation()) != generation
        {
            return Ok(None);
        }
        store.check_token(token)?;
        Ok(Some(rows))
    }

    /// [`Self::fetch_latest_equal_in`]'s read of a table with sealed rows:
    /// the ids the volumes' side files and the hot index hold for `value`,
    /// each row read as it is now from `store` and its manager `mgr`. A
    /// volume keeps an updated row's old copy until compaction, so only the
    /// rows that hold `value` now are kept, before the caller asks any its
    /// WHERE. None when the probe declines or more than `cap` ids hold the
    /// key, or the table publishes after `epoch`
    #[cold]
    #[inline(never)]
    fn fetch_sealed_equal(
        &self,
        store: &Arc<VersionStore>,
        mgr: &Arc<crate::storage::volume::manifest::SegmentManager>,
        (column, value): (usize, &Value),
        (cap, token, epoch): (usize, crate::storage::mvcc::version_store::LayoutToken, u64),
        (needed, deadline): (Option<&[bool]>, crate::common::deadline::Deadline),
    ) -> Result<Option<crate::core::RowVec>> {
        use crate::storage::expression::{ComparisonExpr, Expression};
        use crate::storage::traits::{CappedEqual, ProbeScratch};
        let schema = store.schema();
        let Some(name) = schema.columns.get(column).map(|c| c.name.as_str()) else {
            return Ok(None);
        };
        // A latest committed handle on the store and manager the plan holds,
        // as a read committed statement without a view opens one; an
        // unloaded volume is the normal path's to report
        let generation = mgr.schema_generation();
        let hot = MVCCTable::new_for_read(INVALID_TRANSACTION_ID + 1, Arc::clone(store));
        if mgr.check_available().is_err()
            || hot.admit_local_rows().is_err()
            || !mgr.schema_generation_is(generation)
        {
            return Ok(None);
        }
        let table = crate::storage::volume::table::SegmentedTable::from_captured_schema(
            Box::new(hot),
            Arc::clone(mgr),
            None,
            generation,
        );
        // A declined read's side file decisions are the plan's to count
        let held = crate::storage::volume::secondary::HeldReads::new();
        let mut ids = Vec::new();
        let mut scratch = ProbeScratch {
            deadline,
            side_ids: Some(Vec::new()),
            ..ProbeScratch::default()
        };
        let found = table.equality_candidates_in(
            &[name],
            std::slice::from_ref(value),
            cap,
            &mut ids,
            &mut scratch,
        )?;
        if found != Some(CappedEqual::Copied) {
            return Ok(None);
        }
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::index_get_ids_taken();
        let key = ComparisonExpr::eq(name, value.clone()).with_column_index(column);
        let mut rows = crate::core::RowVec::with_capacity(ids.len());
        table.fetch_rows_needed_into(
            &ids,
            (&key as &dyn Expression, needed),
            &mut rows,
            deadline,
        )?;
        if store.publish_epoch_if_quiet() != Some(epoch) {
            return Ok(None);
        }
        store.check_token(token)?;
        // The rows the side files answered: those they named that hold the key
        let mut named = scratch.side_ids.unwrap_or_default();
        named.sort_unstable();
        let kept = (rows.iter())
            .filter(|(id, _)| named.binary_search(id).is_ok())
            .count();
        held.release(kept as u64);
        Ok(Some(rows))
    }

    /// Whether a key of `keys` whose index holds fewer than `held` ids, the
    /// fewest of them, each counted in one lookup without copying one, was
    /// read into `ids` in place of what they held: false when none holds
    /// fewer, `ids` untouched; None when that key's read did not fit its
    /// count, `ids` left empty
    #[inline(never)]
    fn read_fewer_ids(
        store: &VersionStore,
        schema: &crate::core::Schema,
        (keys, key_at): InsteadKeys<'_>,
        held: usize,
        ids: &mut Vec<i64>,
    ) -> Result<Option<bool>> {
        use crate::storage::traits::CappedEqual;
        let mut fewest: Option<(usize, usize, Value)> = None;
        for at in 0..keys {
            let Some((column, value)) = key_at(at) else {
                continue;
            };
            let (Some(index), Some(name)) = (
                store.index_on(column),
                schema.columns.get(column).map(|c| c.name.as_str()),
            ) else {
                continue;
            };
            let below = fewest.as_ref().map_or(held, |(count, ..)| *count);
            let count = crate::storage::mvcc::table::index_equality_count(
                &*index,
                schema,
                name,
                &value,
                below.saturating_sub(1),
            );
            if let Some(count) = count.filter(|&count| count < below) {
                fewest = Some((count, column, value));
            }
        }
        let Some((count, column, value)) = fewest else {
            return Ok(Some(false));
        };
        let value = &value;
        let (Some(index), Some(name)) = (
            store.index_on(column),
            schema.columns.get(column).map(|c| c.name.as_str()),
        ) else {
            return Ok(Some(false));
        };
        ids.clear();
        let found = crate::storage::mvcc::table::index_equality_candidates(
            &*index, schema, name, value, count, ids,
        )?;
        Ok(matches!(found, Some(CappedEqual::Copied)).then_some(true))
    }

    /// The row the volumes of `table_name` hold `value` in at `column`, the
    /// volumes read through the owners one snapshot captured, so a
    /// compaction after it cannot hide the row; no row as an empty answer
    fn cold_unique_row(
        &self,
        table_name: &str,
        store: &Arc<VersionStore>,
        (column, value): (usize, &Value),
        token: crate::storage::mvcc::version_store::LayoutToken,
        epoch: u64,
        needed: Option<&[bool]>,
    ) -> Result<Option<crate::core::KeyRows>> {
        let mgr = self.get_or_create_segment_manager(table_name);
        // A seal removes its hot rows before it clears their tombstones: the
        // value is looked up in a settled state, and one a seal moved is let go
        let generation = mgr.settled_seal_generation();
        let found = match mgr.has_segments() {
            true => {
                let default = (store.schema().columns.get(column))
                    .map_or(Value::null_unknown(), super::table::absent_cell);
                let snapshot = mgr.cold_snapshot();
                #[cfg(feature = "test-failpoints")]
                crate::test_failpoints::unique_read_cold_snapshot_taken();
                let loads = crate::storage::volume::manifest::ColdLoads::default();
                let found = mgr.find_row_id_by_values_with_snapshot(
                    &snapshot,
                    Some(&loads),
                    &[column],
                    &[value],
                    std::slice::from_ref(&default),
                );
                mgr.publish_loaded(loads.take());
                found?
            }
            false => None,
        };
        let rows = match found {
            Some(row_id) => {
                self.fetch_rows_by_ids_in(table_name, store, &[row_id], token, Some(epoch), needed)?
            }
            None => Some(crate::core::RowVec::new()),
        };
        if mgr.seal_generation() != generation {
            return Ok(None);
        }
        Ok(rows.map(crate::core::KeyRows::Many))
    }

    /// The rows `row_ids` name as `view` sees them in the hot store; None
    /// when one is not there, so the caller reads the cold rows too;
    /// `deadline` is charged each older version a chain walk passes
    pub(crate) fn fetch_hot_rows_at(
        &self,
        table_name: &str,
        row_ids: &[i64],
        token: crate::storage::mvcc::version_store::LayoutToken,
        view: &crate::storage::mvcc::registry::StatementView,
        deadline: crate::common::deadline::Deadline,
    ) -> Result<Option<crate::core::RowVec>> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }
        let store = self.get_version_store(table_name)?;
        self.check_cold_available(table_name, &store)?;
        let reader = crate::storage::mvcc::version_store::Reader {
            txn_id: INVALID_TRANSACTION_ID + 1,
            view: Some(view),
        };
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("engine.fetch_hot_rows_at");
        let result = match deadline.is_none() {
            true => store.get_visible_versions_batch(row_ids, reader),
            false => store.get_visible_versions_batch_charged(row_ids, reader, deadline)?,
        };
        if result.len() < row_ids.len() {
            return Ok(None);
        }
        store.check_token(token)?;
        Ok(Some(result))
    }

    /// The table `name` read as `view` sees it, by a reader that writes
    /// nothing and so needs no transaction of its own
    pub(crate) fn read_table_in_view(
        &self,
        name: &str,
        view: &crate::storage::mvcc::registry::StatementView,
    ) -> Result<Box<dyn Table>> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }
        self.operations().get_table_for_transaction(
            INVALID_TRANSACTION_ID + 1,
            name,
            None,
            Some(view.clone()),
            TableUse::Read,
        )
    }
}

// =============================================================================
// Cleanup Functions
// =============================================================================

impl MVCCEngine {
    /// Cleanup old transactions that have been idle for too long
    pub fn cleanup_old_transactions(&self, max_age: std::time::Duration) -> i32 {
        if !self.is_open() {
            return 0;
        }
        self.registry.cleanup_old_transactions(max_age)
    }

    /// Cleanup deleted rows older than retention period from all tables
    pub fn cleanup_deleted_rows(&self, max_age: std::time::Duration) -> i32 {
        if !self.is_open() {
            return 0;
        }

        let stores = self.version_stores.read();
        let mut total_removed = 0;

        for store in stores.values() {
            total_removed += store.cleanup_deleted_rows(max_age);
        }

        total_removed
    }

    /// Cleanup old previous versions that are no longer needed from all tables
    pub fn cleanup_old_previous_versions(&self) -> i32 {
        if !self.is_open() {
            return 0;
        }

        let stores = self.version_stores.read();
        let mut total_cleaned = 0;

        for store in stores.values() {
            total_cleaned += store.cleanup_old_previous_versions();
        }

        total_cleaned
    }

    /// Manual VACUUM: cleanup deleted rows, old versions, and stale transactions.
    ///
    /// Get the oldest snapshot timestamp that was loaded during startup.
    /// Used by CLI restore to pick the correct DDL file after Database::open()
    /// has determined which snapshots were actually loadable.
    pub fn oldest_loaded_snapshot_timestamp(&self) -> Option<String> {
        let ts = self.snapshot_timestamps.read();
        ts.values().min().cloned()
    }

    /// When `table_name` is `Some`, only that table is vacuumed.
    /// Returns `(deleted_rows_cleaned, old_versions_cleaned, transactions_cleaned)`.
    pub fn vacuum(
        &self,
        table_name: Option<&str>,
        retention: std::time::Duration,
    ) -> crate::core::Result<(i32, i32, i32)> {
        if !self.is_open() {
            return Ok((0, 0, 0));
        }

        let txn_cleaned = self.cleanup_old_transactions(retention);

        let stores = self.version_stores.read();

        let mut rows_cleaned = 0;
        let mut versions_cleaned = 0;

        if let Some(name) = table_name {
            if let Some(store) = stores.get(name) {
                rows_cleaned += store.cleanup_deleted_rows(retention);
                versions_cleaned += store.cleanup_old_previous_versions_with_retention(retention);
            } else {
                return Err(crate::core::Error::TableNotFound(name.to_string()));
            }
        } else {
            for store in stores.values() {
                rows_cleaned += store.cleanup_deleted_rows(retention);
                versions_cleaned += store.cleanup_old_previous_versions_with_retention(retention);
            }
        }

        drop(stores);

        Ok((rows_cleaned, versions_cleaned, txn_cleaned))
    }
}

/// Handle for stopping the cleanup thread
pub struct CleanupHandle {
    stop_flag: Arc<AtomicBool>,
    #[cfg(not(target_arch = "wasm32"))]
    thread: Option<std::thread::JoinHandle<()>>,
}

impl CleanupHandle {
    /// Stop the cleanup thread
    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(handle) = self.thread.take() {
            handle.thread().unpark();
            let _ = handle.join();
        }
    }
}

impl Drop for CleanupHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

/// See MVCCEngine::close_for_column_change; the caller holds the DDL guard
fn close_and_settle(
    version_stores: &RwLock<KeyMap<String, Arc<VersionStore>>>,
    segment_managers: &RwLock<
        KeyMap<String, Arc<crate::storage::volume::manifest::SegmentManager>>,
    >,
    persistence: &Option<PersistenceManager>,
    registry: &TransactionRegistry,
    table_name: &str,
) -> Result<super::version_store::ColumnClosure> {
    const SETTLE_WAIT: std::time::Duration = std::time::Duration::from_secs(2);
    let name = to_lowercase_cow(table_name);
    let store = version_stores
        .read()
        .get(name.as_ref())
        .cloned()
        .ok_or_else(|| Error::TableNotFound(name.to_string()))?;
    // Before the close: what maintenance prepares from now on carries it
    if let Some(mgr) = column_change_manager(segment_managers, persistence, name.as_ref())? {
        mgr.advance_definition_epoch();
    }
    let closure = super::version_store::ColumnClosure::close(store);
    #[cfg(feature = "test-failpoints")]
    crate::test_failpoints::column_change_waiting();
    let deadline = Instant::now() + SETTLE_WAIT;
    let refused = || Error::TableHasOpenTransactionRows {
        table: name.to_string(),
    };
    if !closure.store().wait_until_quiet(deadline) {
        return Err(refused());
    }
    let open = |txn_id: i64| txn_id > 0 && registry.is_open(txn_id);
    while closure.store().holds_versions_of(&open) {
        // Single-threaded: no other transaction can finish while this one waits
        if cfg!(target_arch = "wasm32") || Instant::now() >= deadline {
            return Err(refused());
        }
        #[cfg(not(target_arch = "wasm32"))]
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    Ok(closure)
}

/// Engine operations for transaction callbacks
///
/// Holds Arc references to shared engine state, allowing safe access
/// from transactions without raw pointers.
struct EngineOperations {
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
    tracking_txns: parking_lot::Mutex<KeySet<i64>>,
    /// Whether `tracking_txns` has an entry, so a store or an end skips its lock
    tracking_any: AtomicBool,
}

// EngineOperations is Send + Sync because all fields are Arc-wrapped thread-safe types

impl EngineOperations {
    /// Drops the table named `name` for transaction `txn_id`, whose store
    /// over it goes with it; with `creation`, only the table made with it,
    /// false when the name holds another table now
    fn drop_table_of(&self, txn_id: i64, name: &str, creation: Option<u64>) -> Result<bool> {
        let table_name_lower = name.to_lowercase();
        check_name_changeable(
            &self.schemas().read(),
            &self.segment_managers.read(),
            &table_name_lower,
        )?;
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
        crate::test_failpoints::table_unlisted();
        // Close and remove version store
        let dropped = self.version_stores().write().remove(&table_name_lower);
        if let Some(store) = dropped {
            store.close();
            self.let_go_of_store_over(txn_id, &store);
        }

        // Record DDL to WAL so the drop survives crash recovery
        if !self.should_skip_wal()
            && let Some(ref pm) = *self.persistence()
            && pm.is_enabled()
        {
            pm.record_ddl_operation(name, WALOperationType::DropTable, &[])?;
        }

        // Clear in-memory segment state (prevents phantom rows on re-create)
        let mgr = self.segment_managers.read().get(&table_name_lower).cloned();
        if let Some(mgr) = &mgr {
            mgr.clear();
            mgr.persist()?;
        }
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

    fn txn_version_stores(&self) -> &RwLock<TxnVersionStoreMap> {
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
            crate::test_failpoints::commit_fence_next();
            let guard = mgr.acquire_seal_read();
            #[cfg(feature = "test-failpoints")]
            let decided = crate::test_failpoints::RecheckFenceSection::enter();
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
            crate::test_failpoints::commit_fence_next();
            // Declared after the snapshot, so every return lets the fence go first
            let guard = mgr.acquire_seal_read();
            #[cfg(feature = "test-failpoints")]
            let decided = crate::test_failpoints::RecheckFenceSection::enter();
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
            crate::test_failpoints::commit_round_moved();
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
        crate::test_failpoints::cold_rechecked();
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
        crate::test_failpoints::cold_recheck_started();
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
                if let Some(&seq) = snapshot.tombstones.get(&cold_rid) {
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

    /// Logs `table`'s pending versions under `table_name`, the name the
    /// transaction found it by: its store keeps the name it was created
    /// with, which a rename since does not change
    fn record_table_to_wal(&self, txn_id: i64, table_name: &str, table: &MVCCTable) -> Result<()> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::table_wal_record_written();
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

        // Get version store
        let stores = self.version_stores().read();
        let version_store = stores
            .get(&*table_name_lower)
            .cloned()
            .ok_or_else(|| Error::TableNotFound(table_name_lower.to_string()))?;
        drop(stores);
        if !matches!(table_use, TableUse::Ddl | TableUse::Metadata) {
            self.ddl.check_reserved(&version_store)?;
        }

        // Check if we have a cached transaction version store for this
        // (txn_id, table_name); a new one comes admitted at the layout read
        // before any other handle of the transaction can reach it
        let (txn_versions, admitted) = {
            let cache = self.txn_version_stores().read();
            let found = if let Some(txn_tables) = cache.get(txn_id) {
                // Linear search on SmallVec (fast for 1-2 tables)
                txn_tables
                    .iter()
                    .find(|(name, _)| name == &*table_name_lower)
                    .map(|(_, cached)| Arc::clone(cached))
            } else {
                None
            };
            drop(cache);

            // A store published later would not reach a read handle, so one
            // is taken only where the statement cannot write, or reads as
            // found, before any write it makes
            let reads_only = || match table_use {
                TableUse::Write | TableUse::Ddl => false,
                TableUse::Read
                | TableUse::KeyCheck
                | TableUse::Metadata
                | TableUse::ReadAsFound(_) => true,
            };
            if let Some(cached) = found {
                (Some(cached), None)
            } else if reads_only() {
                (None, None)
            } else {
                // Upgrade to write lock and re-check (another thread may have inserted)
                let mut cache = self.txn_version_stores().write();
                let txn_tables = cache.entry(txn_id).or_default();
                if let Some((_, cached)) = txn_tables
                    .iter()
                    .find(|(name, _)| name == &*table_name_lower)
                {
                    (Some(Arc::clone(cached)), None)
                } else {
                    let layout = version_store.layout();
                    let unique_at = version_store.unique_generation();
                    let store = TransactionVersionStore::new(Arc::clone(&version_store), txn_id);
                    let new_store =
                        Arc::new(TxnTableStore::admitted_with(store, layout, unique_at));
                    // Built in place first: a store borrowed before it moves is copied
                    if self.tracks_keys(txn_id) {
                        new_store.write_store().track_keys();
                    }
                    txn_tables.push((
                        table_name_lower.clone().into_owned().into(),
                        Arc::clone(&new_store),
                    ));
                    (Some(new_store), Some(layout))
                }
            }
        };
        let cut = match table_use {
            TableUse::ReadAsFound(cut) => cut,
            _ => crate::storage::mvcc::version_store::EVERY_WRITE,
        };
        let open = |version_store| match txn_versions {
            Some(txn_versions) => {
                MVCCTable::new_with_shared_store(txn_id, version_store, txn_versions).with_cut(cut)
            }
            None => MVCCTable::new_for_read(txn_id, version_store).with_cut(cut),
        };
        #[cfg(feature = "test-failpoints")]
        if admitted.is_some() {
            crate::test_failpoints::txn_store_published();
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
        let mgr = if self.persistence.is_some() {
            get_or_create_segment_manager(
                &self.segment_managers,
                &self.persistence,
                &table_name_lower,
            )
        } else {
            let mgrs = self.segment_managers.read();
            match mgrs.get(&*table_name_lower) {
                Some(mgr) if mgr.has_segments() => Arc::clone(mgr),
                _ => {
                    drop(mgrs);
                    let table = open(version_store)
                        .with_txn_gate(gate.cloned())
                        .with_view(view);
                    admit(&table)?;
                    return Ok(Box::new(table));
                }
            }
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
            .with_cut(cut),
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
        let table_name = name.to_lowercase();

        let version_store = new_table_store(&schema, &self.registry, indexes, self.persistence())?;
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
                version_store.bind_raw_seal_fence(&mgr);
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
        )?;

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

        // Rename in version stores
        {
            let mut stores = self.version_stores().write();
            if let Some(store) = stores.remove(&old_name_lower) {
                {
                    let mut vs_schema_guard = store.schema_mut();
                    let schema = CompactArc::make_mut(&mut *vs_schema_guard);
                    schema.table_name = new_name.to_string();
                    schema.table_name_lower = new_name_lower.clone();
                }
                stores.insert(new_name_lower.clone(), store);
            }
        }
        {
            let mut schemas = self.schemas().write();
            let stores = self.version_stores().read();
            retarget_fk_references(&mut schemas, &stores, &old_name_lower, &new_name_lower);
        }

        if by_id {
            {
                let mut mgrs = self.segment_managers.write();
                if let Some(mgr) = mgrs.remove(&old_name_lower) {
                    mgr.rename(new_name_lower.as_str());
                    mgrs.insert(new_name_lower.clone(), mgr);
                }
            }
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::test_failpoints::rename_directory_moved();
            self.renamed(&old_name_lower, &new_name_lower);
            return Ok(());
        }

        // Move segment manager to new name and update its manifest table_name
        // (persist() uses manifest.table_name for the on-disk directory)
        {
            let mut mgrs = self.segment_managers.write();
            if let Some(mgr) = mgrs.remove(&old_name_lower) {
                mgrs.entry(new_name_lower.clone()).or_insert(mgr);
            }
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
                crate::test_failpoints::rename_directory_moving();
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
                    {
                        let mut stores = self.version_stores().write();
                        if let Some(store) = stores.remove(&new_name_lower) {
                            {
                                let mut vs_schema_guard = store.schema_mut();
                                let schema = CompactArc::make_mut(&mut *vs_schema_guard);
                                schema.table_name = old_name.to_string();
                                schema.table_name_lower = old_name_lower.clone();
                            }
                            stores.insert(old_name_lower.clone(), store);
                        }
                    }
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
                    {
                        let mut mgrs = self.segment_managers.write();
                        if let Some(mgr) = mgrs.remove(&new_name_lower) {
                            mgrs.insert(old_name_lower.clone(), mgr);
                        }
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

        // Phase 2: No hot changes found. Now collect table names for cold check.
        let touched_tables: smallvec::SmallVec<[crate::common::SmartString; 4]> =
            txn_tables.iter().map(|(name, _)| name.clone()).collect();
        drop(cache);

        // Check cold-side pending tombstones only for tables this txn touched.
        // Cold DELETE/UPDATE on non-int-pk tables may create tombstones without
        // hot mutations, but they always go through get_table_for_transaction first.
        let mgrs = self.segment_managers.read();
        for table_name in &touched_tables {
            if let Some(mgr) = mgrs.get(table_name.as_str())
                && mgr.has_pending_tombstones(txn_id)
            {
                return true;
            }
        }
        false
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
                        stores
                            .get(table_name.as_str())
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
            crate::test_failpoints::table_wal_recorded();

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
                    crate::test_failpoints::commit_fence_next();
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
                let Some(version_store) = stores.get(table_name.as_str()) else {
                    continue;
                };
                {
                    let store = txn_store.read();
                    if !store.has_local_changes() {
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
        // Collect touched table names BEFORE removing the cache entry,
        // so we only rollback tombstones on tables this txn actually used
        // instead of iterating every segment manager (O(tables) → O(touched)).
        let mut cache = self.txn_version_stores().write();
        let touched: smallvec::SmallVec<[crate::common::SmartString; 4]> = cache
            .get(txn_id)
            .map(|tables| tables.iter().map(|(name, _)| name.clone()).collect())
            .unwrap_or_default();
        let removed = cache.remove(txn_id);
        drop(cache);
        if let (true, Some(tables)) = (handed_out, removed) {
            Self::discard_stores(&tables);
        }

        // Rollback pending tombstones and clean up seal generation records
        // only on tables this transaction touched.
        if !touched.is_empty() {
            let mgrs = self.segment_managers.read();
            for name in &touched {
                if let Some(mgr) = mgrs.get(name.as_str()) {
                    mgr.rollback_pending_tombstones(txn_id);
                    mgr.clear_txn_seal_generation(txn_id);
                }
            }
        }
    }

    fn rollback_dml_after(&self, txn_id: i64, timestamp: i64) {
        let cache = self.txn_version_stores().read();
        let touched: smallvec::SmallVec<[(crate::common::SmartString, Arc<TxnTableStore>); 4]> =
            cache
                .get(txn_id)
                .map(|tables| {
                    tables
                        .iter()
                        .map(|(name, store)| (name.clone(), Arc::clone(store)))
                        .collect()
                })
                .unwrap_or_default();
        drop(cache);

        for (name, txn_store) in &touched {
            let mgr = self.segment_managers.read().get(name.as_str()).cloned();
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
        let touched: smallvec::SmallVec<[(crate::common::SmartString, Arc<TxnTableStore>); 4]> =
            (cache.get(txn_id).into_iter().flatten())
                .filter(|(_, store)| changed(store))
                .map(|(name, store)| (name.clone(), Arc::clone(store)))
                .collect();
        drop(cache);
        for (name, txn_store) in &touched {
            let mgr = self.segment_managers.read().get(name.as_str()).cloned();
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

/// The rewrite acceptance rule for a normal size merge: the largest input
/// holds at most four times the rows of the batch's other inputs together,
/// so a volume is rewritten for peers of its own order and not for a
/// volume forty times smaller. A row ratio, not a memory bound: width,
/// deduplication and tombstones change what a rewrite costs
const REWRITE_ACCEPTANCE_RATIO: usize = 4;

/// Whether the batch's largest member is within the acceptance ratio of
/// the rest; a batch of fewer than two members trivially is
fn batch_within_proportion(planned: &[(u64, usize, bool, bool)]) -> bool {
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
fn mark_dead_copies(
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
fn compaction_chunk_rows(target_volume_rows: usize) -> usize {
    let row_group_size = 65_536usize;
    (target_volume_rows / row_group_size).max(1) * row_group_size
}

/// The commit_seq of a row's tombstone when a compaction may apply it: one
/// committed below the maintenance limit
fn applied_commit_seq(tombstones: &KeyMap<i64, u64>, row_id: i64, limit: u64) -> Option<u64> {
    tombstones
        .get(&row_id)
        .copied()
        .filter(|&commit_seq| commit_seq < limit)
}

/// A volume outside a compaction's batch, with the id range its manifest
/// entry records when it still has one
type OutsideVolume = (
    Arc<crate::storage::volume::writer::FrozenVolume>,
    Option<(i64, i64)>,
);

/// The ids of `candidates` of which a volume in `outside` holds a copy,
/// dead copies included. Only candidates in a volume's range are looked
/// for; a volume whose ids ascend is searched, one whose order is not
/// decided and whose ids do not ascend is walked, so no permutation is
/// built for it
fn held_outside(outside: &[OutsideVolume], candidates: &KeySet<i64>) -> KeySet<i64> {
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
fn accept_batch<'a>(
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
fn drop_unaccepted_size_members(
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
fn close_batch_over_overlap<'a>(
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{DataType, IndexType, Row, SchemaBuilder, Value};

    #[test]
    fn a_default_text_of_an_older_record_keeps_its_leap_second() {
        let leap = chrono::DateTime::from_timestamp(1_483_228_799, 1_500_000_000).unwrap();
        let next = chrono::DateTime::from_timestamp(1_483_228_800, 500_000_000).unwrap();
        for text in [
            "'2016-12-31 23:59:60.5'",
            "TIMESTAMP '2016-12-31 23:59:60.5'",
        ] {
            let read = |older| try_parse_default_literal(text, DataType::Timestamp, older);
            assert_eq!(read(true), Some(Value::Timestamp(leap)), "{text}");
            assert_eq!(read(false), Some(Value::Timestamp(next)), "{text}");
        }
        // A TIMESTAMP that already holds one is cast to its own type unchanged
        let held = Value::Timestamp(leap);
        let cast = |older| held.coerce_to_type_logged(DataType::Timestamp, older);
        assert_eq!(cast(true), Value::Timestamp(leap));
        assert_eq!(cast(false), Value::Timestamp(next));
    }

    fn volume_holding(ids: &[i64]) -> Arc<crate::storage::volume::writer::FrozenVolume> {
        let schema = SchemaBuilder::new("t")
            .column("id", DataType::Integer, false, true)
            .build();
        let mut builder = crate::storage::volume::writer::VolumeBuilder::new(&schema);
        for &id in ids {
            builder.add_row(id, &Row::from_values(vec![Value::Integer(id)]));
        }
        Arc::new(builder.finish().unwrap())
    }

    #[test]
    fn a_create_table_record_reads_its_table_id_apart_from_its_id_counter() {
        let engine = MVCCEngine::in_memory();
        let schema = SchemaBuilder::new("t")
            .column("id", DataType::Integer, false, true)
            .build();
        let record = |table_id, counter| {
            let mut data = MVCCEngine::serialize_schema(&schema);
            write_catalog_trailer(&mut data, table_id, counter);
            data
        };
        let table_id = crate::storage::volume::manifest::TableId::from_bits(7);
        let mut copy_before_ids = MVCCEngine::serialize_schema(&schema);
        copy_before_ids.extend_from_slice(&41i64.to_le_bytes());
        for (data, expected) in [
            (copy_before_ids, (None, Some(41))),
            (record(None, None), (None, None)),
            (record(table_id, None), (table_id, None)),
            (record(table_id, Some(41)), (table_id, Some(41))),
        ] {
            let (_, read_id, read_counter, _) = engine.deserialize_schema(&data).unwrap();
            assert_eq!((read_id, read_counter), expected);
        }
        let mut cut = record(table_id, Some(41));
        cut.pop();
        assert!(engine.deserialize_schema(&cut).is_err());
    }

    /// An AddColumn record for a TIMESTAMP column `d` of table `t`, with the
    /// default value field when `value` is given
    fn add_column_record(expr: &str, value: Option<&Value>) -> Vec<u8> {
        let mut data = vec![1u8];
        for name in ["t", "d"] {
            data.extend_from_slice(&(name.len() as u16).to_le_bytes());
            data.extend_from_slice(name.as_bytes());
        }
        data.push(DataType::Timestamp.as_u8());
        data.push(1);
        data.extend_from_slice(&(expr.len() as u16).to_le_bytes());
        data.extend_from_slice(expr.as_bytes());
        if let Some(value) = value {
            let bytes = super::super::persistence::serialize_value(value).unwrap();
            data.extend_from_slice(&(bytes.len() as u16).to_le_bytes());
            data.extend_from_slice(&bytes);
        }
        data
    }

    #[test]
    fn an_add_column_record_gives_the_default_it_carries_or_reads_its_expression() {
        let at_alter = crate::core::value::parse_timestamp("2020-02-02 02:02:02.123456789")
            .map(Value::Timestamp)
            .unwrap();
        let cases = [
            ("'2024-01-01 12:00:00'", None, "2024-01-01 12:00:00"),
            (
                "TIMESTAMP '2024-01-01 12:00:00'",
                None,
                "2024-01-01 12:00:00",
            ),
            ("NOW()", Some(&at_alter), "2020-02-02 02:02:02.123456789"),
        ];
        for (expr, carried, want) in cases {
            let engine = MVCCEngine::in_memory();
            engine.open_engine().unwrap();
            let schema = SchemaBuilder::new("t")
                .column("id", DataType::Integer, false, true)
                .build();
            engine.create_table(schema).unwrap();
            engine
                .replay_alter_table(&add_column_record(expr, carried), 1)
                .unwrap();
            let schema = engine.get_table_schema("t").unwrap();
            let want = crate::core::value::parse_timestamp(want)
                .map(Value::Timestamp)
                .unwrap();
            assert_eq!(
                schema.columns[1].default_value,
                Some(want),
                "default of {expr} carrying {carried:?}"
            );
            engine.close_engine().unwrap();
        }
    }

    #[test]
    fn a_tombstone_held_by_a_volume_left_out_of_the_batch_is_not_applied() {
        // The batch is the selection alone; the older volume that holds a
        // copy of 7 waits outside it, as the base does behind a recluster
        let waiting = volume_holding(&[1, 3, 7, 9]);
        let other = volume_holding(&[20, 30]);
        let candidates: KeySet<i64> = [7, 8, 25].into_iter().collect();
        let held = held_outside(
            &[
                (Arc::clone(&other), Some((20, 30))),
                (Arc::clone(&waiting), None),
            ],
            &candidates,
        );
        assert_eq!(held, [7].into_iter().collect(), "8 and 25 fall in no copy");
        assert!(held_outside(&[(other, Some((20, 30)))], &candidates).is_empty());
        assert!(held_outside(&[], &candidates).is_empty());
        // The recorded range decides before any id is read
        assert!(held_outside(&[(waiting, Some((100, 200)))], &candidates).is_empty());
    }

    #[test]
    fn a_clustered_seal_classifies_its_rows_in_id_order() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::api::Database::open(&format!(
            "file://{}?checkpoint_interval=0&checkpoint_on_close=off",
            dir.path().display()
        ))
        .unwrap();
        db.execute(
            "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER) CLUSTER BY (v)",
            (),
        )
        .unwrap();
        let values: Vec<String> = (1..=3_000)
            .map(|id| format!("({id},{})", 3_000 - id))
            .collect();
        db.execute(&format!("INSERT INTO t VALUES {}", values.join(",")), ())
            .unwrap();
        let before = crate::storage::mvcc::version_store::seal_walks();
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        let walks = crate::storage::mvcc::version_store::seal_walks() - before;
        assert_eq!(
            walks, 2,
            "the classification walked its two chunks in id order"
        );
        let rows: i64 = db.query_one("SELECT COUNT(*) FROM t", ()).unwrap();
        assert_eq!(rows, 3_000);
    }

    #[test]
    fn a_compaction_applies_a_tombstone_only_below_the_maintenance_limit() {
        let tombstones: KeyMap<i64, u64> = [(1, 9), (2, 10), (3, 11)].into_iter().collect();
        assert_eq!(applied_commit_seq(&tombstones, 1, 10), Some(9));
        assert_eq!(applied_commit_seq(&tombstones, 2, 10), None, "at the limit");
        assert_eq!(applied_commit_seq(&tombstones, 3, 10), None);
        assert_eq!(applied_commit_seq(&tombstones, 4, 12), None);
    }

    /// Volumes at positions 0..n with the given row ids; none base, none
    /// deferred unless said
    fn batch_of(ids: &[&[i64]]) -> Vec<(u64, usize, bool, bool)> {
        ids.iter()
            .enumerate()
            .map(|(i, rows)| (i as u64 + 1, rows.len(), false, false))
            .collect()
    }

    /// The pre-closure step: the batch is the base and the selection
    fn drop_size_members(
        planned: &[(u64, usize, bool, bool)],
        base: &mut [bool],
        size_only: &[bool],
        selected: &[usize],
        target: usize,
    ) {
        let members: Vec<bool> = (0..planned.len())
            .map(|position| base[position] || selected.contains(&position))
            .collect();
        drop_unaccepted_size_members(planned, &members, base, size_only, selected, target);
    }

    #[test]
    fn a_near_target_volume_is_not_rewritten_for_a_volume_forty_times_smaller() {
        let target = 1_048_576;
        // The seed volume just under the target and one seal's worth of rows:
        // the seed waits, the small one stays in the batch alone
        let planned = vec![(1, 1_044_000, true, false), (2, 26_215, true, false)];
        let mut base = vec![true, true];
        drop_size_members(&planned, &mut base, &[true, true], &[], target);
        assert_eq!(base, vec![false, true]);
        // Two volumes of the same order merge: one volume instead of two
        let planned = vec![(1, 600_000, true, false), (2, 200_000, true, false)];
        let mut base = vec![true, true];
        drop_size_members(&planned, &mut base, &[true, true], &[], target);
        assert_eq!(base, vec![true, true]);
        // The largest is there to shed tombstones: its own reason, kept;
        // the small one would only come out as a remainder and waits
        let planned = vec![(1, 1_044_000, true, false), (2, 26_215, true, false)];
        let mut base = vec![true, true];
        drop_size_members(&planned, &mut base, &[false, true], &[], target);
        assert_eq!(base, vec![true, false]);
        // The largest was selected by the recluster: kept as well
        let planned = vec![(1, 1_044_000, false, false), (2, 26_215, true, false)];
        let mut base = vec![false, true];
        drop_size_members(&planned, &mut base, &[true, true], &[0], target);
        assert_eq!(base, vec![false, false]);
        // Several small ones and one large: the large waits, the small merge
        let planned = vec![
            (1, 1_000_000, true, false),
            (2, 30_000, true, false),
            (3, 30_000, true, false),
            (4, 30_000, true, false),
        ];
        let mut base = vec![true; 4];
        drop_size_members(&planned, &mut base, &[true; 4], &[], target);
        assert_eq!(base, vec![false, true, true, true]);
        let mut members = planned.clone();
        for (entry, keep) in members.iter_mut().zip(&base) {
            entry.2 = *keep;
        }
        assert!(batch_within_proportion(&members));
    }

    #[test]
    fn a_size_member_the_batch_gains_nothing_from_waits() {
        let target = 1_048_576;
        // The seed with the volume the small ones accumulated into and
        // three seals: within the ratio, but five inputs give two outputs
        // with the seed and four inputs give one without it, the same
        // reduction, so the seed waits. Then the accumulated volume is
        // more than four times the three seals and waits as well
        let planned = vec![
            (1, 1_044_000, true, false),
            (2, 235_944, true, false),
            (3, 13_108, true, false),
            (4, 13_108, true, false),
            (5, 13_108, true, false),
        ];
        let mut base = vec![true; 5];
        drop_size_members(&planned, &mut base, &[true; 5], &[], target);
        assert_eq!(base, vec![false, false, true, true, true]);
        // Without the seed the accumulated volume and the seals merge to
        // one volume instead of four
        let mut base = vec![false, true, true, true, true];
        let planned_rows = [
            (1, 1_044_000),
            (2, 100_000),
            (3, 13_108),
            (4, 13_108),
            (5, 13_108),
        ];
        let planned: Vec<(u64, usize, bool, bool)> = planned_rows
            .iter()
            .map(|(id, rows)| (*id, *rows, true, false))
            .collect();
        drop_size_members(&planned, &mut base, &[true; 5], &[], target);
        assert_eq!(base, vec![false, true, true, true, true]);
        // An oversized volume of exactly two targets and one row: the
        // split gives two volumes either way, the row waits
        let planned = vec![(1, 2 * target, true, false), (2, 1, true, false)];
        let mut base = vec![true, true];
        drop_size_members(&planned, &mut base, &[false, true], &[], target);
        assert_eq!(base, vec![true, false]);
    }

    #[test]
    fn the_estimated_output_count_uses_the_rows_an_output_holds() {
        // A target of 100,000 rows writes outputs of 65,536: three volumes
        // of 40,000 rows become two outputs, one volume fewer, and all
        // three stay; against the raw target one of them would leave
        let planned = vec![
            (1, 40_000, true, false),
            (2, 40_000, true, false),
            (3, 40_000, true, false),
        ];
        let mut base = vec![true; 3];
        drop_size_members(&planned, &mut base, &[true; 3], &[], 100_000);
        assert_eq!(base, vec![true; 3]);
        assert_eq!(compaction_chunk_rows(100_000), 65_536);
        assert_eq!(compaction_chunk_rows(1_000), 65_536);
        assert_eq!(compaction_chunk_rows(1_048_576), 1_048_576);
    }

    #[test]
    fn the_closed_batch_is_judged_again() {
        // Manifest order 31k, 85k, 31k, 1, 1, 1 at a target of 65,536: the
        // five sub-target volumes give one output from five. The clean
        // 85k volume shares a row with the first 31k one, so the closure
        // pulls it in: six inputs for three outputs, and the first 31k
        // volume no longer removes a volume. It leaves and the closure no
        // longer reaches the 85k volume; the second 31k volume is then
        // out of proportion with three single rows and waits as well
        let rows: Vec<&[i64]> = vec![&[1, 2], &[2, 3], &[4], &[5], &[6], &[7]];
        let row_ids: Vec<RowIds> = rows.iter().map(|r| RowIds::from(r.to_vec())).collect();
        let ids_of = |id: u64| &row_ids[id as usize - 1];
        let mut planned = vec![
            (1, 31_000, true, false),
            (2, 85_000, false, false),
            (3, 31_000, true, false),
            (4, 1, true, false),
            (5, 1, true, false),
            (6, 1, true, false),
        ];
        let mut base = vec![true, false, true, true, true, true];
        let size_only = vec![true, false, true, true, true, true];
        let mut selected = Vec::new();
        let (held, reduced) = accept_batch(
            &mut planned,
            &mut base,
            &size_only,
            &mut selected,
            4,
            65_536,
            ids_of,
        );
        assert!(!held && !reduced);
        assert_eq!(
            planned.iter().map(|entry| entry.2).collect::<Vec<_>>(),
            vec![false, false, false, true, true, true]
        );
    }

    #[test]
    fn a_member_the_closure_brings_back_counts_in_the_closed_batch() {
        // Manifest order 5k, 40k, 20k, 20k, 1 at a target of 65,536, the
        // 40k volume sharing a row with the 5k one. The base drops the
        // 40k volume (four inputs give one output without it, five give
        // two with it) and the closure brings it back. It then counts as
        // a member of the closed batch: 85,001 rows for two outputs, and
        // one 20k volume leaves for the same reduction of three at
        // 65,001 rows, the closure holding through the 5k volume
        let rows: Vec<&[i64]> = vec![&[1, 2], &[2, 3], &[4], &[5], &[6]];
        let row_ids: Vec<RowIds> = rows.iter().map(|r| RowIds::from(r.to_vec())).collect();
        let ids_of = |id: u64| &row_ids[id as usize - 1];
        let mut planned = vec![
            (1, 5_000, true, false),
            (2, 40_000, true, false),
            (3, 20_000, true, false),
            (4, 20_000, true, false),
            (5, 1, true, false),
        ];
        let mut base = vec![true; 5];
        let mut selected = Vec::new();
        accept_batch(
            &mut planned,
            &mut base,
            &[true; 5],
            &mut selected,
            4,
            65_536,
            ids_of,
        );
        assert_eq!(
            planned.iter().map(|entry| entry.2).collect::<Vec<_>>(),
            vec![true, true, false, true, true]
        );
        assert_eq!(base, vec![true, false, false, true, true]);
    }

    #[test]
    fn a_closed_batch_stays_within_the_recluster_limit() {
        let rows: Vec<&[i64]> = vec![&[1, 2], &[2, 3], &[3, 4]];
        let row_ids: Vec<RowIds> = rows.iter().map(|r| RowIds::from(r.to_vec())).collect();
        let ids_of = |id: u64| &row_ids[id as usize - 1];
        // Two selected around an ordered volume that shares rows with both:
        // the closure would take all three, so the selection drops to one
        let mut planned = batch_of(&rows);
        let mut selected = vec![0, 2];
        let (held, reduced) =
            close_batch_over_overlap(&mut planned, &[false; 3], &mut selected, 2, ids_of);
        assert!(!held && reduced);
        assert_eq!(selected, vec![0]);
        assert_eq!(
            planned.iter().map(|e| e.2).collect::<Vec<_>>(),
            vec![true, false, false]
        );
        // With room for three the closure takes the middle volume
        let mut planned = batch_of(&rows);
        let mut selected = vec![0, 2];
        let (_, reduced) =
            close_batch_over_overlap(&mut planned, &[false; 3], &mut selected, 3, ids_of);
        assert!(!reduced);
        assert!(planned.iter().all(|e| e.2));
        // A lone member closes over nothing: the volumes around it keep
        // their places on either side of its rewrite
        let rows: Vec<&[i64]> = vec![&[1], &[1, 2], &[2, 3], &[3, 4]];
        let row_ids: Vec<RowIds> = rows.iter().map(|r| RowIds::from(r.to_vec())).collect();
        let ids_of = |id: u64| &row_ids[id as usize - 1];
        let mut planned = batch_of(&rows);
        let mut selected = vec![0];
        let (_, reduced) =
            close_batch_over_overlap(&mut planned, &[false; 4], &mut selected, 2, ids_of);
        assert!(!reduced);
        assert_eq!(
            planned.iter().map(|e| e.2).collect::<Vec<_>>(),
            vec![true, false, false, false]
        );
        // Beside distant base work the same selection goes alone and the
        // base work waits for the next cycle
        let mut planned = batch_of(&rows);
        planned[3].2 = true;
        let mut selected = vec![0];
        let (_, reduced) = close_batch_over_overlap(
            &mut planned,
            &[false, false, false, true],
            &mut selected,
            2,
            ids_of,
        );
        assert!(!reduced && selected == vec![0]);
        assert_eq!(
            planned.iter().map(|e| e.2).collect::<Vec<_>>(),
            vec![true, false, false, false]
        );
    }

    #[test]
    fn a_deferred_volume_sharing_a_row_with_the_batch_holds_it() {
        let rows: Vec<&[i64]> = vec![&[1], &[1, 2], &[5], &[5, 6]];
        let row_ids: Vec<RowIds> = rows.iter().map(|r| RowIds::from(r.to_vec())).collect();
        let ids_of = |id: u64| &row_ids[id as usize - 1];
        let mut planned = batch_of(&rows);
        planned[1].3 = true;
        let mut selected = vec![0, 3];
        let (held, reduced) =
            close_batch_over_overlap(&mut planned, &[false; 4], &mut selected, 3, ids_of);
        assert!(held && !reduced);
        assert!(!planned[1].2, "a deferred volume joined the batch");
        assert!(
            planned[2].2,
            "the volume sharing a row with a member was left out"
        );
    }

    #[test]
    fn test_engine_creation() {
        let engine = MVCCEngine::in_memory();
        assert!(!engine.is_open());
    }

    #[test]
    fn a_committed_transaction_and_upsert_end_their_tracking() {
        let db = crate::api::Database::open("memory://committed_tracking_ends").unwrap();
        for sql in [
            "CREATE TABLE t (id INTEGER PRIMARY KEY, u INTEGER UNIQUE)",
            "BEGIN",
            "INSERT INTO t VALUES (1, 10)",
            "COMMIT",
            "INSERT INTO t VALUES (2, 20) ON CONFLICT (u) DO NOTHING",
        ] {
            db.execute(sql, ()).unwrap();
        }
        let mut tx = db.begin().unwrap();
        tx.execute("INSERT INTO t VALUES (3, 30)", ()).unwrap();
        db.execute("INSERT INTO t VALUES (4, 30)", ()).unwrap();
        assert!(tx.commit().is_err(), "the commit meets key 30");
        drop(tx);
        let operations = db.engine().operations();
        assert!(operations.tracking_txns.lock().is_empty(), "tracked ids");
        assert!(!operations.tracking_any.load(Ordering::Acquire), "flag");
    }

    #[test]
    fn failed_inserts_of_a_transaction_leave_no_keys_entered() {
        let db = crate::api::Database::open("memory://failed_inserts_leave_no_keys").unwrap();
        for sql in [
            "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER UNIQUE, b INTEGER UNIQUE)",
            "INSERT INTO t VALUES (0, 0, 0)",
            "BEGIN",
        ] {
            db.execute(sql, ()).unwrap();
        }
        for n in 1..=50 {
            let undone = format!("INSERT INTO t VALUES ({n}, {n}, {n}), (-{n}, 0, -{n})");
            assert!(db.execute(&undone, ()).is_err(), "{undone}");
            let half = format!("INSERT INTO t VALUES ({m}, {m}, 0)", m = n + 100);
            assert!(db.execute(&half, ()).is_err(), "{half}");
        }
        let operations = db.engine().operations();
        let entered: usize = (operations.txn_version_stores().read().values())
            .flatten()
            .map(|(_, store)| store.read().entered_keys())
            .sum();
        assert_eq!(entered, 0, "rows entered under a key");
        db.execute("ROLLBACK", ()).unwrap();
    }

    #[test]
    fn an_added_vector_default_holds_finite_components_unless_replayed() {
        let engine = MVCCEngine::in_memory();
        engine.open_engine().unwrap();
        let schema = SchemaBuilder::new("t")
            .column("id", DataType::Integer, false, true)
            .build();
        engine.create_table(schema).unwrap();
        let nan = || (None, Some(Value::vector(vec![f32::NAN, 1.0])), None);
        let live = engine.create_column_with_default("t", "e", DataType::Vector, true, nan(), 2);
        assert!(
            live.unwrap_err().to_string().contains("cannot hold NaN"),
            "a live change refuses it"
        );
        let short = || (None, Some(Value::vector(vec![1.0])), None);
        let live = engine.create_column_with_default("t", "e", DataType::Vector, true, short(), 2);
        assert!(
            live.unwrap_err().to_string().contains("dimension mismatch"),
            "a live change refuses a short default"
        );
        engine.loading_from_disk.store(true, Ordering::Release);
        let replayed =
            engine.create_column_with_default("t", "e", DataType::Vector, true, nan(), 2);
        let replayed_short =
            engine.create_column_with_default("t", "f", DataType::Vector, true, short(), 2);
        engine.loading_from_disk.store(false, Ordering::Release);
        assert!(replayed.is_ok(), "a replayed change keeps it: {replayed:?}");
        assert!(
            replayed_short.is_ok(),
            "a replayed short default keeps its column: {replayed_short:?}"
        );
        engine.close_engine().unwrap();
    }

    #[test]
    fn column_ddl_only_uses_an_existing_memory_segment_manager() {
        let engine = MVCCEngine::in_memory();
        engine.open_engine().unwrap();
        let schema = SchemaBuilder::new("t")
            .column("id", DataType::Integer, false, true)
            .build();
        engine.create_table(schema).unwrap();
        engine
            .create_column_with_default("t", "v", DataType::Integer, true, (None, None, None), 0)
            .unwrap();
        assert!(engine.segment_managers.read().is_empty());

        let mgr = engine.get_or_create_segment_manager("t");
        let before = mgr.schema_generation();
        engine
            .create_column_with_default("t", "w", DataType::Integer, true, (None, None, None), 0)
            .unwrap();
        assert_eq!(mgr.schema_generation(), before + 2);
        engine.close_engine().unwrap();
    }

    #[test]
    fn test_engine_open_close() {
        let engine = MVCCEngine::in_memory();

        engine.open_engine().unwrap();
        assert!(engine.is_open());

        engine.close_engine().unwrap();
        assert!(!engine.is_open());
    }

    #[test]
    fn test_engine_create_table() {
        let engine = MVCCEngine::in_memory();
        engine.open_engine().unwrap();

        let schema = SchemaBuilder::new("users")
            .column("id", DataType::Integer, false, true)
            .column("name", DataType::Text, true, false)
            .build();

        let created = engine.create_table(schema).unwrap();
        assert_eq!(created.table_name, "users");

        // Table should exist
        assert!(engine.table_exists("users").unwrap());
        assert!(engine.table_exists("USERS").unwrap()); // Case insensitive

        engine.close_engine().unwrap();
    }

    #[test]
    fn test_engine_drop_table() {
        let engine = MVCCEngine::in_memory();
        engine.open_engine().unwrap();

        let schema = SchemaBuilder::new("temp")
            .column("id", DataType::Integer, false, true)
            .build();

        engine.create_table(schema).unwrap();
        assert!(engine.table_exists("temp").unwrap());

        engine.drop_table_internal("temp").unwrap();
        assert!(!engine.table_exists("temp").unwrap());

        engine.close_engine().unwrap();
    }

    #[test]
    fn test_a_rollback_restores_a_table_whose_name_a_new_one_cannot_take() {
        let engine = MVCCEngine::in_memory();
        engine.open_engine().unwrap();

        // Renamed as recovery renames a table a database written before holds
        let name = "a\\b";
        assert!(
            check_path_name(name, 0, "a table name").is_err(),
            "a new table cannot take it"
        );
        let schema = SchemaBuilder::new("ab")
            .column("id", DataType::Integer, false, true)
            .build();
        engine.create_table(schema).unwrap();
        engine.rename_table("ab", name).unwrap();

        let mut txn = engine.begin_transaction().unwrap();
        txn.drop_table(name).unwrap();
        txn.rollback().unwrap();
        assert!(
            engine.table_exists(name).unwrap(),
            "restored by the rollback"
        );

        engine.close_engine().unwrap();
    }

    #[test]
    fn test_engine_duplicate_table_error() {
        let engine = MVCCEngine::in_memory();
        engine.open_engine().unwrap();

        let schema = SchemaBuilder::new("dup")
            .column("id", DataType::Integer, false, true)
            .build();

        engine.create_table(schema.clone()).unwrap();

        let result = engine.create_table(schema);
        assert!(result.is_err());

        engine.close_engine().unwrap();
    }

    #[test]
    fn test_engine_begin_transaction() {
        let engine = MVCCEngine::in_memory();
        engine.open_engine().unwrap();

        let txn = engine.begin_transaction();
        assert!(txn.is_ok());

        let mut txn = txn.unwrap();
        assert!(txn.id() > 0);

        txn.rollback().unwrap();
        engine.close_engine().unwrap();
    }

    #[test]
    fn test_engine_transaction_create_table() {
        let engine = MVCCEngine::in_memory();
        engine.open_engine().unwrap();

        let mut txn = engine.begin_transaction().unwrap();

        // Create table through transaction
        let schema = SchemaBuilder::new("txn_table")
            .column("id", DataType::Integer, false, true)
            .column("value", DataType::Text, true, false)
            .build();

        let table = txn
            .create_table_with_indexes("txn_table", schema, &[])
            .unwrap();
        assert_eq!(table.name(), "txn_table");

        txn.commit().unwrap();
        engine.close_engine().unwrap();
    }

    #[test]
    fn test_engine_transaction_insert_and_select() {
        let engine = MVCCEngine::in_memory();
        engine.open_engine().unwrap();

        // Create table
        let schema = SchemaBuilder::new("data")
            .column("id", DataType::Integer, false, true)
            .column("name", DataType::Text, true, false)
            .build();
        engine.create_table(schema).unwrap();

        // Insert data in transaction
        let mut txn = engine.begin_transaction().unwrap();
        let mut table = txn.get_table("data").unwrap();

        table
            .insert(Row::from_values(vec![
                Value::Integer(1),
                Value::text("Alice"),
            ]))
            .unwrap();

        table
            .insert(Row::from_values(vec![
                Value::Integer(2),
                Value::text("Bob"),
            ]))
            .unwrap();

        // Scan to verify
        let mut scanner = table
            .scan(&[0, 1], None, crate::common::deadline::Deadline::NONE)
            .unwrap();
        let mut count = 0;
        while scanner.next() {
            count += 1;
        }
        assert_eq!(count, 2);

        txn.commit().unwrap();
        engine.close_engine().unwrap();
    }

    #[test]
    fn test_engine_isolation_level() {
        let engine = MVCCEngine::in_memory();
        engine.open_engine().unwrap();

        // Default should be ReadCommitted
        assert_eq!(engine.get_isolation_level(), IsolationLevel::ReadCommitted);

        engine.close_engine().unwrap();
    }

    #[test]
    fn test_engine_get_version_store() {
        let engine = MVCCEngine::in_memory();
        engine.open_engine().unwrap();

        let schema = SchemaBuilder::new("versioned")
            .column("id", DataType::Integer, false, true)
            .build();
        engine.create_table(schema).unwrap();

        let store = engine.get_version_store("versioned");
        assert!(store.is_ok());

        let store = engine.get_version_store("nonexistent");
        assert!(store.is_err());

        engine.close_engine().unwrap();
    }

    #[test]
    fn test_engine_get_table_schema() {
        let engine = MVCCEngine::in_memory();
        engine.open_engine().unwrap();

        let schema = SchemaBuilder::new("test_schema")
            .column("id", DataType::Integer, false, true)
            .column("name", DataType::Text, true, false)
            .build();
        engine.create_table(schema).unwrap();

        let retrieved = engine.get_table_schema("test_schema").unwrap();
        assert_eq!(retrieved.columns.len(), 2);
        assert_eq!(retrieved.columns[0].name, "id");

        // Non-existent table
        assert!(engine.get_table_schema("nonexistent").is_err());

        engine.close_engine().unwrap();
    }

    #[test]
    fn test_engine_transaction_with_isolation_level() {
        let engine = MVCCEngine::in_memory();
        engine.open_engine().unwrap();

        let txn = engine.begin_transaction_with_level(IsolationLevel::SnapshotIsolation);
        assert!(txn.is_ok());

        let mut txn = txn.unwrap();
        txn.rollback().unwrap();

        engine.close_engine().unwrap();
    }

    #[test]
    fn test_engine_create_snapshot() {
        let engine = MVCCEngine::in_memory();
        engine.open_engine().unwrap();

        // Should succeed (no-op for now)
        assert!(engine.create_snapshot().is_ok());

        engine.close_engine().unwrap();
    }

    #[test]
    fn test_restart_merges_snapshot_and_newer_standalone_volume_without_duplicates() {
        fn count_rows(engine: &MVCCEngine, table_name: &str) -> i64 {
            let tx = engine.begin_transaction().unwrap();
            let table = tx.get_table(table_name).unwrap();
            let mut scanner = table
                .scan(&[0], None, crate::common::deadline::Deadline::NONE)
                .unwrap();
            let mut count = 0i64;
            while scanner.next() {
                count += 1;
            }
            count
        }

        fn pseudo_random_payload(seed: i64, chunks: usize) -> String {
            let mut state = seed as u64 ^ 0x9E37_79B9_7F4A_7C15;
            let mut payload = String::with_capacity(chunks * 16);
            for _ in 0..chunks {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                payload.push_str(&format!("{:016x}", state));
            }
            payload
        }

        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("volume_restart_dedupe");
        let db_path_str = db_path.to_string_lossy().to_string();

        let config = Config::with_path(&db_path_str);
        let engine = MVCCEngine::new(config);
        engine.open_engine().unwrap();

        let schema = SchemaBuilder::new("items")
            .column("id", DataType::Integer, false, true)
            .column("note", DataType::Text, false, false)
            .build();
        engine.create_table(schema).unwrap();

        {
            let mut tx = engine.begin_transaction().unwrap();
            let mut table = tx.get_table("items").unwrap();
            for i in 0..100_000i64 {
                table
                    .insert(Row::from_values(vec![
                        Value::Integer(i),
                        Value::text(pseudo_random_payload(i, 16)),
                    ]))
                    .unwrap();
            }
            tx.commit().unwrap();
        }

        // Checkpoint cycle: seals hot rows into frozen volumes and persists manifests.
        engine.force_checkpoint_cycle().unwrap();
        let table_dir =
            crate::storage::volume::manifest::table_dir_named(&db_path.join("volumes"), "items")
                .unwrap();
        assert!(
            !crate::storage::volume::io::list_volumes(&table_dir).is_empty(),
            "expected sealed standalone volume after checkpoint cycle"
        );

        // Verify manifest was persisted with checkpoint_lsn
        let manifest_path = table_dir.join("manifest.bin");
        assert!(
            manifest_path.exists(),
            "expected manifest.bin after checkpoint cycle"
        );

        engine.close_engine().unwrap();

        let reopen_config = Config::with_path(&db_path_str);
        let reopened = MVCCEngine::new(reopen_config);
        reopened.open_engine().unwrap();
        assert_eq!(count_rows(&reopened, "items"), 100_000);
        reopened.close_engine().unwrap();
    }

    #[test]
    fn test_btree_index_on_volume_backed_table_covers_hot_rows_only() {
        // In the new architecture, hot indexes only cover hot rows.
        // Cold data is accessed via segment zone maps, binary search, and dictionary filters.
        let engine = MVCCEngine::in_memory();
        engine.open_engine().unwrap();

        let schema = SchemaBuilder::new("items")
            .column("id", DataType::Integer, false, true)
            .column("age", DataType::Integer, false, false)
            .build();
        engine.create_table(schema.clone()).unwrap();

        let mut builder = crate::storage::volume::writer::VolumeBuilder::new(&schema);
        builder.add_row(
            1,
            &Row::from_values(vec![Value::Integer(1), Value::Integer(30)]),
        );
        builder.add_row(
            2,
            &Row::from_values(vec![Value::Integer(2), Value::Integer(45)]),
        );
        engine
            .register_volume("items", Arc::new(builder.finish().unwrap()))
            .unwrap();

        let tx = engine.begin_transaction().unwrap();
        let table = tx.get_table("items").unwrap();
        table
            .create_index("idx_items_age", &["age"], false)
            .unwrap();

        // Hot index should be empty (no hot rows)
        let index = table
            .get_index_on_column("age")
            .expect("btree index should exist");
        let row_ids = index.get_row_ids_equal(&[Value::Integer(30)]);
        assert!(
            row_ids.is_empty(),
            "hot index should not contain volume rows"
        );

        // But full table scan should still find volume rows
        let rows = table.collect_all_rows(None).unwrap();
        assert_eq!(rows.len(), 2, "scan should merge volume + hot rows");

        engine.close_engine().unwrap();
    }

    #[test]
    fn test_unique_index_rejects_duplicate_cold_data() {
        // CREATE UNIQUE INDEX must validate cold volume data for duplicates.
        // If cold data already has duplicate values, the unique index must be rejected.
        let engine = MVCCEngine::in_memory();
        engine.open_engine().unwrap();

        let schema = SchemaBuilder::new("items")
            .column("id", DataType::Integer, false, true)
            .column("dup", DataType::Text, false, false)
            .build();
        engine.create_table(schema.clone()).unwrap();

        let mut builder = crate::storage::volume::writer::VolumeBuilder::new(&schema);
        builder.add_row(
            1,
            &Row::from_values(vec![Value::Integer(1), Value::text("dup")]),
        );
        builder.add_row(
            2,
            &Row::from_values(vec![Value::Integer(2), Value::text("dup")]),
        );
        engine
            .register_volume("items", Arc::new(builder.finish().unwrap()))
            .unwrap();

        let tx = engine.begin_transaction().unwrap();
        let table = tx.get_table("items").unwrap();
        let result = table.create_index("idx_dup_unique", &["dup"], true);
        assert!(
            result.is_err(),
            "unique index creation should fail when cold data has duplicates"
        );
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("unique constraint"));

        engine.close_engine().unwrap();
    }

    #[test]
    fn test_unique_index_succeeds_on_distinct_cold_data() {
        // CREATE UNIQUE INDEX should succeed when cold data has no duplicates.
        let engine = MVCCEngine::in_memory();
        engine.open_engine().unwrap();

        let schema = SchemaBuilder::new("items")
            .column("id", DataType::Integer, false, true)
            .column("name", DataType::Text, false, false)
            .build();
        engine.create_table(schema.clone()).unwrap();

        let mut builder = crate::storage::volume::writer::VolumeBuilder::new(&schema);
        builder.add_row(
            1,
            &Row::from_values(vec![Value::Integer(1), Value::text("alice")]),
        );
        builder.add_row(
            2,
            &Row::from_values(vec![Value::Integer(2), Value::text("bob")]),
        );
        engine
            .register_volume("items", Arc::new(builder.finish().unwrap()))
            .unwrap();

        let tx = engine.begin_transaction().unwrap();
        let table = tx.get_table("items").unwrap();
        let result = table.create_index("idx_name_unique", &["name"], true);
        assert!(
            result.is_ok(),
            "unique index creation should succeed when cold data is distinct"
        );

        engine.close_engine().unwrap();
    }

    #[test]
    fn test_hnsw_index_on_volume_backed_table_populates_cold() {
        // HNSW indexes must include cold data because vector similarity search
        // cannot fall back to zone maps like B-tree/Hash indexes can.
        let engine = MVCCEngine::in_memory();
        engine.open_engine().unwrap();

        let schema = SchemaBuilder::new("items")
            .column("id", DataType::Integer, false, true)
            .column("embedding", DataType::Vector, false, false)
            .set_last_vector_dimensions(2)
            .build();
        engine.create_table(schema.clone()).unwrap();

        let mut builder = crate::storage::volume::writer::VolumeBuilder::new(&schema);
        builder.add_row(
            1,
            &Row::from_values(vec![Value::Integer(1), Value::vector(vec![1.0, 0.0])]),
        );
        engine
            .register_volume("items", Arc::new(builder.finish().unwrap()))
            .unwrap();

        let tx = engine.begin_transaction().unwrap();
        let table = tx.get_table("items").unwrap();
        table
            .create_index_with_type(
                "idx_embedding",
                &["embedding"],
                false,
                Some(IndexType::Hnsw),
            )
            .unwrap();

        // HNSW index should include cold data after creation
        let index = table
            .get_index_on_column("embedding")
            .expect("hnsw index should exist");
        let results = index
            .search_nearest(&Value::vector(vec![1.0, 0.0]), 1, 32)
            .unwrap_or_default();
        assert_eq!(
            results.len(),
            1,
            "HNSW index should include cold volume rows"
        );

        // Full table scan also returns volume data
        let rows = table.collect_all_rows(None).unwrap();
        assert_eq!(rows.len(), 1, "scan should find volume rows");

        engine.close_engine().unwrap();
    }

    #[test]
    fn test_engine_list_table_indexes() {
        let engine = MVCCEngine::in_memory();
        engine.open_engine().unwrap();

        let schema = SchemaBuilder::new("indexed")
            .column("id", DataType::Integer, false, true)
            .build();
        engine.create_table(schema).unwrap();

        // Should return empty map (no indexes yet)
        let indexes = engine.list_table_indexes("indexed").unwrap();
        assert!(indexes.is_empty());

        engine.close_engine().unwrap();
    }

    #[test]
    fn test_cross_transaction_visibility() {
        // This test simulates the executor pattern: INSERT in one transaction, SELECT in another
        let engine = MVCCEngine::in_memory();
        engine.open_engine().unwrap();

        // Create table
        let schema = SchemaBuilder::new("test_xact")
            .column("id", DataType::Integer, false, true)
            .column("name", DataType::Text, true, false)
            .build();
        engine.create_table(schema).unwrap();

        // Transaction 1: INSERT
        {
            let mut tx1 = engine.begin_transaction().unwrap();

            let mut table = tx1.get_table("test_xact").unwrap();
            table
                .insert(Row::from_values(vec![
                    Value::Integer(1),
                    Value::text("Alice"),
                ]))
                .unwrap();

            // Just commit the transaction - it commits all tables via commit_all_tables()
            tx1.commit().unwrap();
        }

        // Transaction 2: SELECT (different transaction)
        {
            let tx2 = engine.begin_transaction().unwrap();
            let table = tx2.get_table("test_xact").unwrap();
            let mut scanner = table
                .scan(&[0, 1], None, crate::common::deadline::Deadline::NONE)
                .unwrap();

            let mut count = 0;
            while scanner.next() {
                count += 1;
            }
            // Should see the committed row from tx1
            assert_eq!(
                count, 1,
                "Transaction 2 should see 1 row committed by Transaction 1"
            );
        }

        engine.close_engine().unwrap();
    }

    // =========================================================================
    // Cleanup Mechanism Tests
    // =========================================================================

    use crate::storage::CleanupConfig;
    use std::time::Duration;

    #[test]
    fn test_cleanup_config_disabled() {
        let config = Config::in_memory().with_cleanup(CleanupConfig::disabled());
        let engine = MVCCEngine::new(config);
        engine.open_engine().unwrap();
        let engine = Arc::new(engine);

        // start_cleanup should be a no-op when disabled
        engine.start_cleanup();

        // Verify no cleanup handle was set
        let handle = engine.cleanup_handle.lock();
        assert!(
            handle.is_none(),
            "Cleanup handle should be None when disabled"
        );
        drop(handle);

        engine.close_engine().unwrap();
    }

    #[test]
    fn test_cleanup_config_custom_settings() {
        let config = Config::in_memory().with_cleanup(
            CleanupConfig::default()
                .with_interval_secs(30)
                .with_deleted_row_retention_secs(120)
                .with_transaction_retention_secs(600),
        );

        assert_eq!(config.cleanup.interval_secs, 30);
        assert_eq!(config.cleanup.deleted_row_retention_secs, 120);
        assert_eq!(config.cleanup.transaction_retention_secs, 600);
        assert!(config.cleanup.enabled);
    }

    #[test]
    fn test_cleanup_old_transactions_read_committed() {
        // In READ COMMITTED mode (default), transactions cannot be cleaned
        // because visibility depends on their presence in the registry
        let config = Config::in_memory().with_cleanup(CleanupConfig::disabled());
        let engine = MVCCEngine::new(config);
        engine.open_engine().unwrap();

        // Create and commit multiple transactions
        for _ in 0..10 {
            let mut txn = engine.begin_transaction().unwrap();
            txn.commit().unwrap();
        }

        // In READ COMMITTED mode, cleanup returns 0 (by design)
        let cleaned = engine.cleanup_old_transactions(Duration::from_secs(0));
        assert_eq!(
            cleaned, 0,
            "READ COMMITTED mode should not clean transactions"
        );

        engine.close_engine().unwrap();
    }

    #[test]
    fn test_cleanup_old_transactions_snapshot_isolation() {
        use crate::core::IsolationLevel;

        // In SNAPSHOT ISOLATION mode, old transactions can be cleaned
        let config = Config::in_memory().with_cleanup(CleanupConfig::disabled());
        let engine = MVCCEngine::new(config);
        engine.open_engine().unwrap();

        // Set isolation level to Snapshot Isolation
        engine
            .registry
            .set_global_isolation_level(IsolationLevel::SnapshotIsolation);

        // Create and commit multiple transactions
        for _ in 0..10 {
            let mut txn = engine.begin_transaction().unwrap();
            txn.commit().unwrap();
        }

        // Wait a tiny bit for transactions to be "old"
        std::thread::sleep(Duration::from_millis(10));

        // Cleanup with 0 retention should clean all committed transactions
        let cleaned = engine.cleanup_old_transactions(Duration::from_secs(0));
        assert!(
            cleaned > 0,
            "SNAPSHOT mode should clean up old committed transactions"
        );

        engine.close_engine().unwrap();
    }

    #[test]
    fn test_start_and_stop_cleanup() {
        let config = Config::in_memory().with_cleanup(
            CleanupConfig::default()
                .with_interval_secs(60) // Long interval so it doesn't run during test
                .with_deleted_row_retention_secs(0),
        );
        let engine = MVCCEngine::new(config);
        engine.open_engine().unwrap();
        let engine = Arc::new(engine);

        // Start cleanup
        engine.start_cleanup();

        // Verify cleanup handle was set
        {
            let handle = engine.cleanup_handle.lock();
            assert!(
                handle.is_some(),
                "Cleanup handle should be set after start_cleanup"
            );
        }

        // Close engine should stop cleanup
        engine.close_engine().unwrap();

        // Verify cleanup handle was cleared
        {
            let handle = engine.cleanup_handle.lock();
            assert!(
                handle.is_none(),
                "Cleanup handle should be cleared after close"
            );
        }
    }

    #[test]
    fn test_scheduled_cleanup_runs() {
        let config = Config::in_memory().with_cleanup(
            CleanupConfig::default()
                .with_interval_secs(1) // 1 second interval
                .with_deleted_row_retention_secs(0), // Immediate cleanup
        );
        let engine = MVCCEngine::new(config);
        engine.open_engine().unwrap();

        // Create table
        let schema = SchemaBuilder::new("cleanup_test")
            .column("id", DataType::Integer, false, true)
            .build();
        engine.create_table(schema).unwrap();

        // Insert rows
        {
            let mut tx = engine.begin_transaction().unwrap();
            let mut table = tx.get_table("cleanup_test").unwrap();
            for i in 1..=20 {
                table
                    .insert(Row::from_values(vec![Value::Integer(i)]))
                    .unwrap();
            }
            tx.commit().unwrap();
        }

        // Delete all rows using DELETE with no WHERE clause
        {
            let mut tx = engine.begin_transaction().unwrap();
            let mut table = tx.get_table("cleanup_test").unwrap();
            table
                .delete(
                    crate::storage::traits::ScanAccess::Seq,
                    None,
                    crate::common::deadline::Deadline::NONE,
                )
                .unwrap();
            tx.commit().unwrap();
        }

        // Wrap in Arc for start_cleanup
        let engine = Arc::new(engine);

        // Start cleanup
        engine.start_cleanup();

        // Wait for scheduled cleanup to run
        std::thread::sleep(Duration::from_millis(1500));

        // Verify rows are cleaned
        {
            let tx = engine.begin_transaction().unwrap();
            let table = tx.get_table("cleanup_test").unwrap();
            let mut scanner = table
                .scan(&[0], None, crate::common::deadline::Deadline::NONE)
                .unwrap();
            let mut count = 0;
            while scanner.next() {
                count += 1;
            }
            assert_eq!(
                count, 0,
                "All deleted rows should be cleaned by scheduled cleanup"
            );
        }

        engine.close_engine().unwrap();
    }

    #[test]
    fn a_backup_converted_to_a_volume_gives_a_row_from_before_a_column_its_default() {
        use crate::storage::mvcc::snapshot::{SnapshotReader, SnapshotWriter};
        let dir = tempfile::tempdir().unwrap();
        let convert = |name: &str, default: &str| {
            let mut schema = SchemaBuilder::new("t")
                .column("id", DataType::Integer, false, true)
                .column("ts", DataType::Timestamp, true, false)
                .build();
            schema.columns[1].default_expr = Some(default.to_string());
            let path = dir.path().join(name).join("snapshot-1.bin");
            let mut snapshot = SnapshotWriter::new(&path).unwrap();
            snapshot.write_schema(&schema).unwrap();
            let row = Row::from_values(vec![Value::Integer(1)]);
            let version = crate::storage::mvcc::version_store::RowVersion::new(1, row);
            snapshot.append_row(1, &version).unwrap();
            snapshot.finalize().unwrap();
            drop(snapshot);
            fill_schema_defaults(&mut schema);
            let vol_path = path.with_extension("vol");
            let converted = SnapshotReader::open(&path)
                .and_then(|reader| convert_backup_snapshot(reader, &schema, &vol_path));
            (converted, vol_path.exists())
        };

        let (converted, written) = convert("stored", "'2024-01-01 00:00:00'");
        let day = chrono::DateTime::from_timestamp(1_704_067_200, 0).unwrap();
        let volume = converted.unwrap();
        assert_eq!(
            volume.get_row(0).unwrap().get(1),
            Some(&Value::Timestamp(day))
        );
        assert!(written);

        let (converted, written) = convert("refused", "'2254-01-01 00:00:00.000000001'");
        assert!(
            matches!(&converted, Err(e) if e.to_string().contains("holds no value of its own")),
            "{:?}",
            converted.map(|volume| volume.meta.row_count)
        );
        assert!(!written, "a refused conversion leaves its file");
    }

    #[test]
    fn a_large_backup_with_a_time_no_table_stores_leaves_the_live_rows() {
        use crate::storage::mvcc::snapshot::SnapshotWriter;
        use crate::storage::mvcc::version_store::RowVersion;
        let dir = tempfile::tempdir().unwrap();
        let config = Config::with_path(dir.path().join("db").to_string_lossy().as_ref());
        let schema = SchemaBuilder::new("t")
            .column("id", DataType::Integer, false, true)
            .column("ts", DataType::Timestamp, true, false)
            .column("note", DataType::Text, true, false)
            .build();
        let row = |id: i64, ts: chrono::DateTime<chrono::Utc>, note: String| {
            Row::from_values(vec![
                Value::Integer(id),
                Value::Timestamp(ts),
                Value::text(note),
            ])
        };
        let day = chrono::DateTime::from_timestamp(1_717_200_000, 0).unwrap();
        let ids = |engine: &MVCCEngine| {
            let tx = engine.begin_transaction().unwrap();
            let table = tx.get_table("t").unwrap();
            let none = crate::common::deadline::Deadline::NONE;
            let mut scanner = table.scan(&[0], None, none).unwrap();
            let mut ids = Vec::new();
            while scanner.next() {
                ids.push(scanner.row().get(0).cloned());
            }
            ids
        };
        let engine = MVCCEngine::new(config.clone());
        engine.open_engine().unwrap();
        engine.create_table(schema.clone()).unwrap();
        let mut tx = engine.begin_transaction().unwrap();
        tx.get_table("t")
            .unwrap()
            .insert(row(9, day, "live".into()))
            .unwrap();
        tx.commit().unwrap();

        // Rows 100 to 119 of text no compression shortens take the backup
        // past 16 MiB, and row 120 holds `last`
        let backup_at = |name: &str, last: chrono::DateTime<chrono::Utc>| {
            let backup = dir.path().join("db/snapshots/t").join(name);
            let mut snapshot = SnapshotWriter::new(&backup).unwrap();
            snapshot.write_schema(&schema).unwrap();
            let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
            for id in 100..120 {
                let note = (0..1 << 20)
                    .map(|_| {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        char::from(b'a' + (seed % 26) as u8)
                    })
                    .collect();
                let version = RowVersion::new(1, row(id, day, note));
                snapshot.append_row(id, &version).unwrap();
            }
            let version = RowVersion::new(1, row(120, last, String::new()));
            snapshot.append_row(120, &version).unwrap();
            snapshot.finalize().unwrap();
            drop(snapshot);
            let size = std::fs::metadata(&backup).unwrap().len();
            assert!(
                size > 16 << 20,
                "{size} bytes restore as rows, not a volume"
            );
            backup
        };
        let backup_names = || {
            let listed = std::fs::read_dir(dir.path().join("db/snapshots/t")).unwrap();
            let mut names: Vec<String> = listed
                .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                .collect();
            names.sort();
            names
        };
        let last = chrono::DateTime::from_timestamp_nanos(i64::MAX);
        let backup = backup_at("snapshot-20240101-000000.000.bin", last);

        let restored = engine.restore_from_snapshot(None);
        assert!(
            matches!(&restored, Err(e) if e.to_string().contains("row 120")
                && e.to_string().contains("take a new backup")),
            "{restored:?}"
        );
        let live = vec![Some(Value::Integer(9))];
        assert_eq!(ids(&engine), live);
        let first = "snapshot-20240101-000000.000.bin";
        assert_eq!(
            backup_names(),
            [first],
            "a file of the refused restore stayed"
        );
        assert!(backup.exists());
        engine.close_engine().unwrap();
        drop(engine);
        let engine = MVCCEngine::new(config);
        engine.open_engine().unwrap();
        assert_eq!(ids(&engine), live, "reopened");

        // A time this build stores outside the window restores, and the
        // volume converted for it leaves nothing an older build would read
        let second = "snapshot-20240102-000000.000.bin";
        let far = chrono::DateTime::from_timestamp(9_000_000_000, 0).unwrap();
        backup_at(second, far);
        engine.restore_from_snapshot(None).unwrap();
        let restored: Vec<_> = (100..=120).map(|id| Some(Value::Integer(id))).collect();
        assert_eq!(ids(&engine), restored);
        assert_eq!(
            backup_names(),
            [first, second],
            "the converted volume stayed"
        );
        engine.close_engine().unwrap();
    }
}
