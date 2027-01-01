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

mod commit;

use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::Arc;

use parking_lot::{Mutex, RwLock};
use smallvec::{smallvec, SmallVec};

use crate::common::deadline::{Deadline, DeadlineSite, CHARGE_BEAT};
use crate::common::{CompactArc, I64Map};
use crate::core::{Error, Row, RowVec, Schema, Value};
use crate::storage::mvcc::next_write_order;
use crate::storage::traits::PlannedUpdate;
use crate::storage::Index;

use super::layout::is_closed;
use super::map_pool::{
    get_version_list_map, get_write_set_map, return_version_list_map, return_write_set_map,
};
use super::publication::IndexUndo;
use super::{
    newest_change, read_for_delete, Applied, HeldClaim, MetKey, Removals, RowVersion, VersionList,
    VersionStore, WriteSetEntry,
};

/// Rows a transaction writes into `local_versions` before new rows it
/// inserts go into `FreshRows` instead
const FRESH_AFTER: usize = 256;

/// Slots below which the fresh rows' list keeps its empty ones rather than
/// rebuild its positions for them
const CLOSE_UP_FROM: usize = 1024;

/// New rows a transaction inserted where it saw none, written once since:
/// one version each, no claim and no write set entry, in write order. A
/// row written again moves out and leaves its slot empty, until the empty
/// slots outnumber the rows and the list closes up
#[derive(Default)]
struct FreshRows {
    rows: Vec<(i64, Option<RowVersion>)>,
    positions: I64Map<u32>,
    /// The rows moved out into `local_versions`, still inserts where none
    /// was seen, with no write set entry
    moved: Vec<i64>,
}

impl FreshRows {
    fn get(&self, row_id: i64) -> Option<&RowVersion> {
        let at = *self.positions.get(row_id)? as usize;
        self.rows[at].1.as_ref()
    }

    /// Takes `version` of `row_id` in, unless the slots run past `u32`
    #[inline(always)]
    fn insert(&mut self, row_id: i64, version: RowVersion) -> Option<RowVersion> {
        let Ok(at) = u32::try_from(self.rows.len()) else {
            return Some(version);
        };
        self.positions.insert(row_id, at);
        self.rows.push((row_id, Some(version)));
        None
    }

    fn take(&mut self, row_id: i64) -> Option<RowVersion> {
        let at = self.positions.remove(row_id)? as usize;
        let version = self.rows[at].1.take();
        self.moved.push(row_id);
        if self.rows.len() >= CLOSE_UP_FROM
            && self.rows.len() - self.positions.len() > self.positions.len()
        {
            self.close_up();
        }
        version
    }

    /// Keeps the moved rows `keep` holds, giving back the room of the rest
    fn keep_moved(&mut self, keep: impl Fn(i64) -> bool) {
        self.moved.retain(|&row_id| keep(row_id));
        if self.moved.capacity() > 2 * self.moved.len() {
            self.moved.shrink_to_fit();
        }
    }

    /// Drops the empty slots, keeping the write order, and gives back the
    /// room of the list and of the positions
    fn close_up(&mut self) {
        self.rows.retain(|(_, version)| version.is_some());
        self.rows.shrink_to_fit();
        let mut positions = I64Map::with_capacity(self.rows.len());
        for (at, (row_id, _)) in self.rows.iter().enumerate() {
            positions.insert(*row_id, at as u32);
        }
        self.positions = positions;
    }

    fn len(&self) -> usize {
        self.positions.len()
    }

    fn iter(&self) -> impl Iterator<Item = (i64, &RowVersion)> {
        (self.rows.iter()).filter_map(|(row_id, version)| Some((*row_id, version.as_ref()?)))
    }

    /// Drops the rows written after the write order `cut`, the tail of the
    /// slots, adding their ids to `dropped`
    fn drop_after(&mut self, cut: i64, dropped: &mut Vec<i64>) {
        while let Some((row_id, version)) = self.rows.last() {
            if version.as_ref().is_some_and(|v| v.create_time <= cut) {
                break;
            }
            if version.is_some() {
                self.positions.remove(*row_id);
                dropped.push(*row_id);
            }
            self.rows.pop();
        }
        if self.rows.capacity() >= CLOSE_UP_FROM && self.rows.capacity() > 2 * self.rows.len() {
            self.close_up();
        }
    }
}

/// The rows a transaction holds, across `local_versions` and its fresh rows
#[derive(Clone, Copy)]
struct LocalRows<'a> {
    versions: Option<&'a I64Map<VersionList>>,
    fresh: Option<&'a FreshRows>,
}

impl<'a> LocalRows<'a> {
    fn get(self, row_id: i64) -> Option<&'a [RowVersion]> {
        if let Some(versions) = self.versions.and_then(|all| all.get(row_id)) {
            return Some(versions.as_slice());
        }
        (self.fresh?.get(row_id)).map(std::slice::from_ref)
    }

    fn contains(self, row_id: i64) -> bool {
        self.get(row_id).is_some()
    }

    fn len(self) -> usize {
        self.versions.map_or(0, |all| all.len()) + self.fresh.map_or(0, FreshRows::len)
    }

    fn iter(self) -> impl Iterator<Item = (i64, &'a [RowVersion])> {
        let versions = (self.versions.into_iter())
            .flat_map(|all| all.iter())
            .map(|(row_id, versions)| (row_id, versions.as_slice()));
        let fresh = (self.fresh.into_iter())
            .flat_map(FreshRows::iter)
            .map(|(row_id, version)| (row_id, std::slice::from_ref(version)));
        versions.chain(fresh)
    }
}

/// Transaction-local version store for uncommitted changes
pub struct TransactionVersionStore {
    /// Local versions for this transaction - stores version history per row for savepoint support
    /// The list is ordered by create_time (oldest first, newest last)
    /// Lazily allocated on first write to avoid allocation overhead for read-only queries.
    /// Uses SmallVec<[RowVersion; 1]> to avoid heap allocation for single-version rows.
    pub(super) local_versions: Option<I64Map<VersionList>>,
    /// New rows past the first `FRESH_AFTER`, kept apart at a fraction of
    /// a `local_versions` entry and its write set entry
    fresh: Option<FreshRows>,
    /// Parent (shared) version store
    pub(super) parent_store: Arc<VersionStore>,
    /// This transaction's ID
    txn_id: i64,
    /// Write set for conflict detection
    /// Lazily allocated on first write to avoid allocation overhead for read-only queries
    pub(super) write_set: Option<I64Map<WriteSetEntry>>,
    /// Committed rows an UPDATE matched and left as they are, claimed and
    /// not written. Held until the commit is visible or the transaction
    /// ends, when the claims go with the map, and left out of the commit's
    /// conflict check
    held: Mutex<Option<I64Map<HeldClaim>>>,
    /// Index updates applied by commit, until the commit is visible or undone
    index_undo: Mutex<SmallVec<[IndexUndo; 2]>>,
    /// The keys the commit published before taking them out of the indexes,
    /// until it is visible or undone
    removals: Mutex<Option<Arc<Removals>>>,
    /// The commit's sequence, 0 until the commit gives it
    commit_seq: AtomicI64,
    /// What commit's application of each version left for its undo, until
    /// the commit is visible or undone
    applied: Mutex<SmallVec<[Applied; 2]>>,
    /// The layouts the transaction's handles wrote rows under, each with
    /// the time of its first row, so a rollback to a savepoint keeps the
    /// layouts of the rows that survive it
    bound: SmallVec<[(u64, i64); 2]>,
    /// The layout of the handle about to write, for the row it writes, and
    /// whether that handle is older than one admitted since
    writing: Option<(u64, bool)>,
    /// The keys of a transaction that judges its unique keys as it writes
    /// them, an explicit transaction or an upsert, rather than at commit alone
    pub(super) tracking: Option<Box<KeyTracking>>,
    /// Whether the parent store counts this transaction among its inserters
    inserting: AtomicBool,
    /// Whether a failed commit's undo let the claims go, which the
    /// transaction's end then names no more; a claim taken since clears it
    claims_released: AtomicBool,
    /// The rows by the keys indexed reads asked for, once they hold enough
    local_indexes: Mutex<Option<Box<LocalIndexes>>>,
}

/// The transaction's rows by the keys of the columns its indexed reads
/// asked for, each set built at the first such read
#[derive(Default)]
struct LocalIndexes {
    by_columns: LocalKeys,
    /// The rows written since the keys were last brought up to date
    dirty: crate::common::I64Set,
}

/// The fewest rows a transaction keeps keys for; fewer are scanned
const LOCAL_KEYS_FROM: usize = 64;

/// What a transaction that judges its unique keys as it writes them keeps
#[derive(Default)]
pub(super) struct KeyTracking {
    /// The unique keys the transaction's rows were given, by the index's
    /// columns; each a candidate its row's latest version confirms
    pub(super) local_keys: LocalKeys,
    /// The rows whose unique keys a write changed since the statement began,
    /// judged when it ends, each with a bit per changed index position
    key_changes: Vec<(i64, u64)>,
    /// The index generation the positions are of, ALL_KEYS once it moved
    changes_read_at: u64,
    /// How many of `key_changes` a claim has entered under their new keys
    changes_entered: usize,
    /// The unique indexes beside the key, by the generation of the parent's
    /// indexes they were read at
    unique_indexes: Option<(u64, UniqueIndexes)>,
}

/// An index generation no read has: every key of a changed row is judged
pub(crate) const ALL_KEYS: u64 = u64::MAX;

/// A table's unique indexes beside its key
pub(crate) type UniqueIndexes = SmallVec<[Arc<dyn Index>; 4]>;

/// The rows entered under the keys of each unique index, by its columns
pub(super) type LocalKeys = Vec<(SmallVec<[i32; 4]>, KeyRows)>;

/// The rows entered under the keys of one unique index: each row once,
/// under the hash of the key it was last given
#[derive(Default)]
pub(super) struct KeyRows {
    pub(super) by_hash: crate::common::HashedMap<SmallVec<[i64; 1]>>,
    /// Each entered row's hash and its place among that hash's rows
    by_row: I64Map<(u64, u32)>,
}

impl KeyRows {
    /// Enters `row_id` under `hash` alone, out of any hash it was under;
    /// none takes it out
    fn set(&mut self, row_id: i64, hash: Option<u64>) {
        let old = self.by_row.get(row_id).copied();
        if old.map(|(held, _)| held) == hash {
            return;
        }
        if let Some((held, at)) = old {
            self.take_out(held, at as usize);
        }
        match hash {
            Some(hash) => {
                let rows = self.by_hash.entry(hash).or_default();
                rows.push(row_id);
                let at = (rows.len() - 1) as u32;
                self.by_row.insert(row_id, (hash, at));
            }
            None => {
                self.by_row.remove(row_id);
            }
        }
    }

    /// Takes the row at `at` among `hash`'s rows out of them, the last row
    /// moving into its place; the row's own entry is the caller's
    fn take_out(&mut self, hash: u64, at: usize) {
        let Some(rows) = self.by_hash.get_mut(&hash) else {
            return;
        };
        rows.swap_remove(at);
        if let Some(&moved) = rows.get(at)
            && let Some(entry) = self.by_row.get_mut(moved)
        {
            entry.1 = at as u32;
        }
        if rows.is_empty() {
            self.by_hash.remove(&hash);
        }
    }
}

/// Whether `row` holds `values` in the columns `columns`
pub(crate) fn key_held(row: &Row, columns: &[i32], values: &[Value]) -> bool {
    (columns.iter().zip(values)).all(|(&id, value)| row.get(id as usize) == Some(value))
}

/// The error of the key `values` of `index` that the row `holder` holds
pub(crate) fn unique_error(index: &dyn Index, values: &[Value], holder: i64) -> Error {
    Error::UniqueConstraint {
        index: index.name().to_string(),
        column: index.column_names().join(", "),
        value: values.to_vec().into(),
        row_id: holder,
    }
}

/// Whether `row`'s values at `column_ids` are the key `values`
pub(crate) fn row_holds(row: &Row, column_ids: &[i32], values: &[Value]) -> bool {
    column_ids
        .iter()
        .zip(values)
        .all(|(&col_id, value)| row.get(col_id as usize) == Some(value))
}

/// Whether `index` still holds the key `values` for `row_id`
fn index_holds(index: &dyn Index, values: &[Value], row_id: i64) -> bool {
    let hnsw = index
        .as_any()
        .downcast_ref::<crate::storage::index::HnswIndex>();
    match (hnsw, values) {
        (Some(hnsw), [value]) => {
            let mut passed = crate::common::I64Set::default();
            while let Some(found) = hnsw.find_exact_duplicate(value, i64::MIN, Some(&passed)) {
                if found == row_id {
                    return true;
                }
                passed.insert(found);
            }
            false
        }
        _ => (index.find(values)).is_ok_and(|entries| entries.iter().any(|e| e.row_id == row_id)),
    }
}

/// The hash a unique key is kept under among a transaction's own holders
pub(crate) fn key_hash<'v>(values: impl IntoIterator<Item = &'v Value>) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = crate::common::KeyHasher::default();
    for value in values {
        value.hash(&mut hasher);
    }
    hasher.finish()
}

/// The rows entered among `keys` under the keys of `columns`
fn key_rows<'k>(keys: &'k mut LocalKeys, columns: &[i32]) -> &'k mut KeyRows {
    let at = match keys.iter().position(|(held, _)| held.as_slice() == columns) {
        Some(at) => at,
        None => {
            keys.push((SmallVec::from_slice(columns), KeyRows::default()));
            keys.len() - 1
        }
    };
    &mut keys[at].1
}

/// The hash of the key `row` holds in `columns`, none when one is NULL
fn row_key_hash(row: &Row, columns: &[i32]) -> Option<u64> {
    let values: Option<SmallVec<[&Value; 4]>> = (columns.iter())
        .map(|&id| row.get(id as usize).filter(|v| !v.is_null()))
        .collect();
    values.map(key_hash)
}

/// No row of the transaction is held yet
const NO_ROWS: u64 = u64::MAX;

/// A write order cut that keeps every write the transaction made
pub const EVERY_WRITE: i64 = i64::MAX;

/// A transaction's local store for one table, with the admission of the
/// handles that read it, which takes no lock of the store
pub struct TxnTableStore {
    store: RwLock<TransactionVersionStore>,
    /// The newest layout a handle was admitted under
    newest: AtomicU64,
    /// The layout the transaction's rows are written under, or `NO_ROWS`
    rows: AtomicU64,
    parent: u64,
    /// The parent's unique index generation before any write was checked
    unique_at: u64,
}

impl TxnTableStore {
    pub fn new(store: TransactionVersionStore) -> Self {
        Self::admitted_at(store, 0)
    }

    /// A store whose first handle reads under `layout`, admitted before any
    /// other handle of the transaction can reach the store
    pub fn admitted_at(store: TransactionVersionStore, layout: u64) -> Self {
        let unique_at = store.parent_store.unique_generation();
        Self::admitted_with(store, layout, unique_at)
    }

    /// `admitted_at`, opened when the parent's unique index generation was
    /// `unique_at`: read before the store is made, as reading the store's
    /// parent first copies the store
    pub(crate) fn admitted_with(
        store: TransactionVersionStore,
        layout: u64,
        unique_at: u64,
    ) -> Self {
        Self {
            parent: store.parent_store.store_id,
            unique_at,
            rows: AtomicU64::new(store.layout_bound().unwrap_or(NO_ROWS)),
            store: RwLock::new(store),
            newest: AtomicU64::new(layout),
        }
    }

    /// The store held for reading
    pub fn read(&self) -> parking_lot::RwLockReadGuard<'_, TransactionVersionStore> {
        self.store.read()
    }

    /// Whether the store was opened over `store`
    pub(crate) fn is_over(&self, store: &VersionStore) -> bool {
        self.parent == store.store_id
    }

    /// Whether `store`'s indexes changed since this store was opened, so a
    /// unique index the writes were not checked against may stand
    pub(crate) fn indexes_moved(&self, store: &VersionStore) -> bool {
        store.unique_generation() != self.unique_at
    }

    /// Admits a handle that reads `store` under `layout`: the transaction's
    /// rows must be held in that layout, and from now on no handle under an
    /// older layout writes here
    pub fn admit(&self, store: &VersionStore, layout: u64) -> Result<(), Error> {
        // Raised before the rows are read; `admits_write` stores before it reads
        self.newest.fetch_max(layout, Ordering::SeqCst);
        let rows = self.rows.load(Ordering::SeqCst);
        if store.store_id != self.parent || (rows != NO_ROWS && rows != layout) {
            return Err(Error::SchemaChanged {
                table: store.table_name.to_string(),
            });
        }
        Ok(())
    }

    /// The store held for work that writes no row, as a commit or a
    /// rollback; the layout of the rows it holds is published when let go
    pub fn write_store(&self) -> TxnStoreWrite<'_> {
        TxnStoreWrite {
            guard: self.store.write(),
            rows: &self.rows,
        }
    }

    /// The store held for a handle under `layout` to write rows: refused
    /// when the store holds rows under another layout, or once a newer
    /// handle was admitted. Accepted rows count as written under `layout`
    /// until the store is let go
    pub fn write_for(&self, layout: u64) -> TxnStoreWrite<'_> {
        let mut store = self.write_store();
        let refused = match store.layout_bound() {
            _ if is_closed(layout) => true,
            Some(held) if held != layout => true,
            _ => {
                // Stored before `newest` is read; `admit` raises it before it reads
                self.rows.store(layout, Ordering::SeqCst);
                self.newest.load(Ordering::SeqCst) > layout
            }
        };
        store.writing_under(layout, refused);
        store
    }
}

/// A transaction's store held for writing through `TxnTableStore`
pub struct TxnStoreWrite<'a> {
    guard: parking_lot::RwLockWriteGuard<'a, TransactionVersionStore>,
    rows: &'a AtomicU64,
}

impl std::ops::Deref for TxnStoreWrite<'_> {
    type Target = TransactionVersionStore;

    fn deref(&self) -> &TransactionVersionStore {
        &self.guard
    }
}

impl std::ops::DerefMut for TxnStoreWrite<'_> {
    fn deref_mut(&mut self) -> &mut TransactionVersionStore {
        &mut self.guard
    }
}

impl Drop for TxnStoreWrite<'_> {
    fn drop(&mut self) {
        let held = self.guard.layout_bound().unwrap_or(NO_ROWS);
        self.rows.store(held, Ordering::SeqCst);
    }
}

impl TransactionVersionStore {
    /// Creates a new transaction-local version store
    ///
    /// Uses lazy allocation for local_versions and write_set maps to avoid
    /// allocation overhead for read-only queries. These are only allocated
    /// when the first write operation occurs.
    pub fn new(parent_store: Arc<VersionStore>, txn_id: i64) -> Self {
        Self {
            // Lazy allocation - maps are created on first write
            local_versions: None,
            fresh: None,
            parent_store,
            txn_id,
            write_set: None,
            held: Mutex::new(None),
            index_undo: Mutex::new(SmallVec::new()),
            removals: Mutex::new(None),
            commit_seq: AtomicI64::new(0),
            applied: Mutex::new(SmallVec::new()),
            bound: SmallVec::new(),
            writing: None,
            tracking: None,
            inserting: AtomicBool::new(false),
            claims_released: AtomicBool::new(false),
            local_indexes: Mutex::new(None),
        }
    }

    /// The rows the transaction holds
    #[inline]
    fn local_rows(&self) -> LocalRows<'_> {
        LocalRows {
            versions: self.local_versions.as_ref(),
            fresh: self.fresh.as_ref(),
        }
    }

    /// Moves a fresh `row_id` into `local_versions` for a write to change,
    /// whether it was fresh. Its missing write set entry reads as the one
    /// of a row inserted where none was seen; the commit checks it as such
    #[inline]
    fn promote(&mut self, row_id: i64) -> bool {
        let Some(version) = self.fresh.as_mut().and_then(|fresh| fresh.take(row_id)) else {
            return false;
        };
        self.ensure_local_versions()
            .insert(row_id, smallvec![version]);
        true
    }

    /// Marks `row_id` written, for keys built before the write
    #[inline]
    fn local_written(&mut self, row_id: i64) {
        if let Some(indexes) = self.local_indexes.get_mut().as_deref_mut() {
            indexes.dirty.insert(row_id);
        }
    }

    /// The transaction's rows whose newest version holds `key` in
    /// `columns`, perhaps with others a caller's filter drops; None while it
    /// holds too few rows to keep keys for, or holds a row written under
    /// another layout than the reader's `layout`. A NULL in `key` matches no
    /// row
    pub(crate) fn local_rows_keyed(
        &self,
        layout: u64,
        columns: &[i32],
        key: &[&Value],
    ) -> Option<Vec<i64>> {
        let local = self.local_rows();
        if local.len() < LOCAL_KEYS_FROM || self.bound.iter().any(|(held, _)| *held != layout) {
            return None;
        }
        if key.iter().any(|value| value.is_null()) {
            return Some(Vec::new());
        }
        let newest_hash = |row_id: i64, columns: &[i32]| {
            (local.get(row_id))
                .and_then(|versions| versions.last())
                .filter(|version| !version.is_deleted())
                .and_then(|version| row_key_hash(&version.data, columns))
        };
        let mut held = self.local_indexes.lock();
        let indexes = held.get_or_insert_with(Box::default);
        if !indexes.dirty.is_empty() {
            for (held_columns, keys) in &mut indexes.by_columns {
                for row_id in indexes.dirty.iter() {
                    keys.set(row_id, newest_hash(row_id, held_columns));
                }
            }
            indexes.dirty = crate::common::I64Set::default();
        }
        if !indexes
            .by_columns
            .iter()
            .any(|(held, _)| held.as_slice() == columns)
        {
            let keys = key_rows(&mut indexes.by_columns, columns);
            for (row_id, _) in local.iter() {
                keys.set(row_id, newest_hash(row_id, columns));
            }
        }
        let keys = key_rows(&mut indexes.by_columns, columns);
        Some(
            keys.by_hash
                .get(&key_hash(key.iter().copied()))
                .map_or_else(Vec::new, |rows| rows.to_vec()),
        )
    }

    /// Counts this transaction among the parent store's inserters, once,
    /// before its first new row takes an id
    pub(crate) fn note_inserting(&self) {
        if self.inserting.load(Ordering::Acquire) {
            return;
        }
        self.parent_store.enter_inserter();
        if self.inserting.swap(true, Ordering::AcqRel) {
            self.parent_store.leave_inserter();
        }
    }

    /// Lets go of the count `note_inserting` took, once the rows are
    /// published or gone
    pub(crate) fn stop_inserting(&self) {
        if self.inserting.swap(false, Ordering::AcqRel) {
            self.parent_store.leave_inserter();
        }
    }

    /// Judges the unique keys this transaction writes from now on as it
    /// writes them, as an explicit transaction and an upsert do, entering
    /// those its rows already hold
    pub(crate) fn track_keys(&mut self) {
        if self.tracking.is_some() {
            return;
        }
        self.tracking = Some(Box::default());
        // The first read of the indexes enters every key the rows hold
        if self.has_local_changes() {
            self.unique_indexes();
        }
    }

    /// Enters `rows` under the keys of `indexes` their latest versions hold,
    /// and out of any other
    fn enter_row_keys(&mut self, rows: Vec<i64>, indexes: &[Arc<dyn Index>]) {
        let local = LocalRows {
            versions: self.local_versions.as_ref(),
            fresh: self.fresh.as_ref(),
        };
        let Some(tracking) = self.tracking.as_deref_mut() else {
            return;
        };
        for index in indexes {
            let columns = index.column_ids();
            let keys = key_rows(&mut tracking.local_keys, columns);
            for &row_id in &rows {
                let hash = (local.get(row_id))
                    .and_then(|versions| versions.last())
                    .filter(|version| !version.is_deleted())
                    .and_then(|version| row_key_hash(&version.data, columns));
                keys.set(row_id, hash);
            }
        }
    }

    /// Whether the transaction judges its unique keys as it writes them
    pub(crate) fn tracks_keys(&self) -> bool {
        self.tracking.is_some()
    }

    /// The unique indexes beside the key with the generation they were read
    /// at, and the schema, read in one layout of the parent, refused as
    /// SchemaChanged unless the transaction's rows are held in it
    pub(crate) fn unique_indexes_in_layout(
        &mut self,
    ) -> Result<(u64, UniqueIndexes, CompactArc<Schema>), Error> {
        let (schema, layout) = self.parent_store.schema_and_layout();
        let indexes: UniqueIndexes = self.unique_indexes().iter().cloned().collect();
        let read_at = (self.tracking.as_deref())
            .and_then(|tracking| tracking.unique_indexes.as_ref())
            .map_or(ALL_KEYS, |(read, _)| *read);
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::statement_indexes_read();
        let moved = is_closed(layout) || self.parent_store.layout() != layout;
        if moved || self.layout_bound().is_some_and(|bound| bound != layout) {
            return Err(Error::SchemaChanged {
                table: self.parent_store.table_name.to_string(),
            });
        }
        Ok((read_at, indexes, schema))
    }

    /// The unique indexes beside the key a tracking transaction judges,
    /// read again only once the parent's indexes changed, the keys the rows
    /// hold entered for each index new to it; none untracked
    pub(crate) fn unique_indexes(&mut self) -> &[Arc<dyn Index>] {
        let Some(tracking) = self.tracking.as_deref_mut() else {
            return &[];
        };
        let generation = self.parent_store.unique_generation.load(Ordering::Acquire);
        if (tracking.unique_indexes.as_ref()).is_none_or(|(read, _)| *read != generation) {
            let read = self.parent_store.unique_indexes_beside_key();
            let held = (tracking.unique_indexes.as_ref()).map_or(&[][..], |(_, held)| held);
            let added: UniqueIndexes = (read.1.iter())
                .filter(|index| {
                    !held
                        .iter()
                        .any(|old| std::ptr::addr_eq(Arc::as_ptr(old), Arc::as_ptr(index)))
                })
                .cloned()
                .collect();
            tracking.unique_indexes = Some(read);
            if !added.is_empty() {
                let written: Vec<i64> = self.iter_local().map(|(row_id, _)| row_id).collect();
                self.enter_row_keys(written, &added);
            }
        }
        (self.tracking.as_deref())
            .and_then(|tracking| tracking.unique_indexes.as_ref())
            .map_or(&[], |(_, indexes)| indexes)
    }

    /// Notes that a write is giving `row_id` the row `new` in place of the
    /// version it holds now, when a unique key differs, for the statement's
    /// end to judge and the next claim to enter; a new row's insert judged
    /// its keys itself
    fn note_key_change(&mut self, row_id: i64, new: &Row) {
        if self.tracking.is_none() || !self.parent_store.may_hold_unique_beside_key() {
            return;
        }
        self.unique_indexes();
        let local = LocalRows {
            versions: self.local_versions.as_ref(),
            fresh: self.fresh.as_ref(),
        };
        let latest = (local.get(row_id)).and_then(|versions| versions.last());
        let old = match latest {
            Some(version) => (!version.is_deleted()).then_some(&version.data),
            None => (self.write_set.as_ref())
                .and_then(|ws| ws.get(row_id))
                .and_then(|entry| entry.read_version.as_ref())
                .map(|version| &version.data),
        };
        let (Some(old), Some(tracking)) = (old, self.tracking.as_deref_mut()) else {
            return;
        };
        let indexes = tracking
            .unique_indexes
            .as_ref()
            .map_or(&[][..], |(_, all)| all);
        let mut changed = 0u64;
        for (at, index) in indexes.iter().enumerate() {
            let columns = index.column_ids();
            if (columns.iter()).any(|&id| old.get(id as usize) != new.get(id as usize)) {
                changed |= 1u64.checked_shl(at as u32).unwrap_or(u64::MAX);
            }
        }
        if changed != 0 {
            let read_at = tracking
                .unique_indexes
                .as_ref()
                .map_or(0, |(read, _)| *read);
            if tracking.key_changes.is_empty() {
                tracking.changes_read_at = read_at;
            } else if tracking.changes_read_at != read_at {
                tracking.changes_read_at = ALL_KEYS;
            }
            tracking.key_changes.push((row_id, changed));
        }
    }

    /// The rows whose unique keys a write changed since the last statement
    /// end, each with the positions of the indexes it changed, handed over
    /// with the index generation those positions are of
    pub(crate) fn take_key_changes(&mut self) -> (Vec<(i64, u64)>, u64) {
        (self.tracking.as_deref_mut()).map_or_else(
            || (Vec::new(), ALL_KEYS),
            |t| {
                t.changes_entered = 0;
                (std::mem::take(&mut t.key_changes), t.changes_read_at)
            },
        )
    }

    /// Enters the rows of the key changes no claim has entered yet under
    /// the keys their latest versions hold, so a later row of the statement
    /// meets them
    fn enter_noted_keys(&mut self) {
        let local = LocalRows {
            versions: self.local_versions.as_ref(),
            fresh: self.fresh.as_ref(),
        };
        let Some(tracking) = self.tracking.as_deref_mut() else {
            return;
        };
        let Some((read_at, indexes)) = tracking.unique_indexes.as_ref() else {
            return;
        };
        let every = tracking.changes_read_at != *read_at;
        for &(row_id, changed) in &tracking.key_changes[tracking.changes_entered..] {
            let latest = (local.get(row_id))
                .and_then(|versions| versions.last())
                .filter(|version| !version.is_deleted());
            for (at, index) in indexes.iter().enumerate() {
                let bit = 1u64.checked_shl(at as u32).unwrap_or(u64::MAX);
                if !every && changed & bit == 0 {
                    continue;
                }
                let columns = index.column_ids();
                let hash = latest.and_then(|version| row_key_hash(&version.data, columns));
                key_rows(&mut tracking.local_keys, columns).set(row_id, hash);
            }
        }
        tracking.changes_entered = tracking.key_changes.len();
    }

    /// Whether a write changed a unique key since the last statement end
    pub(crate) fn has_key_changes(&self) -> bool {
        self.tracking
            .as_ref()
            .is_some_and(|t| !t.key_changes.is_empty())
    }

    /// A committed row other than `except` the index finds holding the key
    /// `values` of `index` that the transaction left holding it
    fn committed_holder(
        &self,
        index: &dyn Index,
        values: &[Value],
        except: i64,
    ) -> Result<Option<i64>, Error> {
        let columns = index.column_ids();
        let holds = |row_id: i64| match self.get_latest_local(row_id) {
            Some(version) => !version.is_deleted() && key_held(&version.data, columns, values),
            None => true,
        };
        let hnsw = index
            .as_any()
            .downcast_ref::<crate::storage::index::HnswIndex>();
        match (hnsw, values) {
            (Some(hnsw), [value]) => {
                let mut passed = crate::common::I64Set::default();
                while let Some(row_id) = hnsw.find_exact_duplicate(value, except, Some(&passed)) {
                    if holds(row_id) {
                        return Ok(Some(row_id));
                    }
                    passed.insert(row_id);
                }
            }
            _ => loop {
                let ended = self.parent_store.removals_ended();
                let entries = index.find(values)?;
                #[cfg(feature = "test-failpoints")]
                crate::storage::failpoints::mvcc::unique_index_found();
                for entry in entries {
                    if entry.row_id != except && holds(entry.row_id) {
                        return Ok(Some(entry.row_id));
                    }
                }
                // A commit not yet visible took the key out: its row holds it
                let seq = self.commit_seq.load(Ordering::Relaxed);
                if let Some(row_id) = self.parent_store.removed_key_holder(index, values, seq)
                    && row_id != except
                    && holds(row_id)
                {
                    return Ok(Some(row_id));
                }
                if self.parent_store.removals_ended() == ended {
                    break;
                }
            },
        }
        Ok(None)
    }

    /// The row other than `row_id` the transaction sees holding the key
    /// `values` of `index`: a committed row it left holding it, or one of
    /// its own rows; none and `row_id` entered as one of its own rows
    pub(crate) fn claim_key(
        &mut self,
        index: &dyn Index,
        values: &[Value],
        row_id: i64,
    ) -> Result<Option<i64>, Error> {
        // A claim judges against every key the rows hold, so it tracks them
        // all, of an index that came since and of the writes noted since
        self.track_keys();
        self.unique_indexes();
        self.enter_noted_keys();
        if let Some(holder) = self.committed_holder(index, values, row_id)? {
            return Ok(Some(holder));
        }
        Ok(self.meet_or_enter(index.column_ids(), values, row_id))
    }

    /// Whether the volume row `row_id` holds the key `values` in `columns`
    /// as the transaction sees it: by its latest local version when it has
    /// one, else unless the transaction deleted it
    pub(crate) fn cold_row_holds(
        &self,
        row_id: i64,
        columns: &[usize],
        values: &[&Value],
        deleted: impl FnOnce() -> bool,
    ) -> bool {
        match self.get_latest_local(row_id) {
            Some(version) => {
                !version.is_deleted()
                    && (columns.iter().zip(values))
                        .all(|(&at, &value)| version.data.get(at) == Some(value))
            }
            None => !deleted(),
        }
    }

    /// How many rows are entered under a key, across the unique indexes
    #[cfg(test)]
    pub(crate) fn entered_keys(&self) -> usize {
        (self.tracking.as_deref()).map_or(0, |t| {
            t.local_keys.iter().map(|(_, keys)| keys.by_row.len()).sum()
        })
    }

    /// Takes `row_id` out of every key it was entered under, as a row whose
    /// insert claimed some keys and met a holder of another
    pub(crate) fn release_keys(&mut self, row_id: i64) {
        if let Some(tracking) = self.tracking.as_deref_mut() {
            for (_, keys) in &mut tracking.local_keys {
                keys.set(row_id, None);
            }
        }
    }

    /// One of the transaction's own rows other than `row_id` holding the
    /// key `values` of `columns`, or none and `row_id` entered under it;
    /// a row met there whose latest version holds no key so hashed is
    /// taken out, so each is passed once
    fn meet_or_enter(&mut self, columns: &[i32], values: &[Value], row_id: i64) -> Option<i64> {
        let hash = key_hash(values);
        let local = LocalRows {
            versions: self.local_versions.as_ref(),
            fresh: self.fresh.as_ref(),
        };
        let tracking = self.tracking.as_deref_mut()?;
        let keys = key_rows(&mut tracking.local_keys, columns);
        let mut at = 0;
        let mut holder = None;
        while let Some(&held) = keys.by_hash.get(&hash).and_then(|rows| rows.get(at)) {
            let version = (local.get(held))
                .and_then(|versions| versions.last())
                .filter(|version| !version.is_deleted())
                .filter(|version| row_key_hash(&version.data, columns) == Some(hash));
            let Some(version) = version else {
                keys.take_out(hash, at);
                keys.by_row.remove(held);
                continue;
            };
            if held != row_id && key_held(&version.data, columns, values) {
                holder = Some(held);
                break;
            }
            at += 1;
        }
        if holder.is_none() {
            keys.set(row_id, Some(hash));
        }
        holder
    }

    /// Every row the transaction holds with its versions, oldest first
    pub fn local_lists(&self) -> impl Iterator<Item = (i64, &[RowVersion])> {
        self.local_rows().iter()
    }

    /// Read-only access to write set for commit-time cold revalidation.
    pub fn write_set_ref(&self) -> Option<&I64Map<WriteSetEntry>> {
        self.write_set.as_ref()
    }

    /// Ensures local_versions map is allocated, returning a mutable reference.
    /// Uses pooled maps when available to reduce allocation overhead.
    #[inline]
    fn ensure_local_versions(&mut self) -> &mut I64Map<VersionList> {
        self.local_versions.get_or_insert_with(get_version_list_map)
    }

    /// Ensures write_set map is allocated, returning a mutable reference.
    /// Uses pooled maps when available to reduce allocation overhead.
    #[inline]
    fn ensure_write_set(&mut self) -> &mut I64Map<WriteSetEntry> {
        // A row claimed after an undo is let go at the transaction's end
        *self.claims_released.get_mut() = false;
        self.write_set.get_or_insert_with(get_write_set_map)
    }

    /// Put adds or updates a row in the transaction's local store
    /// The layout of the handle about to write: the rows it writes derive
    /// from what it read under that layout
    pub fn writing_under(&mut self, layout: u64, refused: bool) {
        self.writing = Some((layout, refused));
    }

    /// A row written at `at`: the transaction is bound to the writing
    /// handle's layout, and to the oldest of them when handles under two
    /// layouts wrote, which the commit refuses if a change came between
    fn note_layout(&mut self, at: i64) -> Result<(), Error> {
        let seen = self.layout_to_bind()?;
        self.bind_layout(seen, at);
        Ok(())
    }

    /// The layout a write now binds the transaction's rows to, refused while
    /// a handle under a newer layout reads these rows as its own
    fn layout_to_bind(&self) -> Result<u64, Error> {
        match self.writing {
            Some((_, true)) => Err(Error::SchemaChanged {
                table: self.parent_store.table_name.to_string(),
            }),
            Some((layout, false)) => Ok(layout),
            None => Ok(self.parent_store.layout()),
        }
    }

    fn bind_layout(&mut self, seen: u64, at: i64) {
        match self.bound.iter_mut().find(|(layout, _)| *layout == seen) {
            Some((_, first)) => *first = (*first).min(at),
            None => self.bound.push((seen, at)),
        }
    }

    /// The oldest layout the transaction's surviving rows were written under
    pub(crate) fn layout_bound(&self) -> Option<u64> {
        self.bound.iter().map(|(layout, _)| *layout).min()
    }

    pub(crate) fn parent_store(&self) -> &VersionStore {
        &self.parent_store
    }

    pub fn put(&mut self, row_id: i64, data: Row, is_delete: bool) -> Result<(), Error> {
        self.put_row(row_id, data, is_delete, false, None)
    }

    /// Inserts `row_id` where the statement found no row: a live row another
    /// transaction committed there since is a primary key violation, not a
    /// version this insert replaces
    pub fn put_new(&mut self, row_id: i64, data: Row) -> Result<(), Error> {
        self.put_row(row_id, data, false, true, None)
    }

    /// Deletes `row_id` once its head is still the version by `writer` the
    /// delete read, checked after the claim and before anything is written
    pub(crate) fn put_deleted_read(
        &mut self,
        row_id: i64,
        data: Row,
        writer: i64,
        deadline: Deadline,
    ) -> Result<(), Error> {
        self.put_row(row_id, data, true, false, Some((writer, deadline)))
    }

    fn put_row(
        &mut self,
        row_id: i64,
        data: Row,
        is_delete: bool,
        new_key: bool,
        read: Option<(i64, Deadline)>,
    ) -> Result<(), Error> {
        self.local_written(row_id);
        self.promote(row_id);
        // Convert to Shared (Arc) storage immediately for efficient Arc sharing:
        // - get_arc() will return cheap Arc clones (no value cloning)
        // - into_arc() at commit time returns the existing Arc (no clone)
        let data = Row::from_arc(data.into_arc());

        // One write order for the call (RowVersion::new would read the clock)
        let timestamp = next_write_order();
        let txn_id = self.txn_id;
        let version = move |data| {
            let mut rv = RowVersion::new_with_timestamp(txn_id, data, timestamp);
            if is_delete {
                rv.deleted_at_txn_id = txn_id;
            }
            rv
        };

        // Check if we already have a local version for this row
        let has_local = self
            .local_versions
            .as_ref()
            .is_some_and(|lv| lv.contains_key(row_id));

        if has_local {
            if let Some((writer, deadline)) = read {
                self.check_read_writer(row_id, writer, deadline)?;
            }
            self.note_layout(timestamp)?;
            let rv = version(data);
            if !is_delete {
                self.note_key_change(row_id, &rv.data);
            }
            // Already have local version - just append
            self.ensure_local_versions()
                .get_mut(row_id)
                .unwrap()
                .push(rv);
        } else {
            // New row - need to check write-set and parent store
            let needs_write_set_entry = self
                .write_set
                .as_ref()
                .is_none_or(|ws| !ws.contains_key(row_id));
            // A delete's layout is taken before its claim, which no later
            // failure here then leaves held
            let read_seen = match read {
                Some(_) if needs_write_set_entry => Some(self.layout_to_bind()?),
                _ => None,
            };
            let read_version = match (needs_write_set_entry, read) {
                (false, _) => None,
                // A row the delete read is claimed first: no other writer
                // can then publish over it, so its head, read once, is both
                // the version checked and the entry's
                (true, Some((writer, deadline))) => {
                    self.parent_store.try_claim_row(row_id, self.txn_id)?;
                    self.claimed_head(row_id, writer, deadline)?
                }
                (true, None) => (self.parent_store).get_visible_version(row_id, self.txn_id.into()),
            };
            // A new key over a version is judged by its writer before the
            // write binds anything: taken, held by an open writer, or free again
            if new_key && read_version.is_some() {
                self.parent_store.check_seen_key(row_id, self.txn_id)?;
            }
            // Bound once the row is written, so a refused claim binds nothing
            let seen = match read_seen {
                Some(seen) => seen,
                None => self.layout_to_bind()?,
            };
            let mut rv = version(data);

            if needs_write_set_entry {
                let row_exists = read_version.is_some();

                // A new row past the first ones needs neither entry; it
                // changes no key a version held
                if !row_exists
                    && !is_delete
                    && (self.local_versions.as_ref()).is_some_and(|lv| lv.len() >= FRESH_AFTER)
                {
                    let fresh = self.fresh.get_or_insert_with(FreshRows::default);
                    match fresh.insert(row_id, rv) {
                        None => {
                            self.bind_layout(seen, timestamp);
                            return Ok(());
                        }
                        Some(back) => rv = back,
                    }
                }

                // An existing row is claimed before its entry: a refused
                // claim leaves no entry to skip the claim at the next write
                if row_exists && read.is_none() {
                    self.parent_store.try_claim_row(row_id, self.txn_id)?;
                }
                self.ensure_write_set().insert(
                    row_id,
                    WriteSetEntry {
                        read_version,
                        sealed: false,
                        claims: 1,
                    },
                );
            } else if let Some((writer, deadline)) = read {
                self.check_read_writer(row_id, writer, deadline)?;
            }
            self.bind_layout(seen, timestamp);
            if !is_delete {
                self.note_key_change(row_id, &rv.data);
            }
            self.ensure_local_versions().insert(row_id, smallvec![rv]);
        }
        Ok(())
    }

    /// Optimized single-row put with pre-fetched original version
    ///
    /// This avoids redundant get_visible_version() calls by accepting the original
    /// version that was already fetched during the read phase.
    /// Used for PK-based UPDATE operations.
    /// Gives the local version of `row_id` the volume's copy of the row as
    /// the version it replaces, so the commit removes the old keys from the
    /// indexes that keep sealed rows and a failed commit puts them back
    pub fn mark_sealed_original(&mut self, row_id: i64, old_row: Row) -> Result<(), Error> {
        if self.promote(row_id) {
            // Its write set entry, about to hold the original, checks it
            if let Some(fresh) = self.fresh.as_mut() {
                fresh.moved.pop();
            }
            self.ensure_write_set().insert(
                row_id,
                WriteSetEntry {
                    read_version: None,
                    sealed: false,
                    claims: 1,
                },
            );
        }
        let Some(entry) = self.write_set.as_mut().and_then(|ws| ws.get_mut(row_id)) else {
            return Err(Error::internal(
                "a sealed original needs the row's local version first",
            ));
        };
        entry.read_version = Some(RowVersion {
            txn_id: 0,
            deleted_at_txn_id: 0,
            data: old_row,
            create_time: 0,
        });
        entry.sealed = true;
        Ok(())
    }

    #[inline]
    pub fn put_with_original(
        &mut self,
        row_id: i64,
        data: Row,
        original_version: RowVersion,
        is_delete: bool,
    ) -> Result<(), Error> {
        self.local_written(row_id);
        self.promote(row_id);
        // Convert to Shared (Arc) storage immediately for efficient Arc sharing
        let data = Row::from_arc(data.into_arc());

        // One write order for the call (RowVersion::new would read the clock)
        let timestamp = next_write_order();
        // Bound once the row is written, so a refused claim binds nothing
        let seen = self.layout_to_bind()?;

        // Create the new row version with pre-computed timestamp
        let mut rv = RowVersion::new_with_timestamp(self.txn_id, data, timestamp);
        if is_delete {
            rv.deleted_at_txn_id = self.txn_id;
        }

        // Check if we already have a local version for this row
        let has_local = self
            .local_versions
            .as_ref()
            .is_some_and(|lv| lv.contains_key(row_id));

        if has_local {
            if !is_delete {
                self.note_key_change(row_id, &rv.data);
            }
            // Already have local version - just append
            self.ensure_local_versions()
                .get_mut(row_id)
                .unwrap()
                .push(rv);
        } else {
            // Track in write-set using the pre-fetched original version
            let needs_write_set_entry = self
                .write_set
                .as_ref()
                .is_none_or(|ws| !ws.contains_key(row_id));

            if needs_write_set_entry {
                // Claimed before its entry, which a refused claim leaves out
                self.parent_store.try_claim_row(row_id, self.txn_id)?;
                self.ensure_write_set().insert(
                    row_id,
                    WriteSetEntry {
                        read_version: Some(original_version),
                        sealed: false,
                        claims: 1,
                    },
                );
            }
            if !is_delete {
                self.note_key_change(row_id, &rv.data);
            }
            self.ensure_local_versions().insert(row_id, smallvec![rv]);
        }
        self.bind_layout(seen, timestamp);
        Ok(())
    }

    /// Checks a planned UPDATE against the transaction's rows as they are
    /// now, writing nothing: a sealed row and a row read from the committed
    /// store have no local version since, and a row read from the
    /// transaction's own versions still has the version read. The rows
    /// committed or left as they are charge the statement's deadline
    pub fn check_planned(&self, plan: &PlannedUpdate) -> Result<u64, Error> {
        let layout = self.layout_to_bind()?;
        let local = self.local_rows();
        let latest = |row_id: i64| {
            (local.get(row_id))
                .and_then(|versions| versions.last())
                .map(|version| version.create_time)
        };
        let deadline = plan.deadline;
        let committed = (plan.cold.iter().map(|change| change.row_id))
            .chain(plan.cold_same.iter().map(|&(row_id, _)| row_id))
            .chain(plan.hot_same.iter().map(|&(row_id, _)| row_id));
        for row_id in committed {
            deadline.charge(DeadlineSite::StorageUpdate, 1)?;
            if latest(row_id).is_some() {
                return Err(self.written_since(row_id));
            }
        }
        for (row_id, _, read) in &plan.hot {
            let read = (read.txn_id == self.txn_id).then_some(read.create_time);
            if latest(*row_id) != read {
                return Err(self.written_since(*row_id));
            }
        }
        for &(row_id, read) in &plan.own_same {
            deadline.charge(DeadlineSite::StorageUpdate, 1)?;
            if latest(row_id) != Some(read) {
                return Err(self.written_since(row_id));
            }
        }
        Ok(layout)
    }

    fn written_since(&self, row_id: i64) -> Error {
        let table = self.parent_store.name_now();
        Error::write_conflict(
            table.as_str(),
            Some(row_id),
            None,
            format!("row {row_id} of table '{table}' was written since the statement read it"),
        )
    }

    /// Writes a planned UPDATE `check_planned` passed, under the same hold
    /// of the store, with its claims already taken. A sealed row's entry
    /// gets the volume's copy as the version it replaces; an entry already
    /// there keeps its sequence and sharing
    pub fn publish_planned(&mut self, plan: &mut PlannedUpdate, layout: u64) {
        use crate::common::i64_map::Entry;

        // Rows left as they are write nothing and bind no layout
        if plan.cold.is_empty() && plan.hot.is_empty() {
            return;
        }
        let now = next_write_order();
        self.bind_layout(layout, now);
        let txn_id = self.txn_id;
        for change in &mut plan.cold {
            self.local_written(change.row_id);
            self.promote(change.row_id);
            let original = RowVersion {
                txn_id: 0,
                deleted_at_txn_id: 0,
                data: std::mem::take(&mut change.old_row),
                create_time: 0,
            };
            match self.ensure_write_set().entry(change.row_id) {
                Entry::Occupied(mut e) => {
                    let entry = e.get_mut();
                    entry.read_version = Some(original);
                    entry.sealed = true;
                }
                Entry::Vacant(e) => {
                    e.insert(WriteSetEntry {
                        read_version: Some(original),
                        sealed: true,
                        claims: 1,
                    });
                }
            }
            let data = Row::from_arc(std::mem::take(&mut change.new_row).into_arc());
            let rv = RowVersion::new_with_timestamp(txn_id, data, now);
            self.note_key_change(change.row_id, &rv.data);
            self.ensure_local_versions()
                .insert(change.row_id, smallvec![rv]);
        }
        for (row_id, data, read) in plan.hot.drain(..) {
            self.local_written(row_id);
            self.promote(row_id);
            let rv = RowVersion::new_with_timestamp(txn_id, Row::from_arc(data.into_arc()), now);
            // A version of this transaction is never a committed one
            if read.txn_id == txn_id {
                self.note_key_change(row_id, &rv.data);
                if let Some(versions) = self.ensure_local_versions().get_mut(row_id) {
                    versions.push(rv);
                }
                continue;
            }
            if let Entry::Vacant(e) = self.ensure_write_set().entry(row_id) {
                e.insert(WriteSetEntry {
                    read_version: Some(read),
                    sealed: false,
                    claims: 1,
                });
            }
            self.note_key_change(row_id, &rv.data);
            self.ensure_local_versions().insert(row_id, smallvec![rv]);
        }
    }

    /// Optimized batch delete for DELETE operations
    ///
    /// This marks multiple rows as deleted in a single operation, avoiding
    /// the overhead of individual put() calls with lock acquisitions per row.
    ///
    /// Parameters:
    /// - rows: RowVec of (row_id, row_data) to mark as deleted
    pub fn put_batch_deleted(&mut self, rows: RowVec) -> Result<(), Error> {
        self.put_batch_deleted_iter(rows.into_iter(), None)
    }

    /// [`Self::put_batch_deleted`] over `rows`; with `read`, each row from
    /// its first index on is checked, before it is written, against the
    /// writer the delete read for it, the slice's entry at the same offset
    pub(crate) fn put_batch_deleted_iter(
        &mut self,
        rows: impl ExactSizeIterator<Item = (i64, Row)>,
        read: Option<(usize, &[i64], Deadline)>,
    ) -> Result<(), Error> {
        if rows.len() == 0 {
            return Ok(());
        }
        // Get timestamp once for all rows in the batch
        let timestamp = next_write_order();
        // Bound at the first row written, so a claim refused before it
        // binds nothing
        let mut seen = Some(self.layout_to_bind()?);

        // The first row found changed since the delete read it is not
        // written; the rows after it are only claimed, so a claim refused
        // later is the error the delete reports
        let mut changed: Option<Error> = None;
        for (i, (row_id, data)) in rows.enumerate() {
            // The writer the delete read, for a hot row past the local
            // prefix; each run of checks is charged as it starts
            let read_writer = match read {
                Some((hot_start, writers, deadline)) if i >= hot_start => {
                    let at = i - hot_start;
                    if at % CHARGE_BEAT == 0 {
                        let run = (writers.len() - at).min(CHARGE_BEAT);
                        deadline.charge(DeadlineSite::StorageDelete, run)?;
                    }
                    Some((writers[at], deadline))
                }
                _ => None,
            };
            if changed.is_some() {
                if let Some((_, deadline)) = read_writer {
                    self.probe_claim(row_id, deadline)?;
                }
                continue;
            }
            self.local_written(row_id);
            self.promote(row_id);
            // Check if we already have a local version
            let has_local = self
                .local_versions
                .as_ref()
                .is_some_and(|lv| lv.contains_key(row_id));

            if has_local {
                if let Some((writer, deadline)) = read_writer
                    && let Err(e) = self.check_read_writer(row_id, writer, deadline)
                {
                    changed = Some(conflict_only(e)?);
                    continue;
                }
            } else {
                // Check if this row exists in parent store and track in write-set
                let needs_write_set_entry = self
                    .write_set
                    .as_ref()
                    .is_none_or(|ws| !ws.contains_key(row_id));

                if !needs_write_set_entry
                    && let Some((writer, deadline)) = read_writer
                    && let Err(e) = self.check_read_writer(row_id, writer, deadline)
                {
                    changed = Some(conflict_only(e)?);
                    continue;
                }
                if needs_write_set_entry {
                    let store = &self.parent_store;
                    let read_version = match read_writer {
                        // A row the delete read is claimed first: no other
                        // writer can then publish over it, so its newest
                        // version, read once, is both the head checked and
                        // the entry's version
                        Some((writer, deadline)) => {
                            store.try_claim_row(row_id, self.txn_id)?;
                            // A row changed since the delete read it is
                            // refused before its entry and its version
                            match self.claimed_head(row_id, writer, deadline) {
                                Ok(read_version) => read_version,
                                Err(e) => {
                                    changed = Some(conflict_only(e)?);
                                    continue;
                                }
                            }
                        }
                        None => {
                            let read_version =
                                store.get_visible_version(row_id, self.txn_id.into());
                            // An existing row is claimed before its entry,
                            // which a refused claim leaves out
                            if read_version.is_some() {
                                store.try_claim_row(row_id, self.txn_id)?;
                            }
                            read_version
                        }
                    };
                    self.ensure_write_set().insert(
                        row_id,
                        WriteSetEntry {
                            read_version,
                            sealed: false,
                            claims: 1,
                        },
                    );
                }
            }
            if let Some(seen) = seen.take() {
                self.bind_layout(seen, timestamp);
            }
            // Create deleted row version with pre-computed timestamp
            let mut rv = RowVersion::new_with_timestamp(self.txn_id, data, timestamp);
            rv.deleted_at_txn_id = self.txn_id;

            // Append to version history for this row
            let local_versions = self.ensure_local_versions();
            if let Some(versions) = local_versions.get_mut(row_id) {
                versions.push(rv);
            } else {
                local_versions.insert(row_id, smallvec![rv]);
            }
        }
        changed.map_or(Ok(()), Err)
    }

    /// Refuses `row_id`, a row a delete that already failed read, as its
    /// claim would when another transaction holds it, waiting for the claims
    /// no longer than `deadline`; a row the transaction holds is passed
    fn probe_claim(&self, row_id: i64, deadline: Deadline) -> Result<(), Error> {
        let held = (self.write_set.as_ref()).is_some_and(|ws| ws.contains_key(row_id))
            || (self.local_versions.as_ref()).is_some_and(|lv| lv.contains_key(row_id));
        if held {
            return Ok(());
        }
        let store = &self.parent_store;
        let owner = read_for_delete(&store.uncommitted_writes, deadline)?
            .get(row_id)
            .copied();
        match owner {
            Some(owner) if owner != self.txn_id => Err(store.claim_refused(row_id, owner)),
            _ => Ok(()),
        }
    }

    /// The head of `row_id`, a row a delete read from `writer` and just
    /// claimed, while its newest change is still `writer`; on any failure
    /// the claim goes, unless an UPDATE of the transaction held the row
    /// before
    fn claimed_head(
        &self,
        row_id: i64,
        writer: i64,
        deadline: Deadline,
    ) -> Result<Option<RowVersion>, Error> {
        let store = &self.parent_store;
        let failed = match store.head_for_delete(row_id, deadline) {
            Ok(head) if head.as_ref().map(newest_change) == Some(writer) => return Ok(head),
            Ok(head) => store.delete_read_changed(row_id, head.as_ref().map(newest_change)),
            Err(e) => e,
        };
        if !self.holds(row_id) {
            store.release_row_claim(row_id, self.txn_id);
        }
        Err(failed)
    }

    /// Fails when the head of `row_id`, a row the transaction already wrote
    /// or holds an entry for, is no longer the version by `writer` a delete
    /// read or the transaction holds no claim on it
    fn check_read_writer(&self, row_id: i64, writer: i64, deadline: Deadline) -> Result<(), Error> {
        (self.parent_store).verify_delete_version(row_id, self.txn_id, writer, deadline)
    }

    /// Optimized batch delete with pre-fetched original versions
    ///
    /// This avoids redundant get_visible_version() calls by accepting the original
    /// versions that were already fetched during the read phase.
    /// Used for PK range DELETE operations.
    pub fn put_batch_deleted_with_originals(
        &mut self,
        rows: Vec<(i64, Row, RowVersion)>,
    ) -> Result<(), Error> {
        if rows.is_empty() {
            return Ok(());
        }
        // Get timestamp once for all rows in the batch
        let timestamp = next_write_order();
        // Bound at the first row written, so a claim refused before it
        // binds nothing
        let mut seen = Some(self.layout_to_bind()?);

        for (row_id, data, original_version) in rows {
            self.local_written(row_id);
            self.promote(row_id);
            // Create deleted row version with pre-computed timestamp
            let mut rv = RowVersion::new_with_timestamp(self.txn_id, data, timestamp);
            rv.deleted_at_txn_id = self.txn_id;

            // Check if already in local versions (already processed in this transaction)
            if let Some(versions) = self.ensure_local_versions().get_mut(row_id) {
                versions.push(rv);
                if let Some(seen) = seen.take() {
                    self.bind_layout(seen, timestamp);
                }
                continue;
            }

            // Track in write-set using the pre-fetched original version
            let needs_write_set_entry = self
                .write_set
                .as_ref()
                .is_none_or(|ws| !ws.contains_key(row_id));

            if needs_write_set_entry {
                // Claimed before its entry, which a refused claim leaves out
                self.parent_store.try_claim_row(row_id, self.txn_id)?;
                self.ensure_write_set().insert(
                    row_id,
                    WriteSetEntry {
                        read_version: Some(original_version),
                        sealed: false,
                        claims: 1,
                    },
                );
            }
            if let Some(seen) = seen.take() {
                self.bind_layout(seen, timestamp);
            }

            // Insert deleted version for this row
            self.ensure_local_versions().insert(row_id, smallvec![rv]);
        }
        Ok(())
    }

    /// Check if we have local changes for a row
    pub fn has_locally_seen(&self, row_id: i64) -> bool {
        self.local_rows().contains(row_id)
    }

    /// True when the transaction claimed rows that already exist in the hot
    /// store: a seal skips those, so waiting for it cannot free them
    pub fn holds_hot_rows(&self) -> bool {
        self.write_set
            .as_ref()
            .is_some_and(|ws| ws.values().any(|e| e.read_version.is_some() && !e.sealed))
            || (self.held.lock().as_ref()).is_some_and(|held| held.values().any(|h| !h.sealed))
    }

    /// Whether the transaction holds rows it matched and left as they are
    pub fn has_held_claims(&self) -> bool {
        self.held
            .lock()
            .as_ref()
            .is_some_and(|held| !held.is_empty())
    }

    /// Whether an UPDATE of the transaction holds `row_id`
    fn holds(&self, row_id: i64) -> bool {
        (self.held.lock().as_ref()).is_some_and(|held| held.contains_key(row_id))
    }

    /// Holds the claim on committed `row_id`, which an UPDATE matched and
    /// left as it is, until the commit is visible or the transaction ends;
    /// `sealed` when a volume holds it. A row of the transaction's own is
    /// its already. True when a hold was taken, for the statement to give
    /// back with `release_held` if it fails; a row held before keeps the
    /// write order of its first claim
    pub fn hold_claim(&mut self, row_id: i64, sealed: bool) -> Result<bool, Error> {
        if self.local_rows().contains(row_id) {
            return Ok(false);
        }
        let claimed = (self.write_set.as_ref()).is_some_and(|ws| ws.contains_key(row_id));
        *self.claims_released.get_mut() = false;
        let held = self.held.get_mut().get_or_insert_with(I64Map::new);
        if let Some(hold) = held.get_mut(row_id) {
            hold.holds += 1;
            return Ok(true);
        }
        if !claimed {
            self.parent_store.try_claim_row(row_id, self.txn_id)?;
        }
        let hold = HeldClaim {
            order: next_write_order(),
            sealed,
            holds: 1,
        };
        held.insert(row_id, hold);
        Ok(true)
    }

    /// Gives back a hold `hold_claim` took, for a statement that failed;
    /// the last one given back lets the claim go, unless the transaction
    /// wrote the row or its write set has it
    pub fn release_held(&mut self, row_id: i64) {
        let Some(held) = self.held.get_mut() else {
            return;
        };
        let Some(hold) = held.get_mut(row_id) else {
            return;
        };
        hold.holds -= 1;
        if hold.holds > 0 {
            return;
        }
        held.remove(row_id);
        if !self.claimed_otherwise(row_id) {
            self.parent_store.release_row_claim(row_id, self.txn_id);
        }
    }

    /// The transaction holds `row_id`'s claim for a write: a local row, or
    /// an entry of its write set
    fn claimed_otherwise(&self, row_id: i64) -> bool {
        self.local_rows().contains(row_id)
            || (self.write_set.as_ref()).is_some_and(|ws| ws.contains_key(row_id))
    }

    /// The claims held on rows matched and left as they are go, with their
    /// map, once the commit is visible or the transaction ends
    fn release_held_claims(&self) {
        let Some(held) = self.held.lock().take().filter(|held| !held.is_empty()) else {
            return;
        };
        let mut row_ids: Vec<i64> = held.into_iter().map(|(row_id, _)| row_id).collect();
        row_ids.sort_unstable();
        self.parent_store
            .release_row_claims_batch(&row_ids, self.txn_id);
    }

    /// Returns true if this transaction has any uncommitted local changes
    pub fn has_local_changes(&self) -> bool {
        self.local_rows().len() != 0
    }

    fn replaced_image(write_set: Option<&I64Map<WriteSetEntry>>, row_id: i64) -> Option<&Row> {
        let version = write_set?.get(row_id)?.read_version.as_ref()?;
        (!version.is_deleted()).then_some(&version.data)
    }

    pub(crate) fn writes_history(&self) -> bool {
        let (Some(versions), Some(write_set)) = (&self.local_versions, &self.write_set) else {
            return false;
        };
        versions
            .keys()
            .any(|id| Self::replaced_image(Some(write_set), id).is_some())
    }

    /// Stamps only the final live writes, returning the first committed
    /// images they replaced, each with the time it ended right after the
    /// one it began in `column`. Fresh rows cannot replace a committed image.
    pub(crate) fn stage_history(
        &mut self,
        column: usize,
        width: usize,
        stamp: chrono::DateTime<chrono::Utc>,
    ) -> Result<Vec<Row>, Error> {
        let invalid = || Error::internal("a versioned row has an invalid valid_from");
        let mark = |version: &mut RowVersion| {
            if !version.is_deleted() {
                if version.data.len() != width {
                    return Err(invalid());
                }
                version.data.set(column, Value::Timestamp(stamp))?;
                version.data = std::mem::take(&mut version.data).into_shared();
            }
            Ok(())
        };
        let mut archived = Vec::new();
        let write_set = self.write_set.as_ref();
        let mut stage = |row_id, version: &mut RowVersion| {
            if let Some(old) = Self::replaced_image(write_set, row_id) {
                if old.len() != width
                    || !matches!(old.get(column), Some(Value::Timestamp(time)) if *time < stamp)
                {
                    return Err(invalid());
                }
                // The columns added since the history began follow the end
                archived.push(Row::from_arc(CompactArc::from_slice_inserting(
                    old.as_slice(),
                    column + 1,
                    Some(Value::Timestamp(stamp)),
                )));
            }
            mark(version)
        };
        if let Some(local) = self.local_versions.as_mut() {
            let mut result = Ok(());
            local.retain(|row_id, versions| {
                if result.is_ok()
                    && let Some(version) = versions.last_mut()
                {
                    result = stage(row_id, version);
                }
                true
            });
            result?;
        }
        if let Some(fresh) = self.fresh.as_mut() {
            for (_, version) in fresh.rows.iter_mut() {
                if let Some(version) = version {
                    mark(version)?;
                }
            }
        }
        Ok(archived)
    }

    /// Whether the store holds rows or claims for a discard to let go
    pub(crate) fn holds_writes(&self) -> bool {
        self.has_local_changes()
            || self.write_set.as_ref().is_some_and(|ws| !ws.is_empty())
            || self.has_held_claims()
    }

    /// Returns the number of local changes (distinct row IDs)
    pub fn local_count(&self) -> usize {
        self.local_rows().len()
    }

    /// The write conflict when a key this transaction meets is held by
    /// `row_id` and that row is not settled: another transaction's open
    /// write, or a key no committed row version holds. None for its own
    /// rows, a committed row whose values hold `key`, and a row a volume holds
    pub(crate) fn open_holder(
        &self,
        row_id: i64,
        key: Option<(&dyn Index, &[Value])>,
    ) -> Option<Error> {
        if self.get_latest_local(row_id).is_some() {
            return None;
        }
        // A commit publishes a row's index entries before the row; the key
        // is judged before another can
        let published = self.parent_store.hold_key_publication(row_id);
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::key_publication_held();
        let holds = |row: &Row| {
            key.is_none_or(|(index, values)| row_holds(row, index.column_ids(), values))
        };
        let gone = match self.parent_store.met_key(row_id, self.txn_id, holds) {
            MetKey::Open(conflict) => return Some(conflict),
            MetKey::Held | MetKey::Unjudged => return None,
            MetKey::Gone => true,
            // A rollback takes the entries back before the rows: one still
            // there is a row a volume holds
            MetKey::Absent => {
                let (index, values) = key?;
                !index_holds(index, values, row_id)
            }
        };
        drop(published);
        gone.then(|| {
            let table = self.parent_store.name_now();
            crate::storage::traits::table::row_changed_unseen(&table, row_id)
        })
    }

    /// Get the latest local version for a specific row, if any.
    #[inline]
    pub fn get_latest_local(&self, row_id: i64) -> Option<&RowVersion> {
        self.local_version_at(row_id, EVERY_WRITE)
    }

    /// The newest local version of `row_id` written at or before the write
    /// order `cut`: what a rollback to `cut` would leave of it
    #[inline]
    pub fn local_version_at(&self, row_id: i64, cut: i64) -> Option<&RowVersion> {
        let versions = self.local_rows().get(row_id)?;
        versions.iter().rev().find(|v| v.create_time <= cut)
    }

    /// Iterate over local versions (returns most recent version per row)
    /// The `column` value and id of every uncommitted row of this
    /// transaction that holds a value there, and the id of every row it
    /// wrote, deleted ones included: the transaction's version of a row is
    /// the truth about it, whatever key the shared index holds it under.
    /// Only the rows written by the write order `cut` count
    pub fn local_values(
        &self,
        column: usize,
        cut: i64,
        out: &mut Vec<(Value, i64)>,
        written: &mut crate::common::I64Set,
    ) {
        for (row_id, version) in self.iter_local_at(cut) {
            written.insert(row_id);
            if version.is_deleted() {
                continue;
            }
            if let Some(value) = version.data.get(column)
                && !value.is_null()
            {
                out.push((value.clone(), row_id));
            }
        }
    }

    pub fn iter_local(&self) -> impl Iterator<Item = (i64, &RowVersion)> {
        self.iter_local_at(EVERY_WRITE)
    }

    /// Each row's newest local version written at or before the write order `cut`
    pub fn iter_local_at(&self, cut: i64) -> impl Iterator<Item = (i64, &RowVersion)> {
        self.local_rows().iter().filter_map(move |(k, versions)| {
            let version = versions.iter().rev().find(|v| v.create_time <= cut);
            version.map(|v| (k, v))
        })
    }

    /// Get a row, checking local versions first then parent store
    pub fn get(&self, row_id: i64) -> Option<Row> {
        self.get_at(row_id, EVERY_WRITE)
    }

    /// A row as it stood at the write order `cut`: the transaction's version
    /// then, else the parent store's
    pub fn get_at(&self, row_id: i64, cut: i64) -> Option<Row> {
        if let Some(local_version) = self.local_version_at(row_id, cut) {
            if local_version.is_deleted() {
                return None;
            }
            return Some(local_version.data.clone());
        }

        // Check parent store
        self.parent_store
            .get_visible_version(row_id, self.txn_id.into())
            .map(|v| v.data.clone())
    }

    /// Rollback - discard local changes and release claims
    pub fn rollback(&self) {
        self.release_all_claims();
    }

    /// Retain claims for surviving cold tombstones as well as local versions.
    /// `pending` contains sorted row IDs after the cold rollback.
    pub(crate) fn rollback_to_timestamp_with_pending(&mut self, timestamp: i64, pending: &[i64]) {
        debug_assert!(pending.windows(2).all(|pair| pair[0] < pair[1]));
        // The keys the undone writes changed are not judged; their entries
        // among the local keys find no row holding them
        if let Some(tracking) = self.tracking.as_deref_mut() {
            tracking.key_changes.clear();
            tracking.changes_entered = 0;
        }
        // Rows given back an earlier version or none, whose keys are entered
        // again or taken out
        let mut restored: Vec<i64> = Vec::new();
        let tracks = self.tracking.is_some() || self.local_indexes.get_mut().is_some();
        if let Some(local_versions) = self.local_versions.as_mut() {
            local_versions.retain(|row_id, versions| {
                let before = versions.len();
                versions.retain(|v| v.create_time <= timestamp);
                if tracks && versions.len() != before {
                    restored.push(row_id);
                }
                !versions.is_empty()
            });
        }
        if let Some(fresh) = self.fresh.as_mut() {
            let mut dropped = Vec::new();
            fresh.drop_after(timestamp, &mut dropped);
            if tracks {
                restored.extend(dropped);
            }
            let versions = self.local_versions.as_ref();
            fresh.keep_moved(|row_id| versions.is_some_and(|all| all.contains_key(row_id)));
            if fresh.len() == 0 && fresh.moved.is_empty() {
                self.fresh = None;
            }
        }
        if let Some(indexes) = self.local_indexes.get_mut().as_deref_mut() {
            indexes.dirty.extend(restored.iter().copied());
        }
        if !restored.is_empty() {
            let indexes: UniqueIndexes = self.unique_indexes().iter().cloned().collect();
            self.enter_row_keys(restored, &indexes);
        }
        // A layout no surviving row was written under is not the
        // transaction's any more
        self.bound.retain(|(_, first)| *first <= timestamp);
        // A row held from before the cut keeps its claim; one held after it
        // lets it go with the writes undone
        let mut unheld: Vec<i64> = Vec::new();
        if let Some(held) = self.held.get_mut() {
            held.retain(|row_id, hold| {
                let kept = hold.order <= timestamp;
                if !kept {
                    unheld.push(row_id);
                }
                kept
            });
        }
        let local = LocalRows {
            versions: self.local_versions.as_ref(),
            fresh: self.fresh.as_ref(),
        };
        let written =
            |row_id: i64| local.contains(row_id) || pending.binary_search(&row_id).is_ok();
        // An undone write's entry goes; a held row keeps the claim under it
        let mut released: Vec<i64> = Vec::new();
        if let Some(write_set) = self.write_set.as_mut() {
            released.extend(write_set.keys().filter(|&row_id| !written(row_id)));
            for &row_id in &released {
                write_set.remove(row_id);
            }
        }
        let held = self.held.get_mut().as_ref();
        released.retain(|&row_id| held.is_none_or(|held| !held.contains_key(row_id)));
        released.extend(unheld.into_iter().filter(|&row_id| !written(row_id)));
        if !released.is_empty() {
            released.sort_unstable();
            released.dedup();
            self.parent_store
                .release_row_claims_batch(&released, self.txn_id);
        }
    }

    /// Track a claim made directly on the parent VersionStore (not through put()).
    /// Used by SegmentedTable for cold row UPDATE/DELETE claims that bypass
    /// TransactionVersionStore's put methods. Without tracking, these claims
    /// leak because commit() only releases claims found in write_set.
    pub fn track_external_claim(&mut self, row_id: i64) {
        let write_set = self.ensure_write_set();
        // Use empty read_version since this is a cold-only claim — the actual
        // row data lives in cold storage, not in the hot version store.
        use crate::common::i64_map::Entry;
        match write_set.entry(row_id) {
            Entry::Vacant(e) => {
                e.insert(WriteSetEntry {
                    read_version: None,
                    sealed: false,
                    claims: 1,
                });
            }
            Entry::Occupied(mut e) => e.get_mut().claims += 1,
        }
    }

    /// Lets go of a claim `track_external_claim` recorded, and with the last
    /// claim of the transaction on the row of its write set entry, unless a
    /// local version of the row was written; a row an UPDATE holds keeps its
    /// claim, which its hold lets go
    pub fn release_external_claim(&mut self, row_id: i64) {
        if self.local_rows().contains(row_id) {
            return;
        }
        let held = self.holds(row_id);
        let Some(write_set) = self.write_set.as_mut() else {
            return;
        };
        let Some(entry) = write_set.get_mut(row_id) else {
            return;
        };
        entry.claims -= 1;
        if entry.claims > 0 {
            return;
        }
        write_set.remove(row_id);
        if !held {
            self.parent_store.release_row_claim(row_id, self.txn_id);
        }
    }

    /// Release all row claims held by this transaction
    pub(crate) fn release_all_claims(&self) {
        if self.claims_released.load(Ordering::Relaxed) {
            return;
        }
        // A commit drained the set as it let its claims go
        let Some(write_set) = self.write_set.as_ref().filter(|set| !set.is_empty()) else {
            return self.release_held_claims();
        };
        let held = self.held.lock().take().filter(|held| !held.is_empty());
        // OPTIMIZATION: Collect row_ids first, then batch release
        // Avoids holding write_set iterator while accessing parent_store
        let mut row_ids: Vec<i64> = match &held {
            None => write_set.keys().collect(),
            // A row both held and written goes once
            Some(held) => {
                let mut row_ids = Vec::with_capacity(held.len().max(write_set.len()));
                row_ids.extend(held.keys());
                row_ids.extend(
                    write_set
                        .keys()
                        .filter(|&row_id| !held.contains_key(row_id)),
                );
                row_ids
            }
        };
        // Sort by row_id to ensure deterministic locking order
        row_ids.sort_unstable();
        self.parent_store
            .release_row_claims_batch(&row_ids, self.txn_id);
    }
}

impl TransactionVersionStore {
    /// Lets the local rows, the claims and the commit's records go, as the
    /// store's drop does, while a handle kept past the rollback holds it
    pub(crate) fn discard(&mut self) {
        self.let_go();
        self.bound.clear();
    }

    #[inline(always)]
    fn let_go(&mut self) {
        self.stop_inserting();
        *self.local_indexes.get_mut() = None;
        // Records still held belong to a store that published outside its
        // transaction's commit, which no commit holds to settle: the
        // transaction's end does, a rollback taking the publication back.
        // A commit that became visible let them go already
        if !self.applied.get_mut().is_empty() || !self.index_undo.get_mut().is_empty() {
            self.park_publication(None);
        } else if let Some(removals) = self.removals.get_mut().take() {
            self.parent_store.end_removals(&removals);
        }
        // Release any row claims still held by this transaction.
        // This is a safety net for cases where drop happens without explicit
        // commit/rollback (e.g., transaction panics, implicit drop on scope exit).
        // Without this, claims in uncommitted_writes would leak permanently,
        // blocking future UPDATE/DELETE on those rows.
        self.release_all_claims();

        // Return maps to the pool for reuse by future transactions.
        // This reduces allocation overhead from ~5.5KB per transaction to near zero
        // for bulk insert workloads where many short-lived transactions are created.
        self.fresh = None;
        if let Some(map) = self.local_versions.take() {
            return_version_list_map(map);
        }
        if let Some(map) = self.write_set.take() {
            return_write_set_map(map);
        }
    }
}

impl Drop for TransactionVersionStore {
    fn drop(&mut self) {
        self.let_go();
    }
}

impl fmt::Debug for TransactionVersionStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TransactionVersionStore")
            .field("txn_id", &self.txn_id)
            .field("local_version_count", &self.local_count())
            .field(
                "write_set_count",
                &self.write_set.as_ref().map_or(0, |ws| ws.len()),
            )
            .finish()
    }
}

/// A write conflict a batch delete reports after its later claims; any
/// other error, a passed deadline, is returned at once
fn conflict_only(error: Error) -> Result<Error, Error> {
    match error {
        Error::WriteConflict { .. } => Ok(error),
        other => Err(other),
    }
}
