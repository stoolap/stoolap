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

//! Version store for MVCC row versioning
//!
//! This module provides the core version storage for MVCC, including:
//! - [`RowVersion`] - Represents a specific version of a row
//! - [`VersionStore`] - Tracks latest committed versions for a table
//! - [`TransactionVersionStore`] - Transaction-local changes before commit
//!
//! # Performance
//!
//! The version store uses arena-based storage for zero-copy full table scans.
//! Row data is stored contiguously in memory, enabling 50x+ faster scans
//! compared to traditional per-row cloning.
//!

use std::fmt;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use parking_lot::{Mutex, RwLock};

use crate::common::deadline::Deadline;
use crate::common::{
    new_cow_btree_map, new_i64_map, CompactArc, CowBTreeMap, I64Map, KeyMap, SmartString,
};
use crate::core::{Error, Row, Schema, Value};
use crate::storage::mvcc::arena::{Relayout, RowArena};
use crate::storage::mvcc::key_hold::KeyHolds;
use crate::storage::mvcc::next_write_order;
#[cfg(not(test))]
use crate::storage::mvcc::registry::TransactionRegistry;
use crate::storage::Index;
use smallvec::SmallVec;

mod aggregate;
mod history;
mod indexes;
mod layout;
mod map_pool;
mod publication;
mod read;
mod removals;
mod seal;
#[cfg(test)]
mod tests;
mod transaction;
mod write;

use super::{commit_log, table};
pub(crate) use aggregate::PlainCalls;
pub use aggregate::{
    aggregate_bucketed_row, aggregate_row, column_calls, grouped_aggregates, plain_columns,
    AggregateCall, AggregateInput, AggregateOp, ExpressionCalls, GroupBy, NullType, RowCalls,
};
pub(crate) use indexes::IndexEntry;
use layout::is_closed;
pub use layout::{HotCast, LayoutToken};
pub use map_pool::clear_version_map_pools;
pub use publication::{
    ColumnClosure, CommitsHold, GcAdmission, ParkedPublication, PublishGuard, PublishHold,
};
pub use read::{CommitOf, Reader, VisibilityChecker, WriterState, UNSTAMPED};
pub(crate) use read::{HotIds, HotRows, ScanFilter};
use removals::RemovalHistory;
pub use removals::Removals;
#[cfg(test)]
pub(crate) use seal::seal_walks;
pub use seal::{ExtractionSnapshot, SealIndexCleaners, SealOutcome, SealedIndexCleanup};
pub(crate) use transaction::{row_holds, unique_error, UniqueIndexes};
pub use transaction::{TransactionVersionStore, TxnStoreWrite, TxnTableStore, EVERY_WRITE};

/// Type alias for version lists - uses SmallVec to avoid heap allocation
/// for the common case of a single version per row within a transaction.
type VersionList = SmallVec<[RowVersion; 1]>;

/// The key lock stripes a commit holds, inline for a commit of one or two
pub type KeyLocks<'a> = SmallVec<[parking_lot::MutexGuard<'a, ()>; 2]>;

/// The bit of `row_id`'s key lock stripe, one of 64
#[inline]
fn key_stripe(row_id: i64) -> u64 {
    1 << ((row_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58)
}

/// Represents a specific version of a row with complete data
///

#[derive(Clone)]
pub struct RowVersion {
    /// Transaction that created this version
    pub txn_id: i64,
    /// Transaction that deleted this version (0 if not deleted)
    pub deleted_at_txn_id: i64,
    /// Complete row data
    pub data: Row,
    /// In a transaction's own store the order it was written in; once
    /// published, the sequence of the commit that published it, 0 for a
    /// recovered version
    pub create_time: i64,
}

impl RowVersion {
    /// Creates a new row version
    pub fn new(txn_id: i64, data: Row) -> Self {
        Self::new_with_timestamp(txn_id, data, next_write_order())
    }

    /// Creates a new deleted version
    pub fn new_deleted(txn_id: i64, data: Row) -> Self {
        Self {
            deleted_at_txn_id: txn_id,
            ..Self::new(txn_id, data)
        }
    }

    /// Creates a new row version with a pre-computed timestamp
    /// This avoids calling SystemTime::now() for each row in bulk operations
    #[inline]
    pub fn new_with_timestamp(txn_id: i64, data: Row, create_time: i64) -> Self {
        Self {
            txn_id,
            deleted_at_txn_id: 0,
            data,
            create_time,
        }
    }

    /// Returns true if this version has been marked as deleted
    pub fn is_deleted(&self) -> bool {
        self.deleted_at_txn_id != 0
    }
}

impl fmt::Debug for RowVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RowVersion")
            .field("txn_id", &self.txn_id)
            .field("deleted_at_txn_id", &self.deleted_at_txn_id)
            .field("create_time", &self.create_time)
            .finish()
    }
}

impl fmt::Display for RowVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "RowVersion{{TxnID: {}, DeletedAtTxnID: {}, CreateTime: {}}}",
            self.txn_id, self.deleted_at_txn_id, self.create_time
        )
    }
}

/// Entry in the version chain (linked list of versions)
/// Uses Arc for the prev pointer to enable O(1) cloning of the chain
///
/// # Memory Optimization
/// - `arena_idx`: Uses `Option<NonZeroU64>` (8 bytes) instead of `Option<usize>` (16 bytes)
///   Stored as `idx + 1` to enable niche optimization (0 = None)
struct VersionChainEntry {
    /// Current version
    version: RowVersion,
    /// Previous version in the chain (Arc allows cheap cloning)
    prev: Option<Arc<VersionChainEntry>>,
    /// Index into the arena for zero-copy access (None if data not in arena)
    /// Stored as `idx + 1` to enable niche optimization (NonZeroU64)
    arena_idx: Option<NonZeroU64>,
}

impl Drop for VersionChainEntry {
    /// Unlinks the history one entry at a time: an open snapshot can keep
    /// a chain longer than the stack a nested drop would need
    fn drop(&mut self) {
        let mut next = self.prev.take();
        while let Some(entry) = next {
            next = match Arc::try_unwrap(entry) {
                Ok(mut entry) => entry.prev.take(),
                Err(_) => None,
            };
        }
    }
}

/// A copy of the history from `entry` back with every row `relayout`
/// changes rewritten, or None when it changes none of them. The entries
/// below the deepest rewritten one are shared, not copied
fn relayout_history(
    entry: &Arc<VersionChainEntry>,
    relayout: Relayout<'_>,
) -> Option<Arc<VersionChainEntry>> {
    type Moved<'a> = (&'a Arc<VersionChainEntry>, Option<CompactArc<[Value]>>);
    let mut chain: Vec<Moved<'_>> = Vec::new();
    let mut current = Some(entry);
    while let Some(node) = current {
        chain.push((node, relayout(node.version.data.as_slice())));
        current = node.prev.as_ref();
    }
    let deepest = chain.iter().rposition(|(_, moved)| moved.is_some())?;
    let mut below = chain[deepest].0.prev.clone();
    for (node, moved) in chain.into_iter().take(deepest + 1).rev() {
        let mut version = node.version.clone();
        if let Some(data) = moved {
            version.data = Row::from_arc(data);
        }
        below = Some(Arc::new(VersionChainEntry {
            version,
            prev: below,
            arena_idx: node.arena_idx,
        }));
    }
    below
}

/// Whether the chain from `entry` back holds at least `depth` versions,
/// counting no further than that
#[inline]
fn chain_reaches(entry: &VersionChainEntry, depth: usize) -> bool {
    let mut count = 1;
    let mut current = &entry.prev;
    while count < depth {
        let Some(prev) = current else {
            return false;
        };
        count += 1;
        current = &prev.prev;
    }
    true
}

/// A copy of the first `keep` versions of the chain from `entry` back,
/// the last of them with no history behind it
fn chain_prefix(entry: &VersionChainEntry, keep: usize) -> Option<Arc<VersionChainEntry>> {
    let mut kept: SmallVec<[&VersionChainEntry; 16]> = SmallVec::new();
    let mut current = Some(entry);
    while let Some(node) = current {
        if kept.len() == keep {
            break;
        }
        kept.push(node);
        current = node.prev.as_deref();
    }
    let mut below = None;
    for node in kept.into_iter().rev() {
        below = Some(Arc::new(VersionChainEntry {
            version: node.version.clone(),
            prev: below,
            arena_idx: None,
        }));
    }
    below
}

/// Count the depth of a version chain by traversing prev pointers.
/// O(k) where k is the chain length (typically <= max_version_history).
#[inline]
fn count_chain_depth(entry: &VersionChainEntry) -> usize {
    let mut depth = 1;
    let mut current = &entry.prev;
    while let Some(prev) = current {
        depth += 1;
        current = &prev.prev;
    }
    depth
}

/// Whether `index` is a unique index of `column` alone
fn unique_on(index: &Arc<dyn Index>, column: usize) -> bool {
    index.is_unique() && index.column_ids() == [column as i32]
}

/// Whether `index` is a unique index other than one on the key column `key` alone
pub(crate) fn unique_beside_key(index: &dyn Index, key: Option<usize>) -> bool {
    index.is_unique() && key.is_none_or(|key| index.column_ids() != [key as i32])
}

/// Convert arena index (usize) to compact representation (Option<NonZeroU64>)
/// Stores `idx + 1` so that 0 can represent None via niche optimization
#[inline(always)]
fn pack_arena_idx(idx: usize) -> Option<NonZeroU64> {
    // idx + 1 is always > 0, supports full usize range on 64-bit systems
    NonZeroU64::new((idx as u64).saturating_add(1))
}

/// Convert compact arena index back to usize
/// Returns None if the stored value was None
#[inline(always)]
fn unpack_arena_idx(packed: Option<NonZeroU64>) -> Option<usize> {
    packed.map(|nz| (nz.get() - 1) as usize)
}

/// Tracks write operations with the version read for conflict detection
///

#[derive(Clone, Debug)]
/// What a commit's application of one version leaves for its undo: the
/// row and whether it did not exist before. The version the head replaced
/// stays as its previous version until the commit is visible
pub struct Applied {
    pub row_id: i64,
    pub created: bool,
}

#[derive(Clone)]
pub struct WriteSetEntry {
    /// Version when first read (None if row didn't exist)
    pub read_version: Option<RowVersion>,
    /// The version read is a volume's copy of the row: the indexes that
    /// keep sealed rows held its keys, the hot indexes never did
    pub sealed: bool,
    /// The transaction's claims that met this entry, the one that made it
    /// among them, and that no failed statement let go; the row's claim goes
    /// with the last
    pub claims: u32,
}

/// The claim on a committed row an UPDATE matched and left as it is
#[derive(Clone, Copy)]
struct HeldClaim {
    /// The write order of the row's first claim
    order: i64,
    /// A volume holds the row
    sealed: bool,
    /// The holds taken on the row and not given back by a failed
    /// statement; the claim goes when the last is given back
    holds: u32,
}

/// The newest write in a version chain that is not rolled back, as a key
/// check judges it
enum NewestWrite<'v> {
    /// The checking transaction's own
    Own,
    /// Another transaction's, not ended
    Open(i64),
    /// A committed live row
    Live(&'v RowVersion),
    /// A committed delete, or rolled back writes only
    Ended,
    /// No chain, or no visibility checker
    Absent,
}

/// How a key a unique check met at a row stands
pub(crate) enum MetKey {
    /// Another transaction's write to the row is open
    Open(Error),
    /// A committed live row holds it, or the transaction's own
    Held,
    /// The row no longer holds it
    Gone,
    /// The row has no version in memory
    Absent,
    /// The store has no visibility checker
    Unjudged,
}

/// VersionStore tracks the latest committed version of each row for a table
///
/// Uses CowBTreeMap (`RwLock<CowBTree>`) for the version store because:
/// - O(1) snapshot cloning for lock-free reads (critical for MVCC)
/// - Ordered iteration is free (B+ tree is sorted by key)
/// - MVCC has single-writer semantics per transaction, so concurrent map sharding is overhead
/// - Point lookups are O(log n) which is fast enough for typical row counts
/// - Eliminates the ~350μs sort overhead during full scans
///
/// Arena-based storage provides 50x+ faster full table scans by:
/// - Storing all row data contiguously in memory
/// - Returning slices instead of clones during iteration
/// - Eliminating per-row allocation overhead
pub struct VersionStore {
    /// Row versions indexed by row ID (CowBTree for O(1) snapshot cloning)
    versions: CowBTreeMap<VersionChainEntry>,
    /// The name of the table this store belongs to (SmartString inlines up to 15 bytes)
    table_name: SmartString,
    /// Table schema (Arc for zero-cost cloning on read)
    schema: RwLock<CompactArc<Schema>>,
    /// Indexes on this table (KeyMap for fast string key lookups), each
    /// with its definition's identity
    indexes: RwLock<KeyMap<String, IndexEntry>>,
    /// Whether this store has been closed
    closed: AtomicBool,
    /// Whether this table is the history of a currently versioned table
    managed_history: AtomicBool,
    /// Held by a commit with new keys, the stripes of its keys, from its key
    /// check to its publication: two commits of one key cannot both publish it
    key_stripes: Box<[Mutex<()>; 64]>,
    /// Whether the open left one of the table's listed volumes unloaded; the
    /// reads that take no table handle check it here, beside the hot rows
    cold_unavailable: AtomicBool,
    /// Why the open left the table read-only, for the passes that walk the
    /// stores and for a truncate of the store itself
    cold_read_only: std::sync::OnceLock<String>,
    /// Why the open left the table unsettled, for a truncate of the store itself
    cold_unsettled: std::sync::OnceLock<String>,
    /// Auto-increment counter for tables without explicit PK
    auto_increment_counter: AtomicI64,
    /// Open transactions that may hold rows not yet published here, with
    /// `LOWERING` set while the id counter is lowered
    inserters: AtomicUsize,
    /// Held while the id counter is lowered; an inserter waits on it
    lowering: parking_lot::Mutex<()>,
    /// Track which transaction has uncommitted changes to each row
    uncommitted_writes: RwLock<I64Map<i64>>,
    /// The holds on this table's keys that foreign keys reference
    key_holds: KeyHolds,
    /// Visibility checker (registry reference)
    /// Production: concrete type for zero-cost inlining in hot paths
    /// Test: dyn trait for TestVisibilityChecker flexibility
    #[cfg(not(test))]
    visibility_checker: Option<Arc<TransactionRegistry>>,
    #[cfg(test)]
    visibility_checker: Option<Arc<dyn VisibilityChecker>>,
    /// Arena-based storage for zero-copy full table scans
    arena: RowArena,
    /// Zone maps for segment pruning (set by ANALYZE)
    /// Uses Arc to avoid cloning on every read - critical for high QPS workloads
    zone_maps: RwLock<Option<Arc<crate::storage::mvcc::zonemap::TableZoneMap>>>,
    /// Maximum number of previous versions to keep per row (0 = unlimited)
    /// This limits memory growth during write-heavy operations.
    /// Default is 10 - enough for most concurrent transaction scenarios.
    max_version_history: usize,
    /// A point AS OF reads at must have completed through this: raised by
    /// everything that discards state such a point may need
    history_mark: AtomicI64,
    /// Count of committed non-deleted rows for O(1) COUNT(*) queries.
    /// Updated on commit: +1 for INSERT, -1 for DELETE.
    /// This is an optimization for the common case of autocommit queries.
    committed_row_count: AtomicUsize,
    /// Per-table mutex for ON CONFLICT INSERT serialization.
    /// Only acquired for upsert statements to prevent TOCTOU races.
    /// Plain INSERTs (no ON CONFLICT) proceed lock-free.
    upsert_mutex: Arc<parking_lot::Mutex<()>>,
    /// Commits between their index updates and their versions being visible
    publishing: AtomicUsize,
    /// Raised while an index is filled and added, the table's name goes or
    /// its rows are truncated: a commit that would begin publishing waits for
    /// it to fall; see `hold_commits`
    index_build: AtomicBool,
    /// Publishes completed
    publish_epoch: AtomicU64,
    /// The largest commit sequence that began publishing here, set before
    /// its first change; a view at or above it sees every head as it stands
    newest_commit_seq: AtomicI64,
    /// `newest_commit_seq` as a commit that changes an index entry reads it,
    /// before the change: a view at or above it finds its rows by the indexes
    index_seq: AtomicI64,
    /// The same for a change that takes an entry out of an index, or builds
    /// one: a view at or above it finds every row it sees among the entries
    index_removal_seq: AtomicI64,
    /// The largest commit sequence whose removals the history holds: a view
    /// at or above it needs none of them
    removal_seq: AtomicI64,
    /// The entries commits took out of the hot indexes, for older views
    removal_history: RwLock<RemovalHistory>,
    /// The commits among `removal_history`'s publishing ones: a unique check
    /// with none in flight looks no key up there
    removals_in_flight: AtomicUsize,
    /// The commits whose removals ended, counted after their keys are back
    removals_ended: AtomicU64,
    /// The same for a commit that adds or removes a row, or moves a sealed
    /// one hot: a view at or above it counts the rows as the store does
    membership_seq: AtomicI64,
    /// Odd while something other than a commit changes the indexes or the
    /// rows wholesale (a truncate, a cast, a rebinding), moved after it
    index_epoch: AtomicU64,
    /// Whether a unique index other than the primary key's is in the map,
    /// set with the map under its write lock
    unique_beside_key: AtomicBool,
    /// Moved by each change of the map that may change its unique indexes
    unique_generation: AtomicU64,
    /// Moved by every column added or dropped: the rows are laid out as
    /// the schema says from then on, and a transaction that wrote under
    /// the layout before cannot commit its rows
    layout: AtomicU64,
    /// The position of a column dropped from the schema whose cells the
    /// rows still carry, until the drop is durable and the rows follow
    pending_cut: Mutex<Option<usize>>,
    /// This store's number, from `NEXT_STORE_ID`
    store_id: u64,
    /// The creation a transaction made the table with, kept by a restore of
    /// it; 0 for a table no transaction created
    creation: AtomicU64,
}

/// Issues each version store a number no other store in the process takes
static NEXT_STORE_ID: AtomicU64 = AtomicU64::new(1);

/// The bit of `VersionStore::inserters` set while the id counter is lowered
const LOWERING: usize = 1 << (usize::BITS - 1);

/// Opens a store's inserters again when dropped
struct InsertersClosed<'a>(&'a AtomicUsize);

impl Drop for InsertersClosed<'_> {
    fn drop(&mut self) {
        self.0.fetch_and(!LOWERING, Ordering::AcqRel);
    }
}

impl VersionStore {
    /// Creates a new version store
    pub fn new(table_name: impl Into<SmartString>, schema: Schema) -> Self {
        Self::with_capacity(table_name, schema, None, 0)
    }

    /// Creates a new version store with pre-allocated capacity
    ///
    /// Pre-allocating capacity avoids hash map resizing during bulk inserts.
    /// Use this when the expected row count is known (e.g., during recovery).
    #[cfg(not(test))]
    pub fn with_capacity(
        table_name: impl Into<SmartString>,
        schema: Schema,
        checker: Option<Arc<TransactionRegistry>>,
        expected_rows: usize,
    ) -> Self {
        let versions = new_cow_btree_map();
        // No point taken before the table existed reads it
        let created = checker
            .as_ref()
            .map_or(0, |registry| registry.begin_history_event().seq());

        Self {
            versions,
            table_name: table_name.into(),
            schema: RwLock::new(CompactArc::new(schema)),
            indexes: RwLock::new(KeyMap::default()),
            closed: AtomicBool::new(false),
            managed_history: AtomicBool::new(false),
            key_stripes: Box::new(std::array::from_fn(|_| Mutex::new(()))),
            cold_unavailable: AtomicBool::new(false),
            cold_read_only: std::sync::OnceLock::new(),
            cold_unsettled: std::sync::OnceLock::new(),
            auto_increment_counter: AtomicI64::new(0),
            inserters: AtomicUsize::new(0),
            lowering: parking_lot::Mutex::new(()),
            uncommitted_writes: RwLock::new(new_i64_map()),
            key_holds: KeyHolds::default(),
            visibility_checker: checker,
            arena: RowArena::with_capacity(expected_rows),
            zone_maps: RwLock::new(None),
            max_version_history: 10, // Default: keep up to 10 previous versions
            history_mark: AtomicI64::new(created),
            committed_row_count: AtomicUsize::new(0),
            upsert_mutex: Arc::new(parking_lot::Mutex::new(())),
            publishing: AtomicUsize::new(0),
            index_build: AtomicBool::new(false),
            publish_epoch: AtomicU64::new(0),
            newest_commit_seq: AtomicI64::new(0),
            index_seq: AtomicI64::new(0),
            index_removal_seq: AtomicI64::new(0),
            removal_seq: AtomicI64::new(0),
            removal_history: RwLock::new(RemovalHistory::default()),
            removals_in_flight: AtomicUsize::new(0),
            removals_ended: AtomicU64::new(0),
            membership_seq: AtomicI64::new(0),
            index_epoch: AtomicU64::new(0),
            unique_beside_key: AtomicBool::new(false),
            unique_generation: AtomicU64::new(0),
            layout: AtomicU64::new(0),
            pending_cut: Mutex::new(None),
            store_id: NEXT_STORE_ID.fetch_add(1, Ordering::Relaxed),
            creation: AtomicU64::new(0),
        }
    }

    /// Creates a new version store with pre-allocated capacity (test version)
    #[cfg(test)]
    pub fn with_capacity(
        table_name: impl Into<SmartString>,
        schema: Schema,
        checker: Option<Arc<dyn VisibilityChecker>>,
        expected_rows: usize,
    ) -> Self {
        let versions = new_cow_btree_map();

        Self {
            versions,
            table_name: table_name.into(),
            schema: RwLock::new(CompactArc::new(schema)),
            indexes: RwLock::new(KeyMap::default()),
            closed: AtomicBool::new(false),
            managed_history: AtomicBool::new(false),
            key_stripes: Box::new(std::array::from_fn(|_| Mutex::new(()))),
            cold_unavailable: AtomicBool::new(false),
            cold_read_only: std::sync::OnceLock::new(),
            cold_unsettled: std::sync::OnceLock::new(),
            auto_increment_counter: AtomicI64::new(0),
            inserters: AtomicUsize::new(0),
            lowering: parking_lot::Mutex::new(()),
            uncommitted_writes: RwLock::new(new_i64_map()),
            key_holds: KeyHolds::default(),
            visibility_checker: checker,
            arena: RowArena::with_capacity(expected_rows),
            zone_maps: RwLock::new(None),
            max_version_history: 10,
            history_mark: AtomicI64::new(0),
            committed_row_count: AtomicUsize::new(0),
            upsert_mutex: Arc::new(parking_lot::Mutex::new(())),
            publishing: AtomicUsize::new(0),
            index_build: AtomicBool::new(false),
            publish_epoch: AtomicU64::new(0),
            newest_commit_seq: AtomicI64::new(0),
            index_seq: AtomicI64::new(0),
            index_removal_seq: AtomicI64::new(0),
            removal_seq: AtomicI64::new(0),
            removal_history: RwLock::new(RemovalHistory::default()),
            removals_in_flight: AtomicUsize::new(0),
            removals_ended: AtomicU64::new(0),
            membership_seq: AtomicI64::new(0),
            index_epoch: AtomicU64::new(0),
            unique_beside_key: AtomicBool::new(false),
            unique_generation: AtomicU64::new(0),
            layout: AtomicU64::new(0),
            pending_cut: Mutex::new(None),
            store_id: NEXT_STORE_ID.fetch_add(1, Ordering::Relaxed),
            creation: AtomicU64::new(0),
        }
    }

    /// Creates a new version store with a visibility checker (production)
    #[cfg(not(test))]
    pub fn with_visibility_checker(
        table_name: impl Into<SmartString>,
        schema: Schema,
        checker: Arc<TransactionRegistry>,
    ) -> Self {
        Self::with_capacity(table_name, schema, Some(checker), 0)
    }

    /// Creates a new version store with a visibility checker (test)
    #[cfg(test)]
    pub fn with_visibility_checker(
        table_name: impl Into<SmartString>,
        schema: Schema,
        checker: Arc<dyn VisibilityChecker>,
    ) -> Self {
        Self::with_capacity(table_name, schema, Some(checker), 0)
    }

    /// Sets the visibility checker (production)
    #[cfg(not(test))]
    pub fn set_visibility_checker(&mut self, checker: Arc<TransactionRegistry>) {
        self.visibility_checker = Some(checker);
    }

    /// Sets the visibility checker (test)
    #[cfg(test)]
    pub fn set_visibility_checker(&mut self, checker: Arc<dyn VisibilityChecker>) {
        self.visibility_checker = Some(checker);
    }

    /// Returns the table name
    pub fn table_name(&self) -> &str {
        &self.table_name
    }

    pub(crate) fn set_managed_history(&self, managed: bool) {
        self.managed_history.store(managed, Ordering::Release);
    }

    pub(crate) fn is_managed_history(&self) -> bool {
        self.managed_history.load(Ordering::Acquire)
    }

    /// This store's number, distinct from every other store's
    pub(crate) fn store_id(&self) -> u64 {
        self.store_id
    }

    #[inline]
    fn snapshot_versions(&self) -> crate::common::CowBTree<VersionChainEntry> {
        let versions = self.versions.read().clone();
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::mvcc::version_root_captured();
        versions
    }

    /// Returns the current auto-increment counter value
    pub fn get_auto_increment_counter(&self) -> i64 {
        self.auto_increment_counter.load(Ordering::Acquire)
    }

    /// Returns the next available auto-increment ID, or None when the
    /// counter is exhausted. A plain fetch_add would overflow past
    /// i64::MAX: a panic in debug, and in release a wrap to i64::MIN that
    /// poisons every later id.
    pub fn try_next_auto_increment_id(&self) -> Option<i64> {
        let mut current = self.auto_increment_counter.load(Ordering::Acquire);
        loop {
            let next = current.checked_add(1)?;
            match self.auto_increment_counter.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(next),
                Err(observed) => current = observed,
            }
        }
    }

    /// Sets the auto-increment counter to a specific value (only if current is lower)
    ///
    /// Returns true if the value was updated, false if no update was needed
    pub fn set_auto_increment_counter(&self, value: i64) -> bool {
        loop {
            let current = self.auto_increment_counter.load(Ordering::Acquire);
            if current >= value {
                return false;
            }

            if self
                .auto_increment_counter
                .compare_exchange(current, value, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return true;
            }
        }
    }

    /// Counts a transaction about to write rows this store does not hold
    /// yet, before it takes an id; waits while the id counter is lowered
    pub(crate) fn enter_inserter(&self) {
        while self.inserters.fetch_add(1, Ordering::AcqRel) & LOWERING != 0 {
            self.inserters.fetch_sub(1, Ordering::AcqRel);
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::storage::failpoints::mvcc::inserter_waiting();
            drop(self.lowering.lock());
        }
    }

    /// Lets go of a count `enter_inserter` took
    pub(crate) fn leave_inserter(&self) {
        self.inserters.fetch_sub(1, Ordering::AcqRel);
    }

    /// Runs `lower` while no transaction can hold a row this store has not
    /// published; None when one may hold one
    pub(crate) fn with_inserters_closed<T>(&self, lower: impl FnOnce() -> T) -> Option<T> {
        let _lowering = self.lowering.lock();
        self.inserters
            .compare_exchange(0, LOWERING, Ordering::AcqRel, Ordering::Acquire)
            .ok()?;
        let _closed = InsertersClosed(&self.inserters);
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::mvcc::inserters_closed();
        Some(lower())
    }

    /// Sets the auto-increment counter to `value`, lower or higher
    pub(crate) fn store_auto_increment_counter(&self, value: i64) {
        self.auto_increment_counter.store(value, Ordering::Release);
    }

    /// The largest row id whose newest version is a row, or a deletion
    /// whose transaction `open` says may still take it back; 0 for none
    pub(crate) fn max_live_row_id(&self, open: impl Fn(i64) -> bool) -> i64 {
        if self.closed.load(Ordering::Acquire) {
            return 0;
        }
        let mut deleted: SmallVec<[(i64, i64); 4]> = SmallVec::new();
        let live = {
            let versions = self.versions.read();
            let mut live = 0;
            for (&row_id, entry) in versions.iter_rev() {
                if !entry.version.is_deleted() {
                    live = row_id;
                    break;
                }
                deleted.push((row_id, entry.version.deleted_at_txn_id));
            }
            live
        };
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::mvcc::live_rows_read();
        let open_at = deleted.iter().position(|&(_, txn_id)| open(txn_id));
        // A deletion seen ended may have been taken back since, its commit
        // putting the row back before the transaction ends, and the row
        // deleted again by another transaction
        let versions = self.versions.read();
        let restored =
            deleted[..open_at.unwrap_or(deleted.len())]
                .iter()
                .find(|&&(row_id, txn_id)| {
                    versions
                        .get(row_id)
                        .is_some_and(|entry| entry.version.deleted_at_txn_id != txn_id)
                });
        restored
            .or(open_at.map(|at| &deleted[at]))
            .map_or(live, |&(row_id, _)| row_id.max(live))
    }

    /// Sets the maximum version history kept per row, 0 for unlimited
    #[cfg(test)]
    pub fn set_max_version_history(&mut self, limit: usize) {
        self.max_version_history = limit.min(254);
    }

    /// Returns the count of committed non-deleted rows (O(1) operation)
    ///
    /// This is the fast path for COUNT(*) queries without WHERE clause.
    /// The counter is updated atomically on INSERT commit (+1) and DELETE commit (-1).
    ///
    /// # Important
    ///
    /// This count does NOT include uncommitted changes from the current transaction.
    /// Use this only for queries that see committed data (e.g., autocommit queries).
    #[inline]
    pub fn committed_row_count(&self) -> usize {
        self.committed_row_count.load(Ordering::Relaxed)
    }

    /// The largest row id a version chain is kept for, live or deleted
    pub(crate) fn largest_chain_id(&self) -> Option<i64> {
        self.versions.read().range_rev(..).next().map(|(&id, _)| id)
    }

    /// Whether a version chain is kept for some row id in `lo..=hi`
    pub(crate) fn has_chain_in(&self, lo: i64, hi: i64) -> bool {
        self.versions.read().range(lo..=hi).next().is_some()
    }

    /// Bytes of the rows the arena holds, kept exact by every mutation
    #[inline]
    pub fn hot_bytes(&self) -> usize {
        self.arena.bytes()
    }

    /// Arena slots in use (deleted and cleared ones included) and the bytes
    /// its slot vectors reserve
    pub fn arena_footprint(&self) -> (usize, usize) {
        (self.arena.len(), self.arena.capacity_bytes())
    }

    /// Previous versions kept alive by the version chains
    pub fn chain_entries(&self) -> usize {
        let versions = self.versions.read().clone();
        versions
            .iter()
            .map(|(_, chain)| count_chain_depth(chain).saturating_sub(1))
            .sum()
    }

    /// Check if a row_id exists in the committed version store (B-tree).
    /// Used during WAL replay to distinguish sealed INSERTs from post-seal UPDATEs.
    pub fn has_committed_row(&self, row_id: i64) -> bool {
        self.versions.read().contains_key(row_id)
    }

    /// Atomically subtract sealed rows from committed_row_count.
    ///
    /// After seal batch-removes rows from the B-tree, committed_row_count must
    /// decrease by the sealed amount. Using fetch_sub (not store) preserves
    /// concurrent fetch_add/fetch_sub from other threads committing INSERTs or
    /// DELETEs during the seal window. A plain store() would race with those
    /// concurrent updates, causing the counter to drift by ~N (where N is the
    /// number of rows committed during the seal operation).
    pub fn subtract_committed_row_count(&self, sealed: usize) {
        // Use saturating arithmetic to avoid wrapping if concurrent deletes
        // already reduced the counter below the sealed amount.
        loop {
            let current = self.committed_row_count.load(Ordering::Relaxed);
            let new_val = current.saturating_sub(sealed);
            match self.committed_row_count.compare_exchange_weak(
                current,
                new_val,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(_) => continue,
            }
        }
    }

    /// Clears all data in O(1) for TRUNCATE.
    /// Drops all versions, arena data, indexes, and resets row count.
    /// Returns the number of rows that were truncated.
    ///
    /// **Non-rollbackable**: Like MySQL/Oracle, data is physically destroyed
    /// immediately with no undo log. This is O(1) vs O(N) for DELETE.
    /// PostgreSQL/SQL Server support rollbackable TRUNCATE by deferring the
    /// physical destruction to commit time, but that adds complexity to every
    /// read path (13+ code locations). Use `DELETE FROM table` for rollback.
    ///
    /// Fails with `TableHasActiveTransactions` if another transaction holds
    /// uncommitted UPDATE/DELETE claims on this table.
    pub fn truncate_all(&self) -> crate::core::Result<i32> {
        self.truncate_all_then(|| {})
    }

    /// `truncate_all`, running `after_check` once no claim refuses it and
    /// before any row goes, with the claims still shut out
    pub fn truncate_all_then(&self, after_check: impl FnOnce()) -> crate::core::Result<i32> {
        if let Some(reason) = self.cold_read_only.get() {
            return Err(Error::TableReadOnly {
                table: self.schema().table_name_lower.clone(),
                reason: reason.clone(),
            });
        }
        if let Some(reason) = self.cold_unsettled.get() {
            let table = &self.schema().table_name_lower;
            return Err(Error::internal(format!(
                "table '{table}' is unavailable: {reason}"
            )));
        }
        let _history = self.begin_history_event();
        // Hold uncommitted_writes(W) for the ENTIRE check-and-clear sequence
        // to prevent TOCTOU race: without this, a concurrent try_claim_row()
        // could add a claim between the check and the clear, and truncate would
        // silently destroy it — causing a ghost row when the UPDATE commits.
        //
        // Lock ordering: uncommitted_writes(W) → versions(W) → arena(W).
        // This is safe because all read methods that use uncommitted_writes
        // check it BEFORE acquiring arena(R), so there is no circular dependency:
        //   - Read paths: uncommitted_writes(R) [brief, dropped] → arena(R)
        //   - Commit path: versions(W) → arena(W) (never uncommitted_writes(W))
        //   - try_claim_row: uncommitted_writes(W) only — blocked by our lock
        let mut uncommitted = self.uncommitted_writes.write();
        if !uncommitted.is_empty() {
            return Err(crate::core::Error::TableHasActiveTransactions);
        }
        {
            let _held = crate::storage::held::HeldLock::enter();
            after_check();
        }
        // A reader that trusts the indexes' order stands down while the
        // rows leave, and one that captured them before sees the epoch move
        // afterwards, as it does across a commit's publication
        struct Publishing<'a>(&'a VersionStore);
        impl Drop for Publishing<'_> {
            fn drop(&mut self) {
                self.0.publish_epoch.fetch_add(1, Ordering::SeqCst);
                self.0.move_index_epoch();
                self.0.publishing.fetch_sub(1, Ordering::SeqCst);
            }
        }
        self.publishing.fetch_add(1, Ordering::SeqCst);
        self.move_index_epoch();
        let _publishing = Publishing(self);

        // Hold versions(W) while clearing BOTH versions AND arena atomically.
        // INSERT commits acquire versions(W) → arena(W) in the same order,
        // so this blocks them and prevents a race where a commit inserts a
        // version pointing to an arena slot that we then clear.
        // Reset committed_row_count inside the lock so COUNT(*) never sees 0
        // while data still exists.
        let count;
        {
            let mut versions = self.versions.write();
            count = self.committed_row_count.swap(0, Ordering::SeqCst) as i32;
            versions.clear();
            self.arena.clear_all();
        }

        // Clear uncommitted_writes (already held as write lock)
        uncommitted.clear();
        drop(uncommitted);

        // 5. Clear all indexes
        let indexes = self.indexes.read();
        for entry in indexes.values() {
            let _ = entry.index.clear();
        }

        // 6. Lower the id counter to the largest id a row took since the
        //    clear, and no lower than 0, so new rows start at 1; kept while a
        //    transaction holds a new row, whose id the lowered counter would
        //    hand out again
        let _ = self.with_inserters_closed(|| {
            let largest = self.max_live_row_id(|_| true).max(0);
            self.auto_increment_counter
                .store(largest, Ordering::Release);
        });

        // 7. Invalidate zone maps (stale after truncate)
        *self.zone_maps.write() = None;

        Ok(count)
    }

    /// Returns the count of rows
    pub fn row_count(&self) -> usize {
        self.versions.read().len()
    }
    /// The holds on this table's referenced keys
    pub(crate) fn key_holds(&self) -> &KeyHolds {
        &self.key_holds
    }

    /// Tries to claim a row for update (dirty write prevention)
    pub fn try_claim_row(&self, row_id: i64, txn_id: i64) -> Result<(), Error> {
        use crate::common::i64_map::Entry;

        let mut map = self.uncommitted_writes.write();
        match map.entry(row_id) {
            Entry::Occupied(e) => {
                let existing_txn = *e.get();
                if existing_txn != txn_id {
                    return Err(self.claim_refused(row_id, existing_txn));
                }
                Ok(())
            }
            Entry::Vacant(e) => {
                e.insert(txn_id);
                Ok(())
            }
        }
    }

    /// Releases a row claim
    pub fn release_row_claim(&self, row_id: i64, txn_id: i64) {
        let mut map = self.uncommitted_writes.write();
        if let Some(&v) = map.get(row_id)
            && v == txn_id
        {
            map.remove(row_id);
        }
    }

    /// Releases multiple row claims in batch
    /// OPTIMIZATION: Single lock acquisition for all removals
    #[inline]
    pub fn release_row_claims_batch(&self, row_ids: &[i64], txn_id: i64) {
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::mvcc::claim_batch_released(row_ids.len());
        let mut map = self.uncommitted_writes.write();
        for &row_id in row_ids {
            if let Some(&v) = map.get(row_id)
                && v == txn_id
            {
                map.remove(row_id);
            }
        }
    }

    /// Claims every row of `row_ids` for `txn_id` or none: a row another
    /// transaction holds refuses the set before any claim is taken
    pub fn claim_rows_all_or_none(
        &self,
        row_ids: impl Iterator<Item = i64> + Clone,
        txn_id: i64,
    ) -> Result<(), Error> {
        use crate::common::i64_map::Entry;

        let mut map = self.uncommitted_writes.write();
        for row_id in row_ids.clone() {
            if let Some(&holder) = map.get(row_id)
                && holder != txn_id
            {
                return Err(self.claim_refused(row_id, holder));
            }
        }
        for row_id in row_ids {
            if let Entry::Vacant(e) = map.entry(row_id) {
                e.insert(txn_id);
            }
        }
        Ok(())
    }

    /// The table's name as its schema has it now: a rename moves the store
    /// under the new name and changes the schema, not `table_name`
    pub(crate) fn name_now(&self) -> String {
        self.schema().table_name_lower.clone()
    }

    fn claim_refused(&self, row_id: i64, holder: i64) -> Error {
        let table = self.name_now();
        Error::write_conflict(
            table.as_str(),
            Some(row_id),
            Some(holder),
            format!(
                "row {row_id} of table '{table}' has uncommitted changes from transaction {holder}"
            ),
        )
    }

    /// A delete's refusal of `row_id`, whose newest change is `head`'s and
    /// not the one the delete read
    pub(super) fn delete_read_changed(&self, row_id: i64, head: Option<i64>) -> Error {
        let table = self.name_now();
        Error::write_conflict(
            table.as_str(),
            Some(row_id),
            head,
            format!("row {row_id} of table '{table}' changed after DELETE read it"),
        )
    }

    // =========================================================================
    // Zone Map Operations (Statistics for Segment Pruning)
    // =========================================================================

    /// Sets the zone maps for this table
    ///
    /// Zone maps contain min/max statistics per segment, enabling the query
    /// executor to skip entire segments when predicates fall outside the range.
    /// Maps built from rows read under `layout` are dropped once a column
    /// change moved it, which clears the maps after it moves the layout
    pub fn set_zone_maps(
        &self,
        zone_maps: crate::storage::mvcc::zonemap::TableZoneMap,
        layout: u64,
    ) {
        let mut guard = self.zone_maps.write();
        if layout == self.layout() && !is_closed(layout) {
            *guard = Some(Arc::new(zone_maps));
        }
    }

    /// Gets the zone maps for this table
    ///
    /// Returns None if zone maps have not been built (ANALYZE not run)
    /// Uses Arc to avoid expensive cloning on high QPS workloads
    pub fn get_zone_maps(&self) -> Option<Arc<crate::storage::mvcc::zonemap::TableZoneMap>> {
        let guard = self.zone_maps.read();
        guard.clone()
    }

    /// Close the version store
    pub fn close(&self) {
        self.closed.store(true, Ordering::Release);
    }

    /// Check if the version store is closed
    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    /// The creation a transaction made this table with, 0 for none
    pub(crate) fn creation(&self) -> u64 {
        self.creation.load(Ordering::Acquire)
    }

    /// Gives the table the creation a transaction makes it with, before
    /// the table is published
    pub(crate) fn set_creation(&self, creation: u64) {
        self.creation.store(creation, Ordering::Release);
    }

    /// Marks the table's volumes incomplete for the rest of the process
    pub(crate) fn mark_cold_unavailable(&self) {
        self.cold_unavailable.store(true, Ordering::Release);
    }

    /// Marks the table unsettled for the rest of the process, for `reason`:
    /// its volumes are not read and its files stay as they are
    pub(crate) fn mark_cold_unsettled(&self, reason: String) {
        self.mark_cold_unavailable();
        let _ = self.cold_unsettled.set(reason);
    }

    /// Whether the open left one of the table's listed volumes unloaded
    #[inline]
    pub(crate) fn is_cold_unavailable(&self) -> bool {
        self.cold_unavailable.load(Ordering::Acquire)
    }

    /// Marks the table read-only for the rest of the process, for `reason`
    pub(crate) fn mark_cold_read_only(&self, reason: String) {
        let _ = self.cold_read_only.set(reason);
    }

    /// Whether the open left the table unavailable or read-only: its hot
    /// rows stay as the log gave them, unsealed and uncleaned
    #[inline]
    pub(crate) fn is_cold_restricted(&self) -> bool {
        self.is_cold_unavailable() || self.cold_read_only.get().is_some()
    }
}

impl Clone for VersionChainEntry {
    fn clone(&self) -> Self {
        Self {
            version: self.version.clone(),
            prev: self.prev.clone(), // Arc clone is O(1)
            arena_idx: self.arena_idx,
        }
    }
}

impl fmt::Debug for VersionStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VersionStore")
            .field("table_name", &self.table_name)
            .field("row_count", &self.row_count())
            .field("closed", &self.closed.load(Ordering::Acquire))
            .finish()
    }
}

/// The transaction that last changed a chain head: its deleter when the
/// head carries a delete, else its writer
#[inline]
fn newest_change(version: &RowVersion) -> i64 {
    match version.deleted_at_txn_id {
        0 => version.txn_id,
        deleter => deleter,
    }
}

#[inline]
pub(super) fn read_for_delete<T>(
    lock: &RwLock<T>,
    deadline: Deadline,
) -> Result<parking_lot::RwLockReadGuard<'_, T>, Error> {
    let Some(at) = deadline.instant() else {
        return Ok(lock.read());
    };
    if let Some(guard) = lock.try_read() {
        return Ok(guard);
    }
    let left = at.saturating_duration_since(crate::common::time_compat::Instant::now());
    lock.try_read_for(left).ok_or(Error::QueryCancelled)
}
