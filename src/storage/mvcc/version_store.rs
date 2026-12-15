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

use crate::common::deadline::{Deadline, DeadlineSite, CHARGE_BEAT};
use crate::common::names::eq_names;
use crate::common::SmartString;

use crate::common::{
    new_cow_btree_map, new_i64_map, new_i64_map_with_capacity, CompactArc, CowBTreeMap, I64Map,
};
use crate::common::{KeyMap, KeySet};
use crate::core::types::DataType;
use crate::core::{Error, Row, RowVec, Schema, SumAccumulator, Value, NULL_VALUE};
use crate::executor::expression::{ArgumentProgram, ArgumentRun, ExpressionBatch};
use crate::functions::aggregate::{
    CallTemplate, ColumnsKey, CompiledAggregate, GroupKey, GroupedAggregates,
};
use crate::functions::scalar::TimeBucket;
use crate::functions::AggregateOrder;
use crate::storage::expression::CompiledFilter;
use crate::storage::mvcc::arena::{Relayout, RowArena};
use crate::storage::mvcc::commit_log::ReadPoint;
use crate::storage::mvcc::key_hold::KeyHolds;
use crate::storage::mvcc::next_write_order;
#[cfg(not(test))]
use crate::storage::mvcc::registry::TransactionRegistry;
use crate::storage::mvcc::registry::{CommitCut, HistoryEvent, StatementView};
use crate::storage::traits::PlannedUpdate;
use crate::storage::volume::side_index::SideIndexDef;
use crate::storage::Index;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use smallvec::{smallvec, SmallVec};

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

/// Whether `row` passes `filter`, asked through `compiled` (whole when
/// `fully`) when it cannot fail and by `evaluate` when it can, whose error
/// is the statement's; a filter compiled whole has no error to raise
#[inline]
fn compiled_passes(
    filter: &dyn crate::storage::expression::Expression,
    fallible: bool,
    compiled: &CompiledFilter,
    fully: bool,
    row: &Row,
) -> crate::core::Result<bool> {
    if fully {
        Ok(compiled.matches_arc_slice(row.as_slice()))
    } else if fallible {
        filter.evaluate(row)
    } else {
        Ok(compiled.matches(row))
    }
}

/// The filter `compiled_passes` is given for one that cannot fail, which
/// it never evaluates
static UNASKED: crate::storage::expression::ConstBoolExpr =
    crate::storage::expression::ConstBoolExpr::new(true);

/// A scan's filter: compiled once for the schema of the rows the scan took
/// when it cannot fail, kept to evaluate when it can
pub(crate) struct ScanFilter {
    fallible: Option<Box<dyn crate::storage::expression::Expression>>,
    compiled: CompiledFilter,
    fully: bool,
}

impl ScanFilter {
    pub(crate) fn new(
        schema: &Schema,
        filter: &dyn crate::storage::expression::Expression,
    ) -> Self {
        if filter.can_fail() {
            return Self {
                fallible: Some(filter.clone_box()),
                compiled: CompiledFilter::True,
                fully: false,
            };
        }
        let compiled = CompiledFilter::compile(filter, schema);
        Self {
            fallible: None,
            fully: compiled.is_fully_compiled(),
            compiled,
        }
    }

    /// Whether `row` passes, as `compiled_passes` asks it
    #[inline]
    pub(crate) fn passes(&self, row: &Row) -> crate::core::Result<bool> {
        match &self.fallible {
            Some(filter) => compiled_passes(&**filter, true, &self.compiled, false, row),
            None => compiled_passes(&UNASKED, false, &self.compiled, self.fully, row),
        }
    }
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
    /// Another claim of the transaction met this entry, so a statement that
    /// fails does not let its claim go
    pub shared: bool,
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

// ============================================================================
// HashMap Pool for TransactionVersionStore
// ============================================================================
//
// Pools recycled HashMaps to avoid allocation overhead when creating many
// short-lived transactions. Each auto-commit INSERT creates a transaction,
// and without pooling, this causes ~5.5KB allocation per INSERT.
//
// With pooling, maps are returned to the pool on Drop and reused by the next
// transaction, reducing allocation churn by ~99% for bulk insert workloads.

/// Maximum number of maps to keep in each pool.
/// Prevents unbounded memory growth while allowing reasonable reuse.
const MAP_POOL_MAX_SIZE: usize = 64;

/// The most slots a map may hold to go back to a pool: a larger one, grown
/// by a large transaction, is freed when it ends
const POOLED_MAP_MAX_SLOTS: usize = 256;

/// Global pool for VersionList maps (local_versions in TransactionVersionStore)
static VERSION_LIST_MAP_POOL: Mutex<Vec<I64Map<VersionList>>> = Mutex::new(Vec::new());

/// Global pool for WriteSetEntry maps (write_set in TransactionVersionStore)
static WRITE_SET_MAP_POOL: Mutex<Vec<I64Map<WriteSetEntry>>> = Mutex::new(Vec::new());

/// Get a VersionList map from pool or create a new one
#[inline]
fn get_version_list_map() -> I64Map<VersionList> {
    match VERSION_LIST_MAP_POOL.lock().pop() {
        Some(map) => map,
        _ => new_i64_map_with_capacity(TX_VERSION_MAP_INITIAL_CAPACITY),
    }
}

/// Get a WriteSetEntry map from pool or create a new one
#[inline]
fn get_write_set_map() -> I64Map<WriteSetEntry> {
    match WRITE_SET_MAP_POOL.lock().pop() {
        Some(map) => map,
        _ => new_i64_map_with_capacity(TX_VERSION_MAP_INITIAL_CAPACITY),
    }
}

/// Puts `map` back in `pool`, emptied, unless it is larger than a pooled
/// map may be or the pool is full; then it is freed
#[inline]
fn pool_map<V>(pool: &Mutex<Vec<I64Map<V>>>, mut map: I64Map<V>) {
    if map.capacity() > POOLED_MAP_MAX_SLOTS {
        return;
    }
    map.clear();
    let mut pool = pool.lock();
    if pool.len() < MAP_POOL_MAX_SIZE {
        pool.push(map);
    }
}

/// Return a VersionList map to the pool for reuse
#[inline]
fn return_version_list_map(map: I64Map<VersionList>) {
    pool_map(&VERSION_LIST_MAP_POOL, map);
}

/// Return a WriteSetEntry map to the pool for reuse
#[inline]
fn return_write_set_map(map: I64Map<WriteSetEntry>) {
    pool_map(&WRITE_SET_MAP_POOL, map);
}

/// Clear the transaction version map pools.
/// Call this when dropping the database to release pooled memory.
pub fn clear_version_map_pools() {
    VERSION_LIST_MAP_POOL.lock().clear();
    WRITE_SET_MAP_POOL.lock().clear();
}

/// Capacity hint for transaction version maps - used by pool functions
const TX_VERSION_MAP_INITIAL_CAPACITY: usize = 16;

/// What one call of the storage aggregate pushdowns reads of a row: a
/// column, or an expression over columns
#[derive(Clone, Debug)]
pub enum AggregateInput {
    Column(usize),
    Program(std::sync::Arc<ArgumentProgram>),
}

impl AggregateInput {
    /// The column a call reads, None for an expression
    #[inline(always)]
    pub fn column(&self) -> Option<usize> {
        match self {
            AggregateInput::Column(column) => Some(*column),
            AggregateInput::Program(_) => None,
        }
    }
}

/// One call of the storage aggregate pushdowns and what it reads
pub type AggregateCall = (AggregateOp, AggregateInput);

/// Aggregate operation type for the storage aggregate pushdowns
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AggregateOp {
    Count,
    CountStar,
    Sum,
    Min,
    Max,
    Avg,
    /// FIRST of the call's column by the column at `key`
    First {
        key: usize,
        order: AggregateOrder,
    },
    /// LAST of the call's column by the column at `key`
    Last {
        key: usize,
        order: AggregateOrder,
    },
}

impl AggregateOp {
    /// The column of the call's one ORDER BY key, for FIRST and LAST
    #[inline(always)]
    pub fn order_key(self) -> Option<usize> {
        match self {
            AggregateOp::First { key, .. } | AggregateOp::Last { key, .. } => Some(key),
            _ => None,
        }
    }

    /// How every group runs the call, by its compiled implementation
    pub fn template(self) -> CallTemplate {
        let make: fn() -> CompiledAggregate = match self {
            AggregateOp::First { order, .. } => {
                return CallTemplate::Ordered { last: false, order }
            }
            AggregateOp::Last { order, .. } => return CallTemplate::Ordered { last: true, order },
            AggregateOp::Count => || CompiledAggregate::count(false),
            AggregateOp::CountStar => CompiledAggregate::count_star,
            AggregateOp::Sum => || CompiledAggregate::sum(false),
            AggregateOp::Avg => || CompiledAggregate::avg(false),
            AggregateOp::Min => CompiledAggregate::min,
            AggregateOp::Max => CompiledAggregate::max,
        };
        CallTemplate::Compiled(make)
    }
}

/// One key of a grouped aggregation: the column at `column`, truncated to
/// `bucket` when it has one, or the value `program` computes from it
#[derive(Clone, Debug)]
pub struct GroupBy {
    pub column: usize,
    pub bucket: Option<TimeBucket>,
    pub program: Option<std::sync::Arc<ArgumentProgram>>,
    /// The type of the first NULL `program` gave in this read
    pub nulls: NullType,
}

/// The type of the first NULL a computed key gave in one read, which every
/// later NULL of the key must have: NULLs of two types are one group, which
/// shows the one the statement reads first. A copy has seen none
#[derive(Debug, Default)]
pub struct NullType(std::sync::atomic::AtomicU8);

impl Clone for NullType {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl NullType {
    /// Whether a NULL of `of` is the first this read saw, or of its type
    fn takes(&self, of: DataType) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let of = of.as_u8() + 1;
        match self.0.compare_exchange(0, of, Relaxed, Relaxed) {
            Ok(_) => true,
            Err(seen) => seen == of,
        }
    }
}

impl GroupBy {
    /// The key of the plain column at `column`
    pub fn column(column: usize) -> Self {
        Self {
            column,
            bucket: None,
            program: None,
            nulls: NullType::default(),
        }
    }

    /// Whether the key is its column's value as it stands
    pub fn is_plain(&self) -> bool {
        self.bucket.is_none() && self.program.is_none()
    }

    /// The key a row whose column holds `value` falls in, a bucket's or a
    /// program's; None when the bucket rejects the value or `computed`
    /// does not take the program's
    pub fn key_of(&self, value: &Value, run: &mut ArgumentRun) -> Option<Value> {
        match (&self.bucket, &self.program) {
            (Some(bucket), _) => Self::bucketed(*bucket, value),
            (None, Some(program)) => self.computed(program, value, run),
            (None, None) => Some(value.clone()),
        }
    }

    /// The value `program`, the key's, computes from `value`; None when it
    /// fails, or gives a value that may equal another it differs from, as
    /// 0.0 and -0.0, 2 and 2.0, or NULLs of two types do: which one a group
    /// shows is the first the statement reads, an order only its own read
    /// keeps
    pub fn computed(
        &self,
        program: &ArgumentProgram,
        value: &Value,
        run: &mut ArgumentRun,
    ) -> Option<Value> {
        let value = run.evaluate_cells(program, std::iter::once(value)).ok()?;
        let taken = match &value {
            Value::Integer(_) | Value::Text(_) | Value::Timestamp(_) | Value::Boolean(_) => true,
            Value::Null(of) => self.nulls.takes(*of),
            _ => false,
        };
        taken.then_some(value)
    }

    /// The key a row whose column holds `value` falls in: a bucket reads a
    /// timestamp, NULL keeps NULL; None for a timestamp the bucket rejects
    /// or any other value
    pub fn bucketed(bucket: TimeBucket, value: &Value) -> Option<Value> {
        match value {
            Value::Timestamp(ts) => bucket.truncate(*ts).ok().map(Value::Timestamp),
            value if value.is_null() => Some(Value::null_unknown()),
            _ => None,
        }
    }
}

/// The key `keys` give a row read in place: a bucketed or computed key reads
/// its value from `bucketed`, a plain one from the row
struct RowKey<'a> {
    row: &'a [Value],
    keys: &'a [GroupBy],
    bucketed: &'a [Value],
}

impl GroupKey for RowKey<'_> {
    #[inline(always)]
    fn width(&self) -> usize {
        self.keys.len()
    }
    #[inline(always)]
    fn at(&self, i: usize) -> &Value {
        match self.keys[i].is_plain() {
            false => &self.bucketed[i],
            true => self.row.get(self.keys[i].column).unwrap_or(&ABSENT),
        }
    }
}

/// No groups yet of `aggregates` keyed by `keys`
pub fn grouped_aggregates(keys: &[GroupBy], aggregates: &[AggregateCall]) -> GroupedAggregates {
    GroupedAggregates::new(
        aggregates.iter().map(|(op, _)| op.template()).collect(),
        keys.len(),
    )
}

/// What a column past a row's end reads
static ABSENT: Value = NULL_VALUE;

/// The columns of `keys` when each is plain, which `aggregate_row` reads
/// in place; None when one is bucketed or computed, for
/// `aggregate_bucketed_row`
pub fn plain_columns(keys: &[GroupBy]) -> Option<smallvec::SmallVec<[usize; 4]>> {
    keys.iter()
        .map(|key| key.is_plain().then_some(key.column))
        .collect()
}

/// The calls of a statement, each with the column it reads, when none reads
/// an expression; their rows take the loop without it
pub fn column_calls(
    aggregates: &[AggregateCall],
) -> Option<smallvec::SmallVec<[(AggregateOp, usize); 4]>> {
    aggregates
        .iter()
        .map(|(op, input)| Some((*op, input.column()?)))
        .collect()
}

/// The calls a row runs into: `[(AggregateOp, usize)]` when every call reads
/// a column, [`ExpressionCalls`] when one reads an expression
pub trait RowCalls {
    /// Runs `row` into the calls of `group`
    fn accumulate_row(&mut self, groups: &mut GroupedAggregates, group: usize, row: &[Value]);

    /// Whether a row's expression failed, which ends the rows
    fn failed(&self, groups: &GroupedAggregates) -> bool;

    /// Feeds the rows still held to their calls, once the rows end
    fn finish(&mut self, groups: &mut GroupedAggregates);
}

impl RowCalls for [(AggregateOp, usize)] {
    #[inline(always)]
    fn accumulate_row(&mut self, groups: &mut GroupedAggregates, group: usize, row: &[Value]) {
        accumulate_row(groups, group, self, row);
    }

    #[inline(always)]
    fn failed(&self, _: &GroupedAggregates) -> bool {
        false
    }

    #[inline(always)]
    fn finish(&mut self, _: &mut GroupedAggregates) {}
}

/// Column calls none of which is FIRST or LAST: each row's value is fed with
/// no test for an ORDER BY key
pub(crate) struct PlainCalls<'a>(&'a [(AggregateOp, usize)]);

impl<'a> PlainCalls<'a> {
    /// `calls` as plain calls, None when one orders by a key
    pub(crate) fn of(calls: &'a [(AggregateOp, usize)]) -> Option<Self> {
        match calls.iter().any(|(op, _)| op.order_key().is_some()) {
            true => None,
            false => Some(Self(calls)),
        }
    }
}

impl RowCalls for PlainCalls<'_> {
    #[inline(always)]
    fn accumulate_row(&mut self, groups: &mut GroupedAggregates, group: usize, row: &[Value]) {
        for (run, &(_, col_idx)) in groups.aggregates(group).iter_mut().zip(self.0) {
            run.accumulate(row.get(col_idx).unwrap_or(&ABSENT));
        }
    }

    #[inline(always)]
    fn failed(&self, _: &GroupedAggregates) -> bool {
        false
    }

    #[inline(always)]
    fn finish(&mut self, _: &mut GroupedAggregates) {}
}

/// The calls of a statement of which some read an expression: a column
/// call is fed as its row is read, an expression's rows are held and fed a
/// chunk at a time
pub struct ExpressionCalls<'a> {
    calls: &'a [AggregateCall],
    batch: ExpressionBatch,
}

impl<'a> ExpressionCalls<'a> {
    pub fn new(calls: &'a [AggregateCall]) -> Self {
        let arguments = calls
            .iter()
            .enumerate()
            .filter_map(|(at, (_, input))| match input {
                AggregateInput::Program(program) => Some((at, Arc::clone(program))),
                AggregateInput::Column(_) => None,
            });
        Self {
            calls,
            batch: ExpressionBatch::new(arguments),
        }
    }
}

impl RowCalls for ExpressionCalls<'_> {
    #[inline(always)]
    fn accumulate_row(&mut self, groups: &mut GroupedAggregates, group: usize, row: &[Value]) {
        accumulate_row_with_expressions(groups, group, self, row);
    }

    #[inline(always)]
    fn failed(&self, groups: &GroupedAggregates) -> bool {
        groups.has_failed()
    }

    fn finish(&mut self, groups: &mut GroupedAggregates) {
        if let Err(error) = self.batch.flush(groups, |_, _, _, _| {}) {
            groups.fail(error);
        }
    }
}

/// Runs one row, read in place, into its group; a column past the row's
/// end reads NULL
#[inline(always)]
pub fn aggregate_row<C: RowCalls + ?Sized>(
    groups: &mut GroupedAggregates,
    group_by_indices: &[usize],
    aggregates: &mut C,
    row: &[Value],
) {
    let key = ColumnsKey {
        values: row,
        columns: group_by_indices,
    };
    if let Some(group) = groups.group(&key) {
        aggregates.accumulate_row(groups, group, row);
    }
}

/// `aggregate_row` for keys of which some are bucketed or computed, their
/// values held in `bucketed`, which the rows of one aggregation share with
/// the run of the programs; false for a row whose bucket rejects its value
/// or whose program fails
#[inline(always)]
pub fn aggregate_bucketed_row<C: RowCalls + ?Sized>(
    groups: &mut GroupedAggregates,
    keys: &[GroupBy],
    aggregates: &mut C,
    row: &[Value],
    (bucketed, run): (&mut Vec<Value>, &mut ArgumentRun),
) -> bool {
    bucketed.clear();
    for key in keys {
        bucketed.push(match key.is_plain() {
            false => {
                let value = row.get(key.column).unwrap_or(&ABSENT);
                match key.key_of(value, run) {
                    Some(value) => value,
                    None => return false,
                }
            }
            true => Value::null_unknown(),
        });
    }
    let key = RowKey {
        row,
        keys,
        bucketed,
    };
    if let Some(group) = groups.group(&key) {
        aggregates.accumulate_row(groups, group, row);
    }
    true
}

/// Runs `row` into the calls of `group`
#[inline(always)]
fn accumulate_row(
    groups: &mut GroupedAggregates,
    group: usize,
    aggregates: &[(AggregateOp, usize)],
    row: &[Value],
) {
    for (run, &(op, col_idx)) in groups.aggregates(group).iter_mut().zip(aggregates) {
        let value = row.get(col_idx).unwrap_or(&ABSENT);
        match op.order_key() {
            None => run.accumulate(value),
            Some(key) => run.accumulate_ordered(value, row.get(key).unwrap_or(&ABSENT)),
        }
    }
}

/// `accumulate_row` for calls of which some read an expression: the column
/// calls are fed, the row's cells held for the expressions, and a chunk
/// held is fed; the first error a row's expression raises is the groups'
#[inline(never)]
fn accumulate_row_with_expressions(
    groups: &mut GroupedAggregates,
    group: usize,
    calls: &mut ExpressionCalls<'_>,
    row: &[Value],
) {
    for (run, (op, input)) in groups.aggregates(group).iter_mut().zip(calls.calls) {
        let AggregateInput::Column(col_idx) = input else {
            continue;
        };
        let value = row.get(*col_idx).unwrap_or(&ABSENT);
        match op.order_key() {
            None => run.accumulate(value),
            Some(key) => run.accumulate_ordered(value, row.get(key).unwrap_or(&ABSENT)),
        }
    }
    // A number is copied in place, the other values cloned
    let cell = |_, _, column: usize| match row.get(column) {
        Some(Value::Integer(value)) => Value::Integer(*value),
        Some(Value::Float(value)) => Value::Float(*value),
        Some(value) => value.clone(),
        None => NULL_VALUE,
    };
    if calls.batch.hold(group, cell)
        && let Err(error) = calls.batch.flush(groups, |_, _, _, _| {})
    {
        groups.fail(error);
    }
}

/// The stamp of a version published before its transaction took a commit
/// sequence: a reader asks the registry for that commit
pub const UNSTAMPED: i64 = i64::MAX;

/// What became of a transaction, for a version carrying [`UNSTAMPED`]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommitOf {
    Committed(i64),
    /// Active, committing, or rolled back: its versions are not committed
    NotCommitted,
    /// No longer recorded
    Unknown,
}

/// Where a writer stands, from one read of its status
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriterState {
    /// Active or committing: its versions may still commit or go
    Open,
    /// Rolled back: its versions stand for nothing
    RolledBack,
    /// Committed, or no longer recorded
    Ended,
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

/// Visibility checker trait - will be implemented by TransactionRegistry
///
/// This allows VersionStore to check visibility without circular dependencies
pub trait VisibilityChecker: Send + Sync {
    /// Check if a version created by `version_txn_id` is visible to `viewing_txn_id`
    fn is_visible(&self, version_txn_id: i64, viewing_txn_id: i64) -> bool;

    /// [`Self::is_visible`] for a statement of `viewing_txn_id` held to `view`
    fn is_visible_at(
        &self,
        version_txn_id: i64,
        viewing_txn_id: i64,
        _view: &StatementView,
    ) -> bool {
        self.is_visible(version_txn_id, viewing_txn_id)
    }

    /// Get the current global sequence number
    fn get_current_sequence(&self) -> i64;

    /// Check if a transaction was committed before a given commit sequence cutoff.
    ///
    /// Returns true if the transaction is committed AND its commit sequence
    /// is less than the cutoff. Used for consistent snapshot iteration to ensure
    /// only transactions committed before the snapshot point are included.
    ///
    /// Default implementation returns true for all committed transactions.
    fn is_committed_before(&self, _txn_id: i64, _cutoff_commit_seq: i64) -> bool {
        true // Default: no cutoff filtering
    }

    /// Check if a transaction uses snapshot isolation.
    ///
    /// Under snapshot isolation, the arena-only fast path is unsafe because
    /// HEAD versions committed after the viewer's snapshot are not visible,
    /// and the correct behavior requires walking version chains to find older
    /// visible versions.
    fn needs_snapshot_isolation(&self, _txn_id: i64) -> bool {
        false // Default: ReadCommitted (arena fast path is safe)
    }

    /// The sequence maintenance may act below: a commit with a lower
    /// sequence is complete and seen by every snapshot and live view
    fn maintenance_limit(&self) -> i64 {
        i64::MAX
    }

    /// [`Self::maintenance_limit`] for history behind a completed head,
    /// None without a lock when no snapshot or view can read that history
    fn history_limit(&self) -> Option<i64> {
        None
    }

    /// Asked before versions of `txn_id` reach the shared store: true lets
    /// them in, false refuses a transaction that already ended
    fn admit_publication(&self, _txn_id: i64) -> bool {
        true
    }

    /// The commit sequence of `txn_id` while it commits, the stamp its
    /// published versions carry; 0 when it is not committing
    fn committing_sequence(&self, _txn_id: i64) -> i64 {
        0
    }

    /// The commit of `txn_id`, for a version published before it took a
    /// sequence and so carrying [`UNSTAMPED`]
    fn commit_of(&self, _txn_id: i64) -> CommitOf {
        CommitOf::Unknown
    }

    /// Where `txn_id` stands, from one read of its status
    fn writer_state(&self, _txn_id: i64) -> WriterState {
        WriterState::Ended
    }

    /// The transaction whose commit took `commit_seq` and is not yet
    /// visible, if one is
    fn committing_at(&self, _commit_seq: i64) -> Option<i64> {
        None
    }

    /// A place among the publications `txn_id` makes outside its commit,
    /// taken as one begins while the transaction is open; None otherwise
    fn reserve_publication(&self, _txn_id: i64) -> Option<usize> {
        None
    }

    /// [`Self::reserve_publication`] for a publication to `store`, which
    /// the place remembers
    fn reserve_publication_in(&self, txn_id: i64, store: &VersionStore) -> Option<usize> {
        let _ = store;
        self.reserve_publication(txn_id)
    }

    /// Keeps `parked` until `txn_id` ends, in `place` when it took one or
    /// after the others while the transaction is open; gives it back when
    /// it has to be settled now
    fn park_publication(
        &self,
        _txn_id: i64,
        _place: Option<usize>,
        parked: Box<ParkedPublication>,
    ) -> Result<(), Box<ParkedPublication>> {
        Err(parked)
    }

    /// Whether `txn_id` parked a publication that changed `store`, or
    /// holds a place not yet filled
    fn published_early(&self, _txn_id: i64, _store: &VersionStore) -> bool {
        false
    }

    /// Whether any transaction parked a publication that changed `store`,
    /// or holds a place not yet filled
    fn published_early_by_any(&self, _store: &VersionStore) -> bool {
        false
    }

    /// The point a retention pass takes for `time` (nanoseconds): a version
    /// it sees is older than the retention. None: no history is kept for
    /// AS OF, so every version is older
    fn retention_point(&self, _time: i64) -> Option<ReadPoint> {
        None
    }

    /// The time (nanoseconds) of the oldest point that has completed
    /// through `seq`, for an error naming it
    fn oldest_time_through(&self, _seq: i64) -> Option<i64> {
        None
    }

    /// The commits complete now
    fn commit_cut(&self) -> CommitCut {
        CommitCut::every()
    }
}

/// The type a SUM column declares, tested first by [`add_led`]
const SUM_ANY: u8 = 0;
const SUM_INTEGER: u8 = 1;
const SUM_FLOAT: u8 = 2;

/// [`SumAccumulator::add`] with the declared type `LEAD` and NULL tested
/// first and any other value out of line, so the order holds whatever order
/// a match over every type compiles to. A FLOAT of a FLOAT column adds in
/// the caller's run, which settles it
#[inline(always)]
fn add_led<const LEAD: u8>(sum: &mut SumAccumulator, val: &Value) {
    match (LEAD, val) {
        (SUM_ANY, _) => sum.add(val),
        (SUM_INTEGER, Value::Integer(i)) => sum.add_int(*i),
        (SUM_FLOAT, Value::Float(f)) => sum.add_float_in_run(*f),
        (_, Value::Null(_)) => {}
        _ => *sum = add_other(*sum, val),
    }
}

/// [`SumAccumulator::add`] for a value of another type than its column
/// declares. The sum goes by value: an address taken would keep it out of
/// registers
#[inline(never)]
fn add_other(mut sum: SumAccumulator, val: &Value) -> SumAccumulator {
    sum.add(val);
    sum
}

/// SUM over the live heads whose transaction `visible` accepts, asked once
/// per run of heads from one transaction. Kept out of line, so the caller's
/// state does not crowd the loop's registers. `LEAD` is the column's
/// declared type, see [`add_led`]
#[inline(never)]
fn sum_live_heads<const LEAD: u8>(
    meta: &[crate::storage::mvcc::arena::ArenaRowMeta],
    data: &[CompactArc<[Value]>],
    col_idx: usize,
    mut visible: impl FnMut(i64) -> bool,
    total: &mut SumAccumulator,
) {
    let mut sum = *total;
    let mut last_txn_id: i64 = 0;
    let mut last_visible = false;
    for (meta, row) in meta.iter().zip(data) {
        if meta.txn_id == 0 || meta.deleted_at_txn_id != 0 {
            continue;
        }
        if meta.txn_id != last_txn_id {
            last_txn_id = meta.txn_id;
            last_visible = visible(meta.txn_id);
        }
        if last_visible && let Some(val) = row.get(col_idx) {
            add_led::<LEAD>(&mut sum, val);
        }
    }
    sum.settle_run(|| {
        meta.iter().zip(data).any(|(meta, row)| {
            meta.txn_id != 0
                && meta.deleted_at_txn_id == 0
                && matches!(row.get(col_idx), Some(Value::Float(f)) if !f.is_finite())
                && visible(meta.txn_id)
        })
    });
    *total = sum;
}

/// [`sum_live_heads`] a run of heads at a time, each run charged first
fn sum_heads_charged<const LEAD: u8>(
    meta: &[crate::storage::mvcc::arena::ArenaRowMeta],
    data: &[CompactArc<[Value]>],
    col_idx: usize,
    mut visible: impl FnMut(i64) -> bool,
    deadline: Deadline,
) -> crate::core::Result<SumAccumulator> {
    let mut sum = SumAccumulator::default();
    for (metas, rows) in meta.chunks(CHARGE_BEAT).zip(data.chunks(CHARGE_BEAT)) {
        deadline.charge(DeadlineSite::StorageAggregate, metas.len())?;
        sum_live_heads::<LEAD>(metas, rows, col_idx, &mut visible, &mut sum);
    }
    Ok(sum)
}

/// The deadline a timed chain walk charges, and the older versions it has
/// passed since its last charge
type Meter<'u> = (Deadline, &'u mut usize);

/// Whether any version of `chain` is visible to `txn_id` through `checker`.
/// `TIMED` charges `meter` each version it passes
#[inline(always)]
fn chain_seen<C: VisibilityChecker + ?Sized, const TIMED: bool>(
    checker: &ReaderChecker<'_, '_, C>,
    txn_id: i64,
    chain: &VersionChainEntry,
    (deadline, unpaid): Meter<'_>,
) -> crate::core::Result<bool> {
    let mut current = Some(chain);
    while let Some(node) = current {
        if TIMED {
            deadline.charge_one(DeadlineSite::StorageRead, unpaid)?;
        }
        if checker.is_visible(node.version.txn_id, txn_id) {
            return Ok(true);
        }
        current = node.prev.as_deref();
    }
    Ok(false)
}

/// The row of `chain` that `txn_id` sees through `checker`, unless a
/// deletion it sees hides it. `last` is the last head transaction asked
/// and its answer, so a run of heads from one transaction asks once.
/// `TIMED` charges `meter` each older version it passes
#[inline(always)]
fn seen_row<'v, C: VisibilityChecker + ?Sized, const TIMED: bool>(
    chain: &'v VersionChainEntry,
    checker: &ReaderChecker<'_, '_, C>,
    txn_id: i64,
    last: &mut (i64, bool),
    (deadline, unpaid): Meter<'_>,
) -> crate::core::Result<Option<&'v Row>> {
    let head_txn_id = chain.version.txn_id;
    if head_txn_id != last.0 {
        *last = (head_txn_id, checker.is_visible(head_txn_id, txn_id));
    }
    let mut seen = last.1.then_some(chain);
    if seen.is_none() {
        let mut current = chain.prev.as_deref();
        while let Some(e) = current {
            if TIMED {
                deadline.charge_one(DeadlineSite::StorageRead, unpaid)?;
            }
            if checker.is_visible(e.version.txn_id, txn_id) {
                seen = Some(e);
                break;
            }
            current = e.prev.as_deref();
        }
    }
    let Some(e) = seen else {
        return Ok(None);
    };
    let deleted_at = e.version.deleted_at_txn_id;
    if deleted_at != 0 && checker.is_visible(deleted_at, txn_id) {
        return Ok(None);
    }
    Ok(Some(&e.version.data))
}

/// Passes `each` the row `seen_row` gives of every chain of `chunks`
#[inline(always)]
fn visit_visible<'v, C: VisibilityChecker + ?Sized>(
    chunks: impl Iterator<Item = (&'v [i64], &'v [VersionChainEntry])>,
    checker: &ReaderChecker<'_, '_, C>,
    txn_id: i64,
    mut each: impl FnMut(i64, &'v Row) -> crate::core::Result<()>,
) -> crate::core::Result<()> {
    let mut last = (0i64, false);
    let mut unpaid = 0usize;
    for (ids, chains) in chunks {
        for (&row_id, chain) in ids.iter().zip(chains) {
            let meter = (Deadline::NONE, &mut unpaid);
            if let Some(row) = seen_row::<C, false>(chain, checker, txn_id, &mut last, meter)? {
                each(row_id, row)?;
            }
        }
    }
    Ok(())
}

/// [`visit_visible`] charging `deadline` each leaf and each run of older
/// versions it passes, compiled apart so the untimed loop holds no charge,
/// which costs a row loop its registers
#[inline(never)]
fn visit_timed<'v, C: VisibilityChecker + ?Sized>(
    chunks: impl Iterator<Item = (&'v [i64], &'v [VersionChainEntry])>,
    checker: &ReaderChecker<'_, '_, C>,
    txn_id: i64,
    deadline: Deadline,
    mut each: impl FnMut(i64, &'v Row) -> crate::core::Result<()>,
) -> crate::core::Result<()> {
    let mut last = (0i64, false);
    let mut unpaid = 0usize;
    for (ids, chains) in chunks {
        deadline.charge(DeadlineSite::StorageRead, ids.len())?;
        let meter = (deadline, &mut unpaid);
        visit_leaf::<C, true>(ids, chains, checker, txn_id, &mut last, meter, &mut each)?;
    }
    Ok(())
}

/// Adds to `result` the rows of `chains` the reader sees that `matches_row`
/// keeps, past the first `offset` of them, which `skipped` counts: true
/// once `result` holds `limit`. `TIMED` charges `meter` each older version
/// it passes
#[inline(always)]
fn limited_matches_into<'v, C: VisibilityChecker + ?Sized, const TIMED: bool>(
    chains: impl Iterator<Item = (&'v i64, &'v VersionChainEntry)>,
    checker: &ReaderChecker<'_, '_, C>,
    txn_id: i64,
    matches_row: &impl Fn(&Row) -> crate::core::Result<bool>,
    (limit, offset, skipped): (usize, usize, &mut usize),
    (result, (deadline, unpaid)): (&mut RowVec, Meter<'_>),
) -> crate::core::Result<bool> {
    for (&row_id, chain) in chains {
        let mut current: Option<&VersionChainEntry> = Some(chain);

        while let Some(e) = current {
            let version_txn_id = e.version.txn_id;
            let deleted_at_txn_id = e.version.deleted_at_txn_id;

            if checker.is_visible(version_txn_id, txn_id) {
                if deleted_at_txn_id != 0 && checker.is_visible(deleted_at_txn_id, txn_id) {
                    break; // Row is deleted
                }

                if matches_row(&e.version.data)? {
                    if *skipped < offset {
                        *skipped += 1;
                    } else {
                        result.push((row_id, e.version.data.clone()));
                        if result.len() >= limit {
                            return Ok(true); // Early termination!
                        }
                    }
                }
                break;
            }
            if TIMED {
                deadline.charge_one(DeadlineSite::StorageRead, unpaid)?;
            }
            current = e.prev.as_ref().map(|b| b.as_ref());
        }
    }
    Ok(false)
}

/// Adds to `result` the rows of `chains` the reader sees, past the first
/// `offset` of them, which `skipped` counts: true once `result` holds
/// `limit`. `TIMED` charges `meter` each older version it passes
#[inline(always)]
fn limited_rows_into<'v, C: VisibilityChecker + ?Sized, const TIMED: bool>(
    chains: impl Iterator<Item = (&'v i64, &'v VersionChainEntry)>,
    checker: &ReaderChecker<'_, '_, C>,
    txn_id: i64,
    (limit, offset, skipped): (usize, usize, &mut usize),
    (result, (deadline, unpaid)): (&mut RowVec, Meter<'_>),
) -> crate::core::Result<bool> {
    for (&row_id, chain) in chains {
        // FAST PATH: Check HEAD version first - O(1) for common case
        let head_txn_id = chain.version.txn_id;
        let head_deleted_at = chain.version.deleted_at_txn_id;

        // Track the actual visible entry, not just a boolean
        let visible_entry: Option<&VersionChainEntry> = if checker.is_visible(head_txn_id, txn_id) {
            // HEAD is visible - check if deleted
            if head_deleted_at == 0 || !checker.is_visible(head_deleted_at, txn_id) {
                Some(chain)
            } else {
                None
            }
        } else {
            // SLOW PATH: HEAD not visible - traverse chain for older versions
            let mut found_entry: Option<&VersionChainEntry> = None;
            let mut current: Option<&VersionChainEntry> = chain.prev.as_ref().map(|b| b.as_ref());
            while let Some(e) = current {
                if TIMED {
                    deadline.charge_one(DeadlineSite::StorageRead, unpaid)?;
                }
                let version_txn_id = e.version.txn_id;
                let deleted_at_txn_id = e.version.deleted_at_txn_id;

                if checker.is_visible(version_txn_id, txn_id) {
                    if deleted_at_txn_id == 0 || !checker.is_visible(deleted_at_txn_id, txn_id) {
                        found_entry = Some(e);
                    }
                    break;
                }
                current = e.prev.as_ref().map(|b| b.as_ref());
            }
            found_entry
        };

        if let Some(entry) = visible_entry {
            if *skipped < offset {
                *skipped += 1;
            } else {
                result.push((row_id, entry.version.data.clone()));
                if result.len() >= limit {
                    return Ok(true); // Early termination!
                }
            }
        }
    }
    Ok(false)
}

/// Adds to `result` the ids of `chains` the reader sees that `exclude`
/// leaves in: true once `result` holds `limit`. `TIMED` charges `meter`
/// each older version it passes
#[inline(always)]
fn ids_excluding_into<'v, C: VisibilityChecker + ?Sized, const TIMED: bool>(
    chains: impl Iterator<Item = (&'v i64, &'v VersionChainEntry)>,
    checker: &ReaderChecker<'_, '_, C>,
    txn_id: i64,
    (exclude, limit): (&crate::common::I64Set, usize),
    (result, (deadline, unpaid)): (&mut Vec<i64>, Meter<'_>),
) -> crate::core::Result<bool> {
    for (&row_id, chain) in chains {
        if exclude.contains(row_id) {
            continue;
        }
        // The newest version this transaction sees decides whether
        // the row exists for it
        let mut current: Option<&VersionChainEntry> = Some(chain);
        let mut exists = false;
        while let Some(e) = current {
            if checker.is_visible(e.version.txn_id, txn_id) {
                let deleted_at = e.version.deleted_at_txn_id;
                exists = deleted_at == 0 || !checker.is_visible(deleted_at, txn_id);
                break;
            }
            if TIMED {
                deadline.charge_one(DeadlineSite::StorageRead, unpaid)?;
            }
            current = e.prev.as_ref().map(|b| b.as_ref());
        }
        if exists {
            result.push(row_id);
            if result.len() >= limit {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// The store [`VersionStore::for_each_visible`] reads under its locks: the
/// chains, the arena's row metadata and its rows
type HeldStore<'s> = (
    &'s crate::common::CowBTree<VersionChainEntry>,
    &'s [crate::storage::mvcc::arena::ArenaRowMeta],
    &'s [CompactArc<[Value]>],
);

/// Passes `callback` the row the reader sees of each of `row_ids` that has
/// one: false once `callback` stops. `TIMED` charges `meter` each older
/// version it passes
#[inline(always)]
fn each_visible_of<C: VisibilityChecker + ?Sized, const TIMED: bool>(
    row_ids: &[i64],
    store: HeldStore<'_>,
    checker: &ReaderChecker<'_, '_, C>,
    txn_id: i64,
    (callback, (deadline, unpaid)): (&mut impl FnMut(i64, Row) -> bool, Meter<'_>),
) -> crate::core::Result<bool> {
    for &row_id in row_ids {
        if let Some((_, row)) =
            visible_batch_row::<_, TIMED>(row_id, store, checker, txn_id, (deadline, unpaid))?
            && !callback(row_id, row)
        {
            return Ok(false);
        }
    }
    Ok(true)
}

#[inline(always)]
fn visible_batch_row<C: VisibilityChecker + ?Sized, const TIMED: bool>(
    row_id: i64,
    (versions, arena_meta, arena_data): HeldStore<'_>,
    checker: &ReaderChecker<'_, '_, C>,
    txn_id: i64,
    (deadline, unpaid): Meter<'_>,
) -> crate::core::Result<Option<(i64, Row)>> {
    if row_id > 0 {
        let idx = (row_id - 1) as usize;
        if let Some(meta) = arena_meta.get(idx)
            && meta.row_id == row_id
            && checker.is_visible(meta.txn_id, txn_id)
        {
            if meta.deleted_at_txn_id == 0 || !checker.is_visible(meta.deleted_at_txn_id, txn_id) {
                let row = Row::from_arc(CompactArc::clone(&arena_data[idx]));
                return Ok(Some((meta.txn_id, row)));
            }
            return Ok(None);
        }
    }

    let mut current = versions.get(row_id);
    while let Some(entry) = current {
        let version = &entry.version;
        if checker.is_visible(version.txn_id, txn_id) {
            if version.deleted_at_txn_id != 0
                && checker.is_visible(version.deleted_at_txn_id, txn_id)
            {
                return Ok(None);
            }
            let row = unpack_arena_idx(entry.arena_idx)
                .and_then(|idx| arena_data.get(idx))
                .map(|arc| Row::from_arc(CompactArc::clone(arc)))
                .unwrap_or_else(|| version.data.clone());
            return Ok(Some((version.txn_id, row)));
        }
        current = entry.prev.as_deref();
        if TIMED && current.is_some() {
            deadline.charge_one(DeadlineSite::StorageRead, unpaid)?;
        }
    }
    Ok(None)
}

/// Passes `callback` the row the reader sees of each of `chains` that
/// `matches_row` keeps and `hidden` does not name, asked before a filter
/// that is `fallible` and after one that is not: false once `callback`
/// stops. `TIMED` charges `meter` each older version it passes
#[inline(always)]
fn filtered_each_of<'v, C: VisibilityChecker + ?Sized, const TIMED: bool>(
    chains: impl Iterator<Item = (&'v i64, &'v VersionChainEntry)>,
    checker: &ReaderChecker<'_, '_, C>,
    txn_id: i64,
    (matches_row, fallible, hidden): (
        &impl Fn(&Row) -> crate::core::Result<bool>,
        bool,
        &impl Fn(i64) -> bool,
    ),
    (callback, (deadline, unpaid)): (&mut impl FnMut(i64, Row) -> bool, Meter<'_>),
) -> crate::core::Result<bool> {
    for (&row_id, chain) in chains {
        // Before a filter that can fail, after one that cannot
        if fallible && hidden(row_id) {
            continue;
        }
        let mut current: Option<&VersionChainEntry> = Some(chain);

        while let Some(e) = current {
            let version_txn_id = e.version.txn_id;
            let deleted_at_txn_id = e.version.deleted_at_txn_id;

            if checker.is_visible(version_txn_id, txn_id) {
                if deleted_at_txn_id != 0 && checker.is_visible(deleted_at_txn_id, txn_id) {
                    break;
                }

                if matches_row(&e.version.data)?
                    && (fallible || !hidden(row_id))
                    && !callback(row_id, e.version.data.clone())
                {
                    return Ok(false);
                }
                break;
            }
            if TIMED {
                deadline.charge_one(DeadlineSite::StorageRead, unpaid)?;
            }
            current = e.prev.as_deref();
        }
    }
    Ok(true)
}

/// The rows `seen_row` gives of one leaf's chains, passed to `each`;
/// `TIMED` charges `meter` each older version passed
#[inline(always)]
fn visit_leaf<'v, C: VisibilityChecker + ?Sized, const TIMED: bool>(
    ids: &'v [i64],
    chains: &'v [VersionChainEntry],
    checker: &ReaderChecker<'_, '_, C>,
    txn_id: i64,
    last: &mut (i64, bool),
    (deadline, unpaid): Meter<'_>,
    each: &mut impl FnMut(i64, &'v Row) -> crate::core::Result<()>,
) -> crate::core::Result<()> {
    for (&row_id, chain) in ids.iter().zip(chains) {
        let meter = (deadline, &mut *unpaid);
        if let Some(row) = seen_row::<C, TIMED>(chain, checker, txn_id, last, meter)? {
            each(row_id, row)?;
        }
    }
    Ok(())
}

/// The store's rows as they were when a scan took them, whatever commits,
/// seals or truncates after, read a leaf at a time
pub(crate) struct HotRows {
    store: Arc<VersionStore>,
    leaves: crate::common::LeafCursor<VersionChainEntry>,
    last: (i64, bool),
    held: usize,
}

impl HotRows {
    /// The rows taken, seen or not: an upper bound of the rows read
    pub(crate) fn held(&self) -> usize {
        self.held
    }

    /// Adds to `out` the rows of the next leaves that `reader` sees and
    /// `keep` keeps, until `out` holds `rows` rows: false once the leaves
    /// ran out
    pub(crate) fn fill(
        &mut self,
        reader: Reader<'_>,
        out: &mut RowVec,
        rows: usize,
        deadline: Deadline,
        mut keep: impl FnMut(&Row) -> crate::core::Result<bool>,
    ) -> crate::core::Result<bool> {
        let Some(checker) = self.store.visibility_checker.as_ref() else {
            return Ok(false);
        };
        let checker = reader.over(&**checker);
        let txn_id = reader.txn_id;
        let mut take = |id: i64, row: &Row, out: &mut RowVec| {
            if keep(row)? {
                out.push((id, row.clone()));
            }
            Ok(())
        };
        // An untimed scan skips the charge, which costs the row loop its registers
        let timed = !deadline.is_none();
        while out.len() < rows {
            let Some((ids, chains)) = self.leaves.leaf() else {
                return Ok(false);
            };
            if timed {
                deadline.charge(DeadlineSite::StorageRead, ids.len())?;
            }
            let last = &mut self.last;
            let meter = (Deadline::NONE, &mut 0);
            visit_leaf::<_, false>(
                ids,
                chains,
                &checker,
                txn_id,
                last,
                meter,
                &mut |id, row| take(id, row, out),
            )?;
            self.leaves.advance();
        }
        Ok(self.leaves.leaf().is_some())
    }
}

/// The rows of a list of ids as the store held them when a read took its
/// root, whatever commits, seals or truncates after, read in the ids' order
pub(crate) struct HotIds {
    store: Arc<VersionStore>,
    root: crate::common::CowBTree<VersionChainEntry>,
    ids: crate::core::RowIdVec,
    at: usize,
    /// Versions passed in chains since the deadline was last charged
    unpaid: usize,
}

/// The fewest ids of a run [`HotIds::fill`] takes from a walk over the keys
const WALKED_RUN: usize = 256;

/// The most keys a walk passes per id of its run
const WALKED_SPAN: usize = 32;

impl HotIds {
    /// The ids left to read: an upper bound of the rows read
    pub(crate) fn held(&self) -> usize {
        self.ids.len() - self.at
    }

    /// Adds to `out`, normalized to `schema`, the rows of the next ids that
    /// `reader` sees and `keep` keeps, until `out` holds `rows` rows: false
    /// once the ids ran out
    pub(crate) fn fill(
        &mut self,
        reader: Reader<'_>,
        schema: &Schema,
        out: &mut RowVec,
        rows: usize,
        deadline: Deadline,
        mut keep: impl FnMut(&Row) -> crate::core::Result<bool>,
    ) -> crate::core::Result<bool> {
        let Some(checker) = self.store.visibility_checker.as_ref() else {
            return Ok(false);
        };
        let checker = reader.over(&**checker);
        let txn_id = reader.txn_id;
        // Only the root answers: the store's arena holds a row's newest
        // version, which a commit after the root was taken may have changed
        let mut last = (0i64, false);
        // The leaf of the last id looked up: ids near each other share one
        let mut leaf: (&[i64], &[VersionChainEntry]) = (&[], &[]);
        let mut chain_of = |row_id: i64| {
            let held = matches!(leaf.0, [first, .., last] if (*first..=*last).contains(&row_id));
            if !held {
                leaf = self.root.leaf_of(row_id).unwrap_or((&[], &[]));
            }
            let at = leaf.0.binary_search(&row_id).ok()?;
            Some(&leaf.1[at])
        };
        // A long run whose ids lie close together takes its chains from one
        // walk over the root's keys between its least and greatest id, a
        // key walked costing far less than a lookup
        let mut walked: Vec<Option<&VersionChainEntry>> = Vec::new();
        // A run that `keep` thinned reads twice as many ids next
        let mut wanted = 0;
        while out.len() < rows && self.at < self.ids.len() {
            wanted = (rows - out.len()).max(wanted * 2).min(CHARGE_BEAT);
            let run = &self.ids[self.at..self.ids.len().min(self.at + wanted)];
            deadline.charge(DeadlineSite::StorageRead, run.len())?;
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::hot_index_rows_add(run.len());
            let (least, most) = run.iter().fold((i64::MAX, i64::MIN), |(least, most), &id| {
                (least.min(id), most.max(id))
            });
            let span = usize::try_from(most as i128 - least as i128 + 1)
                .ok()
                .filter(|&span| run.len() >= WALKED_RUN && span <= run.len() * WALKED_SPAN);
            walked.clear();
            if let Some(span) = span {
                walked.resize(span, None);
                for (keys, chains) in self.root.range_chunks(least..=most) {
                    for (key, chain) in keys.iter().zip(chains) {
                        walked[(key - least) as usize] = Some(chain);
                    }
                }
            }
            for &row_id in run {
                let chain = match walked.is_empty() {
                    true => chain_of(row_id),
                    false => walked[(row_id - least) as usize],
                };
                let Some(chain) = chain else {
                    continue;
                };
                // Each version a chain passes is charged as well
                let meter = (deadline, &mut self.unpaid);
                let row = match deadline.is_none() {
                    true => seen_row::<_, false>(chain, &checker, txn_id, &mut last, meter)?,
                    false => seen_row::<_, true>(chain, &checker, txn_id, &mut last, meter)?,
                };
                let Some(row) = row else {
                    continue;
                };
                // A row as long as the schema is asked before it is copied
                if row.len() == schema.columns.len() {
                    if keep(row)? {
                        out.push((row_id, row.clone()));
                    }
                    continue;
                }
                let row = crate::storage::mvcc::table::normalize_row_to_schema(row.clone(), schema);
                if keep(&row)? {
                    out.push((row_id, row));
                }
            }
            self.at += run.len();
        }
        Ok(self.at < self.ids.len())
    }
}

/// Who reads the store: the transaction, and the statement view its reads
/// are held to when it has one
#[derive(Clone, Copy)]
pub struct Reader<'a> {
    pub txn_id: i64,
    pub view: Option<&'a StatementView>,
}

impl From<i64> for Reader<'_> {
    fn from(txn_id: i64) -> Self {
        Self { txn_id, view: None }
    }
}

impl<'a> Reader<'a> {
    /// `checker` as this reader sees through it
    #[inline(always)]
    fn over<'c, C: VisibilityChecker + ?Sized>(self, checker: &'c C) -> ReaderChecker<'c, 'a, C> {
        ReaderChecker {
            checker,
            view: self.view,
        }
    }
}

/// How a pass over the arena's heads ended
enum HeadsPass {
    /// Every head the reader sees was visited
    Answered,
    /// The arena holds no rows; the chains may
    Empty,
    /// The heads cannot answer for the reader, or a commit published
    Unheld,
    /// The statement's deadline passed between two strides of heads
    Stopped,
}

/// A checker answering for one reader: through its view when it has one
struct ReaderChecker<'c, 'a, C: ?Sized> {
    checker: &'c C,
    view: Option<&'a StatementView>,
}

impl<C: VisibilityChecker + ?Sized> ReaderChecker<'_, '_, C> {
    #[inline(always)]
    fn is_visible(&self, version_txn_id: i64, viewing_txn_id: i64) -> bool {
        match self.view {
            Some(view) => self
                .checker
                .is_visible_at(version_txn_id, viewing_txn_id, view),
            None => self.checker.is_visible(version_txn_id, viewing_txn_id),
        }
    }

    #[inline(always)]
    fn needs_snapshot_isolation(&self, txn_id: i64) -> bool {
        self.checker.needs_snapshot_isolation(txn_id)
    }
}

/// What a new head keeps of the chain it replaces
#[derive(Clone, Copy, PartialEq, Eq)]
enum KeptHistory {
    /// The replaced head and the history behind it
    Whole,
    /// The first versions of the chain, the replaced head counted: the
    /// last of them is one every open snapshot reaches first
    Prefix(usize),
    /// Nothing: the head is displaced
    Nothing,
}

/// Opaque snapshot of the version store at extraction time, the root the
/// copied heads were read from. Used by `classify_sealed_rows`.
pub struct ExtractionSnapshot {
    inner: crate::common::CowBTree<VersionChainEntry>,
}

#[cfg(test)]
thread_local! {
    /// Entries a seal's classification walked past, and walks it began, on this thread
    static SEAL_WALK_SKIPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static SEAL_WALKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Walks a seal's classification began on this thread
#[cfg(test)]
pub(crate) fn seal_walks() -> usize {
    SEAL_WALKS.with(|w| w.get())
}

/// The value at `key` in an ascending walk, moving the walk past smaller
/// keys and spending a step of `budget` for each; None once it runs out
fn seek<'a, V: 'a>(
    walk: &mut std::iter::Peekable<impl Iterator<Item = (&'a i64, &'a V)>>,
    key: i64,
    budget: &mut usize,
) -> Option<Option<&'a V>> {
    while walk.next_if(|&(&k, _)| k < key).is_some() {
        #[cfg(test)]
        SEAL_WALK_SKIPS.with(|s| s.set(s.get() + 1));
        *budget = budget.checked_sub(1)?;
    }
    Some(walk.next_if(|&(&k, _)| k == key).map(|(_, v)| v))
}

/// What a seal does with each row it extracted, decided under its fence
#[derive(Default)]
pub struct SealOutcome {
    /// Committed head still the extracted version and unclaimed: its copy
    /// gets authority and the row leaves the hot store
    pub moved: Vec<i64>,
    /// A newer head committed, or no hot head is left: its copy never gets
    /// authority and the hot state stays
    pub dead: Vec<i64>,
    /// Claimed by an open transaction, or committed after an open snapshot
    /// began: like a dead copy, and tried again by the next seal
    pub deferred: Vec<i64>,
}

/// Token holding pre-removal snapshot data needed for deferred index cleanup.
/// Created by `remove_moved_rows`, consumed by `remove_sealed_index_entries`.
#[derive(Default)]
pub struct SealedIndexCleanup {
    /// Row IDs that were removed from the version store.
    pub removed_ids: Vec<i64>,
}

/// A seal's hot indexes, each with its removal buffers when it has them,
/// and what the ones without take their keys through, made before the fence
pub struct SealIndexCleaners {
    indexes: Vec<(
        Arc<dyn Index>,
        Option<crate::storage::traits::RemovalBuffers>,
    )>,
    /// Each sealed row's position in the rows the seal passes; empty when
    /// every index removes by id
    positions: I64Map<usize>,
}

/// Held for a table from the first index update of a commit until the
/// commit is visible or undone; see VersionStore::begin_publish
pub struct PublishGuard {
    store: Arc<VersionStore>,
}

impl Drop for PublishGuard {
    fn drop(&mut self) {
        self.store.publish_epoch.fetch_add(1, Ordering::SeqCst);
        self.store.publishing.fetch_sub(1, Ordering::SeqCst);
    }
}

/// New commits held off a table while an index is built on it; see
/// VersionStore::hold_commits_for_index
pub struct IndexBuildHold<'a>(&'a VersionStore);

impl Drop for IndexBuildHold<'_> {
    fn drop(&mut self) {
        self.0.index_build.store(false, Ordering::SeqCst);
    }
}

/// A table closed for a change of a column's definition, opened again when
/// this goes, whether the change completed or not
pub struct ColumnClosure {
    store: Arc<VersionStore>,
    reopen: bool,
}

impl ColumnClosure {
    /// Closes `store`; the caller then waits for what was counted before
    pub fn close(store: Arc<VersionStore>) -> Self {
        store.close_for_column_change();
        Self {
            store,
            reopen: true,
        }
    }

    pub fn store(&self) -> &VersionStore {
        &self.store
    }

    /// Leaves the table closed until the database reopens: a change whose
    /// outcome is durable, or may be, and could not complete
    pub fn keep_closed(mut self) {
        self.reopen = false;
    }
}

impl Drop for ColumnClosure {
    fn drop(&mut self) {
        if self.reopen {
            self.store.open_after_column_change();
        }
    }
}

/// A GC pass, counted as `PublishGuard` counts a commit; see
/// VersionStore::admit_gc. A pass that removed no row publishes nothing
pub struct GcAdmission<'a> {
    store: &'a VersionStore,
    removed: bool,
}

impl Drop for GcAdmission<'_> {
    fn drop(&mut self) {
        if self.removed {
            self.store.publish_epoch.fetch_add(1, Ordering::SeqCst);
        }
        self.store.publishing.fetch_sub(1, Ordering::SeqCst);
    }
}

/// What a committing transaction holds while it publishes: a guard per
/// table it writes, and the tables' stores so their index updates can be
/// undone if the commit fails after they were applied. Four tables fit
/// inline; past that the vectors grow as a Vec would
#[derive(Default)]
pub struct PublishHold {
    guards: SmallVec<[PublishGuard; 4]>,
    stores: SmallVec<[Arc<TxnTableStore>; 4]>,
    /// An index was being built on a table as the commit was counted on it
    building: bool,
}

impl PublishHold {
    pub fn add(
        &mut self,
        version_store: &Arc<VersionStore>,
        txn_store: Arc<TxnTableStore>,
        commit_seq: i64,
    ) {
        self.guards.push(version_store.begin_publish(commit_seq));
        // Read after the count: a build raises its flag before it reads
        // the count, so one of the two sees the other
        self.building |= version_store.index_build.load(Ordering::SeqCst);
        self.stores.push(txn_store);
    }

    /// Keeps a store that publishes nothing and holds rows the transaction
    /// matched and left as they are: their claims go when the commit is
    /// visible or undone, not when the commit drops the store
    pub fn hold_claims(&mut self, txn_store: Arc<TxnTableStore>) {
        self.stores.push(txn_store);
    }

    /// Waits, counted on none of its tables, while an index is built on
    /// any of them: the build waits for its table's count to reach zero,
    /// and the commit, counted again once none is built, reads the indexes
    /// with the new ones among them. Called with no lock held
    pub fn wait_for_index_builds(&self) {
        if self.building {
            self.step_out_for_index_builds();
        }
    }

    #[inline]
    fn building(&self) -> bool {
        (self.guards.iter()).any(|guard| guard.store.index_build.load(Ordering::SeqCst))
    }

    #[cold]
    #[inline(never)]
    fn step_out_for_index_builds(&self) {
        while self.building() {
            for guard in &self.guards {
                guard.store.publishing.fetch_sub(1, Ordering::SeqCst);
            }
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::commit_waiting_for_index();
            // Single-threaded: no build runs beside a commit
            #[cfg(not(target_arch = "wasm32"))]
            while self.building() {
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
            for guard in &self.guards {
                guard.store.publishing.fetch_add(1, Ordering::SeqCst);
            }
        }
    }

    /// True when a table this commit wrote holds `max_rows` committed hot
    /// rows or `max_bytes` hot bytes or more (0 = no limit); asked once the
    /// commit is visible, so the seal it requests can extract the rows
    pub fn any_table_at(&self, max_rows: usize, max_bytes: usize) -> bool {
        self.stores.iter().any(|store| {
            let s = store.read();
            let parent = &s.parent_store;
            (max_rows > 0 && parent.committed_row_count() >= max_rows)
                || (max_bytes > 0 && parent.hot_bytes() >= max_bytes)
        })
    }

    /// Takes back what a commit applied before it failed: the index
    /// updates and the versions, so the store and its indexes describe the
    /// rows that stayed visible; and releases the rows the transaction
    /// claimed, whatever handles to its stores are still held
    pub fn undo_publication(&self) {
        for store in &self.stores {
            store.read().undo_publication();
        }
    }

    /// The commit is visible: nothing of it will be taken back, so what
    /// each store kept for the undo goes
    pub fn release_publication(&self) {
        for store in &self.stores {
            store.read().release_applied();
        }
    }
}

/// One index call a single-row commit has made: index position, whether it
/// was an add, and the key it was made with
type CompletedIndexOp = (usize, bool, SmallVec<[Value; 2]>);

/// The index entries a commit added and removed for one index, kept until
/// the commit is visible or undone. The single-row form carries the key
/// the index call was made with, so recording it allocates nothing.
enum IndexUndo {
    Row {
        index: Arc<dyn Index>,
        row_id: i64,
        values: SmallVec<[Value; 2]>,
        is_add: bool,
    },
    Batch {
        index: Arc<dyn Index>,
        added: Vec<(i64, Vec<Value>)>,
        removed: Option<RemoveList>,
        /// The places in `removed` of keys the index never held, as runs:
        /// the undo puts back only what the commit took out
        unheld: Vec<std::ops::Range<usize>>,
    },
}

/// The removals in `list` but the places in `unheld`, runs in order
fn held_removals<'a>(
    list: &'a [(i64, Vec<Value>)],
    unheld: &[std::ops::Range<usize>],
) -> Vec<(i64, &'a [Value])> {
    let unheld_len: usize = unheld.iter().map(|run| run.len()).sum();
    let mut held = Vec::with_capacity(list.len() - unheld_len);
    let mut from = 0;
    for run in unheld
        .iter()
        .chain(std::iter::once(&(list.len()..list.len())))
    {
        held.extend(
            (list[from..run.start].iter()).map(|(row_id, values)| (*row_id, values.as_slice())),
        );
        from = run.end;
    }
    held
}

/// Takes back a commit's index updates, in reverse; a key it took out goes
/// back to its row as `restore_removed_key` puts it
fn undo_index_entries(store: &VersionStore, undo: &[IndexUndo], removals: Option<&Removals>) {
    for entry in undo.iter().rev() {
        match entry {
            IndexUndo::Row {
                index,
                row_id,
                values,
                is_add: true,
            } => {
                let _ = index.remove(values, *row_id, *row_id);
            }
            IndexUndo::Row {
                index,
                row_id,
                values,
                is_add: false,
            } => store.restore_removed_key(&**index, values, *row_id, removals),
            IndexUndo::Batch {
                index,
                added,
                removed,
                unheld,
            } => {
                if !added.is_empty() {
                    let batch: Vec<(i64, &[Value])> = added
                        .iter()
                        .map(|(row_id, values)| (*row_id, values.as_slice()))
                        .collect();
                    let _ = index.remove_batch_slice(&batch);
                }
                if let Some(removed) = removed.as_ref() {
                    let batch = held_removals(removed, unheld);
                    store.restore_removed_keys(&**index, &batch, removals);
                }
            }
        }
    }
}

/// What a store dropped before its transaction ended had published: the
/// records its commit kept for an undo. The registry holds them until the
/// transaction commits, which lets them go, or rolls back, which takes the
/// publication back
pub struct ParkedPublication {
    store: Arc<VersionStore>,
    txn_id: i64,
    applied: SmallVec<[Applied; 2]>,
    index_undo: SmallVec<[IndexUndo; 2]>,
    removals: Option<Arc<Removals>>,
}

impl ParkedPublication {
    /// The transaction rolled back: its index updates in reverse, then its
    /// versions, as a failed commit's undo takes them back
    pub(crate) fn undo(self) {
        undo_index_entries(&self.store, &self.index_undo, self.removals.as_deref());
        self.release();
        for entry in self.applied.iter().rev() {
            self.store.unpublish_version(entry, self.txn_id);
        }
    }

    /// Whether this publication left versions or index updates in its store
    pub(crate) fn changed(&self) -> bool {
        !(self.applied.is_empty() && self.index_undo.is_empty() && self.removals.is_none())
    }

    /// The id of the store this publication was made in
    pub(crate) fn store_id(&self) -> u64 {
        self.store.store_id
    }

    /// The published removals end: after an undo the keys are back, after
    /// a commit the removals are its own
    pub(crate) fn release(&self) {
        if let Some(removals) = &self.removals {
            self.store.end_removals(removals);
        }
    }
}

/// The batch path's remove list for one index, shared by its undo and the
/// removal history
type RemoveList = Arc<Vec<(i64, Vec<Value>)>>;

/// Bytes of ended removals a store keeps for older views
const REMOVAL_HISTORY_BYTES: usize = 1 << 20;

/// How long a failed commit's put-back waits for an entry holding its key
/// to leave
const RESTORE_WAIT: std::time::Duration = std::time::Duration::from_secs(2);

/// Removed entries an index probe under a view reads back at most; past
/// it the probe declines and the statement scans
const REMOVAL_PROBE_CAP: usize = 256;

/// The keys one commit takes out of the hot indexes, published before the
/// first goes: a view that does not see the commit finds its rows by them
pub struct Removals {
    seq: i64,
    entries: usize,
    bytes: usize,
    lists: SmallVec<[(u64, RemovedKeys); 2]>,
    /// The places of the keys by their index and hash, built by the first
    /// unique check that looks a key up in a record past `HASHED_REMOVALS`
    by_key: std::sync::OnceLock<RemovalsByKey>,
}

/// Each removed key's place, its list and its position there, by the
/// key's index and the key's hash
type RemovalsByKey = ahash::AHashMap<(u64, u64), SmallVec<[(u32, u32); 1]>>;

/// Removals past which a key check hashes the record once, not scan it
const HASHED_REMOVALS: usize = 64;

/// The hash a removed key is found by in `RemovalsByKey`
fn removed_key_hash(key: &[Value]) -> u64 {
    ahash::RandomState::with_seeds(1, 2, 3, 4).hash_one(key)
}

enum RemovedKeys {
    Row(i64, SmallVec<[Value; 2]>),
    /// A batch's list and the runs of it the index never held
    Batch(RemoveList, Box<[std::ops::Range<usize>]>),
}

/// Whether the index held the entry at `position` of a batch whose
/// never-held runs are `unheld`
fn is_held(unheld: &[std::ops::Range<usize>], position: usize) -> bool {
    !unheld.iter().any(|run| run.contains(&position))
}

/// How the removal history names an index's keys
enum HistoryName {
    /// By the identity the store keeps across a rename
    Named(u64),
    /// Not at all: no probe reads these keys back (HNSW)
    Unread,
    /// It cannot: the index has no identity yet
    Unnamed,
}

/// What `key` holds in memory: 16 bytes a value, the heap of a long text
/// or of an extension value (JSON, vectors), and the spilled storage of
/// `capacity` values
fn key_bytes(key: &[Value], capacity: usize) -> usize {
    let heap: usize = key
        .iter()
        .map(|value| match value {
            Value::Text(text) if text.is_heap() => text.len(),
            Value::Extension(payload) => payload.len(),
            _ => 0,
        })
        .sum();
    capacity * std::mem::size_of::<Value>() + heap
}

impl Removals {
    pub(crate) fn new(seq: i64) -> Self {
        Self {
            seq,
            entries: 0,
            bytes: std::mem::size_of::<Self>(),
            lists: SmallVec::new(),
            by_key: std::sync::OnceLock::new(),
        }
    }

    /// The row the commit took `key` of the index `identity` from, if it did:
    /// a row the index never held, which a batch names too, holds no key
    fn row_of_key(&self, identity: u64, key: &[Value]) -> Option<i64> {
        let at = |list: usize, position: usize| -> (i64, &[Value]) {
            match &self.lists[list].1 {
                RemovedKeys::Row(row_id, key) => (*row_id, key),
                RemovedKeys::Batch(batch, _) => (batch[position].0, &batch[position].1),
            }
        };
        if self.entries <= HASHED_REMOVALS {
            return (self.lists.iter())
                .filter(|(list_identity, _)| *list_identity == identity)
                .find_map(|(_, keys)| match keys {
                    RemovedKeys::Row(row_id, removed) => (removed[..] == *key).then_some(*row_id),
                    RemovedKeys::Batch(batch, unheld) => (batch.iter().enumerate())
                        .find(|(position, (_, removed))| {
                            removed[..] == *key && is_held(unheld, *position)
                        })
                        .map(|(_, (row_id, _))| *row_id),
                });
        }
        let by_key = self.by_key.get_or_init(|| {
            let mut by_key = RemovalsByKey::default();
            for (list, (identity, keys)) in self.lists.iter().enumerate() {
                let mut place = |position: usize, key: &[Value]| {
                    (by_key
                        .entry((*identity, removed_key_hash(key)))
                        .or_default())
                    .push((list as u32, position as u32));
                };
                match keys {
                    RemovedKeys::Row(_, key) => place(0, key),
                    RemovedKeys::Batch(batch, unheld) => {
                        // The runs are in order: one walk passes them
                        let mut runs = unheld.iter().peekable();
                        for (position, (_, key)) in batch.iter().enumerate() {
                            while runs.next_if(|run| run.end <= position).is_some() {}
                            if !runs.peek().is_some_and(|run| run.contains(&position)) {
                                place(position, key);
                            }
                        }
                    }
                }
            }
            by_key
        });
        let places = by_key.get(&(identity, removed_key_hash(key)))?;
        places.iter().find_map(|&(list, position)| {
            let (row_id, removed) = at(list as usize, position as usize);
            (removed == key).then_some(row_id)
        })
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.entries == 0
    }

    fn push_row(&mut self, identity: u64, row_id: i64, key: SmallVec<[Value; 2]>) {
        let spilled = if key.spilled() { key.capacity() } else { 0 };
        self.bytes += std::mem::size_of::<(u64, RemovedKeys)>() + key_bytes(&key, spilled);
        self.entries += 1;
        self.lists.push((identity, RemovedKeys::Row(row_id, key)));
    }

    fn push_batch(&mut self, identity: u64, list: RemoveList, unheld: &[std::ops::Range<usize>]) {
        let entry = std::mem::size_of::<(i64, Vec<Value>)>();
        self.bytes += std::mem::size_of::<(u64, RemovedKeys)>()
            + list.capacity() * entry
            + std::mem::size_of_val(unheld)
            + list
                .iter()
                .map(|(_, key)| key_bytes(key, key.capacity()))
                .sum::<usize>();
        self.entries += list.len();
        let unheld = unheld.into();
        self.lists
            .push((identity, RemovedKeys::Batch(list, unheld)));
    }

    /// Hands `found` the row ids whose key in the index `identity`
    /// satisfies `matches`
    pub(crate) fn each_matching(
        &self,
        identity: u64,
        matches: &dyn Fn(&[Value]) -> bool,
        found: &mut dyn FnMut(i64),
    ) {
        for (list_identity, keys) in &self.lists {
            if *list_identity != identity {
                continue;
            }
            match keys {
                RemovedKeys::Row(row_id, key) => {
                    if matches(key) {
                        found(*row_id);
                    }
                }
                RemovedKeys::Batch(list, _) => {
                    for (row_id, key) in list.iter() {
                        if matches(key) {
                            found(*row_id);
                        }
                    }
                }
            }
        }
    }
}

/// An index of a store and its definition's identity: the LSN of the WAL
/// record that created it, None until the catalog issues it. A side file
/// column is served only while it matches; the removal history names keys by it
pub(crate) struct IndexEntry {
    pub(crate) index: Arc<dyn Index>,
    identity: Option<u64>,
}

/// A store's indexes and, at the same positions, their identities
type IndexesWithIdentities = (SmallVec<[Arc<dyn Index>; 4]>, SmallVec<[Option<u64>; 4]>);

impl IndexEntry {
    fn new(index: Arc<dyn Index>) -> Self {
        Self {
            index,
            identity: None,
        }
    }
}

/// The removals of the commits publishing on a store, and of those that
/// ended, kept within a byte budget for the views that do not see them
struct RemovalHistory {
    publishing: SmallVec<[Arc<Removals>; 2]>,
    /// Each ended record with the sequence current when it ended and the
    /// entries appended up to and with it
    ended: std::collections::VecDeque<(i64, u64, Arc<Removals>)>,
    appended: u64,
    bytes: usize,
    /// The largest stamp of a record dropped for the budget
    evicted_stamp: i64,
}

impl Default for RemovalHistory {
    fn default() -> Self {
        Self {
            publishing: SmallVec::new(),
            ended: std::collections::VecDeque::new(),
            appended: 0,
            bytes: 0,
            evicted_stamp: i64::MIN,
        }
    }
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
    /// Raised while an index is filled and added: a commit that would begin
    /// publishing waits for it to fall; see `hold_commits_for_index`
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

/// The table instance and row layout a column position was resolved for:
/// valid only while both are still what the rows are held in
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayoutToken {
    store: u64,
    layout: u64,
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

/// An odd layout is a table closed for a column change: its rows may be
/// read under the schema of that layout, and nothing is written under it
fn is_closed(layout: u64) -> bool {
    layout % 2 == 1
}

/// The dimension and graph parameters of the HNSW index `meta` describes,
/// the dimension from its column in `schema`; None when it has none
fn hnsw_parameters(
    meta: &crate::storage::mvcc::persistence::IndexMetadata,
    schema: &Schema,
) -> Option<(usize, usize, usize, usize)> {
    let dims = schema
        .find_column(meta.column_names.first()?)
        .map(|(_, col)| col.vector_dimensions as usize)
        .unwrap_or(0);
    if dims == 0 {
        return None;
    }
    let m = meta
        .hnsw_m
        .map(|v| v as usize)
        .unwrap_or_else(|| crate::storage::index::default_m_for_dims(dims));
    let ef_construction = meta
        .hnsw_ef_construction
        .map(|v| v as usize)
        .unwrap_or_else(|| crate::storage::index::default_ef_construction(m));
    let ef_search = meta
        .hnsw_ef_search
        .map(|v| v as usize)
        .unwrap_or_else(|| crate::storage::index::default_ef_search(m));
    Some((dims, m, ef_construction, ef_search))
}

fn lay_out_values(
    values: &[Value],
    width: usize,
    cut: Option<usize>,
    schema: &Schema,
) -> Option<CompactArc<[Value]>> {
    if values.len() < width {
        let mut moved = Vec::with_capacity(width);
        moved.extend_from_slice(values);
        let absent = schema.columns[values.len()..].iter();
        moved.extend(absent.map(super::table::absent_cell));
        return Some(CompactArc::from(moved));
    }
    match cut {
        Some(at) if values.len() > width && at < values.len() => {
            let mut moved = Vec::with_capacity(width);
            moved.extend_from_slice(&values[..at]);
            moved.extend_from_slice(&values[at + 1..]);
            Some(CompactArc::from(moved))
        }
        _ => None,
    }
}

/// A column type change's cast of the hot rows and of the indexes over the
/// column, built aside from the store while the table is closed and
/// published at once by `publish_cast`
pub struct HotCast {
    schema: CompactArc<Schema>,
    heads: Vec<CastHead>,
    arena: Vec<(usize, CompactArc<[Value]>)>,
    indexes: Vec<(String, Arc<dyn Index>)>,
}

/// A row's newest committed version in the new type, with its history
/// behind it when any of that changed
struct CastHead {
    row_id: i64,
    data: Row,
    deleted: bool,
    changed: bool,
    history: Option<Arc<VersionChainEntry>>,
}

impl HotCast {
    /// A cast that publishes `schema` and leaves every row as it is, for a
    /// change no row's value or validity depends on
    pub fn of_schema(schema: CompactArc<Schema>) -> Self {
        Self {
            schema,
            heads: Vec::new(),
            arena: Vec::new(),
            indexes: Vec::new(),
        }
    }

    /// The rows the hot store holds live, in the new type
    pub fn live_rows(&self) -> impl Iterator<Item = (i64, &Row)> {
        self.heads
            .iter()
            .filter(|head| !head.deleted)
            .map(|head| (head.row_id, &head.data))
    }

    /// Whether the hot store holds a version of `row_id`, live or deleted,
    /// which hides the row's sealed copies
    pub fn holds(&self, row_id: i64) -> bool {
        self.heads
            .binary_search_by_key(&row_id, |head| head.row_id)
            .is_ok()
    }

    /// The new index objects, each taking the place of the one of its name
    pub fn indexes(&self) -> &[(String, Arc<dyn Index>)] {
        &self.indexes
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

    /// What a new head keeps of `existing`'s chain. Past the history limit
    /// the chain goes, except what a snapshot or view still reads: cut below
    /// a version the maintenance limit sees within the first `limit`
    /// versions, since every reader walking from the head stops there;
    /// kept whole when the oldest reader reads further back. Both walks
    /// stop at the limit, so a write does not traverse a long chain. A cut
    /// raises the history mark to the oldest version kept, `head_stamp`
    /// being the new head's
    fn history_kept(&self, existing: &VersionChainEntry, head_stamp: i64) -> KeptHistory {
        let limit = self.max_version_history;
        // An unstamped head has not committed: every point until it does reads below it
        if limit == 0 || head_stamp == UNSTAMPED || !chain_reaches(existing, limit) {
            return KeptHistory::Whole;
        }
        let Some(checker) = self.visibility_checker.as_ref() else {
            self.raise_history_mark(head_stamp);
            return KeptHistory::Nothing;
        };
        // The writer holds the row, so every version of the chain is complete
        let Some(bound) = checker.history_limit() else {
            self.raise_history_mark(head_stamp);
            return KeptHistory::Nothing;
        };
        let mut walked: SmallVec<[&VersionChainEntry; 16]> = SmallVec::new();
        let mut current = Some(existing);
        while let Some(node) = current {
            if walked.len() == limit {
                break;
            }
            walked.push(node);
            current = node.prev.as_deref();
        }
        let sees =
            |node: &VersionChainEntry| checker.is_committed_before(node.version.txn_id, bound - 1);
        // Any version it sees will do: the cut keeps every version above it
        let (mut low, mut high) = (0, walked.len() - 1);
        if !sees(walked[high]) {
            return KeptHistory::Whole;
        }
        while low < high {
            let mid = (low + high) / 2;
            if sees(walked[mid]) {
                high = mid;
            } else {
                low = mid + 1;
            }
        }
        if chain_reaches(walked[high], 2) {
            self.raise_history_mark(walked[high].version.create_time);
        }
        KeptHistory::Prefix(high + 1)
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

    /// This store's number, distinct from every other store's
    pub(crate) fn store_id(&self) -> u64 {
        self.store_id
    }

    #[inline]
    fn snapshot_versions(&self) -> crate::common::CowBTree<VersionChainEntry> {
        let versions = self.versions.read().clone();
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::test_failpoints::version_root_captured();
        versions
    }

    /// Returns the schema (cheap CompactArc clone)
    pub fn schema(&self) -> CompactArc<Schema> {
        self.schema.read().clone()
    }

    /// The schema and the rows' layout that goes with it, read together:
    /// a column change moves the layout while it holds the schema
    pub fn schema_and_layout(&self) -> (CompactArc<Schema>, u64) {
        let schema = self.schema.read();
        (schema.clone(), self.layout.load(Ordering::Acquire))
    }

    /// Returns a mutable reference to the schema (for modifications)
    /// Callers must use CompactArc::make_mut() to get &mut Schema
    pub fn schema_mut(&self) -> parking_lot::RwLockWriteGuard<'_, CompactArc<Schema>> {
        self.schema.write()
    }

    /// The layout the rows are held in, moved by every column added or dropped
    pub fn layout(&self) -> u64 {
        self.layout.load(Ordering::Acquire)
    }

    /// The schema and the token its positions are valid against, read together
    pub fn schema_and_token(&self) -> (CompactArc<Schema>, LayoutToken) {
        let (schema, layout) = self.schema_and_layout();
        (schema, self.token_for(layout))
    }

    /// The token for `layout` of this store
    pub fn token_for(&self, layout: u64) -> LayoutToken {
        LayoutToken {
            store: self.store_id,
            layout,
        }
    }

    /// Positions resolved under `token` read this store's rows only while
    /// the store is open and its rows are still in that layout
    pub fn check_token(&self, token: LayoutToken) -> Result<(), Error> {
        if self.closed.load(Ordering::Acquire)
            || is_closed(token.layout)
            || token != self.token_for(self.layout())
        {
            return Err(Error::SchemaChanged {
                table: self.table_name.to_string(),
            });
        }
        Ok(())
    }

    /// Drops `name` with no record and no cold rows to follow, as a
    /// table handle does: close, rebind, publish and open back to back
    pub fn drop_column_at_once(&self, name: &str) -> Result<(), Error> {
        let without = self.close_for_drop(name)?;
        self.rebind_indexes_for_drop();
        self.publish_drop(without);
        self.open_after_drop();
        Ok(())
    }

    /// Adds `column` to the schema and closes the table: the rows follow at
    /// `lay_out_rows`, which opens it, once the change is durable; a change
    /// that fails to record reopens at `reopen_after_refused_add`
    pub fn add_column(&self, column: crate::core::SchemaColumn) -> Result<(), Error> {
        let _history = self.begin_history_event();
        let mut schema = self.schema.write();
        CompactArc::make_mut(&mut *schema).add_column(column)?;
        self.layout.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    /// Opens the table again under `schema` after an added column whose
    /// record the log refused; the rows were never laid out for it
    pub fn reopen_after_refused_add(&self, schema: CompactArc<Schema>) {
        let mut current = self.schema.write();
        *current = schema;
        self.layout.fetch_add(1, Ordering::AcqRel);
    }

    /// Closes the table to drop `name`: the drop is checked on a copy of the
    /// schema, which comes back without the column for `publish_drop`, and
    /// the column's position is noted. The schema and the rows stay as they
    /// are, and nothing is written, until the drop is published
    pub fn close_for_drop(&self, name: &str) -> Result<CompactArc<Schema>, Error> {
        let schema = self.schema.write();
        let at = schema
            .get_column_index(name)
            .ok_or_else(|| Error::ColumnNotFound(name.to_string()))?;
        let mut without = Schema::clone(&schema);
        without.remove_column(name)?;
        *self.pending_cut.lock() = Some(at);
        self.layout.fetch_add(1, Ordering::AcqRel);
        Ok(CompactArc::new(without))
    }

    /// Opens the table again after a drop whose record the log refused
    pub fn reopen_after_refused_drop(&self) {
        let _schema = self.schema.write();
        *self.pending_cut.lock() = None;
        self.layout.fetch_add(1, Ordering::AcqRel);
    }

    /// Takes out the indexes over the column a drop removes and binds the
    /// indexes after it one position down, each keeping its data and
    /// identity, as the key holds are. A reader that trusts an index's order
    /// stands down across the swap, as across a commit's publication
    pub fn rebind_indexes_for_drop(&self) {
        let Some(at) = *self.pending_cut.lock() else {
            return;
        };
        self.key_holds.drop_column(at);
        let at = at as i32;
        let current: Vec<(String, Arc<dyn Index>)> = self
            .indexes
            .read()
            .iter()
            .map(|(name, entry)| (name.clone(), Arc::clone(&entry.index)))
            .collect();
        let mut removed = Vec::new();
        let mut rebound = Vec::new();
        for (name, index) in current {
            let ids = index.column_ids();
            if ids.contains(&at) {
                removed.push(name);
            } else if ids.iter().any(|&id| id > at) {
                let moved: Vec<i32> = ids
                    .iter()
                    .map(|&id| if id > at { id - 1 } else { id })
                    .collect();
                rebound.push((name, index.rebound(index.column_names(), &moved)));
            }
        }
        if removed.is_empty() && rebound.is_empty() {
            return;
        }
        // The removal history keeps no rebinding but a rename's
        self.note_index_removal();
        self.publishing.fetch_add(1, Ordering::SeqCst);
        let taken: Vec<IndexEntry> = {
            let mut indexes = self.indexes.write();
            let taken = removed
                .iter()
                .filter_map(|name| indexes.remove(name))
                .collect();
            for (name, index) in rebound {
                match indexes.get_mut(&name) {
                    Some(entry) => entry.index = index,
                    None => {
                        indexes.insert(name, IndexEntry::new(index));
                    }
                }
            }
            self.note_unique_set(&indexes);
            taken
        };
        self.publish_epoch.fetch_add(1, Ordering::SeqCst);
        self.index_epoch.fetch_add(2, Ordering::SeqCst);
        self.publishing.fetch_sub(1, Ordering::SeqCst);
        drop(taken);
    }

    /// Publishes a drop `close_for_drop` prepared to the hot rows: the rows
    /// lose the column's cells and the schema the column under the one
    /// versions lock, and the table stays closed for the cold mappings to
    /// follow. The layout moves on, so no layout stands for two schemas
    pub fn publish_drop(&self, without: CompactArc<Schema>) {
        let _history = self.begin_history_event();
        let width = without.columns.len();
        let cut = self.pending_cut.lock().take();
        let padded = CompactArc::clone(&without);
        self.relayout_rows(
            &|values| lay_out_values(values, width, cut, &padded),
            || {
                *self.schema.write() = without;
                self.layout.fetch_add(2, Ordering::AcqRel);
            },
        );
    }

    /// Opens the table once its schema, hot rows, index bindings and cold
    /// mappings agree again
    pub fn open_after_drop(&self) {
        let _schema = self.schema.write();
        self.layout.fetch_add(1, Ordering::AcqRel);
    }

    /// Moves every row to the schema's layout: a row narrower than the
    /// schema takes the missing columns' defaults, or NULL; a row wider
    /// loses the cell of the column last dropped. A row is read by
    /// position, so the rows take the layout here rather than each read
    /// knowing the layout a row was written under
    pub fn lay_out_rows(&self) {
        let schema = self.schema();
        let width = schema.columns.len();
        let cut = self.pending_cut.lock().take();
        debug_assert!(is_closed(self.layout()), "rows laid out on an open table");
        // The layout opens with the rows, under the versions lock
        self.relayout_rows(
            &|values| lay_out_values(values, width, cut, &schema),
            || {
                self.layout.fetch_add(1, Ordering::AcqRel);
            },
        );
    }

    /// Rewrites every row `relayout` returns a new layout for: the heads
    /// in the arena and the history behind them, under the one versions
    /// lock. `published` runs under that lock once the heads are moved
    fn relayout_rows(&self, relayout: Relayout<'_>, published: impl FnOnce()) {
        let mut versions = self.versions.write();
        self.arena.relayout(relayout);
        published();
        let row_ids: Vec<i64> = versions.keys().collect();
        for row_id in row_ids {
            let Some(entry) = versions.get_mut(row_id) else {
                continue;
            };
            let head = entry
                .arena_idx
                .and_then(|idx| self.arena.get_arc(idx.get() as usize - 1))
                .or_else(|| relayout(entry.version.data.as_slice()));
            if let Some(head) = head {
                entry.version.data = Row::from_arc(head);
            }
            if let Some(prev) = &entry.prev
                && let Some(moved) = relayout_history(prev, relayout)
            {
                entry.prev = Some(moved);
            }
        }
    }

    /// The newest committed version of every row as it stands, nothing
    /// cast, for a check that reads them with the volumes
    pub fn current_heads(&self) -> HotCast {
        let versions = self.versions.read().clone();
        let heads = versions
            .iter()
            .map(|(&row_id, entry)| CastHead {
                row_id,
                data: entry.version.data.clone(),
                deleted: entry.version.is_deleted(),
                changed: false,
                history: None,
            })
            .collect();
        HotCast {
            schema: self.schema(),
            heads,
            arena: Vec::new(),
            indexes: Vec::new(),
        }
    }

    /// The first live row that gives a TIMESTAMP column a time no table
    /// stores, with the column, the type the row holds the value in and the
    /// time: one a log or a backup of an older build held
    pub fn unstored_timestamp(
        &self,
    ) -> Option<(i64, usize, DataType, chrono::DateTime<chrono::Utc>)> {
        let schema = self.schema();
        let stamps: Vec<usize> = (0..schema.columns.len())
            .filter(|&at| schema.columns[at].data_type == DataType::Timestamp)
            .collect();
        if stamps.is_empty() {
            return None;
        }
        let versions = self.versions.read();
        let live = versions.iter().filter(|(_, e)| !e.version.is_deleted());
        for (&row_id, entry) in live {
            for &at in &stamps {
                // A row written before the column was added reads its default, holding nothing
                let absent;
                let (value, held) = match entry.version.data.get(at) {
                    Some(value) => (value, value.data_type()),
                    None => {
                        absent = super::table::absent_cell(&schema.columns[at]);
                        (&absent, DataType::Null)
                    }
                };
                if let Some(t) = crate::core::value::unstored_timestamp(value) {
                    return Some((row_id, at, held, t));
                }
            }
        }
        None
    }

    /// Casts column `column` of every retained version to its type in
    /// `schema`, with the new objects of the indexes over it, aside from the
    /// store, the indexes only when `retyped`. The table is closed, so
    /// nothing changes until `publish_cast`. A unique index the cast rows
    /// do not fit refuses the change. `leap_seconds` is
    /// `Value::coerce_to_type_logged`'s
    pub fn prepare_cast(
        &self,
        column: usize,
        schema: CompactArc<Schema>,
        retyped: bool,
        leap_seconds: bool,
    ) -> Result<HotCast, Error> {
        debug_assert!(is_closed(self.layout()), "cast prepared on an open table");
        let target = schema.columns[column].data_type;
        let cast_as = |values: &[Value], hidden: bool| -> Option<CompactArc<[Value]>> {
            let value = values.get(column)?;
            if value.data_type() == target {
                return None;
            }
            let mut moved = values.to_vec();
            moved[column] = match value.coerce_to_type_logged(target, leap_seconds) {
                // A version no current row reads takes NULL, as its sealed copy does
                Value::Timestamp(t) if hidden && !crate::core::value::timestamp_fits(&t) => {
                    Value::Null(target)
                }
                cast => cast,
            };
            Some(CompactArc::from(moved))
        };
        let hide = |values: &[Value]| cast_as(values, true);
        let versions = self.versions.read().clone();
        let mut heads = Vec::with_capacity(versions.len());
        let mut slots = Vec::new();
        {
            let arena = self.arena.read_guard();
            for (&row_id, entry) in versions.iter() {
                let deleted = entry.version.is_deleted();
                let in_arena = unpack_arena_idx(entry.arena_idx)
                    .filter(|&idx| arena.meta().get(idx).is_some_and(|meta| meta.txn_id != 0));
                let moved = match in_arena {
                    Some(idx) => {
                        let moved = cast_as(&arena.data()[idx], deleted);
                        if let Some(moved) = &moved {
                            slots.push((idx, CompactArc::clone(moved)));
                        }
                        moved
                    }
                    None => cast_as(entry.version.data.as_slice(), deleted),
                };
                let history = entry
                    .prev
                    .as_ref()
                    .and_then(|prev| relayout_history(prev, &hide));
                heads.push(CastHead {
                    row_id,
                    changed: moved.is_some() || history.is_some(),
                    data: moved
                        .map(Row::from_arc)
                        .unwrap_or_else(|| entry.version.data.clone()),
                    deleted,
                    history,
                });
            }
        }
        let mut indexes = Vec::new();
        for index in self.get_all_indexes() {
            if !retyped || !index.column_ids().contains(&(column as i32)) {
                continue;
            }
            let meta = crate::storage::mvcc::persistence::IndexMetadata {
                name: index.name().to_string(),
                table_name: self.table_name.to_string(),
                column_names: index.column_names().to_vec(),
                column_ids: index.column_ids().to_vec(),
                data_types: index
                    .column_ids()
                    .iter()
                    .zip(index.data_types())
                    .map(|(&id, &data_type)| {
                        if id == column as i32 {
                            target
                        } else {
                            data_type
                        }
                    })
                    .collect(),
                is_unique: index.is_unique(),
                index_type: index.index_type(),
                hnsw_m: index.hnsw_m(),
                hnsw_ef_construction: index.hnsw_ef_construction(),
                hnsw_ef_search: index.default_ef_search().map(|v| v as u16),
                hnsw_distance_metric: index.hnsw_distance_metric(),
                identity: self.index_identity(index.name()),
            };
            let rebuilt = self
                .index_object(&meta, &schema, heads.len())
                .ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "index '{}' cannot hold column '{}' as {:?}",
                        meta.name, schema.columns[column].name, target
                    ))
                })?;
            let ids: Vec<usize> = meta.column_ids.iter().map(|&id| id as usize).collect();
            let entries: Vec<(i64, Vec<Value>)> = heads
                .iter()
                .filter(|head| !head.deleted)
                .map(|head| {
                    let values = ids
                        .iter()
                        .map(|&id| head.data.get(id).cloned().unwrap_or(Value::Null(target)))
                        .collect();
                    (head.row_id, values)
                })
                .collect();
            let refs: Vec<(i64, &[Value])> = entries
                .iter()
                .map(|(row_id, values)| (*row_id, values.as_slice()))
                .collect();
            rebuilt.add_batch_slice(&refs)?;
            indexes.push((meta.name, rebuilt));
        }
        Ok(HotCast {
            schema,
            heads,
            arena: slots,
            indexes,
        })
    }

    /// Publishes a cast `prepare_cast` built: the rows, their history and
    /// the schema under the one versions lock, then the index objects, a
    /// reader that trusts an index's order standing down across the swap.
    /// The layout moves on, so no layout stands for two schemas
    pub fn publish_cast(&self, cast: HotCast) {
        debug_assert!(is_closed(self.layout()), "cast published on an open table");
        let _history = self.begin_history_event();
        let HotCast {
            schema,
            heads,
            arena,
            indexes,
        } = cast;
        // The history's keys keep the old type: older views leave the indexes
        self.note_index_removal();
        self.publishing.fetch_add(1, Ordering::SeqCst);
        {
            let mut versions = self.versions.write();
            self.arena.replace_rows(arena);
            for head in heads.into_iter().filter(|head| head.changed) {
                if let Some(entry) = versions.get_mut(head.row_id) {
                    entry.version.data = head.data;
                    if let Some(history) = head.history {
                        entry.prev = Some(history);
                    }
                }
            }
            *self.schema.write() = schema;
            self.layout.fetch_add(2, Ordering::AcqRel);
        }
        // The bounds ANALYZE took hold the old values
        *self.zone_maps.write() = None;
        let replaced: Vec<Arc<dyn Index>> = {
            let mut current = self.indexes.write();
            let replaced = indexes
                .into_iter()
                .filter_map(|(name, index)| match current.get_mut(&name) {
                    Some(entry) => Some(std::mem::replace(&mut entry.index, index)),
                    None => {
                        current.insert(name, IndexEntry::new(index));
                        None
                    }
                })
                .collect();
            self.note_unique_set(&current);
            replaced
        };
        self.publish_epoch.fetch_add(1, Ordering::SeqCst);
        self.index_epoch.fetch_add(2, Ordering::SeqCst);
        self.publishing.fetch_sub(1, Ordering::SeqCst);
        drop(replaced);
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
            crate::test_failpoints::inserter_waiting();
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
        crate::test_failpoints::inserters_closed();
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
        crate::test_failpoints::live_rows_read();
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

    /// Whether the registry lets versions of `txn_id` into this store
    pub fn admit_publication(&self, txn_id: i64) -> bool {
        self.visibility_checker
            .as_ref()
            .is_none_or(|checker| checker.admit_publication(txn_id))
    }

    /// Raises the mark a historical point must pass: called before the
    /// discard it guards becomes visible
    pub fn raise_history_mark(&self, seq: i64) {
        // Callers pass a committed version's stamp: unstamped, every point so far
        let seq = match seq {
            UNSTAMPED => self
                .visibility_checker
                .as_ref()
                .map_or(0, |checker| checker.get_current_sequence()),
            seq => seq,
        };
        self.history_mark.fetch_max(seq, Ordering::AcqRel);
    }

    /// The sequence a historical point must have completed through
    pub fn history_mark(&self) -> i64 {
        self.history_mark.load(Ordering::Acquire)
    }

    /// Every row as it stood at `point`: per chain the newest version the
    /// point sees, unless that is a delete marker. `authority` collects every
    /// row with such a version, a delete marker included. Fails when the
    /// table no longer holds what the point needs, checked before and after
    /// the read
    pub fn rows_at(
        &self,
        point: &ReadPoint,
        mut authority: Option<&mut KeySet<i64>>,
        deadline: Deadline,
    ) -> Result<RowVec, Error> {
        self.check_history(point)?;
        let versions = self.versions.read().clone();
        let mut rows = RowVec::new();
        let mut unpaid = 0;
        for (&row_id, head) in versions.iter() {
            unpaid += 1;
            if unpaid == CHARGE_BEAT {
                unpaid = 0;
                deadline.charge(DeadlineSite::StorageRead, CHARGE_BEAT)?;
            }
            let mut current = Some(head);
            while let Some(entry) = current {
                if self.point_sees(point, &entry.version)? {
                    if let Some(authority) = authority.as_deref_mut() {
                        authority.insert(row_id);
                    }
                    if !entry.version.is_deleted() {
                        rows.push((row_id, entry.version.data.clone()));
                    }
                    break;
                }
                current = entry.prev.as_deref();
                // Each older version read counts as a row
                unpaid += 1;
                if unpaid == CHARGE_BEAT {
                    unpaid = 0;
                    deadline.charge(DeadlineSite::StorageRead, CHARGE_BEAT)?;
                }
            }
        }
        self.check_history(point)?;
        Ok(rows)
    }

    /// The commit of `version`: its stamp, or for an unstamped one the registry's answer
    #[inline]
    fn commit_of(&self, version: &RowVersion) -> CommitOf {
        if version.create_time != UNSTAMPED {
            return CommitOf::Committed(version.create_time);
        }
        self.visibility_checker
            .as_ref()
            .map_or(CommitOf::Unknown, |checker| {
                checker.commit_of(version.txn_id)
            })
    }

    /// Whether `version` had committed by `point`. An unstamped one asks the
    /// registry for its commit; one the registry no longer records cannot
    /// be placed, and the read fails rather than guess
    fn point_sees(&self, point: &ReadPoint, version: &RowVersion) -> Result<bool, Error> {
        match self.commit_of(version) {
            CommitOf::Committed(seq) => Ok(point.sees(seq)),
            CommitOf::NotCommitted => Ok(false),
            CommitOf::Unknown => Err(Error::invalid_argument(format!(
                "AS OF point is older than table '{}' still holds: a version \
                 of transaction {} can no longer be placed",
                self.table_name, version.txn_id
            ))),
        }
    }

    /// Whether this table still holds everything `point` needs
    pub fn check_history(&self, point: &ReadPoint) -> Result<(), Error> {
        let mark = self.history_mark();
        if point.completed_through() >= mark {
            return Ok(());
        }
        let oldest = self
            .visibility_checker
            .as_ref()
            .and_then(|checker| checker.oldest_time_through(mark))
            .map_or_else(
                || "no earlier point than the next commit".to_string(),
                |nanos| {
                    let time = chrono::DateTime::from_timestamp_nanos(nanos);
                    format!("its oldest point is {time}")
                },
            );
        Err(Error::invalid_argument(format!(
            "AS OF point is older than table '{}' still holds: {oldest}",
            self.table_name
        )))
    }

    /// Begins a change that destroys this table's history, held until the
    /// change is done or undone: no point taken before it reads past it
    pub fn begin_history_event(&self) -> Option<HistoryEvent> {
        #[cfg(not(test))]
        let event = self
            .visibility_checker
            .as_ref()
            .map(|registry| registry.begin_history_event());
        #[cfg(test)]
        let event: Option<HistoryEvent> = None;
        if let Some(event) = &event {
            self.raise_history_mark(event.seq());
        }
        event
    }

    /// The point a retention pass for `retention` takes: a version it sees
    /// is older. Without a registry nothing keeps history, so None
    fn retention_point(&self, retention: std::time::Duration) -> Option<ReadPoint> {
        let time = super::commit_log::wall_clock() - retention.as_nanos() as i64;
        self.visibility_checker
            .as_ref()
            .and_then(|checker| checker.retention_point(time))
    }

    /// Whether a retention pass at `point` finds `version` past retention.
    /// One the registry no longer places stays: no mark could bound its discard
    fn past_retention(&self, point: Option<&ReadPoint>, version: &RowVersion) -> bool {
        point.is_none_or(|point| match self.commit_of(version) {
            CommitOf::Committed(seq) => point.sees(seq),
            CommitOf::NotCommitted | CommitOf::Unknown => false,
        })
    }

    /// The stamp versions of `txn_id` carry as it publishes them
    fn committing_sequence(&self, txn_id: i64) -> i64 {
        self.visibility_checker
            .as_ref()
            .map_or(0, |checker| checker.committing_sequence(txn_id))
    }

    /// Sets the maximum version history kept per row, 0 for unlimited
    #[cfg(test)]
    pub fn set_max_version_history(&mut self, limit: usize) {
        self.max_version_history = limit.min(254);
    }

    /// Adds a new version for a row
    ///
    /// Touches no index: the caller keeps the indexes in step with the
    /// version it adds. Reclaiming a deleted row leaves its index entries
    /// alone, so a delete added here keeps its keys in every index until the
    /// caller removes them
    pub fn add_version(&self, row_id: i64, version: RowVersion) {
        if self.closed.load(Ordering::Acquire) {
            return;
        }

        let is_new_version_deleted = version.deleted_at_txn_id != 0;

        // Use write lock for the entire operation (MVCC single-writer semantics)
        let mut versions = self.versions.write();

        // Use entry API to avoid double traversal
        match versions.entry(row_id) {
            crate::common::cow_btree::Entry::Occupied(mut occupied) => {
                // Extract existing data from the entry
                let existing = occupied.get();
                let existing_arena_idx = existing.arena_idx;
                let was_deleted = existing.version.deleted_at_txn_id != 0;

                // Update committed row count based on delete state transitions
                if was_deleted && !is_new_version_deleted {
                    // Row was deleted, now being re-inserted -> increment
                    self.committed_row_count.fetch_add(1, Ordering::Relaxed);
                } else if !was_deleted && is_new_version_deleted {
                    // Row was visible, now being deleted -> decrement
                    self.committed_row_count.fetch_sub(1, Ordering::Relaxed);
                }

                // O(k) chain management - depth computed by traversal
                // When limit exceeded: drop old chain AND reuse arena slot
                let kept = self.history_kept(existing, version.create_time);
                let can_reuse_arena = kept == KeptHistory::Nothing;

                // Only clone existing version data when needed:
                // 1. For delete operations that need to preserve data
                // 2. When keeping version history (not pruning)
                let mut new_version = version;
                if new_version.deleted_at_txn_id != 0 && new_version.data.is_empty() {
                    // For deletes, preserve data from current version
                    new_version.data = existing.version.data.clone();
                }

                // Store in arena (only for non-deleted versions)
                // OPTIMIZATION: Always reuse arena slot - historical data is in prev_chain
                let arena_idx = if new_version.deleted_at_txn_id == 0 {
                    // Convert Row to Arc once (takes ownership, no copy if already Arc)
                    let arc_data = std::mem::take(&mut new_version.data).into_arc();

                    // Always reuse existing arena slot if available
                    // Historical versions are stored in prev_chain.version.data
                    let idx = if let Some(old_idx) = unpack_arena_idx(existing_arena_idx) {
                        // Reuse the arena slot - prevents unbounded growth
                        self.arena.update_at(
                            old_idx,
                            row_id,
                            new_version.txn_id,
                            CompactArc::clone(&arc_data),
                        );
                        old_idx
                    } else {
                        // No existing slot (shouldn't happen for updates), append
                        self.arena.insert_arc(
                            row_id,
                            new_version.txn_id,
                            CompactArc::clone(&arc_data),
                        )
                    };

                    // Reuse the Arc for the version's data - enables O(1) clone on read
                    new_version.data = Row::from_arc(arc_data);

                    pack_arena_idx(idx)
                } else {
                    // Deleted version - mark arena as deleted for visibility
                    if let Some(old_arena_idx) = unpack_arena_idx(existing_arena_idx) {
                        self.arena.mark_deleted(old_arena_idx, new_version.txn_id);
                    }
                    existing_arena_idx
                };

                // Build version chain entry
                // When limit exceeded: drop entire history (no prev_chain allocation)
                // When under limit: create prev_chain with existing version
                let final_prev = if can_reuse_arena {
                    // Exceeded limit - drop all history, no allocation
                    None
                } else {
                    // Under limit - clone existing version and create chain
                    let existing_version = existing.version.clone();
                    let existing_prev = match kept {
                        KeptHistory::Prefix(keep) => existing
                            .prev
                            .as_deref()
                            .and_then(|p| chain_prefix(p, keep - 1)),
                        _ => existing.prev.clone(),
                    };
                    Some(Arc::new(VersionChainEntry {
                        version: existing_version,
                        prev: existing_prev,
                        // Historical versions don't use arena (slot reused by new HEAD)
                        arena_idx: None,
                    }))
                };

                let new_entry = VersionChainEntry {
                    version: new_version,
                    prev: final_prev,
                    arena_idx,
                };

                // Replace entry in-place (no additional tree traversal)
                occupied.insert(new_entry);
            }
            crate::common::cow_btree::Entry::Vacant(vacant) => {
                // First version for this row - store in arena
                // OPTIMIZATION: Convert Row to Arc once, then just clone Arc (no data copy)
                let (arena_idx, final_version) = if version.deleted_at_txn_id == 0 {
                    // New non-deleted row -> increment counter
                    self.committed_row_count.fetch_add(1, Ordering::Relaxed);

                    let mut v = version;
                    // Convert Row to Arc once (takes ownership, no copy if already Arc)
                    let arc_data = std::mem::take(&mut v.data).into_arc();
                    // Insert Arc into arena (just Arc::clone, no data copy)
                    let idx = self
                        .arena
                        .insert_arc(row_id, v.txn_id, CompactArc::clone(&arc_data));
                    // Create version with Arc-backed data for O(1) clone
                    v.data = Row::from_arc(arc_data);
                    (pack_arena_idx(idx), v)
                } else {
                    (None, version)
                };

                let new_entry = VersionChainEntry {
                    version: final_version,
                    prev: None,
                    arena_idx,
                };

                // Insert into vacant slot (no additional traversal)
                vacant.insert(new_entry);
            }
        }
    }

    /// Adds multiple versions in batch - used by commit
    ///
    /// Updates both the version store and the arena atomically per row.
    /// Arena updates are O(1) per row (just an insert), so this is efficient.
    /// Row arena index updates are batched under a single lock acquisition.
    /// Version data uses Arc-backed storage for O(1) clones on read.
    #[inline]
    /// Applies committed versions at the heads of their rows' chains; the
    /// rows that did not exist before come back, for an undo to remove.
    /// Touches no index, as [`Self::add_version`]
    pub fn add_versions_batch(
        &self,
        batch: Vec<(i64, RowVersion)>,
        layout: Option<u64>,
    ) -> Result<Vec<Applied>, Error> {
        let mut applied = Vec::with_capacity(batch.len());
        if self.closed.load(Ordering::Acquire) || batch.is_empty() {
            return Ok(applied);
        }

        // Use write lock for the entire batch operation (MVCC single-writer semantics)
        let mut versions = self.versions.write();
        self.check_layout(layout)?;

        // Track row count delta: positive for inserts, negative for deletes
        let mut count_delta: isize = 0;

        for (row_id, version) in batch {
            let is_new_version_deleted = version.deleted_at_txn_id != 0;

            // Use entry API to avoid double traversal
            match versions.entry(row_id) {
                crate::common::cow_btree::Entry::Occupied(mut occupied) => {
                    // Extract existing data from the entry
                    let existing = occupied.get();
                    let existing_arena_idx = existing.arena_idx;
                    let was_deleted = existing.version.deleted_at_txn_id != 0;

                    // Track row count changes based on delete state transitions
                    if was_deleted && !is_new_version_deleted {
                        count_delta += 1; // Row re-inserted
                    } else if !was_deleted && is_new_version_deleted {
                        count_delta -= 1; // Row deleted
                    }

                    // O(k) chain management - depth computed by traversal
                    // When limit exceeded: drop the chain below the displaced version
                    let kept = self.history_kept(existing, version.create_time);

                    // Only clone existing version data when needed:
                    // 1. For delete operations that need to preserve data
                    // 2. When keeping version history (not pruning)
                    let mut new_version = version;
                    if new_version.deleted_at_txn_id != 0 && new_version.data.is_empty() {
                        // For deletes, preserve data from current version
                        new_version.data = existing.version.data.clone();
                    }

                    // Update arena with Arc reuse for O(1) clones on read
                    // OPTIMIZATION: Always reuse arena slot - historical data is in prev_chain
                    let arena_idx = if new_version.deleted_at_txn_id == 0 {
                        // Convert Row to Arc once (takes ownership, no copy if already Arc)
                        let arc_data = std::mem::take(&mut new_version.data).into_arc();

                        // Always reuse existing arena slot if available
                        // Historical versions are stored in prev_chain.version.data
                        let idx = if let Some(old_idx) = unpack_arena_idx(existing_arena_idx) {
                            // Reuse the arena slot - prevents unbounded growth
                            self.arena.update_at(
                                old_idx,
                                row_id,
                                new_version.txn_id,
                                CompactArc::clone(&arc_data),
                            );
                            old_idx
                        } else {
                            // No existing slot (shouldn't happen for updates), append
                            self.arena.insert_arc(
                                row_id,
                                new_version.txn_id,
                                CompactArc::clone(&arc_data),
                            )
                        };

                        // Reuse the Arc for the version's data
                        new_version.data = Row::from_arc(arc_data);

                        pack_arena_idx(idx)
                    } else {
                        // Deleted version - mark arena as deleted for visibility
                        if let Some(old_arena_idx) = unpack_arena_idx(existing_arena_idx) {
                            self.arena.mark_deleted(old_arena_idx, new_version.txn_id);
                        }
                        existing_arena_idx
                    };

                    // The displaced version stays as prev until the new head's
                    // commit completes; history below it goes past the limit
                    let existing_prev = match kept {
                        KeptHistory::Whole => existing.prev.clone(),
                        KeptHistory::Prefix(keep) => existing
                            .prev
                            .as_deref()
                            .and_then(|p| chain_prefix(p, keep - 1)),
                        KeptHistory::Nothing => None,
                    };
                    let final_prev = Some(Arc::new(VersionChainEntry {
                        version: existing.version.clone(),
                        prev: existing_prev,
                        // Historical versions don't use arena (slot reused by new HEAD)
                        arena_idx: None,
                    }));

                    let new_entry = VersionChainEntry {
                        version: new_version,
                        prev: final_prev,
                        arena_idx,
                    };

                    // Replace entry in-place (no additional tree traversal)
                    occupied.insert(new_entry);
                    applied.push(Applied {
                        row_id,
                        created: false,
                    });
                }
                crate::common::cow_btree::Entry::Vacant(vacant) => {
                    // First version for this row - store in arena with Arc reuse
                    // OPTIMIZATION: Convert Row to Arc once, then just clone Arc (no data copy)
                    let (arena_idx, final_version) = if version.deleted_at_txn_id == 0 {
                        // New non-deleted row -> will increment counter
                        count_delta += 1;

                        let mut v = version;
                        // Convert Row to Arc once (takes ownership, no copy if already Arc)
                        let arc_data = std::mem::take(&mut v.data).into_arc();
                        // Insert Arc into arena (just Arc::clone, no data copy)
                        let idx =
                            self.arena
                                .insert_arc(row_id, v.txn_id, CompactArc::clone(&arc_data));
                        // Create version with Arc-backed data for O(1) clone
                        v.data = Row::from_arc(arc_data);
                        (pack_arena_idx(idx), v)
                    } else {
                        (None, version)
                    };

                    let new_entry = VersionChainEntry {
                        version: final_version,
                        prev: None,
                        arena_idx,
                    };

                    // Insert into vacant slot (no additional traversal)
                    vacant.insert(new_entry);
                    applied.push(Applied {
                        row_id,
                        created: true,
                    });
                }
            }
        }

        // Apply count delta in a single atomic operation
        if count_delta > 0 {
            self.committed_row_count
                .fetch_add(count_delta as usize, Ordering::Relaxed);
        } else if count_delta < 0 {
            self.committed_row_count
                .fetch_sub((-count_delta) as usize, Ordering::Relaxed);
        }
        Ok(applied)
    }

    /// Rows written under `layout` are published only while it is the
    /// rows' layout still; a column change since would read them at the
    /// wrong positions. Checked under the versions lock the change holds
    /// while it moves the rows, so no change slips between the check and
    /// the publication
    pub(crate) fn check_layout(&self, layout: Option<u64>) -> Result<(), Error> {
        // An odd layout is a table closed for a column change
        if layout.is_some_and(|seen| seen != self.layout() || is_closed(seen)) {
            return Err(Error::SchemaChanged {
                table: self.table_name.to_string(),
            });
        }
        Ok(())
    }

    /// Add a single version to the store (optimized for auto-commit single-row inserts)
    ///
    /// This avoids Vec allocation for the common single-row commit case.
    /// True when the row did not exist before, so an undo removes it rather
    /// than restoring the version before. Touches no index, as
    /// [`Self::add_version`]
    #[inline]
    pub fn add_version_single(
        &self,
        row_id: i64,
        version: RowVersion,
        layout: Option<u64>,
    ) -> Result<Applied, Error> {
        if self.closed.load(Ordering::Acquire) {
            return Ok(Applied {
                row_id,
                created: false,
            });
        }

        let is_new_version_deleted = version.deleted_at_txn_id != 0;
        let mut versions = self.versions.write();
        self.check_layout(layout)?;

        let applied = match versions.entry(row_id) {
            crate::common::cow_btree::Entry::Occupied(mut occupied) => {
                // Extract existing data from the entry
                let existing = occupied.get();
                let existing_arena_idx = existing.arena_idx;
                let was_deleted = existing.version.deleted_at_txn_id != 0;

                // Update committed row count based on delete state transitions
                if was_deleted && !is_new_version_deleted {
                    // Row was deleted, now being re-inserted -> increment
                    self.committed_row_count.fetch_add(1, Ordering::Relaxed);
                } else if !was_deleted && is_new_version_deleted {
                    // Row was visible, now being deleted -> decrement
                    self.committed_row_count.fetch_sub(1, Ordering::Relaxed);
                }

                // O(k) chain management - depth computed by traversal
                // When limit exceeded: drop the chain below the displaced version
                let kept = self.history_kept(existing, version.create_time);

                // Only clone existing version data when needed:
                // 1. For delete operations that need to preserve data
                // 2. When keeping version history (not pruning)
                let mut new_version = version;
                if new_version.deleted_at_txn_id != 0 && new_version.data.is_empty() {
                    // For deletes, preserve data from current version
                    new_version.data = existing.version.data.clone();
                }

                // OPTIMIZATION: Always reuse arena slot - historical data is in prev_chain
                let arena_idx = if new_version.deleted_at_txn_id == 0 {
                    let arc_data = std::mem::take(&mut new_version.data).into_arc();

                    // Always reuse existing arena slot if available
                    // Historical versions are stored in prev_chain.version.data
                    let idx = if let Some(old_idx) = unpack_arena_idx(existing_arena_idx) {
                        // Reuse the arena slot - prevents unbounded growth
                        self.arena.update_at(
                            old_idx,
                            row_id,
                            new_version.txn_id,
                            CompactArc::clone(&arc_data),
                        );
                        old_idx
                    } else {
                        // No existing slot (shouldn't happen for updates), append
                        self.arena.insert_arc(
                            row_id,
                            new_version.txn_id,
                            CompactArc::clone(&arc_data),
                        )
                    };

                    new_version.data = Row::from_arc(arc_data);

                    pack_arena_idx(idx)
                } else {
                    // Deleted version - mark arena as deleted for visibility
                    if let Some(old_arena_idx) = unpack_arena_idx(existing_arena_idx) {
                        self.arena.mark_deleted(old_arena_idx, new_version.txn_id);
                    }
                    existing_arena_idx
                };

                // The displaced version stays as prev until the new head's
                // commit completes; history below it goes past the limit
                let existing_prev = match kept {
                    KeptHistory::Whole => existing.prev.clone(),
                    KeptHistory::Prefix(keep) => existing
                        .prev
                        .as_deref()
                        .and_then(|p| chain_prefix(p, keep - 1)),
                    KeptHistory::Nothing => None,
                };
                let final_prev = Some(Arc::new(VersionChainEntry {
                    version: existing.version.clone(),
                    prev: existing_prev,
                    // Historical versions don't use arena (slot reused by new HEAD)
                    arena_idx: None,
                }));

                let new_entry = VersionChainEntry {
                    version: new_version,
                    prev: final_prev,
                    arena_idx,
                };

                occupied.insert(new_entry);
                Applied {
                    row_id,
                    created: false,
                }
            }
            crate::common::cow_btree::Entry::Vacant(vacant) => {
                let (arena_idx, final_version) = if version.deleted_at_txn_id == 0 {
                    // New non-deleted row -> increment counter
                    self.committed_row_count.fetch_add(1, Ordering::Relaxed);

                    let mut v = version;
                    let arc_data = std::mem::take(&mut v.data).into_arc();
                    let idx = self
                        .arena
                        .insert_arc(row_id, v.txn_id, CompactArc::clone(&arc_data));
                    v.data = Row::from_arc(arc_data);
                    (pack_arena_idx(idx), v)
                } else {
                    (None, version)
                };

                let new_entry = VersionChainEntry {
                    version: final_version,
                    prev: None,
                    arena_idx,
                };

                vacant.insert(new_entry);
                Applied {
                    row_id,
                    created: true,
                }
            }
        };
        Ok(applied)
    }

    /// Takes back the version `txn_id` put at the head of `row_id`'s chain
    /// when its commit failed after the version was applied: the version
    /// before it is the head again, in the arena too, a row the commit
    /// created leaves, and the committed row count is what it was.
    /// Touches no index: the caller puts back the keys its publication
    /// changed, and a key it never removed is still found.
    pub fn unpublish_version(&self, applied: &Applied, txn_id: i64) {
        if self.closed.load(Ordering::Acquire) {
            return;
        }
        let Applied { row_id, created } = *applied;
        let mut versions = self.versions.write();
        let Some(head) = versions.get(row_id) else {
            return;
        };
        if head.version.txn_id != txn_id {
            return;
        }
        let head_deleted = head.version.deleted_at_txn_id != 0;
        let arena_idx = unpack_arena_idx(head.arena_idx);
        if created {
            versions.remove(row_id);
            if let Some(idx) = arena_idx {
                self.arena.clear_at(idx);
            }
            if !head_deleted {
                self.committed_row_count.fetch_sub(1, Ordering::Relaxed);
            }
            return;
        }
        // The version before, which the chain keeps until the commit is visible
        let Some(prev) = head.prev.clone() else {
            return;
        };
        let (prev_version, prev_prev) = (prev.version.clone(), prev.prev.clone());
        let prev_deleted = prev_version.deleted_at_txn_id != 0;
        if let Some(idx) = arena_idx {
            self.arena.update_at(
                idx,
                row_id,
                prev_version.txn_id,
                prev_version.data.clone().into_arc(),
            );
            if prev_deleted {
                self.arena.mark_deleted(idx, prev_version.deleted_at_txn_id);
            }
        }
        if head_deleted && !prev_deleted {
            self.committed_row_count.fetch_add(1, Ordering::Relaxed);
        } else if !head_deleted && prev_deleted {
            self.committed_row_count.fetch_sub(1, Ordering::Relaxed);
        }
        let restored = VersionChainEntry {
            version: prev_version,
            prev: prev_prev,
            arena_idx: head.arena_idx,
        };
        versions.insert(row_id, restored);
    }

    /// Quick check if a row might exist
    pub fn quick_check_row_existence(&self, row_id: i64) -> bool {
        if self.closed.load(Ordering::Acquire) {
            return false;
        }

        self.versions.read().contains_key(row_id)
    }

    /// Gets the latest visible version of a row. It carries no delete: a
    /// delete the reader sees leaves no version, and one it does not see
    /// leaves the row live to it
    pub fn get_visible_version(&self, row_id: i64, reader: Reader<'_>) -> Option<RowVersion> {
        // An untimed read charges nothing, so it fails nowhere
        self.visible_version::<false>(row_id, reader, (Deadline::NONE, &mut 0), &mut None)
    }

    /// [`Self::get_visible_version`] charging `meter` each older version
    /// its chain walk passes
    #[inline(never)]
    pub(crate) fn get_visible_version_charged(
        &self,
        row_id: i64,
        reader: Reader<'_>,
        meter: Meter<'_>,
    ) -> crate::core::Result<Option<RowVersion>> {
        let mut failed = None;
        let found = self.visible_version::<true>(row_id, reader, meter, &mut failed);
        failed.map_or(Ok(found), Err)
    }

    /// [`Self::get_visible_version`]; `TIMED` charges `meter` each older
    /// version the chain walk passes, and a charge that fails goes to
    /// `failed` with no version returned
    #[inline(always)]
    fn visible_version<const TIMED: bool>(
        &self,
        row_id: i64,
        reader: Reader<'_>,
        (deadline, unpaid): Meter<'_>,
        failed: &mut Option<crate::core::Error>,
    ) -> Option<RowVersion> {
        if self.closed.load(Ordering::Acquire) {
            return None;
        }

        let checker = reader.over(&**self.visibility_checker.as_ref()?);
        let txn_id = reader.txn_id;

        // Phase 1: Speculative arena probe (arena lock only, self-contained).
        // For row_id N, probe arena slot N-1. Verify meta.row_id == row_id.
        // Hit rate ~100% for sequential-insert tables (arena slot reused on UPDATE).
        // Arena guard is acquired and dropped here to avoid lock ordering inversion
        // with the commit path (which holds versions.write → arena.write).
        if row_id > 0 {
            let probe_idx = (row_id - 1) as usize;
            let arena_guard = self.arena.read_guard();
            let arena_meta = arena_guard.meta();
            if probe_idx < arena_meta.len() {
                let meta = arena_meta[probe_idx];
                if meta.row_id == row_id && checker.is_visible(meta.txn_id, txn_id) {
                    if meta.deleted_at_txn_id != 0
                        && checker.is_visible(meta.deleted_at_txn_id, txn_id)
                    {
                        return None;
                    }
                    let data = Row::from_arc(CompactArc::clone(&arena_guard.data()[probe_idx]));
                    #[cfg(feature = "test-failpoints")]
                    crate::test_failpoints::note_read("vs.get_visible_version.arena_probe");
                    return Some(RowVersion {
                        txn_id: meta.txn_id,
                        deleted_at_txn_id: 0,
                        data,
                        // Arena metadata doesn't store create_time (saves 8 bytes/row).
                        // All callers of get_visible_version() only use .data, .is_deleted(),
                        // and .txn_id. AS OF reads the stamps through the CowBTree (rows_at).
                        create_time: 0,
                    });
                }
            }
            // arena_guard dropped here before acquiring versions lock
        }

        // Phase 2: CowBTree fallback (correct lock ordering: versions first, then arena)
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("vs.get_visible_version.chain");
        let versions = self.versions.read();
        let chain = versions.get(row_id)?;

        // Check HEAD visibility (most common case)
        let head_txn_id = chain.version.txn_id;
        let head_deleted_at = chain.version.deleted_at_txn_id;

        if checker.is_visible(head_txn_id, txn_id) {
            if head_deleted_at != 0 && checker.is_visible(head_deleted_at, txn_id) {
                return None;
            }
            // Use arena data via chain.arena_idx for O(1) Arc clone
            let row = if let Some(idx) = unpack_arena_idx(chain.arena_idx) {
                let arena_guard = self.arena.read_guard();
                if let Some(arc_row) = arena_guard.data().get(idx) {
                    Row::from_arc(CompactArc::clone(arc_row))
                } else {
                    chain.version.data.clone()
                }
            } else {
                chain.version.data.clone()
            };
            return Some(RowVersion {
                txn_id: head_txn_id,
                deleted_at_txn_id: 0,
                data: row,
                create_time: chain.version.create_time,
            });
        }

        // Traverse version chain for older visible versions
        let mut current: Option<&VersionChainEntry> = chain.prev.as_ref().map(|b| b.as_ref());

        while let Some(e) = current {
            if TIMED && let Err(e) = deadline.charge_one(DeadlineSite::StorageRead, unpaid) {
                *failed = Some(e);
                return None;
            }
            let version_txn_id = e.version.txn_id;
            let deleted_at_txn_id = e.version.deleted_at_txn_id;

            if checker.is_visible(version_txn_id, txn_id) {
                if deleted_at_txn_id != 0 && checker.is_visible(deleted_at_txn_id, txn_id) {
                    return None;
                }
                let mut version = e.version.clone();
                version.deleted_at_txn_id = 0;
                return Some(version);
            }
            current = e.prev.as_ref().map(|b| b.as_ref());
        }

        None
    }

    /// The key lock stripes `stripes` names, taken in stripe order
    fn lock_key_stripes(&self, mut stripes: u64) -> KeyLocks<'_> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::key_stripes_locking({
            let (mut held, mut rest) = (false, stripes);
            while rest != 0 {
                held |= self.key_stripes[rest.trailing_zeros() as usize].is_locked();
                rest &= rest - 1;
            }
            held
        });
        let mut held = KeyLocks::new();
        while stripes != 0 {
            held.push(self.key_stripes[stripes.trailing_zeros() as usize].lock());
            stripes &= stripes - 1;
        }
        held
    }

    /// The transaction whose commit took `commit_seq` and is not yet
    /// visible, if one is: a volume row its tombstone names holds its keys
    pub(crate) fn committing_at(&self, commit_seq: u64) -> Option<i64> {
        (self.visibility_checker.as_ref())?.committing_at(commit_seq as i64)
    }

    /// The key lock stripe of `row_id`, once no commit holds it: one that
    /// published an index entry for it before its row has published both.
    /// Held, no commit publishes an entry for it
    pub(crate) fn hold_key_publication(&self, row_id: i64) -> parking_lot::MutexGuard<'_, ()> {
        self.key_stripes[key_stripe(row_id).trailing_zeros() as usize].lock()
    }

    /// Whether `txn_id` may insert at `row_id`, a row it sees: the row holds
    /// the key, also when its newest write is one `txn_id` published, unless
    /// that write is another transaction's delete committed since, which
    /// frees it. An open writer's write is a write conflict with it
    pub fn check_seen_key(&self, row_id: i64, txn_id: i64) -> Result<(), Error> {
        let versions = self.versions.read();
        match self.newest_write(versions.get(row_id), txn_id) {
            NewestWrite::Open(writer) => {
                drop(versions);
                Err(self.open_write(row_id, writer))
            }
            NewestWrite::Ended => Ok(()),
            NewestWrite::Own | NewestWrite::Live(_) | NewestWrite::Absent => {
                Err(Error::PrimaryKeyConstraint { row_id })
            }
        }
    }

    /// Whether `txn_id` may publish new rows at `row_ids`: a key whose newest
    /// version is another transaction's committed live row is taken, and one
    /// whose writer, inserting or deleting, has not ended is a write conflict
    /// with it. A rolled back writer's version is passed over for the one
    /// before it. A store without a visibility checker judges none
    pub fn check_new_keys(&self, row_ids: &[i64], txn_id: i64) -> Result<(), Error> {
        if self.visibility_checker.is_none() || self.closed.load(Ordering::Acquire) {
            return Ok(());
        }
        let versions = self.versions.read();
        for &row_id in row_ids {
            match self.newest_write(versions.get(row_id), txn_id) {
                NewestWrite::Open(writer) => {
                    drop(versions);
                    return Err(self.open_write(row_id, writer));
                }
                NewestWrite::Live(_) => return Err(Error::PrimaryKeyConstraint { row_id }),
                _ => {}
            }
        }
        Ok(())
    }

    /// How the key a unique check met at `row_id` stands for `txn_id`;
    /// `holds` tells whether a committed live row's values hold it
    pub(crate) fn met_key(
        &self,
        row_id: i64,
        txn_id: i64,
        holds: impl FnOnce(&Row) -> bool,
    ) -> MetKey {
        if self.visibility_checker.is_none() || self.closed.load(Ordering::Acquire) {
            return MetKey::Unjudged;
        }
        let versions = self.versions.read();
        match self.newest_write(versions.get(row_id), txn_id) {
            NewestWrite::Open(writer) => {
                drop(versions);
                MetKey::Open(self.open_write(row_id, writer))
            }
            NewestWrite::Live(version) if holds(&version.data) => MetKey::Held,
            NewestWrite::Live(_) | NewestWrite::Ended => MetKey::Gone,
            NewestWrite::Own => MetKey::Held,
            NewestWrite::Absent => MetKey::Absent,
        }
    }

    /// The newest write in `entry`'s chain that is not rolled back, as a key
    /// check judges it for `txn_id`; the store has a visibility checker
    #[inline]
    fn newest_write<'v>(
        &self,
        mut entry: Option<&'v VersionChainEntry>,
        txn_id: i64,
    ) -> NewestWrite<'v> {
        let Some(checker) = self.visibility_checker.as_ref() else {
            return NewestWrite::Absent;
        };
        if entry.is_none() {
            return NewestWrite::Absent;
        }
        while let Some(version) = entry.map(|e| &e.version) {
            let (writer, live) = match version.deleted_at_txn_id {
                0 => (version.txn_id, true),
                deleter => (deleter, false),
            };
            if writer == txn_id {
                return NewestWrite::Own;
            }
            match checker.writer_state(writer) {
                WriterState::RolledBack => entry = entry.and_then(|e| e.prev.as_deref()),
                WriterState::Open => return NewestWrite::Open(writer),
                WriterState::Ended if live => return NewestWrite::Live(version),
                WriterState::Ended => return NewestWrite::Ended,
            }
        }
        NewestWrite::Ended
    }

    /// The write conflict with `writer`, whose write to `row_id` is open
    #[cold]
    fn open_write(&self, row_id: i64, writer: i64) -> Error {
        let table = self.name_now();
        Error::write_conflict(
            table.as_str(),
            Some(row_id),
            Some(writer),
            format!(
                "row {row_id} of table '{table}' has uncommitted changes from transaction {writer}"
            ),
        )
    }

    /// Check if any of the given row_ids have a visible version
    /// Returns the first row_id that has a visible version, or None if none exist
    /// OPTIMIZATION: Used for conflict detection - stops at first hit, no data fetch
    /// `deadline` is charged each older version a chain walk passes
    #[inline]
    pub fn has_any_visible_version(
        &self,
        row_ids: &[i64],
        reader: Reader<'_>,
        deadline: Deadline,
    ) -> crate::core::Result<Option<i64>> {
        if self.closed.load(Ordering::Acquire) || row_ids.is_empty() {
            return Ok(None);
        }

        let Some(checker) = self.visibility_checker.as_ref() else {
            return Ok(None);
        };
        let checker = reader.over(&**checker);
        let txn_id = reader.txn_id;

        // Lock ordering: versions first, then arena (matches commit path)
        let versions = self.versions.read();
        let arena_guard = self.arena.read_guard();
        let arena_meta = arena_guard.meta();

        for &row_id in row_ids {
            // Speculative arena probe: O(1) for auto-increment PKs
            if row_id > 0 {
                let probe_idx = (row_id - 1) as usize;
                if probe_idx < arena_meta.len() {
                    let meta = arena_meta[probe_idx];
                    if meta.row_id == row_id && checker.is_visible(meta.txn_id, txn_id) {
                        if meta.deleted_at_txn_id == 0
                            || !checker.is_visible(meta.deleted_at_txn_id, txn_id)
                        {
                            return Ok(Some(row_id)); // Conflict!
                        }
                        continue; // Deleted, check next
                    }
                }
            }

            // CowBTree lookup: O(log n)
            if let Some(chain) = versions.get(row_id) {
                let head_txn_id = chain.version.txn_id;
                let head_deleted_at = chain.version.deleted_at_txn_id;

                if checker.is_visible(head_txn_id, txn_id) {
                    if head_deleted_at == 0 || !checker.is_visible(head_deleted_at, txn_id) {
                        return Ok(Some(row_id)); // Found visible version - conflict!
                    }
                    continue; // Deleted, check next
                }

                // Check chain for older visible versions
                let mut current: Option<&VersionChainEntry> =
                    chain.prev.as_ref().map(|b| b.as_ref());

                while let Some(e) = current {
                    deadline.charge(DeadlineSite::StorageRead, 1)?;
                    if checker.is_visible(e.version.txn_id, txn_id) {
                        if e.version.deleted_at_txn_id == 0
                            || !checker.is_visible(e.version.deleted_at_txn_id, txn_id)
                        {
                            return Ok(Some(row_id)); // Found visible version - conflict!
                        }
                        break; // Deleted, move to next row
                    }
                    current = e.prev.as_ref().map(|b| b.as_ref());
                }
            }
        }
        Ok(None)
    }

    /// Gets multiple visible versions in a single batch operation
    ///
    /// Pre-acquires all locks once, then performs per-key CowBTree lookups
    /// with visibility checking and version chain traversal as needed.
    pub fn get_visible_versions_batch(&self, row_ids: &[i64], reader: Reader<'_>) -> RowVec {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("vs.get_visible_versions_batch");
        if self.closed.load(Ordering::Acquire) || row_ids.is_empty() {
            return RowVec::new();
        }

        let checker = match self.visibility_checker.as_ref() {
            Some(c) => reader.over(&**c),
            None => return RowVec::new(),
        };
        let txn_id = reader.txn_id;

        // Lock ordering: versions first, then arena (matches commit path)
        let versions = self.versions.read();
        let arena_guard = self.arena.read_guard();
        let arena_meta = arena_guard.meta();
        let arena_data = arena_guard.data();

        // Fast path: if both arena and version tree are empty, no rows can match.
        // This avoids iterating millions of phantom row_ids from volume-populated indexes.
        if arena_meta.is_empty() && versions.is_empty() {
            return RowVec::new();
        }

        // Don't over-allocate: most row_ids may be phantom (from volume indexes)
        let mut results = RowVec::with_capacity(row_ids.len().min(4096));

        for &row_id in row_ids {
            // Speculative arena probe: O(1) for auto-increment PKs
            if row_id > 0 {
                let probe_idx = (row_id - 1) as usize;
                if probe_idx < arena_meta.len() {
                    let meta = arena_meta[probe_idx];
                    if meta.row_id == row_id && checker.is_visible(meta.txn_id, txn_id) {
                        if meta.deleted_at_txn_id == 0
                            || !checker.is_visible(meta.deleted_at_txn_id, txn_id)
                        {
                            #[cfg(feature = "test-failpoints")]
                            crate::test_failpoints::note_read(
                                "vs.get_visible_versions_batch.arena_probe",
                            );
                            let row = Row::from_arc(CompactArc::clone(&arena_data[probe_idx]));
                            results.push((row_id, row));
                        }
                        continue; // Skip CowBTree lookup
                    }
                }
            }

            // CowBTree lookup: O(log n)
            if let Some(chain) = versions.get(row_id) {
                let head_txn_id = chain.version.txn_id;
                let head_deleted_at = chain.version.deleted_at_txn_id;

                if checker.is_visible(head_txn_id, txn_id) {
                    if head_deleted_at == 0 || !checker.is_visible(head_deleted_at, txn_id) {
                        let row = if let Some(idx) = unpack_arena_idx(chain.arena_idx) {
                            if let Some(arc_row) = arena_data.get(idx) {
                                Row::from_arc(CompactArc::clone(arc_row))
                            } else {
                                chain.version.data.clone()
                            }
                        } else {
                            chain.version.data.clone()
                        };
                        results.push((row_id, row));
                    }
                    continue;
                }

                // Traverse version chain for older visible versions
                let mut current: Option<&VersionChainEntry> =
                    chain.prev.as_ref().map(|b| b.as_ref());
                while let Some(e) = current {
                    if checker.is_visible(e.version.txn_id, txn_id) {
                        if e.version.deleted_at_txn_id == 0
                            || !checker.is_visible(e.version.deleted_at_txn_id, txn_id)
                        {
                            let row = if let Some(idx) = unpack_arena_idx(e.arena_idx) {
                                if let Some(arc_row) = arena_data.get(idx) {
                                    Row::from_arc(CompactArc::clone(arc_row))
                                } else {
                                    e.version.data.clone()
                                }
                            } else {
                                e.version.data.clone()
                            };
                            results.push((row_id, row));
                        }
                        break;
                    }
                    current = e.prev.as_ref().map(|b| b.as_ref());
                }
            }
        }
        results
    }

    /// Iterates visible versions for given row_ids with early termination support.
    ///
    /// Pre-acquires all locks ONCE, then performs per-key CowBTree lookups.
    /// Calls `callback(row_id, row_data)` for each visible row.
    /// Stops iteration if callback returns `false` (used for LIMIT).
    ///
    /// This is more efficient than calling get_visible_version() per row_id because:
    /// - Single lock acquisition for CowBTree + arena (not per-row)
    /// - Supports early termination (unlike get_visible_versions_batch which collects all)
    ///
    /// `deadline` is charged a run of ids at a time.
    pub fn for_each_visible<F>(
        &self,
        row_ids: &[i64],
        reader: Reader<'_>,
        deadline: Deadline,
        callback: F,
    ) -> crate::core::Result<()>
    where
        F: FnMut(i64, Row) -> bool,
    {
        self.for_each_visible_with_charge(row_ids, reader, deadline, &mut 0, callback)
    }

    /// [`Self::for_each_visible`] with the unpaid chain work of earlier chunks.
    pub(crate) fn for_each_visible_with_charge(
        &self,
        row_ids: &[i64],
        reader: Reader<'_>,
        deadline: Deadline,
        unpaid: &mut usize,
        callback: impl FnMut(i64, Row) -> bool,
    ) -> crate::core::Result<()> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("vs.for_each_visible");
        let meter = (deadline, unpaid);
        match deadline.is_none() {
            true => self.each_visible::<false>(row_ids, reader, meter, callback),
            false => self.each_visible_timed(row_ids, reader, meter, callback),
        }
    }

    /// [`Self::for_each_visible`]; `TIMED` charges `deadline` a run of ids
    /// at a time
    #[inline(always)]
    fn each_visible<const TIMED: bool>(
        &self,
        row_ids: &[i64],
        reader: Reader<'_>,
        (deadline, unpaid): Meter<'_>,
        mut callback: impl FnMut(i64, Row) -> bool,
    ) -> crate::core::Result<()> {
        if self.closed.load(Ordering::Acquire) || row_ids.is_empty() {
            return Ok(());
        }

        let checker = match self.visibility_checker.as_ref() {
            Some(c) => reader.over(&**c),
            None => return Ok(()),
        };
        let txn_id = reader.txn_id;

        // Lock ordering: versions first, then arena (matches commit path)
        let versions = self.versions.read();
        let arena_guard = self.arena.read_guard();
        let store = (&*versions, arena_guard.meta(), arena_guard.data());
        if TIMED {
            for ids in row_ids.chunks(CHARGE_BEAT) {
                deadline.charge(DeadlineSite::StorageRead, ids.len())?;
                let each = (&mut callback, (deadline, &mut *unpaid));
                if !each_visible_of::<_, true>(ids, store, &checker, txn_id, each)? {
                    break;
                }
            }
        } else {
            let each = (&mut callback, (deadline, unpaid));
            each_visible_of::<_, false>(row_ids, store, &checker, txn_id, each)?;
        }
        Ok(())
    }

    /// [`Self::each_visible`] charged, compiled apart so the untimed loop
    /// holds no charge
    #[inline(never)]
    fn each_visible_timed(
        &self,
        row_ids: &[i64],
        reader: Reader<'_>,
        meter: Meter<'_>,
        callback: impl FnMut(i64, Row) -> bool,
    ) -> crate::core::Result<()> {
        self.each_visible::<true>(row_ids, reader, meter, callback)
    }

    /// [`Self::get_visible_versions_batch`] charging `deadline` a run of ids
    /// and each run of older versions a chain walk passes. The rows come
    /// back with the store's locks let go, so a filter asked of them may
    /// write to the table
    pub(crate) fn get_visible_versions_batch_charged(
        &self,
        row_ids: &[i64],
        reader: Reader<'_>,
        deadline: Deadline,
    ) -> crate::core::Result<RowVec> {
        let mut rows = RowVec::with_capacity(row_ids.len().min(4096));
        self.each_visible_timed(row_ids, reader, (deadline, &mut 0), |row_id, row| {
            rows.push((row_id, row));
            true
        })?;
        Ok(rows)
    }

    /// Appends hot DELETE rows and stores their writers in consumed candidate cells.
    #[inline(never)]
    pub(crate) fn read_delete_batch<const TIMED: bool>(
        &self,
        candidates: &mut Vec<i64>,
        reader: Reader<'_>,
        rows: &mut RowVec,
        deadline: Deadline,
    ) -> crate::core::Result<()> {
        #[cfg(feature = "test-failpoints")]
        if TIMED {
            crate::test_failpoints::note_read("vs.read_delete_batch.timed");
        } else {
            crate::test_failpoints::note_read("vs.read_delete_batch");
        }
        if self.closed.load(Ordering::Acquire) || candidates.is_empty() {
            candidates.clear();
            return Ok(());
        }
        let Some(checker) = self.visibility_checker.as_ref() else {
            candidates.clear();
            return Ok(());
        };
        rows.reserve(candidates.len());
        let start = rows.len();
        let checker = reader.over(&**checker);
        {
            let versions = read_for_delete(&self.versions, deadline)?;
            let arena = self.arena.read_guard_by(deadline)?;
            if !TIMED && arena.meta().is_empty() && versions.is_empty() {
                candidates.clear();
                return Ok(());
            }
            let store = (&*versions, arena.meta(), arena.data());
            let step = if TIMED { CHARGE_BEAT } else { candidates.len() };
            let mut unpaid = 0;
            for from in (0..candidates.len()).step_by(step) {
                let to = (from + step).min(candidates.len());
                if TIMED {
                    deadline.charge(DeadlineSite::StorageRead, to - from)?;
                }
                for i in from..to {
                    let row_id = candidates[i];
                    if let Some((writer, row)) = visible_batch_row::<_, TIMED>(
                        row_id,
                        store,
                        &checker,
                        reader.txn_id,
                        (deadline, &mut unpaid),
                    )? {
                        // The output can only overwrite candidates already read.
                        candidates[rows.len() - start] = writer;
                        rows.push((row_id, row));
                    }
                }
            }
        }
        candidates.truncate(rows.len() - start);
        Ok(())
    }

    /// Counts visible versions for batch operations (COUNT optimization)
    ///
    /// This is an optimized version of get_visible_versions_batch that only counts
    /// visible rows without cloning their data. Used for COUNT(*) subqueries.
    ///
    /// Uses parallel processing for large batches (>1000 row_ids) to leverage
    /// multiple CPU cores for visibility checking.
    pub fn count_visible_versions_batch(&self, row_ids: &[i64], reader: Reader<'_>) -> usize {
        if self.closed.load(Ordering::Acquire) || row_ids.is_empty() {
            return 0;
        }

        let checker = match self.visibility_checker.as_ref() {
            Some(c) => reader.over(&**c),
            None => return 0,
        };
        let txn_id = reader.txn_id;

        /// Minimum batch size before enabling parallel processing
        #[cfg(feature = "parallel")]
        const PARALLEL_THRESHOLD: usize = 1000;
        /// Chunk size for parallel processing
        #[cfg(feature = "parallel")]
        const PARALLEL_CHUNK_SIZE: usize = 512;

        // Lock ordering: versions first, then arena (matches commit path)
        // Clone CowBTree for parallel path (O(1) Arc clone of root node)
        let versions = self.versions.read().clone();
        let arena_guard = self.arena.read_guard();
        let arena_meta = arena_guard.meta();

        #[cfg(feature = "parallel")]
        if row_ids.len() >= PARALLEL_THRESHOLD {
            return row_ids
                .par_chunks(PARALLEL_CHUNK_SIZE)
                .map(|chunk| {
                    let mut chunk_count = 0;
                    for &row_id in chunk {
                        // Speculative arena probe: O(1) for auto-increment PKs
                        if row_id > 0 {
                            let probe_idx = (row_id - 1) as usize;
                            if probe_idx < arena_meta.len() {
                                let meta = arena_meta[probe_idx];
                                if meta.row_id == row_id && checker.is_visible(meta.txn_id, txn_id)
                                {
                                    if meta.deleted_at_txn_id == 0
                                        || !checker.is_visible(meta.deleted_at_txn_id, txn_id)
                                    {
                                        chunk_count += 1;
                                    }
                                    continue;
                                }
                            }
                        }

                        // CowBTree fallback: O(log n)
                        if let Some(chain) = versions.get(row_id) {
                            let head_txn_id = chain.version.txn_id;
                            let head_deleted_at = chain.version.deleted_at_txn_id;

                            if checker.is_visible(head_txn_id, txn_id) {
                                if head_deleted_at == 0
                                    || !checker.is_visible(head_deleted_at, txn_id)
                                {
                                    chunk_count += 1;
                                }
                                continue;
                            }

                            let mut current: Option<&VersionChainEntry> =
                                chain.prev.as_ref().map(|b| b.as_ref());
                            while let Some(e) = current {
                                if checker.is_visible(e.version.txn_id, txn_id) {
                                    if e.version.deleted_at_txn_id == 0
                                        || !checker.is_visible(e.version.deleted_at_txn_id, txn_id)
                                    {
                                        chunk_count += 1;
                                    }
                                    break;
                                }
                                current = e.prev.as_ref().map(|b| b.as_ref());
                            }
                        }
                    }
                    chunk_count
                })
                .sum();
        }

        // Sequential path for small batches (or when parallel feature is disabled)
        let mut count = 0;
        for &row_id in row_ids {
            // Speculative arena probe: O(1) for auto-increment PKs
            if row_id > 0 {
                let probe_idx = (row_id - 1) as usize;
                if probe_idx < arena_meta.len() {
                    let meta = arena_meta[probe_idx];
                    if meta.row_id == row_id && checker.is_visible(meta.txn_id, txn_id) {
                        if meta.deleted_at_txn_id == 0
                            || !checker.is_visible(meta.deleted_at_txn_id, txn_id)
                        {
                            count += 1;
                        }
                        continue;
                    }
                }
            }

            // CowBTree fallback: O(log n)
            if let Some(chain) = versions.get(row_id) {
                let head_txn_id = chain.version.txn_id;
                let head_deleted_at = chain.version.deleted_at_txn_id;

                if checker.is_visible(head_txn_id, txn_id) {
                    if head_deleted_at == 0 || !checker.is_visible(head_deleted_at, txn_id) {
                        count += 1;
                    }
                    continue;
                }

                let mut current: Option<&VersionChainEntry> =
                    chain.prev.as_ref().map(|b| b.as_ref());
                while let Some(e) = current {
                    if checker.is_visible(e.version.txn_id, txn_id) {
                        if e.version.deleted_at_txn_id == 0
                            || !checker.is_visible(e.version.deleted_at_txn_id, txn_id)
                        {
                            count += 1;
                        }
                        break;
                    }
                    current = e.prev.as_ref().map(|b| b.as_ref());
                }
            }
        }
        count
    }

    /// Gets visible versions for batch update operations
    ///
    /// Returns (row_id, row_data, original_version) for each visible row.
    /// The original_version, its commit stamp kept, is used for write-set
    /// tracking to avoid redundant lookups.
    ///
    /// This is optimized for UPDATE operations where we need to:
    /// 1. Read the current row data
    /// 2. Track the original version for conflict detection
    /// 3. Skip redundant lookups during put
    ///
    /// `deadline` is charged each older version a chain walk passes.
    pub fn get_visible_versions_for_update(
        &self,
        row_ids: &[i64],
        txn_id: i64,
        deadline: Deadline,
    ) -> crate::core::Result<Vec<(i64, Row, RowVersion)>> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("vs.get_visible_versions_for_update");
        match deadline.is_none() {
            true => self.versions_for_update::<false>(row_ids, txn_id, deadline),
            false => self.versions_for_update_timed(row_ids, txn_id, deadline),
        }
    }

    /// [`Self::versions_for_update`] charged, compiled apart so the untimed
    /// loop holds no charge
    #[inline(never)]
    fn versions_for_update_timed(
        &self,
        row_ids: &[i64],
        txn_id: i64,
        deadline: Deadline,
    ) -> crate::core::Result<Vec<(i64, Row, RowVersion)>> {
        self.versions_for_update::<true>(row_ids, txn_id, deadline)
    }

    /// [`Self::get_visible_versions_for_update`]; `TIMED` charges `deadline`
    /// each older version a chain walk passes
    #[inline(always)]
    fn versions_for_update<const TIMED: bool>(
        &self,
        row_ids: &[i64],
        txn_id: i64,
        deadline: Deadline,
    ) -> crate::core::Result<Vec<(i64, Row, RowVersion)>> {
        if self.closed.load(Ordering::Acquire) {
            return Ok(Vec::new());
        }

        let checker = match self.visibility_checker.as_ref() {
            Some(c) => c,
            None => return Ok(Vec::new()),
        };

        let mut results = Vec::with_capacity(row_ids.len());

        // Clone CowBTree to release read lock early, allowing concurrent commits
        let versions = self.snapshot_versions();

        for &row_id in row_ids {
            if let Some(chain) = versions.get(row_id) {
                // FAST PATH: Check HEAD version first - O(1) for common case
                let head_txn_id = chain.version.txn_id;
                let head_deleted_at = chain.version.deleted_at_txn_id;

                if checker.is_visible(head_txn_id, txn_id) {
                    // HEAD is visible - check if deleted
                    if head_deleted_at == 0 || !checker.is_visible(head_deleted_at, txn_id) {
                        results.push((row_id, chain.version.data.clone(), chain.version.clone()));
                    }
                    continue;
                }

                // SLOW PATH: HEAD not visible - traverse chain for older versions
                let mut current: Option<&VersionChainEntry> =
                    chain.prev.as_ref().map(|b| b.as_ref());
                while let Some(e) = current {
                    if TIMED {
                        deadline.charge(DeadlineSite::StorageRead, 1)?;
                    }
                    let version_txn_id = e.version.txn_id;
                    let deleted_at_txn_id = e.version.deleted_at_txn_id;

                    if checker.is_visible(version_txn_id, txn_id) {
                        if deleted_at_txn_id == 0 || !checker.is_visible(deleted_at_txn_id, txn_id)
                        {
                            results.push((row_id, e.version.data.clone(), e.version.clone()));
                        }
                        break;
                    }
                    current = e.prev.as_ref().map(|b| b.as_ref());
                }
            }
        }

        Ok(results)
    }

    /// Returns all row IDs in the version store (sorted)
    pub fn get_all_row_ids(&self) -> Vec<i64> {
        if self.closed.load(Ordering::Acquire) {
            return Vec::new();
        }

        // Clone tree to avoid holding lock for the duration of iteration
        let versions = self.versions.read().clone();
        versions.keys().collect()
    }

    /// [`Self::collect_seen_row_ids_into`] for a reader of the newest
    /// committed state: while no commit publishes here every chain is
    /// committed, so every id is added without a visibility check
    pub fn collect_decided_row_ids_into(
        &self,
        reader: Reader<'_>,
        dest: &mut crate::common::KeySet<i64>,
    ) {
        if self.closed.load(Ordering::Acquire) {
            return;
        }
        let versions = self.versions.read();
        if self.publish_epoch_if_quiet().is_some() {
            dest.reserve(versions.len().saturating_sub(dest.len()));
            for key in versions.keys() {
                dest.insert(key);
            }
            return;
        }
        drop(versions);
        self.collect_seen_row_ids_into(reader, dest);
    }

    /// [`Self::collect_decided_row_ids_into`] for one row, or, when `seen`,
    /// [`Self::collect_seen_row_ids_into`]; the reader is built only when
    /// a version must be checked
    pub fn has_decided_row<'r>(
        &self,
        reader: impl FnOnce() -> Reader<'r>,
        row_id: i64,
        seen: bool,
    ) -> bool {
        let versions = self.versions.read();
        let Some(chain) = versions.get(row_id) else {
            return false;
        };
        if !seen && self.publishing.load(Ordering::SeqCst) == 0 {
            return true;
        }
        let Some(checker) = self.visibility_checker.as_ref() else {
            return false;
        };
        let reader = reader();
        let meter = (Deadline::NONE, &mut 0);
        let seen = chain_seen::<_, false>(&reader.over(&**checker), reader.txn_id, chain, meter);
        matches!(seen, Ok(true))
    }

    /// Adds the row ids whose chain holds a version `reader` sees, a delete
    /// included: that version, not any sealed copy, decides the row for it
    pub fn collect_seen_row_ids_into(
        &self,
        reader: Reader<'_>,
        dest: &mut crate::common::KeySet<i64>,
    ) {
        let seen = self.seen_row_ids(reader);
        dest.reserve(seen.len().saturating_sub(dest.len()));
        for row_id in seen {
            dest.insert(row_id);
        }
    }

    /// [`Self::collect_seen_row_ids_into`] inserting each id into `dest` as
    /// it is met, `deadline` charged each version passed
    pub fn insert_seen_row_ids(
        &self,
        reader: Reader<'_>,
        dest: &mut crate::common::KeySet<i64>,
        deadline: Deadline,
    ) -> crate::core::Result<()> {
        if self.closed.load(Ordering::Acquire) {
            return Ok(());
        }
        let Some(checker) = self.visibility_checker.as_ref() else {
            return Ok(());
        };
        let checker = reader.over(&**checker);
        // The root only under the lock: the set grows with it let go
        let versions = self.snapshot_versions();
        let mut unpaid = 0usize;
        for (&row_id, chain) in versions.iter() {
            let meter = (deadline, &mut unpaid);
            if chain_seen::<_, true>(&checker, reader.txn_id, chain, meter)? {
                dest.insert(row_id);
            }
        }
        Ok(())
    }

    /// The ids [`Self::collect_seen_row_ids_into`] adds, in a buffer that
    /// grows only by them, so the set it fills grows once
    fn seen_row_ids(&self, reader: Reader<'_>) -> Vec<i64> {
        let mut seen = Vec::new();
        if self.closed.load(Ordering::Acquire) {
            return seen;
        }
        let Some(checker) = self.visibility_checker.as_ref() else {
            return seen;
        };
        let checker = reader.over(&**checker);
        let versions = self.versions.read();
        let mut unpaid = 0usize;
        for (&row_id, chain) in versions.iter() {
            let meter = (Deadline::NONE, &mut unpaid);
            if matches!(
                chain_seen::<_, false>(&checker, reader.txn_id, chain, meter),
                Ok(true)
            ) {
                seen.push(row_id);
            }
        }
        seen
    }

    /// Returns all row IDs that are visible to the given transaction
    ///
    /// OPTIMIZATION: Single-pass iteration with O(1) lock acquisition instead of O(N).
    /// Uses the same HEAD-first visibility pattern as count_visible_rows.
    pub fn get_all_visible_row_ids(&self, reader: Reader<'_>) -> Vec<i64> {
        if self.closed.load(Ordering::Acquire) {
            return Vec::new();
        }

        let checker = match self.visibility_checker.as_ref() {
            Some(c) => reader.over(&**c),
            None => return Vec::new(),
        };
        let txn_id = reader.txn_id;

        // FAST PATH: Scan the arena's heads; dropped if a publish overlapped
        if let Some(epoch) = self.arena_window(&checker, reader) {
            let arena_guard = self.arena.read_guard();
            let arena_meta = arena_guard.meta();
            let arena_len = arena_guard.len();

            if arena_len > 0 {
                let mut visible_row_ids = Vec::with_capacity(arena_len);
                for meta in arena_meta {
                    if meta.txn_id != 0
                        && meta.deleted_at_txn_id == 0
                        && checker.is_visible(meta.txn_id, txn_id)
                    {
                        visible_row_ids.push(meta.row_id);
                    }
                }
                if self.publish_epoch_if_quiet() == Some(epoch) {
                    return visible_row_ids;
                }
            }
        }

        // SLOW PATH: Full CowBTree iteration
        let versions = self.versions.read().clone();
        let mut visible_row_ids = Vec::with_capacity(versions.len());

        for (&row_id, chain) in versions.iter() {
            // FAST PATH: Check HEAD version first - O(1) for common case
            let head_txn_id = chain.version.txn_id;
            let head_deleted_at = chain.version.deleted_at_txn_id;

            if checker.is_visible(head_txn_id, txn_id) {
                // HEAD is visible - check if deleted
                if head_deleted_at == 0 || !checker.is_visible(head_deleted_at, txn_id) {
                    visible_row_ids.push(row_id);
                }
                continue;
            }

            // SLOW PATH: HEAD not visible - traverse chain for older versions
            let mut current: Option<&VersionChainEntry> = chain.prev.as_ref().map(|b| b.as_ref());
            while let Some(e) = current {
                let version_txn_id = e.version.txn_id;
                let deleted_at_txn_id = e.version.deleted_at_txn_id;

                if checker.is_visible(version_txn_id, txn_id) {
                    if deleted_at_txn_id == 0 || !checker.is_visible(deleted_at_txn_id, txn_id) {
                        visible_row_ids.push(row_id);
                    }
                    break;
                }
                current = e.prev.as_ref().map(|b| b.as_ref());
            }
        }

        visible_row_ids
    }

    /// Count visible non-deleted rows in a single pass (optimized for row_count)
    ///
    /// OPTIMIZATION: This method counts rows in O(1) lock acquisition instead of O(N)
    /// by iterating through versions once without cloning any row data.
    pub fn count_visible_rows(
        &self,
        reader: Reader<'_>,
        deadline: Deadline,
    ) -> crate::core::Result<usize> {
        if self.closed.load(Ordering::Acquire) {
            return Ok(0);
        }

        let checker = match self.visibility_checker.as_ref() {
            Some(c) => reader.over(&**c),
            None => return Ok(0),
        };
        let txn_id = reader.txn_id;

        // FAST PATH: Count the arena's heads; dropped if a publish overlapped
        if let Some(epoch) = self.arena_window(&checker, reader) {
            let arena_guard = self.arena.read_guard();
            let arena_meta = arena_guard.meta();
            let arena_len = arena_guard.len();

            if arena_len > 0 {
                let mut count = 0usize;
                for metas in arena_meta.chunks(CHARGE_BEAT) {
                    deadline.charge(DeadlineSite::StorageRead, metas.len())?;
                    for meta in metas {
                        if meta.txn_id != 0
                            && meta.deleted_at_txn_id == 0
                            && checker.is_visible(meta.txn_id, txn_id)
                        {
                            count += 1;
                        }
                    }
                }
                if self.publish_epoch_if_quiet() == Some(epoch) {
                    return Ok(count);
                }
            }
        }

        // SLOW PATH: Full CowBTree iteration
        let mut count = 0;
        let mut unpaid = 0;
        let versions = self.versions.read().clone();
        for chain in versions.values() {
            unpaid += 1;
            if unpaid == CHARGE_BEAT {
                unpaid = 0;
                deadline.charge(DeadlineSite::StorageRead, CHARGE_BEAT)?;
            }
            // FAST PATH: Check HEAD version first - O(1) for common case
            let head_txn_id = chain.version.txn_id;
            let head_deleted_at = chain.version.deleted_at_txn_id;

            if checker.is_visible(head_txn_id, txn_id) {
                // HEAD is visible - check if deleted
                if head_deleted_at == 0 || !checker.is_visible(head_deleted_at, txn_id) {
                    count += 1;
                }
                continue;
            }

            // SLOW PATH: HEAD not visible - traverse chain for older versions
            let mut current: Option<&VersionChainEntry> = chain.prev.as_ref().map(|b| b.as_ref());
            while let Some(e) = current {
                unpaid += 1;
                if unpaid == CHARGE_BEAT {
                    unpaid = 0;
                    deadline.charge(DeadlineSite::StorageRead, CHARGE_BEAT)?;
                }
                let version_txn_id = e.version.txn_id;
                let deleted_at_txn_id = e.version.deleted_at_txn_id;

                if checker.is_visible(version_txn_id, txn_id) {
                    if deleted_at_txn_id == 0 || !checker.is_visible(deleted_at_txn_id, txn_id) {
                        count += 1;
                    }
                    break;
                }
                current = e.prev.as_ref().map(|b| b.as_ref());
            }
        }

        Ok(count)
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

    /// Check if a transaction requires snapshot isolation visibility checks.
    /// When true, the O(1) committed_row_count is inaccurate because it includes
    /// rows committed after this transaction's snapshot point.
    #[inline]
    /// Marks a commit's publish, from its index updates until its versions
    /// are visible or undone, so a reader that trusts the index order can
    /// stand down
    pub fn begin_publish(self: &Arc<Self>, commit_seq: i64) -> PublishGuard {
        self.newest_commit_seq
            .fetch_max(commit_seq, Ordering::SeqCst);
        self.publishing.fetch_add(1, Ordering::SeqCst);
        PublishGuard {
            store: Arc::clone(self),
        }
    }

    /// Holds new commits off the table until the returned hold goes, once
    /// those publishing now are done: an index filled and added under it
    /// misses no row a commit publishes. None when another build holds the
    /// table, or a publication is still running, at `deadline`
    pub fn hold_commits_for_index(
        &self,
        deadline: crate::common::time_compat::Instant,
    ) -> Option<IndexBuildHold<'_>> {
        while self
            .index_build
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::index_build_waiting();
            if cfg!(target_arch = "wasm32")
                || crate::common::time_compat::Instant::now() >= deadline
            {
                return None;
            }
            #[cfg(not(target_arch = "wasm32"))]
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
        let hold = IndexBuildHold(self);
        self.wait_until_quiet(deadline).then_some(hold)
    }

    /// Whether an index build holds the table: a publication outside a
    /// commit counts in no commit the build waits for, so it asks once its
    /// place is taken; see [`Self::published_early_by`]
    fn index_building(&self) -> bool {
        self.index_build.load(Ordering::SeqCst)
    }

    /// Whether `txn_id` published rows here outside its commit, or is
    /// publishing them: asked by a build that holds the table, as an index
    /// filled from the committed rows would miss them once it commits
    pub(crate) fn published_early_by(&self, txn_id: i64) -> bool {
        (self.visibility_checker.as_ref())
            .is_some_and(|checker| checker.published_early(txn_id, self))
    }

    /// Whether any open transaction published rows here outside its
    /// commit, or is publishing them; see [`Self::published_early_by`]
    pub(crate) fn published_early_by_any(&self) -> bool {
        (self.visibility_checker.as_ref())
            .is_some_and(|checker| checker.published_early_by_any(self))
    }

    /// Admits a GC pass until the guard goes; None once a column change
    /// closed the table. The count is taken before the layout is read and
    /// the change closes before it reads the count, so one sees the other
    pub fn admit_gc(&self) -> Option<GcAdmission<'_>> {
        self.publishing.fetch_add(1, Ordering::SeqCst);
        if is_closed(self.layout.load(Ordering::SeqCst)) {
            self.publishing.fetch_sub(1, Ordering::SeqCst);
            return None;
        }
        Some(GcAdmission {
            store: self,
            removed: false,
        })
    }

    /// Closes the table for a change of a column's definition: GC passes are
    /// refused from here, commits by the layout checks, and those counted
    /// before are waited for with `wait_until_quiet`
    pub fn close_for_column_change(&self) {
        let _schema = self.schema.write();
        self.layout.fetch_add(1, Ordering::SeqCst);
    }

    /// Opens the table a column change closed
    pub fn open_after_column_change(&self) {
        let _schema = self.schema.write();
        debug_assert!(is_closed(self.layout()), "opened a table not closed");
        self.layout.fetch_add(1, Ordering::AcqRel);
    }

    /// Waits until no publication counted before the close is running;
    /// false when one still is at `deadline`
    pub fn wait_until_quiet(&self, deadline: crate::common::time_compat::Instant) -> bool {
        while self.publishing.load(Ordering::SeqCst) != 0 {
            // Single-threaded: a publication still running never finishes
            if cfg!(target_arch = "wasm32")
                || crate::common::time_compat::Instant::now() >= deadline
            {
                return false;
            }
            #[cfg(not(target_arch = "wasm32"))]
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
        true
    }

    /// Whether a version in the store, a head or behind one, was written or
    /// deleted by a transaction `open` names
    pub fn holds_versions_of(&self, open: &dyn Fn(i64) -> bool) -> bool {
        let of_open = |v: &RowVersion| {
            open(v.txn_id) || (v.deleted_at_txn_id != 0 && open(v.deleted_at_txn_id))
        };
        let root = self.snapshot_versions();
        for (_, chain) in root.iter() {
            if of_open(&chain.version) {
                return true;
            }
            let mut behind = chain.prev.as_ref();
            while let Some(node) = behind {
                if of_open(&node.version) {
                    return true;
                }
                behind = node.prev.as_ref();
            }
        }
        false
    }

    /// The publish epoch while no commit is publishing; None while one is.
    /// Equal values before and after a read mean no publish overlapped it.
    pub fn publish_epoch_if_quiet(&self) -> Option<u64> {
        if self.publishing.load(Ordering::SeqCst) != 0 {
            return None;
        }
        Some(self.publish_epoch.load(Ordering::SeqCst))
    }

    /// Whether `view` sees every commit that published here. Asked after a
    /// quiet epoch and before the same epoch is read again, it holds for the
    /// newest committed state read in between
    pub fn view_sees_newest(&self, view: &StatementView) -> bool {
        self.newest_commit_seq.load(Ordering::SeqCst) <= view.floor()
    }

    /// The commits complete now
    #[inline]
    pub fn commit_cut(&self) -> CommitCut {
        self.visibility_checker
            .as_ref()
            .map_or_else(CommitCut::every, |checker| checker.commit_cut())
    }

    /// Notes, before a commit changes an index entry, that it does
    pub fn note_index_change(&self) {
        let seq = self.newest_commit_seq.load(Ordering::SeqCst);
        self.index_seq.fetch_max(seq, Ordering::SeqCst);
    }

    /// Notes, before a change takes an entry out of an index or builds one,
    /// that it does: the entries may then miss a row an older view sees
    pub fn note_index_removal(&self) {
        let seq = self.newest_commit_seq.load(Ordering::SeqCst);
        self.index_removal_seq.fetch_max(seq, Ordering::SeqCst);
        self.index_seq.fetch_max(seq, Ordering::SeqCst);
    }

    /// Notes, before a commit adds or removes a row, that it does
    pub fn note_membership_change(&self) {
        let seq = self.newest_commit_seq.load(Ordering::SeqCst);
        self.membership_seq.fetch_max(seq, Ordering::SeqCst);
    }

    /// The token under which the indexes hold the keys `view` sees: no
    /// wholesale change running, and every commit that changed an entry
    /// visible to it. A probe answers when the same token holds after it
    pub fn index_token(&self, view: &StatementView) -> Option<u64> {
        self.token(&self.index_seq, view)
    }

    /// The token under which the indexes name every row `view` sees under
    /// a key, and maybe rows it does not: a probe's rows are read through
    /// the view and their keys checked again
    pub fn candidate_token(&self, view: &StatementView) -> Option<u64> {
        self.token(&self.index_removal_seq, view)
    }

    /// Publishes, before a commit takes its first entry out of an index, the
    /// keys it takes out
    pub(crate) fn publish_removals(&self, removals: &Arc<Removals>) {
        self.removal_seq.fetch_max(removals.seq, Ordering::SeqCst);
        let mut history = self.removal_history.write();
        history.publishing.push(Arc::clone(removals));
        self.removals_in_flight.fetch_add(1, Ordering::SeqCst);
    }

    /// The row a commit other than the one at `own_seq` took the key
    /// `values` of the unique `index` from, while that commit is not yet
    /// visible or undone: the row holds the key until then, and a check
    /// judges it as one the index names
    #[inline]
    pub(crate) fn removed_key_holder(
        &self,
        index: &dyn Index,
        values: &[Value],
        own_seq: i64,
    ) -> Option<i64> {
        if self.removals_in_flight.load(Ordering::SeqCst) == 0 {
            return None;
        }
        self.removed_key_holder_in_flight(index, values, own_seq)
    }

    #[cold]
    fn removed_key_holder_in_flight(
        &self,
        index: &dyn Index,
        values: &[Value],
        own_seq: i64,
    ) -> Option<i64> {
        let identity = self.history_identity(index)?;
        let history = self.removal_history.read();
        (history.publishing.iter())
            .filter(|removals| removals.seq != own_seq)
            .find_map(|removals| removals.row_of_key(identity, values))
    }

    /// The commits whose removals ended, counted as each ends: a check that
    /// read the index before one ended and its removals after reads again,
    /// the key it missed being back in the index
    #[inline]
    pub(crate) fn removals_ended(&self) -> u64 {
        self.removals_ended.load(Ordering::SeqCst)
    }

    /// Moves a commit's removals, once it is visible or undone with its
    /// entries put back, among the ended ones, stamped with the sequence
    /// current under the lock, and drops the oldest past the budget
    pub(crate) fn end_removals(&self, removals: &Arc<Removals>) {
        let mut dropped: SmallVec<[Arc<Removals>; 2]> = SmallVec::new();
        {
            let mut history = self.removal_history.write();
            let Some(at) = history
                .publishing
                .iter()
                .position(|held| Arc::ptr_eq(held, removals))
            else {
                return;
            };
            let held = history.publishing.swap_remove(at);
            self.removals_ended.fetch_add(1, Ordering::SeqCst);
            self.removals_in_flight.fetch_sub(1, Ordering::SeqCst);
            let stamp = self
                .visibility_checker
                .as_ref()
                .map_or(i64::MAX, |checker| checker.get_current_sequence());
            history.appended += removals.entries as u64;
            history.bytes += removals.bytes;
            let appended = history.appended;
            history.ended.push_back((stamp, appended, held));
            while history.bytes > REMOVAL_HISTORY_BYTES {
                let Some((stamp, _, oldest)) = history.ended.pop_front() else {
                    break;
                };
                history.bytes -= oldest.bytes;
                history.evicted_stamp = history.evicted_stamp.max(stamp);
                dropped.push(oldest);
            }
        }
        // The keys go outside the lock
        drop(dropped);
    }

    /// Puts back the key `values` a failed commit took out of `index` for
    /// `row_id`. A commit that added the key since, while the published
    /// `removals` were in flight, meets them at the check that follows its
    /// add and takes its entry out: the put-back waits for that, and the
    /// removals end only after it. An entry no commit takes out (an index
    /// that failed to remove it) ends the wait after [`RESTORE_WAIT`]
    pub(crate) fn restore_removed_key(
        &self,
        index: &dyn Index,
        values: &[Value],
        row_id: i64,
        removals: Option<&Removals>,
    ) {
        let mut waits = None;
        let mut deadline = None;
        loop {
            match index.add(values, row_id, row_id) {
                Err(Error::UniqueConstraint { .. }) => {}
                _ => return,
            }
            let waits = *waits.get_or_insert_with(|| {
                index.index_type() != crate::core::IndexType::PrimaryKey
                    && removals.is_some_and(|removals| {
                        self.history_identity(index).is_some_and(|identity| {
                            removals.row_of_key(identity, values) == Some(row_id)
                        })
                    })
            });
            if !waits || index.get_row_ids_equal(values).contains(&row_id) {
                return;
            }
            let now = crate::common::time_compat::Instant::now();
            if now >= *deadline.get_or_insert(now + RESTORE_WAIT) {
                return;
            }
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::restore_add_refused();
            std::thread::yield_now();
        }
    }

    /// [`Self::restore_removed_key`] for a batch, put back at once when no
    /// other commit took one of its keys
    pub(crate) fn restore_removed_keys(
        &self,
        index: &dyn Index,
        batch: &[(i64, &[Value])],
        removals: Option<&Removals>,
    ) {
        if batch.is_empty() || index.add_batch_slice(batch).is_ok() {
            return;
        }
        for &(row_id, values) in batch {
            self.restore_removed_key(index, values, row_id, removals);
        }
    }

    /// Hands `out` the removals of the commits `view` does not see, and says
    /// whether those are all of them within the probe budget
    pub(crate) fn removals_unseen(
        &self,
        view: &StatementView,
        out: &mut SmallVec<[Arc<Removals>; 4]>,
    ) -> bool {
        if self.removal_seq.load(Ordering::SeqCst) <= view.floor() {
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::removal_history_read(0);
            return true;
        }
        let history = self.removal_history.read();
        if history.evicted_stamp >= view.seq() {
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::removal_history_read(2);
            return false;
        }
        let from = history
            .ended
            .partition_point(|(stamp, _, _)| *stamp < view.seq());
        let before = match from {
            0 => history
                .ended
                .front()
                .map_or(history.appended, |(_, upto, first)| {
                    upto - first.entries as u64
                }),
            _ => history.ended[from - 1].1,
        };
        let publishing: usize = history
            .publishing
            .iter()
            .filter(|removals| !view.sees_commit(removals.seq))
            .map(|removals| removals.entries)
            .sum();
        if publishing + (history.appended - before) as usize > REMOVAL_PROBE_CAP {
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::removal_history_read(3);
            return false;
        }
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::removal_history_read(1);
        out.extend(
            history
                .publishing
                .iter()
                .chain(history.ended.range(from..).map(|(_, _, removals)| removals))
                .filter(|removals| !view.sees_commit(removals.seq))
                .cloned(),
        );
        true
    }

    /// The token under which the committed row count is `view`'s
    pub fn membership_token(&self, view: &StatementView) -> Option<u64> {
        self.token(&self.membership_seq, view)
    }

    fn token(&self, seq: &AtomicI64, view: &StatementView) -> Option<u64> {
        let epoch = self.index_epoch.load(Ordering::SeqCst);
        (epoch.is_multiple_of(2) && seq.load(Ordering::SeqCst) <= view.floor()).then_some(epoch)
    }

    /// Marks a wholesale change of the indexes or rows begun or ended
    fn move_index_epoch(&self) {
        self.index_epoch.fetch_add(1, Ordering::SeqCst);
    }

    /// The epoch a pass over the arena's heads may answer `reader` under, or
    /// None when the chains must be walked: rows are claimed, the reader
    /// reads a snapshot, a commit is publishing, or its view excludes a
    /// commit that published here. The pass answers only if the epoch holds
    fn arena_window<C: VisibilityChecker + ?Sized>(
        &self,
        checker: &ReaderChecker<'_, '_, C>,
        reader: Reader<'_>,
    ) -> Option<u64> {
        // Read before the checks: a commit that ends between the two moves it
        let epoch = self.publish_epoch_if_quiet()?;
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::arena_epoch_read();
        if !self.uncommitted_writes.read().is_empty()
            || checker.needs_snapshot_isolation(reader.txn_id)
            || reader
                .view
                .is_some_and(|view| self.newest_commit_seq.load(Ordering::SeqCst) > view.floor())
        {
            return None;
        }
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::arena_window_opened();
        Some(epoch)
    }

    pub fn needs_snapshot_isolation(&self, txn_id: i64) -> bool {
        self.visibility_checker
            .as_ref()
            .is_some_and(|c| c.needs_snapshot_isolation(txn_id))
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
        after_check();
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

    /// Extract the rows whose head is visible to `txn_id` and live, AND the
    /// root they were read from. Used by seal: `classify_sealed_rows`
    /// compares each copied head's `txn_id` with the current head's.
    pub fn extract_for_seal(&self, txn_id: i64) -> (RowVec, ExtractionSnapshot) {
        let Some(checker) = self.visibility_checker.as_ref() else {
            return self.extract_heads(Some(0), |_| false);
        };
        self.extract_heads(None, |v| {
            checker.is_visible(v.txn_id, txn_id)
                && (v.deleted_at_txn_id == 0 || !checker.is_visible(v.deleted_at_txn_id, txn_id))
        })
    }

    /// Extract committed rows for seal, filtered by commit_seq cutoff.
    /// Only includes rows committed at or before `commit_seq_cutoff`, ensuring
    /// the snapshots and views that see the cutoff can still see those rows
    /// after they move to cold storage. A view's cutoff may be 0.
    pub fn extract_for_seal_with_cutoff(
        &self,
        commit_seq_cutoff: i64,
    ) -> (RowVec, ExtractionSnapshot) {
        let Some(checker) = self.visibility_checker.as_ref() else {
            return self.extract_heads(Some(0), |_| false);
        };
        // The live rows, not the deleted heads the root also keeps
        self.extract_heads(Some(self.committed_row_count()), |v| {
            checker.is_visible(v.txn_id, i64::MAX)
                && checker.is_committed_before(v.txn_id, commit_seq_cutoff)
                && !(v.deleted_at_txn_id != 0
                    && checker.is_visible(v.deleted_at_txn_id, i64::MAX)
                    && checker.is_committed_before(v.deleted_at_txn_id, commit_seq_cutoff))
        })
    }

    /// The rows of one captured root whose head `copies` accepts, and the
    /// root, room reserved for `reserve` rows or else one per head. Only heads
    /// are copied, never an older version behind a head that is not yet
    /// visible: such a row stays hot for a later seal
    fn extract_heads(
        &self,
        reserve: Option<usize>,
        copies: impl Fn(&RowVersion) -> bool,
    ) -> (RowVec, ExtractionSnapshot) {
        let root = self.snapshot_versions();
        let mut rows = RowVec::new();
        if !self.closed.load(Ordering::Acquire) {
            rows.reserve(reserve.unwrap_or(root.len()));
            for (&row_id, chain) in root.iter() {
                if copies(&chain.version) {
                    rows.push((row_id, chain.version.data.clone()));
                }
            }
        }
        (rows, ExtractionSnapshot { inner: root })
    }

    /// Returns all visible rows using RowVec for zero-allocation reuse.
    ///
    /// The returned `RowVec` auto-returns to cache on drop. `deadline` is
    /// charged a leaf of the rows read at a time
    #[inline]
    pub fn get_all_visible_rows_cached(
        &self,
        reader: Reader<'_>,
        deadline: Deadline,
    ) -> crate::core::Result<RowVec> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("vs.get_all_visible_rows_cached");
        match deadline.is_none() {
            true => self.all_visible_rows::<false>(reader, deadline),
            false => self.all_visible_rows::<true>(reader, deadline),
        }
    }

    /// [`Self::get_all_visible_rows_cached`]; `TIMED` charges `deadline` a
    /// leaf of the rows read at a time. Each copy stays out of its caller,
    /// which keeps the row copy inlined in its loop
    #[inline(never)]
    fn all_visible_rows<const TIMED: bool>(
        &self,
        reader: Reader<'_>,
        deadline: Deadline,
    ) -> crate::core::Result<RowVec> {
        let mut result = RowVec::new();

        if self.closed.load(Ordering::Acquire) {
            return Ok(result);
        }

        let checker = match self.visibility_checker.as_ref() {
            Some(c) => reader.over(&**c),
            None => return Ok(result),
        };
        let txn_id = reader.txn_id;

        // Clone CowBTree to release read lock early, allowing concurrent commits
        let versions = self.snapshot_versions();

        // Ensure capacity
        let current_capacity = result.capacity();
        let needed = versions.len();
        if current_capacity < needed {
            result.reserve(needed - current_capacity);
        }
        let keep = |row_id, row: &Row| {
            result.push((row_id, row.clone()));
            Ok(())
        };
        if TIMED {
            visit_timed(versions.iter_chunks(), &checker, txn_id, deadline, keep)?;
        } else {
            let collected = visit_visible(versions.iter_chunks(), &checker, txn_id, keep);
            debug_assert!(collected.is_ok());
        }
        Ok(result)
    }

    /// Returns all visible rows with their original RowVersions for UPDATE operations.
    ///
    /// This is optimized for UPDATE operations that need to track the original version
    /// for conflict detection. By returning the RowVersion along with the row data,
    /// callers can avoid redundant `get_visible_version()` calls during the put phase.
    ///
    /// Returns: Vec of (row_id, row_data, original_version) tuples.
    #[inline]
    pub fn get_all_visible_rows_for_update(
        &self,
        txn_id: i64,
        deadline: Deadline,
    ) -> crate::core::Result<Vec<(i64, Row, RowVersion)>> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("vs.get_all_visible_rows_for_update");
        match deadline.is_none() {
            true => self.rows_for_update::<false>(txn_id, deadline),
            false => self.rows_for_update_timed(txn_id, deadline),
        }
    }

    /// [`Self::rows_for_update`] charged, compiled apart so the untimed
    /// loop holds no charge
    #[inline(never)]
    fn rows_for_update_timed(
        &self,
        txn_id: i64,
        deadline: Deadline,
    ) -> crate::core::Result<Vec<(i64, Row, RowVersion)>> {
        self.rows_for_update::<true>(txn_id, deadline)
    }

    /// [`Self::get_all_visible_rows_for_update`]; `TIMED` charges `deadline`
    /// each older version a chain walk passes
    #[inline(always)]
    fn rows_for_update<const TIMED: bool>(
        &self,
        txn_id: i64,
        deadline: Deadline,
    ) -> crate::core::Result<Vec<(i64, Row, RowVersion)>> {
        if self.closed.load(Ordering::Acquire) {
            return Ok(Vec::new());
        }

        let checker = match self.visibility_checker.as_ref() {
            Some(c) => c,
            None => return Ok(Vec::new()),
        };

        let current_seq = checker.get_current_sequence();

        // Clone CowBTree to release read lock early, allowing concurrent commits
        let versions = self.snapshot_versions();

        let mut result: Vec<(i64, Row, RowVersion)> = Vec::with_capacity(versions.len());

        for (&row_id, chain) in versions.iter() {
            deadline.charge(DeadlineSite::StorageUpdate, 1)?;
            // FAST PATH: Check HEAD version first - O(1) for common case
            let head_txn_id = chain.version.txn_id;
            let head_deleted_at = chain.version.deleted_at_txn_id;

            if checker.is_visible(head_txn_id, txn_id) {
                // HEAD is visible - check if deleted
                if head_deleted_at == 0 || !checker.is_visible(head_deleted_at, txn_id) {
                    let mut version_copy = chain.version.clone();
                    version_copy.create_time = current_seq;
                    result.push((row_id, chain.version.data.clone(), version_copy));
                }
                continue;
            }

            // SLOW PATH: HEAD not visible - traverse chain for older versions
            let mut current: Option<&VersionChainEntry> = chain.prev.as_ref().map(|b| b.as_ref());
            while let Some(e) = current {
                if TIMED {
                    deadline.charge(DeadlineSite::StorageUpdate, 1)?;
                }
                let version_txn_id = e.version.txn_id;
                let deleted_at_txn_id = e.version.deleted_at_txn_id;

                if checker.is_visible(version_txn_id, txn_id) {
                    if deleted_at_txn_id == 0 || !checker.is_visible(deleted_at_txn_id, txn_id) {
                        let mut version_copy = e.version.clone();
                        version_copy.create_time = current_seq;
                        result.push((row_id, e.version.data.clone(), version_copy));
                    }
                    break;
                }
                current = e.prev.as_ref().map(|b| b.as_ref());
            }
        }

        Ok(result)
    }

    /// Get all visible rows for UPDATE with filter applied BEFORE cloning.
    ///
    /// This is a performance optimization for UPDATE operations with WHERE clauses.
    /// Instead of fetching all rows and then filtering, we filter during the scan
    /// to avoid allocating Row objects for non-matching rows.
    ///
    /// Returns (row_id, Row, RowVersion) tuples - the RowVersion is needed for
    /// MVCC conflict detection during the update. A row `hidden` names is
    /// left out, before a filter that can fail is asked of it; an error on a
    /// row `forgives` names, asked only then, leaves that row out instead.
    pub fn get_all_visible_rows_for_update_filtered(
        &self,
        txn_id: i64,
        filter: &dyn crate::storage::expression::Expression,
        hidden: impl Fn(i64) -> bool,
        forgives: impl Fn(i64) -> bool,
        deadline: Deadline,
    ) -> crate::core::Result<Vec<(i64, Row, RowVersion)>> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("vs.get_all_visible_rows_for_update_filtered");
        let keep = (filter, hidden, forgives);
        match deadline.is_none() {
            true => self.filtered_for_update::<false>(txn_id, keep, deadline),
            false => self.filtered_for_update_timed(txn_id, keep, deadline),
        }
    }

    /// [`Self::filtered_for_update`] charged, compiled apart so the untimed
    /// loop holds no charge
    #[inline(never)]
    fn filtered_for_update_timed(
        &self,
        txn_id: i64,
        keep: (
            &dyn crate::storage::expression::Expression,
            impl Fn(i64) -> bool,
            impl Fn(i64) -> bool,
        ),
        deadline: Deadline,
    ) -> crate::core::Result<Vec<(i64, Row, RowVersion)>> {
        self.filtered_for_update::<true>(txn_id, keep, deadline)
    }

    /// [`Self::get_all_visible_rows_for_update_filtered`]; `TIMED` charges
    /// `deadline` each older version a chain walk passes
    #[inline(always)]
    fn filtered_for_update<const TIMED: bool>(
        &self,
        txn_id: i64,
        (filter, hidden, forgives): (
            &dyn crate::storage::expression::Expression,
            impl Fn(i64) -> bool,
            impl Fn(i64) -> bool,
        ),
        deadline: Deadline,
    ) -> crate::core::Result<Vec<(i64, Row, RowVersion)>> {
        if self.closed.load(Ordering::Acquire) {
            return Ok(Vec::new());
        }

        let checker = match self.visibility_checker.as_ref() {
            Some(c) => c,
            None => return Ok(Vec::new()),
        };

        let current_seq = checker.get_current_sequence();

        // Compile the filter once at the start for speedup in hot loop
        let schema = self.schema.read();
        let compiled_filter = CompiledFilter::compile(filter, &schema);
        drop(schema); // Release lock early
        let fully = compiled_filter.is_fully_compiled();
        let fallible = !fully && filter.can_fail();
        let matches_row =
            |row: &Row| compiled_passes(filter, fallible, &compiled_filter, fully, row);

        // Clone CowBTree to release read lock early, allowing concurrent commits
        let versions = self.snapshot_versions();

        // Single-pass: read, filter, and collect in one loop
        let mut result: Vec<(i64, Row, RowVersion)> = Vec::with_capacity(versions.len() / 4);

        for (&row_id, chain) in versions.iter() {
            deadline.charge(DeadlineSite::StorageUpdate, 1)?;
            // Before a filter that can fail, after one that cannot
            if fallible && hidden(row_id) {
                continue;
            }
            // FAST PATH: Check HEAD version first - O(1) for common case
            let head_txn_id = chain.version.txn_id;
            let head_deleted_at = chain.version.deleted_at_txn_id;

            if checker.is_visible(head_txn_id, txn_id) {
                // HEAD is visible - check if deleted
                if (head_deleted_at == 0 || !checker.is_visible(head_deleted_at, txn_id))
                    && matches_row(&chain.version.data).or_else(|error| {
                        if forgives(row_id) {
                            Ok(false)
                        } else {
                            Err(error)
                        }
                    })?
                    && (fallible || !hidden(row_id))
                {
                    let mut version_copy = chain.version.clone();
                    version_copy.create_time = current_seq;
                    result.push((row_id, chain.version.data.clone(), version_copy));
                }
                continue;
            }

            // SLOW PATH: HEAD not visible - traverse chain for older versions
            let mut current: Option<&VersionChainEntry> = chain.prev.as_ref().map(|b| b.as_ref());
            while let Some(e) = current {
                if TIMED {
                    deadline.charge(DeadlineSite::StorageUpdate, 1)?;
                }
                let version_txn_id = e.version.txn_id;
                let deleted_at_txn_id = e.version.deleted_at_txn_id;

                if checker.is_visible(version_txn_id, txn_id) {
                    if (deleted_at_txn_id == 0 || !checker.is_visible(deleted_at_txn_id, txn_id))
                        && matches_row(&e.version.data).or_else(|error| {
                            if forgives(row_id) {
                                Ok(false)
                            } else {
                                Err(error)
                            }
                        })?
                        && (fallible || !hidden(row_id))
                    {
                        let mut version_copy = e.version.clone();
                        version_copy.create_time = current_seq;
                        result.push((row_id, e.version.data.clone(), version_copy));
                    }
                    break;
                }
                current = e.prev.as_ref().map(|b| b.as_ref());
            }
        }

        Ok(result)
    }

    /// Get visible rows with limit and offset applied at the storage layer.
    ///
    /// # True Early Termination
    /// Iteration is ordered by row_id, enabling true
    /// early termination: skip `offset` visible rows, then collect `limit` rows
    /// and stop iterating.
    ///
    /// # Arguments
    /// * `txn_id` - Transaction ID for visibility check
    /// * `limit` - Maximum number of rows to return
    /// * `offset` - Number of rows to skip before collecting
    /// * `deadline` - Charged a leaf of the rows read at a time
    pub fn get_visible_rows_with_limit(
        &self,
        reader: Reader<'_>,
        limit: usize,
        offset: usize,
        deadline: Deadline,
    ) -> crate::core::Result<RowVec> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("vs.get_visible_rows_with_limit");
        match deadline.is_none() {
            true => self.rows_with_limit::<false>(reader, (limit, offset), deadline),
            false => self.rows_with_limit_timed(reader, (limit, offset), deadline),
        }
    }

    /// [`Self::get_visible_rows_with_limit`]; `TIMED` charges `deadline` a
    /// leaf of the rows read at a time
    #[inline(always)]
    fn rows_with_limit<const TIMED: bool>(
        &self,
        reader: Reader<'_>,
        (limit, offset): (usize, usize),
        deadline: Deadline,
    ) -> crate::core::Result<RowVec> {
        if self.closed.load(Ordering::Acquire) || limit == 0 {
            return Ok(RowVec::new());
        }

        let checker = match self.visibility_checker.as_ref() {
            Some(c) => reader.over(&**c),
            None => return Ok(RowVec::new()),
        };
        let txn_id = reader.txn_id;

        // Clone CowBTree to release read lock early, allowing concurrent commits
        let versions = self.snapshot_versions();

        // Collect with early termination
        // A user-supplied limit can be i64::MAX; only pre-allocate what
        // the store could actually return
        let mut result = RowVec::with_capacity(limit.min(4096));
        let mut skipped = 0usize;
        let mut unpaid = 0usize;
        if TIMED {
            for (ids, chains) in versions.iter_chunks() {
                deadline.charge(DeadlineSite::StorageRead, ids.len())?;
                let bounds = (limit, offset, &mut skipped);
                let into = (&mut result, (deadline, &mut unpaid));
                let leaf = ids.iter().zip(chains);
                if limited_rows_into::<_, true>(leaf, &checker, txn_id, bounds, into)? {
                    break;
                }
            }
        } else {
            let bounds = (limit, offset, &mut skipped);
            let into = (&mut result, (deadline, &mut unpaid));
            limited_rows_into::<_, false>(versions.iter(), &checker, txn_id, bounds, into)?;
        }
        Ok(result)
    }

    /// [`Self::rows_with_limit`] charged, compiled apart so the untimed
    /// loop holds no charge
    #[inline(never)]
    fn rows_with_limit_timed(
        &self,
        reader: Reader<'_>,
        bounds: (usize, usize),
        deadline: Deadline,
    ) -> crate::core::Result<RowVec> {
        self.rows_with_limit::<true>(reader, bounds, deadline)
    }

    /// The row ids visible to `txn_id`, in key order, leaving out the ones
    /// in `exclude` and stopping after `limit` of them; `deadline` is
    /// charged a leaf of the ids read at a time
    pub fn visible_row_ids_excluding(
        &self,
        reader: Reader<'_>,
        exclude: &crate::common::I64Set,
        limit: usize,
        deadline: Deadline,
    ) -> crate::core::Result<Vec<i64>> {
        match deadline.is_none() {
            true => self.ids_excluding::<false>(reader, (exclude, limit), deadline),
            false => self.ids_excluding_timed(reader, (exclude, limit), deadline),
        }
    }

    /// [`Self::visible_row_ids_excluding`]; `TIMED` charges `deadline` a
    /// leaf of the ids read at a time
    #[inline(always)]
    fn ids_excluding<const TIMED: bool>(
        &self,
        reader: Reader<'_>,
        (exclude, limit): (&crate::common::I64Set, usize),
        deadline: Deadline,
    ) -> crate::core::Result<Vec<i64>> {
        if self.closed.load(Ordering::Acquire) || limit == 0 {
            return Ok(Vec::new());
        }
        let checker = match self.visibility_checker.as_ref() {
            Some(c) => reader.over(&**c),
            None => return Ok(Vec::new()),
        };
        let txn_id = reader.txn_id;
        // Read under the lock rather than cloning the tree: the walk stops
        // at the limit, and a full one only reads keys and heads
        let versions = self.versions.read();
        let mut result = Vec::with_capacity(limit.min(4096));
        let keep = (exclude, limit);
        let mut unpaid = 0usize;
        if TIMED {
            for (ids, chains) in versions.iter_chunks() {
                deadline.charge(DeadlineSite::StorageRead, ids.len())?;
                let leaf = ids.iter().zip(chains);
                let into = (&mut result, (deadline, &mut unpaid));
                if ids_excluding_into::<_, true>(leaf, &checker, txn_id, keep, into)? {
                    break;
                }
            }
        } else {
            let into = (&mut result, (deadline, &mut unpaid));
            ids_excluding_into::<_, false>(versions.iter(), &checker, txn_id, keep, into)?;
        }
        Ok(result)
    }

    /// [`Self::ids_excluding`] charged, compiled apart so the untimed loop
    /// holds no charge
    #[inline(never)]
    fn ids_excluding_timed(
        &self,
        reader: Reader<'_>,
        keep: (&crate::common::I64Set, usize),
        deadline: Deadline,
    ) -> crate::core::Result<Vec<i64>> {
        self.ids_excluding::<true>(reader, keep, deadline)
    }

    /// Get visible rows with LIMIT (with early termination).
    ///
    /// Note: Functionally identical to get_visible_rows_with_limit. Kept for API compatibility.
    #[inline]
    pub fn get_visible_rows_with_limit_unordered(
        &self,
        reader: Reader<'_>,
        limit: usize,
        offset: usize,
        deadline: Deadline,
    ) -> crate::core::Result<RowVec> {
        // Delegate to the sorted version
        self.get_visible_rows_with_limit(reader, limit, offset, deadline)
    }

    /// Collect visible rows ordered by row_id (PRIMARY KEY) with efficient OFFSET/LIMIT
    ///
    /// This method uses range iteration to efficiently skip OFFSET rows
    /// without cloning them, providing O(offset + limit) complexity instead of
    /// O(n) for full materialization.
    ///
    /// # Arguments
    /// * `txn_id` - Transaction ID for visibility checks
    /// * `ascending` - If true, iterate from smallest to largest row_id
    /// * `limit` - Maximum number of rows to return
    /// * `offset` - Number of visible rows to skip before collecting
    ///
    /// # Returns
    /// Vector of rows in row_id order, or None if iteration fails
    pub fn collect_rows_pk_ordered(
        &self,
        reader: Reader<'_>,
        ascending: bool,
        limit: usize,
        offset: usize,
    ) -> Option<RowVec> {
        // An untimed read charges nothing, so it raises no error
        self.pk_ordered::<false>(reader, ascending, (limit, offset), Deadline::NONE)
            .unwrap_or_default()
    }

    /// [`Self::collect_rows_pk_ordered`] charging `deadline` each chain it
    /// reads and each run of older versions it passes; compiled apart so
    /// the untimed loop holds no charge
    #[inline(never)]
    pub(crate) fn collect_rows_pk_ordered_charged(
        &self,
        reader: Reader<'_>,
        ascending: bool,
        (limit, offset): (usize, usize),
        deadline: Deadline,
    ) -> crate::core::Result<Option<RowVec>> {
        self.pk_ordered::<true>(reader, ascending, (limit, offset), deadline)
    }

    /// [`Self::collect_rows_pk_ordered`]; `TIMED` charges `deadline` a run
    /// of the chains and older versions read
    #[inline(always)]
    fn pk_ordered<const TIMED: bool>(
        &self,
        reader: Reader<'_>,
        ascending: bool,
        (limit, offset): (usize, usize),
        deadline: Deadline,
    ) -> crate::core::Result<Option<RowVec>> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("vs.collect_rows_pk_ordered");
        if self.closed.load(Ordering::Acquire) || limit == 0 {
            return Ok(Some(RowVec::new()));
        }

        let checker = match self.visibility_checker.as_ref() {
            Some(c) => reader.over(&**c),
            None => return Ok(Some(RowVec::new())),
        };
        let txn_id = reader.txn_id;

        // Clone CowBTree to release read lock early, allowing concurrent commits
        let versions = self.snapshot_versions();

        // Collect with offset/limit
        // Cap capacity to avoid overflow when limit is usize::MAX
        let capacity = limit.min(versions.len()).min(10_000);
        let mut result = RowVec::with_capacity(capacity);
        let mut skipped = 0usize;
        let mut unpaid = 0usize;

        if ascending {
            // Forward iteration with early termination
            for (row_id, chain) in versions.iter() {
                // Inline visibility check
                let mut current: Option<&VersionChainEntry> = Some(chain);
                while let Some(entry) = current {
                    if TIMED {
                        deadline.charge_one(DeadlineSite::StorageRead, &mut unpaid)?;
                    }
                    if checker.is_visible(entry.version.txn_id, txn_id) {
                        if entry.version.deleted_at_txn_id == 0
                            || !checker.is_visible(entry.version.deleted_at_txn_id, txn_id)
                        {
                            // Found visible entry
                            if skipped < offset {
                                skipped += 1;
                            } else {
                                result.push((*row_id, entry.version.data.clone()));
                                if result.len() >= limit {
                                    return Ok(Some(result));
                                }
                            }
                        }
                        break;
                    }
                    current = entry.prev.as_ref().map(|b| b.as_ref());
                }
            }
        } else {
            // Reverse iteration with early termination: O(limit + offset) instead of O(n)
            for (&row_id, chain) in versions.iter_rev() {
                let mut current: Option<&VersionChainEntry> = Some(chain);
                while let Some(entry) = current {
                    if TIMED {
                        deadline.charge_one(DeadlineSite::StorageRead, &mut unpaid)?;
                    }
                    if checker.is_visible(entry.version.txn_id, txn_id) {
                        if entry.version.deleted_at_txn_id == 0
                            || !checker.is_visible(entry.version.deleted_at_txn_id, txn_id)
                        {
                            if skipped < offset {
                                skipped += 1;
                            } else {
                                result.push((row_id, entry.version.data.clone()));
                                if result.len() >= limit {
                                    return Ok(Some(result));
                                }
                            }
                        }
                        break;
                    }
                    current = entry.prev.as_ref().map(|b| b.as_ref());
                }
            }
        }

        Ok(Some(result))
    }

    /// Collect visible rows using keyset pagination (WHERE id > X ORDER BY id LIMIT Y)
    ///
    /// This method uses range iteration starting from a specific row_id,
    /// providing O(limit) complexity instead of O(n) for full table scans.
    ///
    /// # Arguments
    /// * `txn_id` - Transaction ID for visibility checks
    /// * `start_after_row_id` - Start iteration after this row_id (exclusive, for id > X)
    /// * `start_from_row_id` - Start iteration from this row_id (inclusive, for id >= X)
    /// * `ascending` - If true, iterate from smallest to largest row_id
    /// * `limit` - Maximum number of rows to return
    ///
    /// # Returns
    /// RowVec of (row_id, row) pairs in row_id order
    pub fn collect_rows_keyset(
        &self,
        reader: Reader<'_>,
        start_after_row_id: Option<i64>,
        start_from_row_id: Option<i64>,
        ascending: bool,
        limit: usize,
        deadline: Deadline,
    ) -> crate::core::Result<RowVec> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("vs.collect_rows_keyset");
        if self.closed.load(Ordering::Acquire) || limit == 0 {
            return Ok(RowVec::new());
        }

        let checker = match self.visibility_checker.as_ref() {
            Some(c) => reader.over(&**c),
            None => return Ok(RowVec::new()),
        };
        let txn_id = reader.txn_id;

        // Clone CowBTree to release read lock early, allowing concurrent commits
        let versions = self.snapshot_versions();

        // Helper to find visible version and get row data
        let find_visible_row =
            |chain: &VersionChainEntry, unpaid: &mut usize| -> crate::core::Result<Option<Row>> {
                let mut current: Option<&VersionChainEntry> = Some(chain);
                while let Some(e) = current {
                    let version_txn_id = e.version.txn_id;
                    let deleted_at_txn_id = e.version.deleted_at_txn_id;

                    if checker.is_visible(version_txn_id, txn_id) {
                        if deleted_at_txn_id != 0 && checker.is_visible(deleted_at_txn_id, txn_id) {
                            break; // Row is deleted
                        }

                        return Ok(Some(e.version.data.clone()));
                    }
                    current = e.prev.as_ref().map(|b| b.as_ref());
                    // Each older version read counts as an entry
                    *unpaid += 1;
                    if *unpaid == CHARGE_BEAT {
                        *unpaid = 0;
                        deadline.charge(DeadlineSite::StorageRead, CHARGE_BEAT)?;
                    }
                }
                Ok(None)
            };

        // Determine range bounds
        let start_bound = if let Some(after_id) = start_after_row_id {
            std::ops::Bound::Excluded(after_id)
        } else if let Some(from_id) = start_from_row_id {
            std::ops::Bound::Included(from_id)
        } else {
            std::ops::Bound::Unbounded
        };

        // Collect with early termination
        // A user-supplied limit can be i64::MAX; only pre-allocate what
        // the store could actually return
        let mut result = RowVec::with_capacity(limit.min(4096));
        // Entries no snapshot sees are walked past uncounted by the limit
        let mut unpaid = 0;

        if ascending {
            for (&row_id, chain) in versions.range((start_bound, std::ops::Bound::Unbounded::<i64>))
            {
                unpaid += 1;
                if unpaid == CHARGE_BEAT {
                    unpaid = 0;
                    deadline.charge(DeadlineSite::StorageRead, CHARGE_BEAT)?;
                }
                if let Some(row_data) = find_visible_row(chain, &mut unpaid)? {
                    result.push((row_id, row_data));
                    if result.len() >= limit {
                        break;
                    }
                }
            }
        } else {
            // Reverse range iteration with early termination: O(limit) instead of O(n)
            for (&row_id, chain) in
                versions.range_rev((start_bound, std::ops::Bound::Unbounded::<i64>))
            {
                unpaid += 1;
                if unpaid == CHARGE_BEAT {
                    unpaid = 0;
                    deadline.charge(DeadlineSite::StorageRead, CHARGE_BEAT)?;
                }
                if let Some(row_data) = find_visible_row(chain, &mut unpaid)? {
                    result.push((row_id, row_data));
                    if result.len() >= limit {
                        break;
                    }
                }
            }
        }
        deadline.charge(DeadlineSite::StorageRead, unpaid)?;

        Ok(result)
    }

    /// Get all visible rows with filter applied during collection
    /// This saves memory by not allocating space for non-matching rows
    ///
    /// # Performance
    ///
    /// The filter expression is compiled into a `CompiledFilter` at the start
    /// to eliminate virtual dispatch overhead in the hot loop. This provides
    /// ~3-5x speedup for filter-heavy queries.
    pub fn get_all_visible_rows_filtered(
        &self,
        reader: Reader<'_>,
        filter: &dyn crate::storage::expression::Expression,
        deadline: Deadline,
    ) -> crate::core::Result<RowVec> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("vs.get_all_visible_rows_filtered");
        if self.closed.load(Ordering::Acquire) {
            return Ok(RowVec::new());
        }

        let checker = match self.visibility_checker.as_ref() {
            Some(c) => reader.over(&**c),
            None => return Ok(RowVec::new()),
        };
        let txn_id = reader.txn_id;

        // Compile the filter once at the start for ~3-5x speedup in hot loop
        // CompiledFilter eliminates virtual dispatch via enum-based specialization
        let schema = self.schema.read();
        let compiled_filter = CompiledFilter::compile(filter, &schema);
        drop(schema); // Release lock early
        let fully = compiled_filter.is_fully_compiled();
        let fallible = !fully && filter.can_fail();
        let matches_row =
            |row: &Row| compiled_passes(filter, fallible, &compiled_filter, fully, row);

        // Clone CowBTree to release read lock early, allowing concurrent commits
        let versions = self.snapshot_versions();

        // Single-pass: read, filter, and collect in one loop
        let mut result = RowVec::with_capacity(versions.len() / 4);
        let keep = |row_id, row: &Row| {
            if matches_row(row)? {
                result.push((row_id, row.clone()));
            }
            Ok(())
        };
        match deadline.is_none() {
            true => visit_visible(versions.iter_chunks(), &checker, txn_id, keep)?,
            false => visit_timed(versions.iter_chunks(), &checker, txn_id, deadline, keep)?,
        }
        Ok(result)
    }

    /// The rows a scan reads a leaf at a time, taken now; None when the
    /// store reads no row
    pub(crate) fn hot_rows(self: &Arc<Self>) -> Option<HotRows> {
        if self.closed.load(Ordering::Acquire) || self.visibility_checker.is_none() {
            return None;
        }
        let versions = self.snapshot_versions();
        Some(HotRows {
            store: Arc::clone(self),
            leaves: versions.leaves(),
            last: (0, false),
            held: versions.len(),
        })
    }

    /// The rows of `ids`, read later from the root taken now
    pub(crate) fn hot_ids(self: &Arc<Self>, ids: crate::core::RowIdVec) -> Option<HotIds> {
        if self.closed.load(Ordering::Acquire) || self.visibility_checker.is_none() {
            return None;
        }
        Some(HotIds {
            store: Arc::clone(self),
            root: self.snapshot_versions(),
            ids,
            at: 0,
            unpaid: 0,
        })
    }

    /// Iterate visible rows matching a filter with early termination via callback.
    ///
    /// Calls `callback(row_id, row_data)` for each matching row. The callback
    /// returns `true` to continue or `false` to stop iteration.
    /// This avoids materializing all matching rows into a Vec. A row `hidden`
    /// names is left out, before a filter that can fail is asked of it.
    /// `deadline` is charged a leaf of the rows read at a time.
    pub fn for_each_visible_filtered<F>(
        &self,
        reader: Reader<'_>,
        filter: &dyn crate::storage::expression::Expression,
        hidden: impl Fn(i64) -> bool,
        deadline: Deadline,
        callback: F,
    ) -> crate::core::Result<()>
    where
        F: FnMut(i64, Row) -> bool,
    {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("vs.for_each_visible_filtered");
        match deadline.is_none() {
            true => self.filtered_each::<false>(reader, filter, hidden, deadline, callback),
            false => self.filtered_each_timed(reader, filter, hidden, deadline, callback),
        }
    }

    /// [`Self::for_each_visible_filtered`]; `TIMED` charges `deadline` a
    /// leaf of the rows read at a time
    #[inline(always)]
    fn filtered_each<const TIMED: bool>(
        &self,
        reader: Reader<'_>,
        filter: &dyn crate::storage::expression::Expression,
        hidden: impl Fn(i64) -> bool,
        deadline: Deadline,
        mut callback: impl FnMut(i64, Row) -> bool,
    ) -> crate::core::Result<()> {
        if self.closed.load(Ordering::Acquire) {
            return Ok(());
        }

        let checker = match self.visibility_checker.as_ref() {
            Some(c) => reader.over(&**c),
            None => return Ok(()),
        };
        let txn_id = reader.txn_id;

        let schema = self.schema.read();
        let compiled_filter = CompiledFilter::compile(filter, &schema);
        drop(schema);
        let fully = compiled_filter.is_fully_compiled();
        let fallible = !fully && filter.can_fail();
        let matches_row =
            |row: &Row| compiled_passes(filter, fallible, &compiled_filter, fully, row);

        let versions = self.snapshot_versions();
        let keep = (&matches_row, fallible, &hidden);
        let mut unpaid = 0usize;
        if TIMED {
            for (ids, chains) in versions.iter_chunks() {
                deadline.charge(DeadlineSite::StorageRead, ids.len())?;
                let leaf = ids.iter().zip(chains);
                let each = (&mut callback, (deadline, &mut unpaid));
                if !filtered_each_of::<_, true>(leaf, &checker, txn_id, keep, each)? {
                    break;
                }
            }
        } else {
            let each = (&mut callback, (deadline, &mut unpaid));
            filtered_each_of::<_, false>(versions.iter(), &checker, txn_id, keep, each)?;
        }
        Ok(())
    }

    /// [`Self::filtered_each`] charged, compiled apart so the untimed loop
    /// holds no charge
    #[inline(never)]
    fn filtered_each_timed(
        &self,
        reader: Reader<'_>,
        filter: &dyn crate::storage::expression::Expression,
        hidden: impl Fn(i64) -> bool,
        deadline: Deadline,
        callback: impl FnMut(i64, Row) -> bool,
    ) -> crate::core::Result<()> {
        self.filtered_each::<true>(reader, filter, hidden, deadline, callback)
    }

    /// Get visible rows with filter, limit and offset applied at the storage layer.
    ///
    /// # True Early Termination
    /// Iteration is ordered. After collecting `limit` matching rows
    /// (after skipping `offset`), we can stop iterating.
    ///
    /// # Arguments
    /// * `txn_id` - Transaction ID for visibility check
    /// * `filter` - Expression filter to apply to rows
    /// * `limit` - Maximum number of matching rows to return
    /// * `offset` - Number of matching rows to skip before collecting
    /// * `deadline` - Charged a leaf of the rows read at a time
    pub fn get_visible_rows_filtered_with_limit(
        &self,
        reader: Reader<'_>,
        filter: &dyn crate::storage::expression::Expression,
        limit: usize,
        offset: usize,
        deadline: Deadline,
    ) -> crate::core::Result<RowVec> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("vs.get_visible_rows_filtered_with_limit");
        let bounds = (limit, offset);
        match deadline.is_none() {
            true => self.filtered_with_limit::<false>(reader, filter, bounds, deadline),
            false => self.filtered_with_limit_timed(reader, filter, bounds, deadline),
        }
    }

    /// [`Self::get_visible_rows_filtered_with_limit`]; `TIMED` charges
    /// `deadline` a leaf of the rows read at a time
    #[inline(always)]
    fn filtered_with_limit<const TIMED: bool>(
        &self,
        reader: Reader<'_>,
        filter: &dyn crate::storage::expression::Expression,
        (limit, offset): (usize, usize),
        deadline: Deadline,
    ) -> crate::core::Result<RowVec> {
        if self.closed.load(Ordering::Acquire) || limit == 0 {
            return Ok(RowVec::new());
        }

        let checker = match self.visibility_checker.as_ref() {
            Some(c) => reader.over(&**c),
            None => return Ok(RowVec::new()),
        };
        let txn_id = reader.txn_id;

        // Compile the filter once at the start
        let schema = self.schema.read();
        let compiled_filter = CompiledFilter::compile(filter, &schema);
        drop(schema);
        let fully = compiled_filter.is_fully_compiled();
        let fallible = !fully && filter.can_fail();
        let matches_row =
            |row: &Row| compiled_passes(filter, fallible, &compiled_filter, fully, row);

        // Clone CowBTree to release read lock early, allowing concurrent commits
        let versions = self.snapshot_versions();

        // Collect with offset/limit and early termination
        // A user-supplied limit can be i64::MAX; only pre-allocate what
        // the store could actually return
        let mut result = RowVec::with_capacity(limit.min(4096));
        let mut skipped = 0usize;
        let mut unpaid = 0usize;
        if TIMED {
            for (ids, chains) in versions.iter_chunks() {
                deadline.charge(DeadlineSite::StorageRead, ids.len())?;
                let rows = ids.iter().zip(chains);
                let bounds = (limit, offset, &mut skipped);
                let into = (&mut result, (deadline, &mut unpaid));
                if limited_matches_into::<_, true>(
                    rows,
                    &checker,
                    txn_id,
                    &matches_row,
                    bounds,
                    into,
                )? {
                    break;
                }
            }
        } else {
            let rows = versions.iter();
            let bounds = (limit, offset, &mut skipped);
            let into = (&mut result, (deadline, &mut unpaid));
            limited_matches_into::<_, false>(rows, &checker, txn_id, &matches_row, bounds, into)?;
        }
        Ok(result)
    }

    /// [`Self::filtered_with_limit`] charged, compiled apart so the untimed
    /// loop holds no charge
    #[inline(never)]
    fn filtered_with_limit_timed(
        &self,
        reader: Reader<'_>,
        filter: &dyn crate::storage::expression::Expression,
        bounds: (usize, usize),
        deadline: Deadline,
    ) -> crate::core::Result<RowVec> {
        self.filtered_with_limit::<true>(reader, filter, bounds, deadline)
    }

    /// Get visible rows with filter and LIMIT (with early termination).
    ///
    /// Note: Functionally identical to get_visible_rows_filtered_with_limit. Kept for API compatibility.
    #[inline]
    pub fn get_visible_rows_filtered_with_limit_unordered(
        &self,
        reader: Reader<'_>,
        filter: &dyn crate::storage::expression::Expression,
        limit: usize,
        offset: usize,
        deadline: Deadline,
    ) -> crate::core::Result<RowVec> {
        // Delegate to the sorted version
        self.get_visible_rows_filtered_with_limit(reader, filter, limit, offset, deadline)
    }

    /// Compute SUM(column) without materializing full rows
    ///
    /// OPTIMIZATION: Single-pass approach that combines visibility checking with summing.
    /// Avoids Vec allocation and second iteration over indices.
    /// Returns the exact sum, for SUM and AVG to read.
    pub fn sum_column(
        &self,
        reader: Reader<'_>,
        col_idx: usize,
        deadline: Deadline,
    ) -> crate::core::Result<SumAccumulator> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("vs.sum_column");
        let checker = match self.visibility_checker.as_ref() {
            Some(c) => reader.over(&**c),
            None => return Ok(SumAccumulator::default()),
        };
        let txn_id = reader.txn_id;
        let mut sum = SumAccumulator::default();

        // FAST PATH: the arena's heads in a single pass: its sums are dropped
        // whole if a publish overlapped it.
        //
        // LOCK ORDERING: Check uncommitted_writes BEFORE acquiring arena to maintain
        // consistent ordering with truncate_all (uncommitted_writes → arena).
        if let Some(epoch) = self.arena_window(&checker, reader) {
            let declared = self.schema.read().columns.get(col_idx).map(|c| c.data_type);
            let arena_guard = self.arena.read_guard();
            let (meta, data) = (arena_guard.meta(), arena_guard.data());
            let visible = |version_txn_id| checker.is_visible(version_txn_id, txn_id);
            let heads = match declared {
                Some(DataType::Integer) => {
                    sum_heads_charged::<SUM_INTEGER>(meta, data, col_idx, visible, deadline)
                }
                Some(DataType::Float) => {
                    sum_heads_charged::<SUM_FLOAT>(meta, data, col_idx, visible, deadline)
                }
                _ => sum_heads_charged::<SUM_ANY>(meta, data, col_idx, visible, deadline),
            }?;
            if !arena_guard.is_empty() && self.publish_epoch_if_quiet() == Some(epoch) {
                return Ok(heads);
            }
            // arena_guard dropped here — no need to hold it for slow path
        }

        // SLOW PATH: the version of every chain the reader sees
        self.visit_visible_chains(
            &checker,
            txn_id,
            |row| {
                if let Some(val) = row.get(col_idx) {
                    sum.add(val);
                }
            },
            deadline,
        )?;
        Ok(sum)
    }

    /// Compute MIN(column) without materializing full rows
    ///
    /// OPTIMIZATION: Single-pass approach that combines visibility checking with min computation.
    pub fn min_column(
        &self,
        reader: Reader<'_>,
        col_idx: usize,
        deadline: Deadline,
    ) -> crate::core::Result<Option<Value>> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("vs.min_column");
        self.column_extreme(reader, col_idx, CompiledAggregate::min(), deadline)
    }

    /// Compute MAX(column) without materializing full rows
    ///
    /// OPTIMIZATION: Single-pass approach that combines visibility checking with max computation.
    pub fn max_column(
        &self,
        reader: Reader<'_>,
        col_idx: usize,
        deadline: Deadline,
    ) -> crate::core::Result<Option<Value>> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("vs.max_column");
        self.column_extreme(reader, col_idx, CompiledAggregate::max(), deadline)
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
        crate::test_failpoints::claim_batch_released(row_ids.len());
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

    /// Check if an index exists
    pub fn index_exists(&self, index_name: &str) -> bool {
        let indexes = self.indexes.read();
        indexes.contains_key(index_name)
    }

    /// The stored name a statement's `name` refers to: the exact name, else
    /// the one name equal to it under the schema's case fold. Two such names,
    /// left by a release that accepted both, are ambiguous
    pub fn resolve_index_name(&self, name: &str) -> Result<Option<String>, Error> {
        let indexes = self.indexes.read();
        if indexes.contains_key(name) {
            return Ok(Some(name.to_string()));
        }
        let folded = name.to_lowercase();
        let mut found = indexes
            .keys()
            .filter(|stored| stored.to_lowercase() == folded);
        match (found.next(), found.next()) {
            (None, _) => Ok(None),
            (Some(stored), None) => Ok(Some(stored.clone())),
            (Some(_), Some(_)) => Err(Error::InvalidArgument(format!(
                "index name '{}' matches more than one index; name it exactly",
                name
            ))),
        }
    }

    /// List all indexes
    pub fn list_indexes(&self) -> Vec<String> {
        let indexes = self.indexes.read();
        indexes
            .iter()
            .filter(|(_, entry)| entry.index.index_type() != crate::core::IndexType::PrimaryKey)
            .map(|(name, _)| name.clone())
            .collect()
    }

    /// Iterate over all indexes, calling the provided function for each with
    /// its definition's identity, under the index map's read lock: `f` must
    /// not take that lock again, as a writer queued behind it would wait on it
    /// OPTIMIZATION: Avoids collecting index names and allows early exit on error
    pub fn for_each_index<F>(&self, mut f: F) -> crate::core::Result<()>
    where
        F: FnMut(&Arc<dyn Index>, Option<u64>) -> crate::core::Result<()>,
    {
        let indexes = self.indexes.read();
        for entry in indexes.values() {
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::index_visited();
            f(&entry.index, entry.identity)?;
        }
        Ok(())
    }

    /// Whether a writer holds the index map or waits for it: no new reader
    /// may take it then
    #[cfg(feature = "test-failpoints")]
    pub fn index_map_writer_queued(&self) -> bool {
        self.indexes.try_read().is_none()
    }

    /// Iterate over unique indexes only, calling the provided function for each
    /// OPTIMIZATION: Avoids collecting index names and allows early exit on error
    pub fn for_each_unique_index<F>(&self, mut f: F) -> crate::core::Result<()>
    where
        F: FnMut(&str, &Arc<dyn Index>) -> crate::core::Result<()>,
    {
        let indexes = self.indexes.read();
        for (name, entry) in indexes.iter() {
            if entry.index.is_unique() {
                f(name, &entry.index)?;
            }
        }
        Ok(())
    }

    /// Whether a unique index of `column` alone exists
    pub(crate) fn has_unique_index_on(&self, column: usize) -> bool {
        self.indexes
            .read()
            .values()
            .any(|entry| unique_on(&entry.index, column))
    }

    /// The hot row the unique index of `column` alone holds for `value`:
    /// None without such an index, Some(None) when it holds no row
    pub(crate) fn unique_row_id(&self, column: usize, value: &Value) -> Option<Option<i64>> {
        let indexes = self.indexes.read();
        let index = indexes
            .values()
            .map(|entry| &entry.index)
            .find(|index| unique_on(index, column))?;
        Some(
            index
                .get_row_ids_equal(std::slice::from_ref(value))
                .first()
                .copied(),
        )
    }

    /// Acquire the per-table upsert mutex. Returns an owned guard.
    /// Only used for ON CONFLICT statements to serialize check+insert+commit.
    #[inline]
    pub fn acquire_upsert_lock(&self) -> parking_lot::ArcMutexGuard<parking_lot::RawMutex, ()> {
        parking_lot::Mutex::lock_arc(&self.upsert_mutex)
    }

    /// Notes whether `indexes`, held under their write lock, hold a unique
    /// index that is not the primary key's own
    fn note_unique_set(&self, indexes: &KeyMap<String, IndexEntry>) {
        let unique = indexes.values().any(|entry| {
            entry.index.is_unique()
                && entry.index.index_type() != crate::core::IndexType::PrimaryKey
        });
        self.unique_beside_key.store(unique, Ordering::Release);
        self.unique_generation.fetch_add(1, Ordering::AcqRel);
    }

    /// Moved by each change of the indexes that may change the unique ones
    pub(crate) fn unique_generation(&self) -> u64 {
        self.unique_generation.load(Ordering::Acquire)
    }

    /// Whether a unique index other than the primary key's may be in the
    /// map: a transaction tracks the keys its writes give when one is
    pub(crate) fn may_hold_unique_beside_key(&self) -> bool {
        self.unique_beside_key.load(Ordering::Acquire)
    }

    /// The unique indexes beside the key, with the generation they were
    /// read at
    fn unique_indexes_beside_key(&self) -> (u64, UniqueIndexes) {
        let generation = self.unique_generation.load(Ordering::Acquire);
        let key = self.schema().pk_column_index();
        let indexes = self.indexes.read();
        let unique = (indexes.values())
            .map(|entry| &entry.index)
            .filter(|index| unique_beside_key(&***index, key))
            .cloned()
            .collect();
        (generation, unique)
    }

    /// Add an index, with no identity until the catalog issues one
    pub fn add_index(&self, name: String, index: Arc<dyn Index>) {
        let mut indexes = self.indexes.write();
        indexes.insert(name, IndexEntry::new(index));
        self.note_unique_set(&indexes);
        // Built from the newest rows: a view that misses a commit before it
        // does not find its rows by it
        self.note_index_removal();
        self.index_epoch.fetch_add(2, Ordering::SeqCst);
    }

    /// Remove an index
    pub fn remove_index(&self, name: &str) -> Option<Arc<dyn Index>> {
        let mut indexes = self.indexes.write();
        let removed = indexes.remove(name).map(|entry| entry.index);
        self.note_unique_set(&indexes);
        removed
    }

    /// Records the identity the catalog issued to `name`'s definition,
    /// under the name exactly as the index map keys it; an index not in the
    /// map, as one whose build failed, takes none
    pub fn set_index_identity(&self, name: &str, identity: u64) {
        if let Some(entry) = self.indexes.write().get_mut(name) {
            entry.identity = Some(identity);
        }
    }

    /// The identity of `name`'s definition, None for an index the catalog
    /// has not issued one to yet
    pub fn index_identity(&self, name: &str) -> Option<u64> {
        self.indexes.read().get(name)?.identity
    }

    /// The name the removal history gives `index`'s keys: its identity, or
    /// one fixed name for the primary key, which no rename or cast reaches
    pub(crate) fn history_identity(&self, index: &dyn Index) -> Option<u64> {
        Self::history_name_of(index, || self.index_identity(index.name()))
    }

    /// [`Self::history_identity`] with the map's identity for `index` given
    fn history_name_of(index: &dyn Index, identity: impl FnOnce() -> Option<u64>) -> Option<u64> {
        if index.index_type() == crate::core::IndexType::PrimaryKey {
            return Some(u64::MAX);
        }
        identity()
    }

    /// Binds every index on column `old` to its new name `new`, each keeping
    /// its data, position and identity. A reader that trusts an index's
    /// order stands down across the swap, as across a commit's publication
    pub fn rename_index_column(&self, old: &str, new: &str) {
        // Matched as the schema resolves a column name
        let old = old.to_lowercase();
        let is_old = |column: &String| column.to_lowercase() == old;
        let mut indexes = self.indexes.write();
        let renamed: Vec<(String, Arc<dyn Index>)> = indexes
            .iter()
            .filter(|(_, entry)| entry.index.column_names().iter().any(is_old))
            .map(|(name, entry)| {
                let index = &entry.index;
                let columns: Vec<String> = index
                    .column_names()
                    .iter()
                    .map(|column| {
                        if is_old(column) {
                            new.to_string()
                        } else {
                            column.clone()
                        }
                    })
                    .collect();
                (name.clone(), index.rebound(&columns, index.column_ids()))
            })
            .collect();
        if renamed.is_empty() {
            return;
        }
        self.publishing.fetch_add(1, Ordering::SeqCst);
        for (name, index) in renamed {
            if let Some(entry) = indexes.get_mut(&name) {
                entry.index = index;
            }
        }
        // An index a transaction took before names the old column
        self.unique_generation.fetch_add(1, Ordering::AcqRel);
        self.publish_epoch.fetch_add(1, Ordering::SeqCst);
        self.index_epoch.fetch_add(2, Ordering::SeqCst);
        self.publishing.fetch_sub(1, Ordering::SeqCst);
    }

    /// Get an index by name
    pub fn get_index(&self, name: &str) -> Option<Arc<dyn Index>> {
        let indexes = self.indexes.read();
        indexes.get(name).map(|entry| Arc::clone(&entry.index))
    }

    /// The index of the column at `column` alone, found by position
    pub(crate) fn index_on(&self, column: usize) -> Option<Arc<dyn Index>> {
        self.indexes
            .read()
            .values()
            .find(|entry| entry.index.column_ids() == [column as i32])
            .map(|entry| Arc::clone(&entry.index))
    }

    /// Get an index by column name (single-column indexes only)
    pub fn get_index_by_column(&self, column_name: &str) -> Option<Arc<dyn Index>> {
        let indexes = self.indexes.read();
        for entry in indexes.values() {
            let column_names = entry.index.column_names();
            if column_names.len() == 1 && eq_names(&column_names[0], column_name) {
                return Some(Arc::clone(&entry.index));
            }
        }
        None
    }

    /// Find the best multi-column index that matches a set of predicate columns.
    /// Returns the index if predicate columns cover a prefix of the index columns (leftmost prefix rule).
    /// For example, an index on (a, b, c) can be used for queries that include (a), (a, b), or (a, b, c).
    /// The predicate columns don't need to be in the same order as the index columns.
    pub fn get_multi_column_index(
        &self,
        predicate_columns: &[&str],
    ) -> Option<(Arc<dyn Index>, usize)> {
        if predicate_columns.is_empty() {
            return None;
        }

        let indexes = self.indexes.read();
        let mut best_match: Option<(Arc<dyn Index>, usize)> = None;

        // Create a set of predicate columns for O(1) lookup
        let pred_set: KeySet<&str> = predicate_columns.iter().copied().collect();

        for index in indexes.values().map(|entry| &entry.index) {
            let index_columns = index.column_names();
            if index_columns.len() < 2 {
                continue; // Skip single-column indexes
            }

            // Count how many of the leading index columns are in the predicate set.
            // This implements the leftmost prefix rule: we can only use the index
            // if we have predicates on a contiguous prefix of the index columns.
            let mut matched = 0;
            for idx_col in index_columns.iter() {
                if pred_set.contains(idx_col.as_str()) {
                    matched += 1;
                } else {
                    // Stop at the first index column not in predicates
                    break;
                }
            }

            // Use composite index if predicate covers a leftmost prefix
            if matched >= 1 {
                // Prefer index with more matching columns
                if best_match.is_none() || matched > best_match.as_ref().unwrap().1 {
                    best_match = Some((index.clone(), matched));
                }
            }
        }

        best_match
    }

    /// Get all indexes as Arc clones - avoids String allocation and repeated lookups
    /// OPTIMIZATION: Arc clones are cheap (atomic increment), uses SmallVec for ≤4 indexes
    #[inline]
    pub fn get_all_indexes(&self) -> SmallVec<[Arc<dyn Index>; 4]> {
        let indexes = self.indexes.read();
        indexes
            .values()
            .map(|entry| Arc::clone(&entry.index))
            .collect()
    }

    /// Every index and, at the same position, its definition's identity,
    /// read under the one lock that holds both
    fn indexes_with_identities(&self) -> IndexesWithIdentities {
        let indexes = self.indexes.read();
        let mut out = (SmallVec::new(), SmallVec::new());
        for entry in indexes.values() {
            out.0.push(Arc::clone(&entry.index));
            out.1.push(entry.identity);
        }
        out
    }

    /// Borrow the indexes map under a read lock — no Arc clones, no allocations.
    #[inline]
    pub(crate) fn indexes_read(
        &self,
    ) -> parking_lot::RwLockReadGuard<'_, KeyMap<String, IndexEntry>> {
        self.indexes.read()
    }

    /// Get column indices and names for all non-PK unique indexes.
    /// Used by commit-time cold revalidation.
    pub fn get_unique_non_pk_index_columns(&self) -> Vec<(Vec<usize>, Vec<String>)> {
        let key = self.schema().pk_column_index();
        let indexes = self.indexes.read();
        (indexes.values())
            .filter(|entry| unique_beside_key(&*entry.index, key))
            .map(|entry| {
                let idx = &entry.index;
                let at = idx.column_ids().iter().map(|&id| id as usize).collect();
                (at, idx.column_names().to_vec())
            })
            .collect()
    }

    /// The indexes a volume's side file holds entries for, as `kind_for`
    /// admits them, other than the primary key, by identity. An index the
    /// catalog has not issued an identity to is left out: nothing can be
    /// built or served for it.
    pub fn side_index_defs(&self) -> Vec<SideIndexDef> {
        let mut result = Vec::new();
        self.side_index_defs_into(&mut result);
        result
    }

    /// The same definitions, into a buffer the caller keeps
    pub fn side_index_defs_into(&self, result: &mut Vec<SideIndexDef>) {
        result.clear();
        self.side_index_defs_in(result);
        result.sort_unstable_by_key(|def| def.identity);
    }

    /// The same definitions handed to `each` one at a time, in no order,
    /// once the index locks are let go; a table of four such indexes or
    /// fewer collects them on the stack
    pub fn for_each_side_index_def(&self, mut each: impl FnMut(SideIndexDef)) {
        let mut defs: smallvec::SmallVec<[SideIndexDef; 4]> = smallvec::SmallVec::new();
        self.side_index_defs_in(&mut defs);
        for def in defs {
            each(def);
        }
    }

    /// The definitions, added to `out` under the index locks
    fn side_index_defs_in(&self, out: &mut impl Extend<SideIndexDef>) {
        use crate::core::types::IndexType;
        use crate::storage::volume::side_index::{kind_for, Component, Domain};
        let schema = self.schema();
        let pk = schema.pk_column_index();
        let indexes = self.indexes.read();
        'indexes: for entry in indexes.values() {
            let idx = &entry.index;
            let index_type = idx.index_type();
            if !matches!(
                index_type,
                IndexType::BTree | IndexType::Hash | IndexType::MultiColumn
            ) {
                continue;
            }
            let Some(identity) = entry.identity else {
                continue;
            };
            let mut components: smallvec::SmallVec<[Component; 4]> = smallvec::SmallVec::new();
            for name in idx.column_names() {
                let Some(column) = schema.columns.iter().position(|c| eq_names(&c.name, name))
                else {
                    continue 'indexes;
                };
                let Some(domain) = Domain::of(schema.columns[column].data_type) else {
                    continue 'indexes;
                };
                components.push(Component {
                    column: column as u32,
                    domain,
                });
            }
            if components.len() == 1 && pk == Some(components[0].column as usize) {
                continue;
            }
            let Some(kind) = kind_for(index_type, &components) else {
                continue;
            };
            out.extend(std::iter::once(SideIndexDef {
                identity,
                components,
                kind,
                index_type,
            }));
        }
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

    // =========================================================================
    // Recovery Functions (for WAL replay)
    // =========================================================================

    /// Apply a recovered row version during WAL replay
    ///
    /// This is used during database recovery to apply row versions from the WAL.
    /// Unlike normal operations, this directly adds the version without visibility checks.
    /// Also updates any existing indexes with the new row data.
    /// Also updates the auto_increment counter if row_id is higher than current.
    ///
    /// Duplicate Detection: If the row already exists with identical data (same values),
    /// the version is skipped to avoid duplicate entries in the version chain. This can
    /// occur when snapshot and WAL both contain the same committed data due to race
    /// conditions during snapshot creation.
    pub fn apply_recovered_version(&self, row_id: i64, mut version: RowVersion) {
        // Recovered state is the open point's, before every stamp of this run
        version.create_time = 0;
        let is_deleted = version.is_deleted();
        let row_data = version.data.clone();

        // Check for duplicate: if row already exists with identical data, skip adding
        // This prevents duplicate version chain entries when both snapshot and WAL
        // contain the same row data (can happen due to race conditions during snapshot)
        // No need to clone tree for single-row lookup - just hold read guard
        let replaced = {
            let versions = self.versions.read();
            match versions.get(row_id) {
                Some(existing_entry) => {
                    let existing = &existing_entry.version;
                    // Check if data is identical (both deleted status and row data)
                    if existing.is_deleted() == is_deleted && existing.data == row_data {
                        // Identical data already exists, skip to avoid duplicate
                        // Still update auto_increment counter
                        if row_id > 0 {
                            self.set_auto_increment_counter(row_id);
                        }
                        return;
                    }
                    (!existing.is_deleted()).then(|| existing.data.clone())
                }
                None => None,
            }
        };

        // Add the version to the store
        self.add_version(row_id, version);

        // The row's keys in the indexes are the version's it replaces
        if let Some(old_data) = replaced {
            self.remove_from_indexes(row_id, &old_data);
        }

        // Update auto_increment counter if this row_id is higher
        // This ensures the counter is restored to at least the max seen row_id
        if row_id > 0 {
            self.set_auto_increment_counter(row_id);
        }

        // Update indexes with the new row data (if not deleted)
        if !is_deleted {
            let indexes = self.indexes.read();
            for index in indexes.values().map(|entry| &entry.index) {
                let column_ids = index.column_ids();
                if column_ids.is_empty() {
                    continue;
                }
                if column_ids.len() == 1 {
                    let col_id = column_ids[0] as usize;
                    if let Some(value) = row_data.get(col_id) {
                        let _ = index.add(std::slice::from_ref(value), row_id, row_id);
                    }
                } else {
                    let values: Vec<crate::core::Value> = column_ids
                        .iter()
                        .map(|&col_id| {
                            row_data
                                .get(col_id as usize)
                                .cloned()
                                .unwrap_or(crate::core::Value::Null(crate::core::DataType::Null))
                        })
                        .collect();
                    let _ = index.add(&values, row_id, row_id);
                }
            }
        }
    }

    // A checkerless store has no snapshot view, but deletion still needs the live index key.
    fn checkerless_index_row(&self, row_id: i64) -> Option<Row> {
        if self.visibility_checker.is_some() || self.closed.load(Ordering::Acquire) {
            return None;
        }
        self.versions
            .read()
            .get(row_id)
            .filter(|entry| !entry.version.is_deleted())
            .map(|entry| entry.version.data.clone())
    }

    /// Mark a row as deleted during WAL replay
    ///
    /// This creates a deleted version for the row during recovery.
    /// Also removes the row from any existing indexes.
    pub fn mark_deleted(&self, row_id: i64, txn_id: i64) {
        // Get the old row data for index removal BEFORE creating the deleted version
        let old_row = self
            .get_visible_version(row_id, txn_id.into())
            .map(|v| v.data)
            .or_else(|| self.checkerless_index_row(row_id));

        // Create a deleted version (empty data with deleted flag)
        let deleted_version = RowVersion {
            txn_id,
            deleted_at_txn_id: txn_id,
            data: Row::new(),
            create_time: 0,
        };
        self.add_version(row_id, deleted_version);

        // Remove from indexes using old row data
        if let Some(old_data) = old_row {
            self.remove_from_indexes(row_id, &old_data);
        }
    }

    /// Takes the keys `old_data` gives `row_id` out of every index, during
    /// recovery: an index finds a row's entry by its key
    fn remove_from_indexes(&self, row_id: i64, old_data: &Row) {
        let indexes = self.indexes.read();
        for index in indexes.values().map(|entry| &entry.index) {
            let column_ids = index.column_ids();
            if column_ids.is_empty() {
                continue;
            }
            if column_ids.len() == 1 {
                let col_id = column_ids[0] as usize;
                if let Some(value) = old_data.get(col_id) {
                    let _ = index.remove(std::slice::from_ref(value), row_id, row_id);
                }
            } else {
                let values: Vec<crate::core::Value> = column_ids
                    .iter()
                    .map(|&col_id| {
                        old_data
                            .get(col_id as usize)
                            .cloned()
                            .unwrap_or(crate::core::Value::Null(crate::core::DataType::Null))
                    })
                    .collect();
                let _ = index.remove(&values, row_id, row_id);
            }
        }
    }

    /// Drop an index by name (alias for remove_index)
    pub fn drop_index(&self, name: &str) -> Option<Arc<dyn Index>> {
        self.remove_index(name)
    }

    /// Create an index from persisted metadata, optionally loading HNSW graph from disk.
    /// `hnsw_graph_path` is the full path to the HNSW graph file (timestamped to match the
    /// loaded data snapshot, ensuring consistency during fallback recovery).
    pub fn create_index_from_metadata_with_graph(
        &self,
        meta: &crate::storage::mvcc::persistence::IndexMetadata,
        skip_population: bool,
        hnsw_graph_path: Option<&std::path::Path>,
    ) -> crate::core::Result<()> {
        use crate::core::IndexType;

        // Check if we have the required column information
        if meta.column_names.is_empty() {
            return Err(crate::core::Error::internal(
                "index metadata must have at least one column",
            ));
        }

        // Check if index already exists
        if self.index_exists(&meta.name) {
            return Ok(()); // Already recovered, skip
        }

        // Skip if a PkIndex already covers this single column
        if meta.column_names.len() == 1
            && let Some(existing) = self.get_index_by_column(&meta.column_names[0])
            && existing.index_type() == IndexType::PrimaryKey
        {
            return Ok(()); // PK column covered by PkIndex
        }

        // Get row count for capacity hint
        // No need to clone tree just for len()
        let expected_rows = self.versions.read().len();

        if meta.column_names.len() == 1 {
            let column_id = meta.column_ids.first().copied().unwrap_or(0);
            let loaded = hnsw_graph_path.and_then(|path| self.load_hnsw_graph(meta, path));
            let index = match loaded {
                Some(index) => index,
                None => match self.index_object(meta, &self.schema(), expected_rows) {
                    Some(index) => index,
                    None => return Ok(()),
                },
            };

            // Populate the index with existing data unless deferred
            // Uses batch_slice for better performance
            if !skip_population {
                let col_idx = column_id as usize;
                let versions = self.versions.read().clone();
                let mut entries: Vec<(i64, Vec<crate::core::Value>)> = Vec::new();
                for (&row_id, version_chain) in versions.iter() {
                    let version = &version_chain.version;
                    if !version.is_deleted()
                        && let Some(value) = version.data.get(col_idx)
                    {
                        entries.push((row_id, vec![value.clone()]));
                    }
                }
                if !entries.is_empty() {
                    let entry_refs: Vec<(i64, &[crate::core::Value])> = entries
                        .iter()
                        .map(|(row_id, values)| (*row_id, values.as_slice()))
                        .collect();
                    let _ = index.add_batch_slice(&entry_refs);
                }
            }

            self.add_index(meta.name.clone(), index);
        } else {
            let Some(index) = self.index_object(meta, &self.schema(), expected_rows) else {
                return Ok(());
            };

            // Populate the index with existing data unless deferred
            // Uses batch_slice for better performance
            if !skip_population {
                let col_indices: Vec<usize> =
                    meta.column_ids.iter().map(|&id| id as usize).collect();
                let versions = self.versions.read().clone();
                let mut entries: Vec<(i64, Vec<crate::core::Value>)> = Vec::new();
                for (&row_id, version_chain) in versions.iter() {
                    let version = &version_chain.version;
                    if !version.is_deleted() {
                        let values: Vec<crate::core::Value> =
                            col_indices
                                .iter()
                                .map(|&idx| {
                                    version.data.get(idx).cloned().unwrap_or(
                                        crate::core::Value::Null(crate::core::DataType::Null),
                                    )
                                })
                                .collect();
                        entries.push((row_id, values));
                    }
                }
                if !entries.is_empty() {
                    let entry_refs: Vec<(i64, &[crate::core::Value])> = entries
                        .iter()
                        .map(|(row_id, values)| (*row_id, values.as_slice()))
                        .collect();
                    let _ = index.add_batch_slice(&entry_refs);
                }
            }

            self.add_index(meta.name.clone(), index);
        }

        Ok(())
    }

    /// The HNSW index `meta` describes, read from its saved graph at `path`;
    /// None when it is not HNSW or the graph cannot be loaded
    fn load_hnsw_graph(
        &self,
        meta: &crate::storage::mvcc::persistence::IndexMetadata,
        path: &std::path::Path,
    ) -> Option<Arc<dyn crate::storage::Index>> {
        if meta.index_type != crate::core::IndexType::Hnsw {
            return None;
        }
        let column_name = meta.column_names.first()?;
        let column_id = meta.column_ids.first().copied().unwrap_or(0);
        let (dims, m, ef_construction, ef_search) = hnsw_parameters(meta, &self.schema())?;
        let mut loaded = crate::storage::index::HnswIndex::load_graph(
            path,
            meta.name.clone(),
            meta.table_name.clone(),
            column_name.clone(),
            column_id,
            dims,
            m,
            ef_construction,
            ef_search,
        )
        .ok()
        .flatten()?;
        loaded.set_unique(meta.is_unique);
        Some(Arc::new(loaded))
    }

    /// A new, empty index object for `meta` under `schema`, not added to the
    /// store; None for a primary key, which the schema creates, and for an
    /// HNSW index whose column has no dimension
    pub(crate) fn index_object(
        &self,
        meta: &crate::storage::mvcc::persistence::IndexMetadata,
        schema: &Schema,
        expected_rows: usize,
    ) -> Option<Arc<dyn crate::storage::Index>> {
        use crate::core::IndexType;
        use crate::storage::index::{BitmapIndex, HashIndex};
        if meta.column_names.len() != 1 {
            return Some(Arc::new(crate::storage::index::MultiColumnIndex::new(
                meta.name.clone(),
                meta.table_name.clone(),
                meta.column_names.clone(),
                meta.column_ids.clone(),
                meta.data_types.clone(),
                meta.is_unique,
                expected_rows,
            )));
        }
        let column_name = &meta.column_names[0];
        let column_id = meta.column_ids.first().copied().unwrap_or(0);
        let data_type = meta
            .data_types
            .first()
            .copied()
            .unwrap_or(crate::core::DataType::Null);
        let index: Arc<dyn crate::storage::Index> = match meta.index_type {
            IndexType::Hash => {
                let idx = HashIndex::new(
                    meta.name.clone(),
                    meta.table_name.clone(),
                    vec![column_name.clone()],
                    vec![column_id],
                    vec![data_type],
                    meta.is_unique,
                    expected_rows,
                );
                Arc::new(idx)
            }
            IndexType::Bitmap => {
                let idx = BitmapIndex::new(
                    meta.name.clone(),
                    meta.table_name.clone(),
                    vec![column_name.clone()],
                    vec![column_id],
                    vec![data_type],
                    meta.is_unique,
                );
                Arc::new(idx)
            }
            IndexType::BTree => {
                // BTree uses BTreeIndex implementation
                let idx = crate::storage::index::BTreeIndex::new(
                    meta.name.clone(),
                    meta.table_name.clone(),
                    column_id,
                    column_name.clone(),
                    data_type,
                    meta.is_unique,
                );
                Arc::new(idx)
            }
            IndexType::MultiColumn => {
                // MultiColumn uses MultiColumnIndex implementation
                let idx = crate::storage::index::MultiColumnIndex::new(
                    meta.name.clone(),
                    meta.table_name.clone(),
                    meta.column_names.clone(),
                    meta.column_ids.clone(),
                    meta.data_types.clone(),
                    meta.is_unique,
                    expected_rows,
                );
                Arc::new(idx)
            }
            IndexType::PrimaryKey => return None,
            IndexType::Hnsw => {
                let (dims, m, ef_construction, ef_search) = hnsw_parameters(meta, schema)?;
                let mut idx = crate::storage::index::HnswIndex::new(
                    meta.name.clone(),
                    meta.table_name.clone(),
                    column_name.clone(),
                    column_id,
                    dims,
                    m,
                    ef_construction,
                    ef_search,
                    crate::storage::index::HnswDistanceMetric::from_u8(
                        meta.hnsw_distance_metric.unwrap_or(0),
                    )
                    .unwrap_or(crate::storage::index::HnswDistanceMetric::L2),
                );
                idx.set_unique(meta.is_unique);
                Arc::new(idx)
            }
        };
        Some(index)
    }

    /// Populate all indexes in a single pass over the version store
    ///
    /// This is O(N + M) where N = number of rows and M = number of indexes,
    /// compared to O(N * M) when populating each index separately.
    ///
    /// OPTIMIZATION: Uses batch_slice operations to reduce lock acquisitions
    /// from O(rows × indexes) to O(indexes).
    ///
    /// Call this after WAL replay completes with skip_population=true.
    pub fn populate_all_indexes(&self) {
        let indexes = self.indexes.read();
        if indexes.is_empty() {
            return;
        }

        // Collect index info: (column_ids as Vec<usize>, index_arc)
        // Supports both single-column and multi-column indexes
        // HNSW indexes loaded from graph are included — HnswInner::insert skips duplicate row_ids
        let index_infos: Vec<(Vec<usize>, Arc<dyn Index>)> = indexes
            .values()
            .map(|entry| &entry.index)
            .filter_map(|idx| {
                let col_ids = idx.column_ids();
                if col_ids.is_empty() {
                    return None;
                }
                let col_indices: Vec<usize> = col_ids.iter().map(|&id| id as usize).collect();
                Some((col_indices, Arc::clone(idx)))
            })
            .collect();

        drop(indexes); // Release lock before iteration

        if index_infos.is_empty() {
            return;
        }

        // Pre-allocate per-index batch vectors
        let num_indexes = index_infos.len();
        let mut batches: Vec<Vec<(i64, Vec<crate::core::Value>)>> =
            (0..num_indexes).map(|_| Vec::new()).collect();

        // First pass: Collect all entries per index
        let versions = self.versions.read().clone();
        for (&row_id, version_chain) in versions.iter() {
            let version = &version_chain.version;

            if version.is_deleted() {
                continue;
            }

            // Collect entries for each index
            for (idx, (col_indices, _)) in index_infos.iter().enumerate() {
                if col_indices.len() == 1 {
                    // Single-column index
                    if let Some(value) = version.data.get(col_indices[0]) {
                        batches[idx].push((row_id, vec![value.clone()]));
                    }
                } else {
                    // Multi-column index
                    let values: Vec<crate::core::Value> =
                        col_indices
                            .iter()
                            .map(|&col_idx| {
                                version.data.get(col_idx).cloned().unwrap_or(
                                    crate::core::Value::Null(crate::core::DataType::Null),
                                )
                            })
                            .collect();
                    batches[idx].push((row_id, values));
                }
            }
        }

        // Second pass: Apply batch operations per index
        // This reduces lock acquisitions from O(rows × indexes) to O(indexes)
        for (idx, (_, index)) in index_infos.iter().enumerate() {
            if !batches[idx].is_empty() {
                let entry_refs: Vec<(i64, &[crate::core::Value])> = batches[idx]
                    .iter()
                    .map(|(row_id, values)| (*row_id, values.as_slice()))
                    .collect();
                let _ = index.add_batch_slice(&entry_refs);
            }
        }
    }

    // =========================================================================
    // Cleanup Functions
    // =========================================================================

    /// Sorts the rows a seal extracted into moved, dead and deferred without
    /// changing anything. Every copy is its root's head, so the same head txn
    /// now proves the copy current. Called under the table's seal fence: every
    /// claim is taken under its read side, so a moved row stays movable.
    /// With `snapshot_begin`, a head not committed before it is deferred.
    pub fn classify_sealed_rows(
        &self,
        row_ids: &[i64],
        extraction_snapshot: &ExtractionSnapshot,
        snapshot_begin: Option<i64>,
    ) -> SealOutcome {
        const SUB_BATCH_SIZE: usize = 2_000;
        let mut outcome = SealOutcome {
            moved: Vec::with_capacity(row_ids.len()),
            ..SealOutcome::default()
        };
        let recheck = snapshot_begin.zip(self.visibility_checker.as_ref());
        // Answers by the id's low bits; a txn found in its slot is not asked again
        const SLOTS: usize = 256;
        let mut answers = [(i64::MIN, false); SLOTS];
        // Ascending ids walk the root once for the call and the hot store once
        // per chunk, under its lock, while the entries passed over stay within
        // four per candidate; others are looked up one by one
        let mut skip_budget = row_ids.len() * 4;
        let mut roots = row_ids
            .first()
            .zip(row_ids.last())
            .filter(|_| row_ids.windows(2).all(|w| w[0] < w[1]))
            .map(|(&lo, &hi)| extraction_snapshot.inner.range(lo..=hi).peekable());
        for chunk in row_ids.chunks(SUB_BATCH_SIZE) {
            let uncommitted = self.uncommitted_writes.read();
            let versions = self.versions.read();
            let mut walks = match (roots.as_mut(), chunk.first(), chunk.last()) {
                (Some(roots), Some(&lo), Some(&hi)) => {
                    #[cfg(test)]
                    SEAL_WALKS.with(|w| w.set(w.get() + 1));
                    Some((roots, versions.range(lo..=hi).peekable()))
                }
                _ => None,
            };
            for &row_id in chunk {
                if uncommitted.contains_key(row_id) {
                    outcome.deferred.push(row_id);
                    continue;
                }
                let walked = walks.as_mut().and_then(|(roots, heads)| {
                    let extracted = seek(roots, row_id, &mut skip_budget)?;
                    Some((extracted, seek(heads, row_id, &mut skip_budget)?))
                });
                let (extracted, head) = match walked {
                    Some(found) => found,
                    None => {
                        walks = None;
                        (extraction_snapshot.inner.get(row_id), versions.get(row_id))
                    }
                };
                let extracted = extracted.map(|e| e.version.txn_id);
                match head {
                    Some(entry) if Some(entry.version.txn_id) == extracted => {
                        let txn_id = entry.version.txn_id;
                        let visible = recheck.is_none_or(|(begin, checker)| {
                            let slot = &mut answers[txn_id as usize & (SLOTS - 1)];
                            if slot.0 != txn_id {
                                *slot = (txn_id, checker.is_committed_before(txn_id, begin));
                            }
                            slot.1
                        });
                        if visible {
                            outcome.moved.push(row_id)
                        } else {
                            outcome.deferred.push(row_id)
                        }
                    }
                    _ => outcome.dead.push(row_id),
                }
            }
            if walks.is_none() {
                roots = None;
            }
        }
        outcome
    }

    /// Remove sealed rows from the hot version store (phase 1 of seal).
    /// Removes version data and arena slots but KEEPS hot index entries.
    /// The stale index entries act as a safety net: unique constraint checks
    /// still find them, preventing duplicate inserts during the seal window
    /// when the row has moved to cold but might not yet be visible to a
    /// cold check that took a snapshot before register_volume.
    ///
    /// Callers MUST also call `subtract_committed_row_count(n)` with the
    /// returned count to keep the committed row count accurate.
    ///
    /// Takes the rows `classify_sealed_rows` found moved, under the same
    /// fence, so they are removed without being checked again.
    /// Returns `(removed_count, index_cleanup)`.
    pub fn remove_moved_rows(&self, row_ids: &[i64]) -> (usize, SealedIndexCleanup) {
        if row_ids.is_empty() {
            return (0, SealedIndexCleanup::default());
        }

        // Remove rows in small sub-batches to reduce write lock hold time.
        // Each sub-batch acquires versions.write() briefly, then releases it,
        // giving concurrent commits a chance to proceed between sub-batches.
        // Without this, a 50K-row seal batch holds the write lock for the
        // entire removal, blocking all commits on this table for ~100ms+.
        const SUB_BATCH_SIZE: usize = 2_000;
        let mut removed_ids: Vec<i64> = Vec::with_capacity(row_ids.len());
        let mut arena_indices_to_clear: Vec<usize> = Vec::new();

        for chunk in row_ids.chunks(SUB_BATCH_SIZE) {
            let mut versions = self.versions.write();
            for &row_id in chunk {
                if let Some(entry) = versions.remove(row_id) {
                    if let Some(idx) = unpack_arena_idx(entry.arena_idx) {
                        arena_indices_to_clear.push(idx);
                    }
                    removed_ids.push(row_id);
                }
            }
            // Locks released here — concurrent commits can proceed
        }

        // Invalidate sealed arena slots so speculative probes don't return
        // stale data. This sets row_id=0 in the meta, making the probe fail.
        if !arena_indices_to_clear.is_empty() {
            self.arena.clear_batch(&arena_indices_to_clear);
        }

        let count = removed_ids.len();
        (count, SealedIndexCleanup { removed_ids })
    }

    /// The hot indexes a seal cleans, every index but HNSW, each with the
    /// buffers its cleanup uses for calls of up to `batch_rows` rows, and the
    /// positions of `rows`, the sealed rows, when an index removes by key.
    /// Taken under the DDL guard before the fence, so nothing is made under it.
    pub fn seal_index_cleaners(&self, batch_rows: usize, rows: &RowVec) -> SealIndexCleaners {
        let indexes: Vec<(
            Arc<dyn Index>,
            Option<crate::storage::traits::RemovalBuffers>,
        )> = self
            .indexes
            .read()
            .values()
            .map(|entry| &entry.index)
            .filter(|idx| idx.index_type() != crate::core::IndexType::Hnsw)
            .map(|index| (Arc::clone(index), index.removal_buffers(batch_rows)))
            .collect();
        let mut positions = new_i64_map();
        if indexes.iter().any(|(_, buffers)| buffers.is_none()) {
            positions.reserve(rows.len());
            for (pos, (row_id, _)) in rows.iter().enumerate() {
                positions.insert(*row_id, pos);
            }
        }
        SealIndexCleaners { indexes, positions }
    }

    /// Remove stale hot index entries for sealed rows (phase 2 of seal).
    /// Called while the table's seal fence is still held so INSERT cannot race
    /// between cold constraint checks and hot-index cleanup.
    /// Indexes with removal buffers remove by row id; the others get their
    /// values from `rows`, the sealed rows. `cleaners` comes from
    /// `seal_index_cleaners`, and what the indexes release stays in it.
    pub fn remove_sealed_index_entries(
        &self,
        cleanup: SealedIndexCleanup,
        rows: &RowVec,
        cleaners: &mut SealIndexCleaners,
    ) {
        if cleanup.removed_ids.is_empty() || cleaners.indexes.is_empty() {
            return;
        }

        let positions = &cleaners.positions;
        for (index, buffers) in cleaners.indexes.iter_mut() {
            if let Some(buffers) = buffers
                && index
                    .remove_batch_ids(&cleanup.removed_ids, buffers)
                    .is_some()
            {
                continue;
            }
            // Every row's key in one buffer, so nothing is allocated per row
            let col_ids = index.column_ids();
            let mut ids: Vec<i64> = Vec::with_capacity(cleanup.removed_ids.len());
            let mut keys: Vec<Value> = Vec::with_capacity(ids.capacity() * col_ids.len());
            for &row_id in &cleanup.removed_ids {
                let Some(&pos) = positions.get(row_id) else {
                    continue;
                };
                let row = &rows[pos].1;
                ids.push(row_id);
                keys.extend(
                    col_ids
                        .iter()
                        .map(|&col_id| row.get(col_id as usize).unwrap_or(&NULL_VALUE).clone()),
                );
            }
            if ids.is_empty() || col_ids.is_empty() {
                continue;
            }
            let entries: Vec<(i64, &[Value])> = ids
                .iter()
                .copied()
                .zip(keys.chunks(col_ids.len()))
                .collect();
            let _ = index.remove_batch_slice(&entries);
        }
    }

    /// Cleanup deleted rows that are older than the retention period.
    ///
    /// This removes soft-deleted rows that are no longer visible to any active
    /// transaction and are older than the specified retention period.
    /// Also clears the arena slots to release memory.
    pub fn cleanup_deleted_rows(&self, retention_period: std::time::Duration) -> i32 {
        if self.closed.load(Ordering::Acquire) || self.is_cold_restricted() {
            return 0;
        }
        // Held through the index maintenance and the release of the slots'
        // data after the versions lock; the slots' identity is cleared under it
        let Some(mut admitted) = self.admit_gc() else {
            return 0;
        };

        let point = self.retention_point(retention_period);

        let mut rows_to_delete = Vec::new();
        // A delete committed below the bound is complete and seen by every reader
        let checker = self.visibility_checker.as_ref();
        let cutoff = checker.map_or(i64::MAX, |checker| checker.maintenance_limit() - 1);
        let removable = |version: &RowVersion| {
            version.is_deleted()
                && checker.is_none_or(|checker| {
                    checker.is_committed_before(version.deleted_at_txn_id, cutoff)
                })
        };

        // Clone CowBTree once (O(1) Arc clone) to choose rows without the lock
        let versions = self.versions.read().clone();

        // First pass: identify deleted rows older than retention period
        for (&row_id, chain) in versions.iter() {
            if self.past_retention(point.as_ref(), &chain.version) && removable(&chain.version) {
                rows_to_delete.push(row_id);
            }
        }

        if rows_to_delete.is_empty() {
            return 0;
        }
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::test_failpoints::gc_rows_chosen();

        // Second pass: acquire write lock and re-validate before removing.
        // Between the snapshot (first pass) and now, a concurrent transaction may have
        // committed a new version for a row_id we marked for deletion (e.g., re-INSERT
        // with the same PK value). We must re-check that each row is still deleted
        // before removing it to prevent data loss.
        // Arena indices are read directly from the live entry under the write lock
        // to avoid index misalignment with the rows_to_delete vector.
        let mut actually_deleted = 0usize;
        let mut actual_arena_indices = Vec::with_capacity(rows_to_delete.len());
        let resets = {
            let mut versions = self.versions.write();
            for &row_id in &rows_to_delete {
                // Re-check: the row must still exist AND still be deleted below the bound
                if let Some(entry) = versions.get(row_id)
                    && removable(&entry.version)
                    && self.past_retention(point.as_ref(), &entry.version)
                {
                    if let Some(idx) = unpack_arena_idx(entry.arena_idx) {
                        actual_arena_indices.push(idx);
                    }
                    // A point before the delete would need the row
                    self.raise_history_mark(entry.version.create_time);
                    versions.remove(row_id);
                    actually_deleted += 1;
                }
            }
            // Readers probe slot row_id - 1 before the chain, so the slot must
            // stop naming the row before a reinsert can commit it elsewhere
            (!actual_arena_indices.is_empty())
                .then(|| self.arena.clear_meta_batch(&actual_arena_indices))
        };

        if actually_deleted == 0 {
            return 0;
        }
        admitted.removed = true;
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::test_failpoints::gc_rows_removed();

        // Commit and replay already removed the reclaimed rows' index entries.
        // Removing them again here could erase a newer row that reused the
        // same key and ID, so only index-specific maintenance runs (e.g. HNSW
        // graph compaction), outside the index map lock
        for index in self.get_all_indexes() {
            if !index.column_ids().is_empty() {
                let _ = index.cleanup();
            }
        }

        // A slot reaches the free list only here, after its row is gone; a
        // TRUNCATE since may have put new rows in these slots
        if let Some(resets) = resets {
            self.arena.release_batch(&actual_arena_indices, resets);
        }

        actually_deleted as i32
    }

    /// Cleanup old previous versions that are no longer needed
    ///
    /// This prunes old version chains, keeping only versions that are:
    /// 1. Needed by active transactions
    /// 2. Within the retention period (for AS OF TIMESTAMP queries)
    pub fn cleanup_old_previous_versions(&self) -> i32 {
        let trimmed = self.trim_history_past_limit();
        // Default 24-hour retention for background cleanup
        trimmed as i32
            + self.cleanup_old_previous_versions_with_retention(std::time::Duration::from_secs(
                24 * 60 * 60,
            ))
    }

    /// Cuts every chain longer than the history limit whose head is
    /// committed: below the first version the maintenance limit sees,
    /// however deep, keeping at least the history limit. A publication
    /// looks no further than the limit, so this pass reclaims what it
    /// leaves. Returns the versions dropped
    pub fn trim_history_past_limit(&self) -> usize {
        let limit = self.max_version_history;
        if limit == 0 || self.closed.load(Ordering::Acquire) {
            return 0;
        }
        let Some(checker) = self.visibility_checker.as_ref() else {
            return 0;
        };
        let candidates: Vec<i64> = {
            let versions = self.versions.read().clone();
            versions
                .iter()
                .filter(|(_, entry)| chain_reaches(entry, limit + 1))
                .map(|(&row_id, _)| row_id)
                .collect()
        };
        if candidates.is_empty() {
            return 0;
        }
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::trim_lock_starting();
        let mut dropped = 0;
        let mut versions = self.versions.write();
        // Read under the lock, so no commit can replace a head a newer snapshot reads
        let cutoff = checker.maintenance_limit() - 1;
        for row_id in candidates {
            let Some(entry) = versions.get(row_id) else {
                continue;
            };
            // A head below the bound is committed; one not yet committed may
            // be taken back onto its history
            let head_seen = checker.is_committed_before(entry.version.txn_id, cutoff);
            if !head_seen && !checker.is_committed_before(entry.version.txn_id, i64::MAX) {
                continue;
            }
            let mut depth = 0;
            let mut seen_at = head_seen.then_some(0);
            let mut current = Some(entry);
            while let Some(node) = current {
                if seen_at.is_none() && checker.is_committed_before(node.version.txn_id, cutoff) {
                    seen_at = Some(depth);
                }
                depth += 1;
                current = node.prev.as_deref();
            }
            let keep = match seen_at {
                Some(at) => limit.max(at + 1),
                None => depth,
            };
            if keep >= depth {
                continue;
            }
            // A point before the oldest kept version would need a dropped one
            let mut oldest = entry;
            for _ in 1..keep {
                match oldest.prev.as_deref() {
                    Some(prev) => oldest = prev,
                    None => break,
                }
            }
            self.raise_history_mark(oldest.version.create_time);
            let prefix = entry
                .prev
                .as_deref()
                .and_then(|p| chain_prefix(p, keep - 1));
            if let Some(entry) = versions.get_mut(row_id) {
                entry.prev = prefix;
                dropped += depth - keep;
            }
        }
        dropped
    }

    pub fn cleanup_old_previous_versions_with_retention(
        &self,
        retention_period: std::time::Duration,
    ) -> i32 {
        if self.closed.load(Ordering::Acquire) || self.is_cold_restricted() {
            return 0;
        }

        let checker = match self.visibility_checker.as_ref() {
            Some(c) => c,
            None => return 0, // Need visibility checker for cleanup
        };

        let point = self.retention_point(retention_period);

        // A version committed below the bound is seen by every reader
        let cutoff = checker.maintenance_limit() - 1;

        // First pass (read lock): identify row_ids that MAY need pruning
        let mut candidate_row_ids: Vec<i64> = Vec::new();
        {
            let versions = self.versions.read().clone();
            for (&row_id, chain_entry) in versions.iter() {
                // Quick check: does this entry have any prev versions?
                if chain_entry.prev.is_none() {
                    continue;
                }
                candidate_row_ids.push(row_id);
            }
        }

        if candidate_row_ids.is_empty() {
            return 0;
        }

        // Second pass (write lock): re-read each entry from live data and prune in-place.
        // This prevents the race where a concurrent commit adds a new HEAD between
        // the snapshot read and the write — we always work on the current live entry.
        let mut cleaned = 0;
        let mut versions = self.versions.write();

        for row_id in candidate_row_ids {
            let Some(chain_entry) = versions.get(row_id) else {
                continue; // Row was removed between passes
            };

            // Collect previous versions from the LIVE entry
            let mut prev_versions: Vec<Arc<VersionChainEntry>> = Vec::new();
            let mut current = chain_entry.prev.as_ref();
            while let Some(prev_entry) = current {
                prev_versions.push(prev_entry.clone());
                current = prev_entry.prev.as_ref();
            }

            if prev_versions.is_empty() {
                continue;
            }

            // Every reader stops at the first version committed below the bound.
            // A head above it keeps that version: its readers read it, and a
            // failed commit's undo restores it
            let mut keep_count = if checker.is_committed_before(chain_entry.version.txn_id, cutoff)
            {
                0
            } else {
                prev_versions
                    .iter()
                    .position(|prev| checker.is_committed_before(prev.version.txn_id, cutoff))
                    .map_or(prev_versions.len(), |at| at + 1)
            };
            // Versions within the retention period stay, with all newer ones
            for (i, prev_entry) in prev_versions.iter().enumerate() {
                if !self.past_retention(point.as_ref(), &prev_entry.version) {
                    keep_count = keep_count.max(i + 1);
                }
            }

            // If we need to prune some versions, modify the live entry
            if keep_count < prev_versions.len() {
                // A point before the oldest kept version would need a dropped one
                let oldest_kept = match keep_count {
                    0 => &chain_entry.version,
                    n => &prev_versions[n - 1].version,
                };
                self.raise_history_mark(oldest_kept.create_time);
                let to_remove = prev_versions.len() - keep_count;
                cleaned += to_remove as i32;

                // Clone the LIVE entry (not stale snapshot) and modify
                let mut modified_entry = chain_entry.clone();

                if keep_count == 0 {
                    modified_entry.prev = None;
                } else {
                    // Rebuild chain with only kept versions
                    let kept_versions: Vec<_> =
                        prev_versions.into_iter().take(keep_count).collect();

                    // Build chain from oldest to newest (reversed)
                    let mut new_prev: Option<Arc<VersionChainEntry>> = None;
                    for entry in kept_versions.into_iter().rev() {
                        let mut cloned = (*entry).clone();
                        cloned.prev = new_prev;
                        new_prev = Some(Arc::new(cloned));
                    }
                    modified_entry.prev = new_prev;
                }

                versions.insert(row_id, modified_entry);
            }
        }

        cleaned
    }

    /// Iterate over committed (non-deleted) versions with a commit sequence
    /// cutoff for consistent snapshots: only transactions committed before
    /// the given `commit_seq_cutoff`. This ensures consistent
    /// point-in-time snapshots even when new transactions commit during iteration.
    ///
    /// # Arguments
    /// * `callback` - Called for each visible, non-deleted version
    /// * `commit_seq_cutoff` - Only include transactions with commit_seq < cutoff (0 = no filter)
    pub fn for_each_committed_version_with_cutoff<F>(&self, mut callback: F, commit_seq_cutoff: i64)
    where
        F: FnMut(i64, &RowVersion) -> bool,
    {
        if self.closed.load(Ordering::Acquire) {
            return;
        }

        // Get visibility checker for determining committed status
        let checker = match self.visibility_checker.as_ref() {
            Some(c) => c,
            None => return,
        };

        // Use a very high txn_id to see all committed rows
        let snapshot_txn_id = i64::MAX;
        let use_cutoff = commit_seq_cutoff > 0;

        // Iterate all versions
        let versions = self.versions.read().clone();
        for (&row_id, chain_entry) in versions.iter() {
            // Walk the version chain to find the visible version
            let mut current: Option<&VersionChainEntry> = Some(chain_entry);

            while let Some(e) = current {
                let version_txn_id = e.version.txn_id;
                let deleted_at_txn_id = e.version.deleted_at_txn_id;

                // Check if this version is visible
                if checker.is_visible(version_txn_id, snapshot_txn_id) {
                    // When cutoff is specified, only include versions from transactions
                    // that committed before the cutoff to ensure snapshot consistency.
                    // CRITICAL: Do NOT walk the prev chain. The extraction snapshot
                    // captures the HEAD txn_id, and classify_sealed_rows compares against
                    // it. If we extract an older version but the HEAD txn_id matches,
                    // the HEAD is removed from hot, permanently losing the newer version.
                    // The row stays entirely in hot where MVCC handles visibility.
                    if use_cutoff && !checker.is_committed_before(version_txn_id, commit_seq_cutoff)
                    {
                        break;
                    }

                    // Skip if deleted and deletion is visible (and within cutoff if specified)
                    if deleted_at_txn_id != 0
                        && checker.is_visible(deleted_at_txn_id, snapshot_txn_id)
                        && (!use_cutoff
                            || checker.is_committed_before(deleted_at_txn_id, commit_seq_cutoff))
                    {
                        break; // Row is deleted, skip
                    }

                    // Found visible, non-deleted version
                    if !callback(row_id, &e.version) {
                        return; // Callback wants to stop
                    }
                    break;
                }

                // Try older version
                current = e.prev.as_ref().map(|arc| arc.as_ref());
            }
        }
    }

    /// Get the transaction ID of the latest committed version for a row.
    ///
    /// This retrieves the "head" of the version chain, effectively checking
    /// the most recently committed change. This is critical for conflict
    /// detection (First-Committer-Wins).
    ///
    /// Returns:
    /// - Some(txn_id) if the row exists
    /// - None if the row does not exist
    pub fn get_latest_version_id(&self, row_id: i64) -> Option<i64> {
        if self.closed.load(Ordering::Acquire) {
            return None;
        }

        let versions = self.versions.read();
        versions.get(row_id).map(|entry| entry.version.txn_id)
    }

    /// The transaction of the newest change to `row_id`'s head, its write
    /// or its delete, read waiting for no longer than `deadline`; None when
    /// the hot store holds no version of it
    pub(crate) fn newest_change_of(
        &self,
        row_id: i64,
        deadline: Deadline,
    ) -> Result<Option<i64>, Error> {
        if self.closed.load(Ordering::Acquire) {
            return Ok(None);
        }
        let versions = read_for_delete(&self.versions, deadline)?;
        Ok(versions
            .get(row_id)
            .map(|entry| newest_change(&entry.version)))
    }

    /// A held row's refusal: its newest change, `head`'s, is not the
    /// version the UPDATE read
    pub(crate) fn held_read_changed(&self, row_id: i64, head: Option<i64>) -> Error {
        let table = self.name_now();
        Error::write_conflict(
            table.as_str(),
            Some(row_id),
            head,
            format!("row {row_id} of table '{table}' was modified by another transaction"),
        )
    }

    /// The head of `row_id`'s chain whatever its visibility, read by a
    /// delete that holds the row's claim and waited for no longer than
    /// `deadline`. Every write of a live head sets its data and its arena
    /// slot to the same row under the versions write lock, so a live head's
    /// own data is the arena's. A deleted head's data may differ from the
    /// slot (marking it deleted changes only the slot's metadata); the
    /// delete's writer check decides such a row, not its data
    pub(crate) fn head_for_delete(
        &self,
        row_id: i64,
        deadline: Deadline,
    ) -> Result<Option<RowVersion>, Error> {
        if self.closed.load(Ordering::Acquire) {
            return Ok(None);
        }
        let versions = read_for_delete(&self.versions, deadline)?;
        Ok(versions.get(row_id).map(|chain| chain.version.clone()))
    }

    pub(crate) fn verify_delete_version(
        &self,
        row_id: i64,
        txn_id: i64,
        writer: i64,
        deadline: Deadline,
    ) -> Result<(), Error> {
        let head = if self.closed.load(Ordering::Acquire) {
            None
        } else {
            read_for_delete(&self.versions, deadline)?
                .get(row_id)
                .map(|entry| newest_change(&entry.version))
        };
        if head != Some(writer) {
            return Err(self.delete_read_changed(row_id, head));
        }
        let owner = read_for_delete(&self.uncommitted_writes, deadline)?
            .get(row_id)
            .copied();
        if owner != Some(txn_id) {
            let table = self.name_now();
            return Err(Error::write_conflict(
                table.as_str(),
                Some(row_id),
                owner,
                format!("DELETE no longer holds the claim on row {row_id} of table '{table}'"),
            ));
        }
        Ok(())
    }

    /// Compute grouped aggregates directly from arena storage, reading each
    /// row in place: a key value is cloned once, when its group is made
    ///
    /// # Arguments
    /// * `reader` - The reader whose snapshot decides visibility
    /// * `keys` - The keys to group by
    /// * `aggregates` - List of (operation, column_index) pairs
    ///
    /// # Returns
    /// The groups, or None when the arena's heads cannot answer for the
    /// reader or a bucket rejects a row's value
    pub fn compute_grouped_aggregates(
        &self,
        reader: Reader<'_>,
        keys: &[GroupBy],
        aggregates: &[AggregateCall],
        deadline: Deadline,
    ) -> crate::core::Result<Option<GroupedAggregates>> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("vs.compute_grouped_aggregates");
        let groups = grouped_aggregates(keys, aggregates);
        if self.closed.load(Ordering::Acquire) {
            return Ok(Some(groups));
        }
        let Some(checker) = self.visibility_checker.as_ref().map(|c| reader.over(&**c)) else {
            return Ok(Some(groups));
        };
        // None lets the caller fall back to regular GROUP BY aggregation
        let mut rejected = false;
        let (pass, groups) = match column_calls(aggregates) {
            Some(mut calls) => match PlainCalls::of(&calls) {
                Some(mut plain) => self.visit_grouped(
                    keys,
                    &mut plain,
                    groups,
                    &mut rejected,
                    (&checker, reader),
                    deadline,
                ),
                None => self.visit_grouped(
                    keys,
                    &mut calls[..],
                    groups,
                    &mut rejected,
                    (&checker, reader),
                    deadline,
                ),
            },
            None => self.visit_grouped(
                keys,
                &mut ExpressionCalls::new(aggregates),
                groups,
                &mut rejected,
                (&checker, reader),
                deadline,
            ),
        };
        match pass {
            _ if rejected => Ok(None),
            HeadsPass::Answered | HeadsPass::Empty => Ok(Some(groups)),
            HeadsPass::Unheld => Ok(None),
            HeadsPass::Stopped => Err(crate::core::Error::QueryCancelled),
        }
    }

    /// Runs every arena head `reader` sees into `groups`, and gives them back;
    /// `rejected` when a bucket rejects a row's value. The groups are taken
    /// by value so the row loop keeps them as its own local
    fn visit_grouped<C: VisibilityChecker + ?Sized, A: RowCalls + ?Sized>(
        &self,
        keys: &[GroupBy],
        aggregates: &mut A,
        mut groups: GroupedAggregates,
        rejected: &mut bool,
        (checker, reader): (&ReaderChecker<'_, '_, C>, Reader<'_>),
        deadline: Deadline,
    ) -> (HeadsPass, GroupedAggregates) {
        let pass = match plain_columns(keys) {
            Some(columns) => {
                let visit = |row: &[Value]| {
                    aggregate_row(&mut groups, &columns, aggregates, row);
                    !aggregates.failed(&groups)
                };
                self.visit_live_heads(checker, reader, visit, deadline)
            }
            None => {
                let mut bucketed = Vec::with_capacity(keys.len());
                let mut run = ArgumentRun::default();
                let visit = |row: &[Value]| {
                    let key = (&mut bucketed, &mut run);
                    *rejected |= !aggregate_bucketed_row(&mut groups, keys, aggregates, row, key);
                    // A rejected key declines the run: the rows after it are not read
                    !*rejected && !aggregates.failed(&groups)
                };
                self.visit_live_heads(checker, reader, visit, deadline)
            }
        };
        // Only a pass whose groups answer feeds the rows it still holds
        if matches!(pass, HeadsPass::Answered | HeadsPass::Empty) && !*rejected {
            aggregates.finish(&mut groups);
        }
        (pass, groups)
    }

    /// Runs `visit` over every arena head `reader` sees, until it returns
    /// false. A head may hide an older version the reader sees, so the pass
    /// runs only inside the arena window, and answers only if no commit
    /// published across it
    fn visit_live_heads<C: VisibilityChecker + ?Sized>(
        &self,
        checker: &ReaderChecker<'_, '_, C>,
        reader: Reader<'_>,
        mut visit: impl FnMut(&[Value]) -> bool,
        deadline: Deadline,
    ) -> HeadsPass {
        // Slots between checks that no commit began publishing: its answer
        // would be dropped, so the pass stops and lets the commit take the arena
        const EPOCH_STRIDE: usize = 1024;

        let Some(epoch) = self.arena_window(checker, reader) else {
            return HeadsPass::Unheld;
        };
        let arena_guard = self.arena.read_guard();
        if arena_guard.is_empty() {
            return HeadsPass::Empty;
        }
        let (arena_meta, arena_data) = (arena_guard.meta(), arena_guard.data());
        let txn_id = reader.txn_id;
        // Asked once per run of heads from one transaction
        let (mut last_txn_id, mut last_visible) = (0i64, false);

        'heads: for (stride, metas) in arena_meta.chunks(EPOCH_STRIDE).enumerate() {
            if self.publish_epoch_if_quiet() != Some(epoch) {
                return HeadsPass::Unheld;
            }
            if deadline
                .charge(DeadlineSite::StorageAggregate, metas.len())
                .is_err()
            {
                return HeadsPass::Stopped;
            }
            for (offset, meta) in metas.iter().enumerate() {
                let idx = stride * EPOCH_STRIDE + offset;
                #[cfg(feature = "test-failpoints")]
                crate::test_failpoints::grouped_slot_reached(idx);
                if meta.txn_id == 0 {
                    continue;
                }
                if meta.txn_id != last_txn_id {
                    last_txn_id = meta.txn_id;
                    last_visible = checker.is_visible(meta.txn_id, txn_id);
                }
                if !last_visible {
                    continue;
                }
                if meta.deleted_at_txn_id != 0 && checker.is_visible(meta.deleted_at_txn_id, txn_id)
                {
                    continue;
                }
                if let Some(row) = arena_data.get(idx)
                    && !visit(row.as_ref())
                {
                    break 'heads;
                }
            }
        }
        if self.publish_epoch_if_quiet() == Some(epoch) {
            HeadsPass::Answered
        } else {
            HeadsPass::Unheld
        }
    }

    /// Runs `visit` over the version of every chain `txn_id` sees, read from
    /// the chains as captured once. Kept out of line: the heads pass it
    /// stands behind runs faster without it inlined
    #[inline(never)]
    fn visit_visible_chains<C: VisibilityChecker + ?Sized>(
        &self,
        checker: &ReaderChecker<'_, '_, C>,
        txn_id: i64,
        mut visit: impl FnMut(&[Value]),
        deadline: Deadline,
    ) -> crate::core::Result<()> {
        let versions = self.snapshot_versions();
        // Asked once per run of versions from one transaction
        let (mut last_txn_id, mut last_visible) = (0i64, false);
        let mut unpaid = 0;
        for chain in versions.values() {
            unpaid += 1;
            if unpaid == CHARGE_BEAT {
                unpaid = 0;
                deadline.charge(DeadlineSite::StorageAggregate, CHARGE_BEAT)?;
            }
            let mut current: Option<&VersionChainEntry> = Some(chain);
            while let Some(e) = current {
                if e.version.txn_id != last_txn_id {
                    last_txn_id = e.version.txn_id;
                    last_visible = checker.is_visible(last_txn_id, txn_id);
                }
                if last_visible {
                    let deleted_at = e.version.deleted_at_txn_id;
                    if deleted_at == 0 || !checker.is_visible(deleted_at, txn_id) {
                        visit(e.version.data.as_slice());
                    }
                    break;
                }
                current = e.prev.as_deref();
                // Each older version read counts as a row
                unpaid += 1;
                if unpaid == CHARGE_BEAT {
                    unpaid = 0;
                    deadline.charge(DeadlineSite::StorageAggregate, CHARGE_BEAT)?;
                }
            }
        }
        Ok(())
    }

    /// The MIN or MAX `run` takes over a column of every row `reader` sees
    fn column_extreme(
        &self,
        reader: Reader<'_>,
        col_idx: usize,
        mut run: CompiledAggregate,
        deadline: Deadline,
    ) -> crate::core::Result<Option<Value>> {
        let Some(checker) = self.visibility_checker.as_ref().map(|c| reader.over(&**c)) else {
            return Ok(None);
        };
        let pass = self.visit_live_heads(
            &checker,
            reader,
            |row| {
                if let Some(value) = row.get(col_idx) {
                    run.accumulate(value);
                }
                true
            },
            deadline,
        );
        match pass {
            HeadsPass::Answered => {}
            HeadsPass::Stopped => return Err(crate::core::Error::QueryCancelled),
            HeadsPass::Unheld | HeadsPass::Empty => {
                run.reset();
                let accumulate = |row: &[Value]| {
                    if let Some(value) = row.get(col_idx) {
                        run.accumulate(value);
                    }
                };
                self.visit_visible_chains(&checker, reader.txn_id, accumulate, deadline)?;
            }
        }
        Ok(match run.result() {
            Ok(value) if !value.is_null() => Some(value),
            _ => None,
        })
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
    local_versions: Option<I64Map<VersionList>>,
    /// New rows past the first `FRESH_AFTER`, kept apart at a fraction of
    /// a `local_versions` entry and its write set entry
    fresh: Option<FreshRows>,
    /// Parent (shared) version store
    parent_store: Arc<VersionStore>,
    /// This transaction's ID
    txn_id: i64,
    /// Write set for conflict detection
    /// Lazily allocated on first write to avoid allocation overhead for read-only queries
    write_set: Option<I64Map<WriteSetEntry>>,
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
    tracking: Option<Box<KeyTracking>>,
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
struct KeyTracking {
    /// The unique keys the transaction's rows were given, by the index's
    /// columns; each a candidate its row's latest version confirms
    local_keys: LocalKeys,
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
type LocalKeys = Vec<(SmallVec<[i32; 4]>, KeyRows)>;

/// The rows entered under the keys of one unique index: each row once,
/// under the hash of the key it was last given
#[derive(Default)]
struct KeyRows {
    by_hash: crate::common::HashedMap<SmallVec<[i64; 1]>>,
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
        crate::test_failpoints::statement_indexes_read();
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
                crate::test_failpoints::unique_index_found();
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

    /// Takes back everything this transaction's commit applied before its
    /// marker failed: the index updates in reverse, then the versions, so
    /// the store describes the rows that stayed visible
    /// Lets go of what the commit kept for its undo, once it is visible
    pub fn release_applied(&self) {
        drop(std::mem::take(&mut *self.applied.lock()));
        self.end_removals();
        self.index_undo.lock().clear();
        self.release_held_claims();
    }

    /// The sequence the commit of this transaction publishes under, given
    /// before the commit touches an index
    pub fn note_commit_seq(&self, commit_seq: i64) {
        self.commit_seq.store(commit_seq, Ordering::Relaxed);
    }

    pub fn undo_publication(&self) {
        self.undo_index_updates();
        let applied: SmallVec<[Applied; 2]> = std::mem::take(&mut *self.applied.lock());
        for entry in applied.iter().rev() {
            self.parent_store.unpublish_version(entry, self.txn_id);
        }
        // The rows the transaction claimed are free for the next writer now,
        // not when the last handle to this store is dropped
        self.release_all_claims();
        self.claims_released.store(true, Ordering::Relaxed);
    }

    /// Takes back the index updates of this transaction's commit, in reverse
    pub fn undo_index_updates(&self) {
        let undo: SmallVec<[IndexUndo; 2]> = std::mem::take(&mut *self.index_undo.lock());
        let removals = self.removals.lock().clone();
        undo_index_entries(&self.parent_store, &undo, removals.as_deref());
        // With the entries back, the keys stay readable to older views
        self.end_removals();
    }

    /// Moves this commit's published removals among the ended ones
    fn end_removals(&self) {
        if let Some(removals) = self.removals.lock().take() {
            self.parent_store.end_removals(&removals);
        }
    }

    /// Publishes the keys the commit takes out of the indexes, before any
    /// goes. Keys the history cannot name keep older views off the indexes
    fn publish_removals(&self, removals: Removals, covered: bool) {
        if !covered || removals.seq <= 0 || self.parent_store.visibility_checker.is_none() {
            self.parent_store.note_index_removal();
            return;
        }
        self.parent_store.note_index_change();
        if removals.is_empty() {
            return;
        }
        let removals = Arc::new(removals);
        self.parent_store.publish_removals(&removals);
        if let Some(earlier) = self.removals.lock().replace(removals) {
            self.parent_store.end_removals(&earlier);
        }
    }

    /// How the history names the keys taken out of `index`, whose identity
    /// the index map gave as `identity`
    fn history_name(index: &dyn Index, identity: Option<u64>) -> HistoryName {
        if index.index_type() == crate::core::IndexType::Hnsw {
            return HistoryName::Unread;
        }
        match VersionStore::history_name_of(index, || identity) {
            Some(identity) => HistoryName::Named(identity),
            None => HistoryName::Unnamed,
        }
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
    fn layout_bound(&self) -> Option<u64> {
        self.bound.iter().map(|(layout, _)| *layout).min()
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
                        shared: false,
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
                    shared: false,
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
                        shared: false,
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
                        shared: false,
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
                    shared: false,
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
                            shared: false,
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
                        shared: false,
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
        crate::test_failpoints::key_publication_held();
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

    /// OCC validation that tolerates seal-removed rows.
    ///
    /// If a row is missing from the hot B-tree, it was moved to cold by seal.
    /// This is not a conflict for READ COMMITTED transactions. The transaction
    /// read the row data into its local txn_versions before seal removed it.
    /// On commit, the updated version is re-inserted into hot, and the
    /// skip-set dedup mechanism ensures the stale cold version is shadowed.
    /// Seal also skips rows claimed by active transactions (uncommitted_writes).
    ///
    /// For INSERT paths (read_version is None), we still check whether another
    /// transaction concurrently inserted the same row_id to prevent lost writes
    /// when explicit PK values are used.
    pub fn detect_conflicts_safe(&self) -> Result<(), Error> {
        self.check_and_hold_keys(&self.parent_store).map(drop)
    }

    /// `detect_conflicts_safe` for the commit, which holds the stripes of
    /// its new keys, locked in order before they are checked, until its rows
    /// are published
    fn check_and_hold_keys<'p>(&self, parent: &'p VersionStore) -> Result<KeyLocks<'p>, Error> {
        let mut stripes = 0u64;
        if let Some(fresh) = self.fresh.as_ref() {
            let ids = (fresh.iter().map(|(row_id, _)| row_id)).chain(fresh.moved.iter().copied());
            for row_id in ids {
                stripes |= key_stripe(row_id);
                if stripes == u64::MAX {
                    break;
                }
            }
        }
        // The write set's new keys: how many, and the first
        let (mut set_inserts, mut first_insert) = (0usize, 0i64);
        if let Some(write_set) = self.write_set.as_ref() {
            for (row_id, write_entry) in write_set.iter() {
                let Some(read_version) = &write_entry.read_version else {
                    stripes |= key_stripe(row_id);
                    set_inserts += 1;
                    first_insert = row_id;
                    continue;
                };
                // UPDATE path: check that the row hasn't been modified concurrently
                match self.parent_store.get_latest_version_id(row_id) {
                    Some(latest_txn_id) if latest_txn_id != read_version.txn_id => {
                        let table = self.parent_store.name_now();
                        return Err(Error::write_conflict(
                            table.as_str(),
                            Some(row_id),
                            Some(latest_txn_id),
                            format!("row {row_id} of table '{table}' was modified by another transaction"),
                        ));
                    }
                    Some(_) => {}
                    None => {
                        // Row is absent from the hot B-tree. This happens when seal
                        // moved the row to cold storage between our read and commit.
                        // This is NOT a real conflict — the row data is unchanged,
                        // just relocated. Skip the conflict check for this row.
                        // The commit will add the updated version to hot, and the
                        // skip-set mechanism at scan time handles dedup with cold.
                        // Its index entries come before any version of it in memory
                        stripes |= key_stripe(row_id);
                    }
                }
            }
        }
        let keys = parent.lock_key_stripes(stripes);
        // A fresh row, or one moved out of the fresh rows, is an insert where
        // none was seen, asked as one, a chunk under one hold of the
        // parent's versions
        if let Some(fresh) = self.fresh.as_ref() {
            let mut chunk = Vec::with_capacity((fresh.len() + fresh.moved.len()).min(4096));
            let mut ids = (fresh.iter().map(|(row_id, _)| row_id))
                .chain(fresh.moved.iter().copied())
                .peekable();
            while ids.peek().is_some() {
                chunk.clear();
                chunk.extend(ids.by_ref().take(4096));
                // A key another transaction took: the same answer a key
                // it sealed gives at the commit's recheck
                self.parent_store.check_new_keys(&chunk, self.txn_id)?;
            }
        }
        // INSERT path: no other transaction took a row_id this one inserted
        // where it saw none, explicit or auto-increment; a lone one is asked
        // without walking the write set again
        match (set_inserts, self.write_set.as_ref()) {
            (0, _) | (_, None) => {}
            (1, _) => self
                .parent_store
                .check_new_keys(&[first_insert], self.txn_id)?,
            (_, Some(write_set)) => {
                for (row_id, entry) in write_set.iter() {
                    if entry.read_version.is_none() {
                        self.parent_store.check_new_keys(&[row_id], self.txn_id)?;
                    }
                }
            }
        }
        Ok(keys)
    }

    /// Commit local changes to parent store
    ///
    /// Performance: This method drains local_versions to take ownership of
    /// RowVersion values, avoiding expensive clones. The transaction is
    /// consumed after commit anyway, so this is safe.
    pub fn commit(&mut self) -> Result<(), Error> {
        // A transaction's commit gives each store it publishes its sequence
        // in `begin_publish`, first; a store without one publishes outside
        // that commit, and the transaction's end settles the publication.
        // Its place among the transaction's publications is taken before
        // its rows are visible, so a publication over them comes after it
        if self.commit_seq.load(Ordering::Relaxed) == 0 && self.has_local_changes() {
            return self.publish_outside_commit();
        }
        self.publish()
    }

    /// [`Self::commit`] of a store without a sequence: the records park in
    /// the place taken before the rows became visible. The place is taken
    /// before an index build is looked for, and a build looks for places
    /// once it holds the table, so one of them sees the other: a build of
    /// the transaction's own is refused, or this publication is, as a write
    /// conflict that publishes nothing. It does not wait: its caller holds
    /// this store, which a build of the transaction's own reads. A build
    /// seen before the place is taken refuses it with no place taken, and
    /// a transaction that ended gets its own error, build or not
    #[cold]
    fn publish_outside_commit(&mut self) -> Result<(), Error> {
        let (store, txn_id) = (Arc::clone(&self.parent_store), self.txn_id);
        // Asked without touching the transaction's state: an open one is
        // refused as a conflict, one that ended goes on to its own error
        let building = || {
            store.index_building()
                && (store.visibility_checker.as_ref())
                    .is_none_or(|checker| matches!(checker.writer_state(txn_id), WriterState::Open))
        };
        let conflict = || {
            Error::write_conflict(
                store.table_name(),
                None,
                None,
                "an index was being built on the table",
            )
        };
        if building() {
            return Err(conflict());
        }
        let place = (store.visibility_checker.as_ref())
            .and_then(|checker| checker.reserve_publication_in(txn_id, &store));
        let published = match building() {
            true => Err(conflict()),
            false => self.publish(),
        };
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::raw_publication_made();
        if place.is_some()
            || !self.applied.get_mut().is_empty()
            || !self.index_undo.get_mut().is_empty()
        {
            self.park_publication(place);
        }
        published
    }

    /// Publishes the local changes: the indexes, then the versions
    fn publish(&mut self) -> Result<(), Error> {
        // Before any index or version is touched: a transaction that ended
        // publishes nothing
        if self.has_local_changes() && !self.parent_store.admit_publication(self.txn_id) {
            return Err(Error::TransactionEnded);
        }
        // Rows written under a layout a column change has since replaced
        // would be read at the wrong positions: refused here before the
        // indexes take them, and again under the versions lock as they
        // are published
        let layout = self.layout_bound();
        self.parent_store.check_layout(layout)?;
        // OCC validation: detect concurrent write conflicts.
        // Rows removed by seal (missing from hot B-tree) are not conflicts —
        // they were moved to cold segments, not modified by another transaction.
        let keys = self.check_and_hold_keys(&self.parent_store)?;
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::commit_index_capture_next();

        // Update indexes BEFORE committing versions
        self.update_indexes_on_commit()?;
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::test_failpoints::indexes_published();

        // Commit local versions to parent store, each stamped with the
        // commit's sequence in place of its write time
        let stamp = match self.parent_store.committing_sequence(self.txn_id) {
            // Published before the commit took a sequence: 0 is recovered state
            0 => UNSTAMPED,
            seq => seq,
        };
        let stamped = |mut version: RowVersion| {
            version.create_time = stamp;
            version
        };
        let fresh = self.fresh.take();
        if let Some(local_versions) = self.local_versions.as_mut() {
            if local_versions.len() == 1 && fresh.is_none() {
                // Single-row fast path: avoid Vec allocation
                let single = local_versions
                    .drain()
                    .next()
                    .and_then(|(row_id, mut versions)| {
                        versions.pop().map(|v| (row_id, stamped(v)))
                    });
                if let Some((row_id, version)) = single {
                    match self
                        .parent_store
                        .add_version_single(row_id, version, layout)
                    {
                        Ok(applied) => self.applied.lock().push(applied),
                        Err(error) => {
                            self.undo_index_updates();
                            return Err(error);
                        }
                    }
                }
            } else {
                // Multi-row path: the fresh rows' slots become the batch
                let mut batch: Vec<(i64, RowVersion)> = match fresh {
                    Some(FreshRows {
                        rows,
                        positions,
                        moved,
                    }) => {
                        drop((positions, moved));
                        (rows.into_iter())
                            .filter_map(|(row_id, version)| Some((row_id, stamped(version?))))
                            .collect()
                    }
                    None => Vec::new(),
                };
                batch.extend(local_versions.drain().filter_map(|(row_id, mut versions)| {
                    versions.pop().map(|v| (row_id, stamped(v)))
                }));

                // Sort by row_id to ensure deterministic locking order; the
                // ids are distinct, so an unstable sort orders them the same
                batch.sort_unstable_by_key(|(row_id, _)| *row_id);

                match self.parent_store.add_versions_batch(batch, layout) {
                    Ok(applied) => self.applied.lock().extend(applied),
                    Err(error) => {
                        self.undo_index_updates();
                        return Err(error);
                    }
                }
            }
        }

        // Release ALL claims from write_set (includes both local and external claims).
        // Must drain the entire write_set — external claims from track_external_claim()
        // have no corresponding local_versions entry. A held row has no
        // version to guard it until the commit is visible: its claim stays
        let held = self.held.get_mut().as_ref().filter(|held| !held.is_empty());
        if let Some(write_set) = self.write_set.as_mut() {
            if write_set.len() == 1 && held.is_none() {
                // Single-claim fast path: avoid Vec allocation
                if let Some((row_id, _)) = write_set.drain().next() {
                    self.parent_store.release_row_claim(row_id, self.txn_id);
                }
            } else {
                let mut unheld = (write_set.drain())
                    .map(|(row_id, _)| row_id)
                    .filter(|&row_id| held.is_none_or(|held| !held.contains_key(row_id)));
                // Rows every one held reserve nothing; from the first row no
                // hold keeps, the entries left bound the list
                if let Some(first) = unheld.next() {
                    let mut row_ids: Vec<i64> =
                        Vec::with_capacity(1 + unheld.size_hint().1.unwrap_or(0));
                    row_ids.push(first);
                    row_ids.extend(unheld);
                    // Sort by row_id to ensure deterministic locking order
                    row_ids.sort_unstable();
                    self.parent_store
                        .release_row_claims_batch(&row_ids, self.txn_id);
                }
            }
        }
        // The rows are the parent store's now, where a lowering sees them
        self.stop_inserting();
        drop(keys);

        Ok(())
    }

    /// Update indexes during commit
    ///
    /// This method updates all indexes with the changes from this transaction.
    /// For each row being committed:
    /// - If there's an old version (UPDATE/DELETE), remove the old indexed values
    /// - If the new version is not deleted (INSERT/UPDATE), add the new indexed values
    ///
    /// Uses two paths:
    /// - Single-row fast path: SmallVec + immediate apply (zero heap allocation for 1-2 column indexes)
    /// - Multi-row batch path: Collects changes, then applies in batch (reduces lock acquisitions)
    ///
    /// Returns an error if a unique constraint is violated.
    fn update_indexes_on_commit(&self) -> Result<(), Error> {
        // Early exit if no local changes
        let local = self.local_rows();
        if local.len() == 0 {
            return Ok(());
        }

        // Get all indexes, each with its identity at the same position - early
        // exit if none
        let (indexes, identities) = self.parent_store.indexes_with_identities();
        // The set taken binds the positions of the layout the rows are in
        self.parent_store.check_layout(self.layout_bound())?;
        if indexes.is_empty() {
            // Without an index to tell inserts from updates, any row counts
            self.parent_store.note_membership_change();
            return Ok(());
        }

        // FAST PATH: Single-row commit (most common case for auto-commit INSERT/UPDATE/DELETE)
        // Uses SmallVec to avoid heap allocation for 1-2 column indexes
        if local.len() == 1 && self.fresh.is_none() {
            return self.update_indexes_single_row(&indexes, &identities);
        }

        // BATCH PATH: Multi-row commit
        // Sort indexes by name for deterministic lock ordering (prevents deadlocks)
        let mut indexes: SmallVec<[_; 4]> = indexes.into_iter().zip(identities).collect();
        indexes.sort_by(|a, b| a.0.name().cmp(b.0.name()));

        let num_indexes = indexes.len();

        // Pre-allocate per-index batch vectors
        let mut add_batches: Vec<Vec<(i64, Vec<crate::core::Value>)>> =
            (0..num_indexes).map(|_| Vec::new()).collect();
        let mut remove_batches: Vec<Vec<(i64, Vec<crate::core::Value>)>> =
            (0..num_indexes).map(|_| Vec::new()).collect();
        // The removals of keys the index never held, as runs of places in
        // each index's removals: an undo puts back only what the commit
        // took out. Sized at the first one
        let mut unheld: Vec<Vec<std::ops::Range<usize>>> = Vec::new();
        let mut membership = false;

        // Collect index updates for each row
        for (row_id, versions) in local.iter() {
            // Get the latest version for this row (last in the list)
            let Some(new_version) = versions.last() else {
                continue;
            };

            let is_deleted = new_version.is_deleted();
            let new_row = &new_version.data;

            let entry = self.write_set.as_ref().and_then(|ws| ws.get(row_id));
            let (old_row, checkerless) = self.previous_index_row(entry, row_id, is_deleted);
            let old_row = old_row.or(checkerless.as_ref());
            let sealed = entry.is_some_and(|entry| entry.sealed);
            membership |= is_deleted || old_row.is_none() || sealed;

            for (idx, (index, _)) in indexes.iter().enumerate() {
                let column_ids = index.column_ids();
                if column_ids.is_empty() {
                    continue;
                }
                // A volume's copy was never in a hot index: to those the row
                // is new, its old keys are removed only where they are, and
                // its deletion takes nothing out
                let kept_sealed = index.index_type() == crate::core::IndexType::Hnsw;
                if sealed && !kept_sealed && is_deleted {
                    continue;
                }
                let old_row = if sealed && !kept_sealed {
                    None
                } else {
                    old_row
                };

                // OPTIMIZATION: For UPDATEs, check if any indexed column changed
                // BEFORE allocating Vecs
                if let Some(old_r) = old_row
                    && !is_deleted
                {
                    // UPDATE case: check if indexed columns differ
                    let any_changed = column_ids.iter().any(|&col_id| {
                        let col_idx = col_id as usize;
                        let old_val = old_r.get(col_idx);
                        let new_val = new_row.get(col_idx);
                        old_val != new_val
                    });

                    if !any_changed {
                        // Indexed columns unchanged - skip this index
                        continue;
                    }

                    // Values differ - collect old and new values
                    let old_values: Vec<crate::core::Value> = column_ids
                        .iter()
                        .map(|&col_id| {
                            old_r
                                .get(col_id as usize)
                                .cloned()
                                .unwrap_or(crate::core::Value::Null(crate::core::DataType::Null))
                        })
                        .collect();

                    let new_values: Vec<crate::core::Value> = column_ids
                        .iter()
                        .map(|&col_id| {
                            new_row
                                .get(col_id as usize)
                                .cloned()
                                .unwrap_or(crate::core::Value::Null(crate::core::DataType::Null))
                        })
                        .collect();

                    remove_batches[idx].push((row_id, old_values));
                    add_batches[idx].push((row_id, new_values));
                    continue;
                }

                if is_deleted {
                    // DELETE: collect values to remove from index
                    // Use old_row if available, otherwise fall back to new_row
                    let source_row = old_row.unwrap_or(new_row);
                    // A hot index held no key of a row with no version before
                    // this transaction: one it wrote, or a volume's
                    if old_row.is_none() && !kept_sealed {
                        if unheld.is_empty() {
                            unheld.resize_with(num_indexes, Vec::new);
                        }
                        let place = remove_batches[idx].len();
                        match unheld[idx].last_mut() {
                            Some(run) if run.end == place => run.end += 1,
                            _ => unheld[idx].push(place..place + 1),
                        }
                    }
                    let values_to_remove: Vec<crate::core::Value> = column_ids
                        .iter()
                        .map(|&col_id| {
                            source_row
                                .get(col_id as usize)
                                .cloned()
                                .unwrap_or(crate::core::Value::Null(crate::core::DataType::Null))
                        })
                        .collect();
                    remove_batches[idx].push((row_id, values_to_remove));
                } else {
                    // INSERT: collect values to add to index
                    // (old_row.is_some() cases with !is_deleted are handled above with continue)
                    let new_values: Vec<crate::core::Value> = column_ids
                        .iter()
                        .map(|&col_id| {
                            new_row
                                .get(col_id as usize)
                                .cloned()
                                .unwrap_or(crate::core::Value::Null(crate::core::DataType::Null))
                        })
                        .collect();
                    add_batches[idx].push((row_id, new_values));
                }
            }
        }

        if membership {
            self.parent_store.note_membership_change();
        }
        let remove_batches: SmallVec<[Option<RemoveList>; 4]> = remove_batches
            .into_iter()
            .map(|batch| (!batch.is_empty()).then(|| Arc::new(batch)))
            .collect();
        if remove_batches.iter().any(Option::is_some) {
            let mut removals = Removals::new(self.commit_seq.load(Ordering::Relaxed));
            let covered = indexes.iter().zip(&remove_batches).enumerate().all(
                |(idx, ((index, identity), list))| {
                    let identity = *identity;
                    let Some(list) = list else {
                        return true;
                    };
                    match Self::history_name(&**index, identity) {
                        HistoryName::Named(identity) => {
                            let unheld = unheld.get(idx).map_or(&[][..], Vec::as_slice);
                            removals.push_batch(identity, Arc::clone(list), unheld);
                            true
                        }
                        HistoryName::Unread => true,
                        HistoryName::Unnamed => false,
                    }
                },
            );
            self.publish_removals(removals, covered);
        } else if add_batches.iter().any(|batch| !batch.is_empty()) {
            self.parent_store.note_index_change();
        }
        let removed_at = |idx: usize| -> &[(i64, Vec<crate::core::Value>)] {
            remove_batches[idx].as_deref().map_or(&[], Vec::as_slice)
        };

        // PHASE 1: Pre-validate ALL unique indexes before modifying ANY index
        // This prevents index pollution when a later index fails
        for (idx, (index, _)) in indexes.iter().enumerate() {
            if !index.is_unique() || add_batches[idx].is_empty() {
                continue;
            }

            // Build a set of row_ids being removed for O(1) conflict resolution
            // For unique indexes, if a row_id is being removed, its current value is being removed.
            // We don't need to track values - just knowing the row_id is sufficient.
            let removals_set: crate::common::I64Set =
                removed_at(idx).iter().map(|(row_id, _)| *row_id).collect();

            // Check for intra-batch duplicates first
            let mut seen: ahash::AHashMap<&[crate::core::Value], i64> =
                ahash::AHashMap::with_capacity(add_batches[idx].len());

            let is_hnsw = index.index_type() == crate::core::IndexType::Hnsw;

            for (row_id, values) in &add_batches[idx] {
                // Skip NULLs - they don't violate uniqueness
                if values.iter().any(|v| v.is_null()) {
                    continue;
                }

                // Check intra-batch duplicates (applies to all index types, including HNSW)
                if let Some(&existing_row_id) = seen.get(values.as_slice())
                    && existing_row_id != *row_id
                {
                    return Err(Error::unique_constraint(
                        index.name(),
                        index.column_names().join(", "),
                        values.to_vec(),
                    ));
                }
                seen.insert(values.as_slice(), *row_id);

                if is_hnsw {
                    // HNSW uniqueness: use exact vector-byte duplicate check.
                    // This is metric-independent and avoids threshold-based false negatives.
                    let Some(hnsw_index) = index
                        .as_any()
                        .downcast_ref::<crate::storage::index::HnswIndex>()
                    else {
                        return Err(Error::internal(format!(
                            "index '{}' advertised HNSW type but cannot be downcast",
                            index.name()
                        )));
                    };

                    if let Some(value) = values.first()
                        && let Some(existing_row_id) =
                            hnsw_index.find_exact_duplicate(value, *row_id, Some(&removals_set))
                    {
                        let dims = value.as_vector_f32().map_or(0, |v| v.len());
                        return Err(Error::unique_constraint(
                            index.name(),
                            index.column_names().join(", "),
                            crate::core::ConflictValues::Vector {
                                dims,
                                holder: Some(existing_row_id),
                            },
                        ));
                    }
                } else {
                    // Non-HNSW: standard equality-based uniqueness check
                    // Check against existing index entries
                    let existing = index.get_row_ids_equal(values);

                    // Identify potential conflicts (exclude self and rows being removed)
                    // O(1) lookup using removals_set instead of O(N) scan
                    let has_real_conflict = existing.iter().any(|&conflict_id| {
                        conflict_id != *row_id && !removals_set.contains(conflict_id)
                    });

                    if has_real_conflict {
                        return Err(Error::unique_constraint(
                            index.name(),
                            index.column_names().join(", "),
                            values.to_vec(),
                        ));
                    }
                }
            }
        }

        // PHASE 2: All validations passed - now modify all indexes
        // Track modifications for rollback if a later index fails (race condition protection)
        // Between Phase 1 validation and Phase 2 modification, another transaction could commit,
        // causing a unique constraint violation that wasn't detected in Phase 1.
        let mut completed_removals: Vec<usize> = Vec::new();
        let mut completed_additions: Vec<usize> = Vec::new();

        for (idx, (index, _)) in indexes.iter().enumerate() {
            // Remove old entries first (for UPDATE correctness)
            if !removed_at(idx).is_empty() {
                let batch: Vec<(i64, &[crate::core::Value])> = removed_at(idx)
                    .iter()
                    .map(|(row_id, values)| (*row_id, values.as_slice()))
                    .collect();
                // Note: remove_batch_slice can fail (e.g., I/O error), but typically succeeds
                if index.remove_batch_slice(&batch).is_ok() {
                    completed_removals.push(idx);
                }
            }

            // Add new entries
            if !add_batches[idx].is_empty() {
                let batch: Vec<(i64, &[crate::core::Value])> = add_batches[idx]
                    .iter()
                    .map(|(row_id, values)| (*row_id, values.as_slice()))
                    .collect();

                // A failed batch may have left some of its entries: the
                // rollback takes the whole batch out
                let added = index.add_batch_slice(&batch);
                completed_additions.push(idx);
                let added = added.and_then(|()| {
                    self.check_removed_keys(&**index, batch.iter().map(|&(_, key)| key))
                });
                if let Err(e) = added {
                    // ROLLBACK: A later index failed - undo all previous modifications
                    // This prevents index corruption where indexes point to uncommitted rows

                    // 1. Remove additions we made to earlier indexes
                    for &rollback_idx in &completed_additions {
                        let rollback_batch: Vec<(i64, &[crate::core::Value])> = add_batches
                            [rollback_idx]
                            .iter()
                            .map(|(row_id, values)| (*row_id, values.as_slice()))
                            .collect();
                        let index = &indexes[rollback_idx].0;
                        // A batch an index refused part way may lack some
                        // entries: each of the others still goes
                        if index.remove_batch_slice(&rollback_batch).is_err() {
                            for &(row_id, values) in &rollback_batch {
                                let _ = index.remove(values, row_id, row_id);
                            }
                        }
                    }

                    // 2. Re-add removals we made to earlier indexes
                    let removals = self.removals.lock().clone();
                    for &rollback_idx in &completed_removals {
                        let rollback_batch = held_removals(
                            removed_at(rollback_idx),
                            unheld.get(rollback_idx).map_or(&[], Vec::as_slice),
                        );
                        self.parent_store.restore_removed_keys(
                            &*indexes[rollback_idx].0,
                            &rollback_batch,
                            removals.as_deref(),
                        );
                    }

                    return Err(e);
                }
            }
        }

        let mut undo = self.index_undo.lock();
        for (idx, (index, _)) in indexes.iter().enumerate() {
            if add_batches[idx].is_empty() && remove_batches[idx].is_none() {
                continue;
            }
            undo.push(IndexUndo::Batch {
                index: Arc::clone(index),
                added: std::mem::take(&mut add_batches[idx]),
                removed: remove_batches[idx].clone(),
                unheld: unheld.get_mut(idx).map(std::mem::take).unwrap_or_default(),
            });
        }

        Ok(())
    }

    fn previous_index_row<'a>(
        &self,
        entry: Option<&'a WriteSetEntry>,
        row_id: i64,
        is_deleted: bool,
    ) -> (Option<&'a Row>, Option<Row>) {
        let judged = entry
            .and_then(|entry| entry.read_version.as_ref())
            .map(|version| &version.data);
        let checkerless = if is_deleted && judged.is_none() {
            self.parent_store.checkerless_index_row(row_id)
        } else {
            None
        };
        (judged, checkerless)
    }

    /// Fast path for single-row index updates
    ///
    /// Uses SmallVec to avoid heap allocation for indexes with 1-2 columns (most common case).
    /// Applies changes immediately without batching overhead.
    fn update_indexes_single_row(
        &self,
        indexes: &[Arc<dyn Index>],
        identities: &[Option<u64>],
    ) -> Result<(), Error> {
        let local_versions = self.local_versions.as_ref().unwrap();

        // Get the single row entry
        let Some((row_id, versions)) = local_versions.iter().next() else {
            return Ok(());
        };

        let Some(new_version) = versions.last() else {
            return Ok(());
        };

        let is_deleted = new_version.is_deleted();
        let new_row = &new_version.data;

        let entry = self.write_set.as_ref().and_then(|ws| ws.get(row_id));
        let (old_row, checkerless) = self.previous_index_row(entry, row_id, is_deleted);
        let old_row = old_row.or(checkerless.as_ref());
        let sealed = entry.is_some_and(|entry| entry.sealed);
        if is_deleted || old_row.is_none() || sealed {
            self.parent_store.note_membership_change();
            self.parent_store.note_index_change();
        }
        // The keys the row leaves the indexes with go to the history first
        if is_deleted || old_row.is_some() {
            let mut removals = Removals::new(self.commit_seq.load(Ordering::Relaxed));
            let mut covered = true;
            let mut key_moved = false;
            for (index, &identity) in indexes.iter().zip(identities) {
                let Some(key) =
                    Self::single_row_removal(&**index, old_row, new_row, is_deleted, sealed)
                else {
                    continue;
                };
                key_moved = true;
                match Self::history_name(&**index, identity) {
                    HistoryName::Named(identity) => removals.push_row(identity, row_id, key),
                    HistoryName::Unread => {}
                    HistoryName::Unnamed => covered = false,
                }
            }
            if !removals.is_empty() || !covered {
                self.publish_removals(removals, covered);
            }
            // A hot UPDATE that moves no key changes no index entry
            if !key_moved && !is_deleted && !sealed {
                return Ok(());
            }
        }

        // Every index call made so far, with the key it was made with, for
        // rollback on error and for the undo log on success
        let mut completed_ops: SmallVec<[CompletedIndexOp; 4]> = SmallVec::new();

        for (idx, index) in indexes.iter().enumerate() {
            let column_ids = index.column_ids();
            if column_ids.is_empty() {
                continue;
            }
            // A volume's copy was never in a hot index: to those the row is
            // new, its old keys are removed only where they are, and its
            // deletion takes nothing out
            let kept_sealed = index.index_type() == crate::core::IndexType::Hnsw;
            if sealed && !kept_sealed && is_deleted {
                continue;
            }
            let old_row = if sealed && !kept_sealed {
                None
            } else {
                old_row
            };

            // OPTIMIZATION: For UPDATEs, check if any indexed column changed BEFORE allocating
            if let Some(old_r) = old_row
                && !is_deleted
            {
                // UPDATE case: check if indexed columns differ (no allocation)
                let any_changed = column_ids.iter().any(|&col_id| {
                    let col_idx = col_id as usize;
                    old_r.get(col_idx) != new_row.get(col_idx)
                });

                if !any_changed {
                    // Indexed columns unchanged - skip this index entirely
                    continue;
                }

                // Values differ - collect and update using SmallVec (stack allocation for 1-2 cols)
                let old_values: SmallVec<[Value; 2]> = column_ids
                    .iter()
                    .map(|&col_id| {
                        old_r
                            .get(col_id as usize)
                            .cloned()
                            .unwrap_or(Value::Null(DataType::Null))
                    })
                    .collect();

                let new_values: SmallVec<[Value; 2]> = column_ids
                    .iter()
                    .map(|&col_id| {
                        new_row
                            .get(col_id as usize)
                            .cloned()
                            .unwrap_or(Value::Null(DataType::Null))
                    })
                    .collect();

                // Remove old, add new; the removal is in completed_ops,
                // so a failed add re-adds it through the rollback
                self.parent_store.note_index_change();
                let _ = index.remove(&old_values, row_id, row_id);
                #[cfg(feature = "test-failpoints")]
                crate::test_failpoints::commit_index_removed();
                completed_ops.push((idx, false, old_values));

                if let Err(e) = index.add(&new_values, row_id, row_id) {
                    self.rollback_single_row_ops(&completed_ops, indexes, row_id);
                    return Err(e);
                }
                completed_ops.push((idx, true, new_values));
                let added = &completed_ops[completed_ops.len() - 1].2[..];
                if let Err(e) = self.check_removed_keys(&**index, [added]) {
                    self.rollback_single_row_ops(&completed_ops, indexes, row_id);
                    return Err(e);
                }
                continue;
            }

            if is_deleted {
                // DELETE: remove from index
                let source_row = old_row.unwrap_or(new_row);
                let values_to_remove: SmallVec<[Value; 2]> = column_ids
                    .iter()
                    .map(|&col_id| {
                        source_row
                            .get(col_id as usize)
                            .cloned()
                            .unwrap_or(Value::Null(DataType::Null))
                    })
                    .collect();
                let _ = index.remove(&values_to_remove, row_id, row_id);
                // A hot index held no key of a row with no version before
                // this transaction: an undo puts back only what it took out
                if old_row.is_some() || kept_sealed {
                    completed_ops.push((idx, false, values_to_remove));
                }
            } else {
                // INSERT: add values to index
                let new_values: SmallVec<[Value; 2]> = column_ids
                    .iter()
                    .map(|&col_id| {
                        new_row
                            .get(col_id as usize)
                            .cloned()
                            .unwrap_or(Value::Null(DataType::Null))
                    })
                    .collect();

                if let Err(e) = index.add(&new_values, row_id, row_id) {
                    self.rollback_single_row_ops(&completed_ops, indexes, row_id);
                    return Err(e);
                }
                completed_ops.push((idx, true, new_values));
                #[cfg(feature = "test-failpoints")]
                if index.index_type() != crate::core::IndexType::PrimaryKey {
                    crate::test_failpoints::commit_index_added();
                }
                let added = &completed_ops[completed_ops.len() - 1].2[..];
                if let Err(e) = self.check_removed_keys(&**index, [added]) {
                    self.rollback_single_row_ops(&completed_ops, indexes, row_id);
                    return Err(e);
                }
            }
        }

        let mut undo = self.index_undo.lock();
        for (idx, is_add, values) in completed_ops {
            undo.push(IndexUndo::Row {
                index: Arc::clone(&indexes[idx]),
                row_id,
                values,
                is_add,
            });
        }

        Ok(())
    }

    /// The key `index` loses when the row commits, as the single-row update
    /// decides it, or None when it loses none
    fn single_row_removal(
        index: &dyn Index,
        old_row: Option<&Row>,
        new_row: &Row,
        is_deleted: bool,
        sealed: bool,
    ) -> Option<SmallVec<[Value; 2]>> {
        let column_ids = index.column_ids();
        if column_ids.is_empty() {
            return None;
        }
        let kept_sealed = index.index_type() == crate::core::IndexType::Hnsw;
        if sealed && !kept_sealed && is_deleted {
            return None;
        }
        let old_row = if sealed && !kept_sealed {
            None
        } else {
            old_row
        };
        let source = match (old_row, is_deleted) {
            (Some(old), false) => {
                let changed = column_ids
                    .iter()
                    .any(|&col_id| old.get(col_id as usize) != new_row.get(col_id as usize));
                if !changed {
                    return None;
                }
                old
            }
            // A hot index held no key of a row with no version before this
            // transaction: one it wrote, or a volume's
            (None, true) if !(sealed && kept_sealed) => return None,
            (old, true) => old.unwrap_or(new_row),
            (None, false) => return None,
        };
        Some(
            column_ids
                .iter()
                .map(|&col_id| {
                    source
                        .get(col_id as usize)
                        .cloned()
                        .unwrap_or(Value::Null(DataType::Null))
                })
                .collect(),
        )
    }

    /// Refuses the keys a commit added to the unique `index` when another
    /// commit, not yet visible, took one of them out: its row holds the key
    /// until then. Asked after the add, so a removal the add's own check
    /// missed was published before it. A failed commit puts such a key back
    /// only after this check took the added entry out, and its removals end
    /// after that
    #[inline]
    fn check_removed_keys<'k>(
        &self,
        index: &dyn Index,
        keys: impl IntoIterator<Item = &'k [Value]>,
    ) -> Result<(), Error> {
        match self.parent_store.removals_in_flight.load(Ordering::SeqCst) {
            0 => Ok(()),
            in_flight => self.check_removed_keys_in_flight(index, keys, in_flight),
        }
    }

    #[cold]
    #[inline(never)]
    fn check_removed_keys_in_flight<'k>(
        &self,
        index: &dyn Index,
        keys: impl IntoIterator<Item = &'k [Value]>,
        in_flight: usize,
    ) -> Result<(), Error> {
        if !index.is_unique()
            || matches!(
                index.index_type(),
                crate::core::IndexType::PrimaryKey | crate::core::IndexType::Hnsw
            )
            // The commit's own removals only
            || (in_flight == 1 && self.removals.lock().is_some())
        {
            return Ok(());
        }
        let seq = self.commit_seq.load(Ordering::Relaxed);
        for key in keys {
            if key.iter().any(Value::is_null) {
                continue;
            }
            if let Some(holder) = self.parent_store.removed_key_holder(index, key, seq) {
                return Err(unique_error(index, key, holder));
            }
        }
        Ok(())
    }

    /// Rollback helper for single-row operations
    #[inline]
    fn rollback_single_row_ops(
        &self,
        completed_ops: &[CompletedIndexOp],
        indexes: &[Arc<dyn Index>],
        row_id: i64,
    ) {
        let removals = self.removals.lock().clone();
        for (idx, is_add, values) in completed_ops.iter().rev() {
            let index = &indexes[*idx];
            if *is_add {
                let _ = index.remove(values, row_id, row_id);
            } else {
                (self.parent_store).restore_removed_key(
                    &**index,
                    values,
                    row_id,
                    removals.as_deref(),
                );
            }
        }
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
        // Only add if not already tracked (idempotent).
        // Use empty read_version since this is a cold-only claim — the actual
        // row data lives in cold storage, not in the hot version store.
        use crate::common::i64_map::Entry;
        match write_set.entry(row_id) {
            Entry::Vacant(e) => {
                e.insert(WriteSetEntry {
                    read_version: None,
                    sealed: false,
                    shared: false,
                });
            }
            Entry::Occupied(mut e) => e.get_mut().shared = true,
        }
    }

    /// Lets go of a claim `track_external_claim` recorded, with its write set
    /// entry, while no other claim of the transaction met it and no local
    /// version of the row was written; a row an UPDATE holds keeps its
    /// claim, which its hold lets go
    pub fn release_external_claim(&mut self, row_id: i64) {
        if self.local_rows().contains(row_id) {
            return;
        }
        let held = self.holds(row_id);
        let Some(write_set) = self.write_set.as_mut() else {
            return;
        };
        if write_set.get(row_id).is_some_and(|e| !e.shared) {
            write_set.remove(row_id);
            if !held {
                self.parent_store.release_row_claim(row_id, self.txn_id);
            }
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

impl TransactionVersionStore {
    /// Hands the records of a publication no commit holds to the
    /// transaction's end, in `place` when the publication took one; one
    /// that ended already settles them here
    #[cold]
    fn park_publication(&mut self, place: Option<usize>) {
        let parked = Box::new(ParkedPublication {
            store: Arc::clone(&self.parent_store),
            txn_id: self.txn_id,
            applied: std::mem::take(self.applied.get_mut()),
            index_undo: std::mem::take(self.index_undo.get_mut()),
            removals: self.removals.get_mut().take(),
        });
        let checker = self.parent_store.visibility_checker.as_ref();
        let parked = match checker {
            Some(checker) => checker.park_publication(self.txn_id, place, parked),
            None => Err(parked),
        };
        if let Err(parked) = parked {
            match checker.map(|checker| checker.writer_state(self.txn_id)) {
                Some(WriterState::RolledBack) => parked.undo(),
                _ => parked.release(),
            }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::Value;
    use std::sync::atomic::AtomicI64;

    #[test]
    fn a_pool_keeps_a_small_map_and_frees_a_large_one() {
        fn pooled<V>(what: &str) {
            let pool = Mutex::new(Vec::new());
            let large = new_i64_map_with_capacity::<V>(700);
            let small = new_i64_map_with_capacity::<V>(96);
            assert_eq!((large.capacity(), small.capacity()), (1_024, 128));
            pool_map(&pool, large);
            pool_map(&pool, small);
            let capacities: Vec<usize> = pool.lock().iter().map(I64Map::capacity).collect();
            assert_eq!(capacities, [128], "{what}");
            for _ in 1..MAP_POOL_MAX_SIZE + 1 {
                pool_map(&pool, new_i64_map_with_capacity::<V>(96));
            }
            assert_eq!(pool.lock().len(), MAP_POOL_MAX_SIZE, "{what}: a full pool");
        }
        pooled::<VersionList>("versions");
        pooled::<WriteSetEntry>("write set");
    }

    /// Simple visibility checker for testing
    struct TestVisibilityChecker {
        current_seq: AtomicI64,
    }

    impl TestVisibilityChecker {
        fn new() -> Self {
            Self {
                current_seq: AtomicI64::new(0),
            }
        }
    }

    impl VisibilityChecker for TestVisibilityChecker {
        fn is_visible(&self, version_txn_id: i64, viewing_txn_id: i64) -> bool {
            // Simple rule: a version is visible if it was created by a transaction
            // with a lower or equal ID (simplified for testing)
            version_txn_id <= viewing_txn_id
        }

        fn get_current_sequence(&self) -> i64 {
            self.current_seq.fetch_add(1, Ordering::AcqRel)
        }
    }

    /// A visibility checker that does not force snapshot isolation, so the
    /// arena-backed grouped aggregation path is reachable.
    struct ReadCommittedChecker;

    impl VisibilityChecker for ReadCommittedChecker {
        fn is_visible(&self, version_txn_id: i64, viewing_txn_id: i64) -> bool {
            version_txn_id <= viewing_txn_id
        }

        fn get_current_sequence(&self) -> i64 {
            0
        }

        fn needs_snapshot_isolation(&self, _txn_id: i64) -> bool {
            false
        }
    }

    /// Every txn committed; odd txns below 200 committed before any
    /// snapshot, and each such question is counted
    struct CountingChecker {
        asked: std::sync::atomic::AtomicUsize,
    }

    impl VisibilityChecker for CountingChecker {
        fn is_visible(&self, _version_txn_id: i64, _viewing_txn_id: i64) -> bool {
            true
        }

        fn get_current_sequence(&self) -> i64 {
            0
        }

        fn is_committed_before(&self, txn_id: i64, _cutoff_commit_seq: i64) -> bool {
            self.asked.fetch_add(1, Ordering::Relaxed);
            txn_id % 2 == 1 && txn_id < 200
        }
    }

    /// Answers the current sequence, counting the questions asked while the
    /// store's removal history was not locked
    struct LockWatchingChecker {
        store: std::sync::OnceLock<std::sync::Weak<VersionStore>>,
        asked: std::sync::atomic::AtomicUsize,
        asked_unlocked: std::sync::atomic::AtomicUsize,
    }

    impl VisibilityChecker for LockWatchingChecker {
        fn is_visible(&self, version_txn_id: i64, viewing_txn_id: i64) -> bool {
            version_txn_id <= viewing_txn_id
        }

        fn get_current_sequence(&self) -> i64 {
            if let Some(store) = self.store.get().and_then(std::sync::Weak::upgrade) {
                self.asked.fetch_add(1, Ordering::Relaxed);
                if store.removal_history.try_write().is_some() {
                    self.asked_unlocked.fetch_add(1, Ordering::Relaxed);
                }
            }
            7
        }
    }

    #[test]
    fn an_ended_removal_is_stamped_under_the_history_lock() {
        let checker = Arc::new(LockWatchingChecker {
            store: std::sync::OnceLock::new(),
            asked: std::sync::atomic::AtomicUsize::new(0),
            asked_unlocked: std::sync::atomic::AtomicUsize::new(0),
        });
        let store = Arc::new(VersionStore::with_visibility_checker(
            "t".to_string(),
            test_schema(),
            Arc::clone(&checker) as Arc<dyn VisibilityChecker>,
        ));
        assert!(checker.store.set(Arc::downgrade(&store)).is_ok());
        let mut removals = Removals::new(5);
        removals.push_row(1, 1, smallvec::smallvec![Value::from(1)]);
        let removals = Arc::new(removals);
        store.publish_removals(&removals);
        store.end_removals(&removals);
        assert_eq!(
            (
                checker.asked.load(Ordering::Relaxed),
                checker.asked_unlocked.load(Ordering::Relaxed)
            ),
            (1, 0),
            "the stamp is read under the lock that orders the ended records"
        );
    }

    /// A record past the hashed size finds a key's row by the hash as a
    /// small one finds it by a scan, in its own index only, past a row the
    /// batch names under the key and the index never held
    #[test]
    fn a_removed_key_is_found_by_its_index_in_small_and_hashed_records() {
        for rows in [3i64, HASHED_REMOVALS as i64 * 4] {
            let mut removals = Removals::new(5);
            let list: Vec<(i64, Vec<Value>)> = std::iter::once((0, vec![Value::from(20)]))
                .chain((1..=rows).map(|row_id| (row_id, vec![Value::from(row_id * 10)])))
                .collect();
            // The index never held the row the list names first
            removals.push_batch(7, Arc::new(list), std::slice::from_ref(&(0..1)));
            removals.push_row(8, 99, smallvec::smallvec![Value::from(20)]);
            for (identity, key, row) in [
                (7, 20, Some(2)),
                (7, rows * 10, Some(rows)),
                (8, 20, Some(99)),
                (8, 30, None),
                (7, 25, None),
                (9, 20, None),
            ] {
                assert_eq!(
                    removals.row_of_key(identity, &[Value::from(key)]),
                    row,
                    "{rows} rows, index {identity}, key {key}"
                );
            }
        }
    }

    #[test]
    fn collecting_hot_ids_into_a_set_holding_them_does_not_grow_it() {
        let store = VersionStore::with_visibility_checker(
            "t".to_string(),
            test_schema(),
            Arc::new(TestVisibilityChecker::new()) as Arc<dyn VisibilityChecker>,
        );
        for row_id in 1..=10_000 {
            store.add_version(
                row_id,
                RowVersion::new(1, Row::from(vec![Value::from(row_id)])),
            );
        }
        let mut dest: crate::common::KeySet<i64> = (1..=10_000).collect();
        let capacity = dest.capacity();
        store.collect_decided_row_ids_into(Reader::from(5), &mut dest);
        assert_eq!(dest.capacity(), capacity, "decided ids");
        store.collect_seen_row_ids_into(Reader::from(5), &mut dest);
        assert_eq!(dest.capacity(), capacity, "seen ids");
        assert_eq!(dest.len(), 10_000);
    }

    /// The ids a reader sees are gathered from the version root, read
    /// under the lock and walked with it let go: a writer of the same
    /// store goes on while the set fills, and its version is not gathered
    #[test]
    fn gathering_seen_ids_holds_no_lock_a_writer_waits_on() {
        let store = Arc::new(VersionStore::with_visibility_checker(
            "t".to_string(),
            test_schema(),
            Arc::new(TestVisibilityChecker::new()) as Arc<dyn VisibilityChecker>,
        ));
        for row_id in 1..=1_000 {
            store.add_version(
                row_id,
                RowVersion::new(1, Row::from(vec![Value::from(row_id)])),
            );
        }
        let wrote = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (writer, done) = (Arc::clone(&store), Arc::clone(&wrote));
        crate::test_failpoints::after_version_root(move || {
            assert!(writer.versions.try_write().is_some(), "lock held");
            writer.add_version(5_000, RowVersion::new(1, Row::from(vec![Value::from(0)])));
            done.store(true, Ordering::SeqCst);
        });
        let mut dest = crate::common::KeySet::<i64>::default();
        store
            .insert_seen_row_ids(Reader::from(5), &mut dest, Deadline::NONE)
            .unwrap();
        assert!(wrote.load(Ordering::SeqCst), "no writer went on");
        assert_eq!(dest.len(), 1_000);
        assert!(!dest.contains(&5_000));
    }

    #[test]
    fn collecting_ids_a_reader_does_not_see_leaves_the_set_as_it_was() {
        let store = VersionStore::with_visibility_checker(
            "t".to_string(),
            test_schema(),
            Arc::new(TestVisibilityChecker::new()) as Arc<dyn VisibilityChecker>,
        );
        for row_id in 1..=10_000 {
            store.add_version(
                row_id,
                RowVersion::new(9, Row::from(vec![Value::from(row_id)])),
            );
        }
        assert_eq!(store.seen_row_ids(Reader::from(5)).capacity(), 0, "buffer");
        let mut dest = crate::common::KeySet::<i64>::default();
        store.collect_seen_row_ids_into(Reader::from(5), &mut dest);
        assert_eq!((dest.len(), dest.capacity()), (0, 0), "set");
    }

    /// Rows 1.. written by `txns` in order, classified under a snapshot:
    /// (moved, deferred, questions asked)
    fn recheck(txns: &[i64]) -> (Vec<i64>, Vec<i64>, usize) {
        let checker = Arc::new(CountingChecker {
            asked: std::sync::atomic::AtomicUsize::new(0),
        });
        let store = VersionStore::with_visibility_checker(
            "t".to_string(),
            test_schema(),
            Arc::clone(&checker) as Arc<dyn VisibilityChecker>,
        );
        for (row_id, &txn_id) in (1i64..).zip(txns) {
            store.add_version(
                row_id,
                RowVersion::new(txn_id, Row::from(vec![Value::from(row_id)])),
            );
        }
        let (rows, root) = store.extract_for_seal(i64::MAX);
        let ids: Vec<i64> = rows.iter().map(|(id, _)| *id).collect();
        let outcome = store.classify_sealed_rows(&ids, &root, Some(10));
        let asked = checker.asked.load(Ordering::Relaxed);
        (outcome.moved, outcome.deferred, asked)
    }

    #[test]
    fn a_seal_classifies_the_same_in_id_order_and_out_of_it() {
        let store = VersionStore::with_visibility_checker(
            "t".to_string(),
            test_schema(),
            Arc::new(TestVisibilityChecker::new()) as Arc<dyn VisibilityChecker>,
        );
        for row_id in (1..=10_000).filter(|id| matches!(id % 5, 1..=3)) {
            store.add_version(
                row_id,
                RowVersion::new(1, Row::from(vec![Value::from(row_id)])),
            );
        }
        let (rows, root) = store.extract_for_seal(i64::MAX);
        // Newer heads, a head gone, and two rows the extraction never saw
        for row_id in [3, 4, 5, 17, 7_001] {
            store.add_version(row_id, RowVersion::new(2, Row::from(vec![Value::from(0)])));
        }
        store.remove_moved_rows(&[8]);
        let mut ids: Vec<i64> = rows.iter().map(|(id, _)| *id).collect();
        ids.push(20_000);
        let expected_dead = vec![3, 8, 17, 7_001, 20_000];
        let expected_moved: Vec<i64> = ids
            .iter()
            .copied()
            .filter(|id| !expected_dead.contains(id))
            .collect();
        let walks = || SEAL_WALKS.with(|w| w.get());
        let before = walks();
        let sorted = store.classify_sealed_rows(&ids, &root, None);
        assert_eq!(
            walks() - before,
            ids.len().div_ceil(2_000),
            "one walk per chunk in id order"
        );
        assert_eq!(
            (&sorted.moved, &sorted.dead),
            (&expected_moved, &expected_dead),
            "in id order"
        );
        ids.reverse();
        let before = walks();
        let reversed = store.classify_sealed_rows(&ids, &root, None);
        assert_eq!(walks() - before, 0, "no walk out of id order");
        let (mut moved, mut dead) = (reversed.moved, reversed.dead);
        moved.sort_unstable();
        dead.sort_unstable();
        assert_eq!(
            (moved, dead),
            (expected_moved, expected_dead),
            "out of id order"
        );
    }

    #[test]
    fn a_seal_walks_past_a_bounded_number_of_entries_between_sparse_candidates() {
        let store = VersionStore::with_visibility_checker(
            "t".to_string(),
            test_schema(),
            Arc::new(TestVisibilityChecker::new()) as Arc<dyn VisibilityChecker>,
        );
        for row_id in (100..=200_000).step_by(100) {
            store.add_version(
                row_id,
                RowVersion::new(1, Row::from(vec![Value::from(row_id)])),
            );
        }
        let (rows, root) = store.extract_for_seal(i64::MAX);
        for row_id in (1..=200_000).filter(|id| id % 100 != 0) {
            store.add_version(
                row_id,
                RowVersion::new(2, Row::from(vec![Value::from(row_id)])),
            );
        }
        let ids: Vec<i64> = rows.iter().map(|(id, _)| *id).collect();
        let skips = || SEAL_WALK_SKIPS.with(|s| s.get());
        let before = skips();
        let outcome = store.classify_sealed_rows(&ids, &root, None);
        assert_eq!((outcome.moved, outcome.dead), (ids.clone(), vec![]));
        let skipped = skips() - before;
        assert!(
            skipped <= ids.len() * 4 + 1,
            "walked past {skipped} entries"
        );
    }

    #[test]
    fn a_seal_recheck_asks_each_txn_once() {
        assert_eq!(recheck(&[1, 1, 2, 2, 1]), (vec![1, 2, 5], vec![3, 4], 2));
    }

    #[test]
    fn a_seal_recheck_remembers_interleaved_txns() {
        let txns: Vec<i64> = (0..100).map(|row| row % 10 + 1).collect();
        let (moved, deferred, asked) = recheck(&txns);
        assert_eq!((moved.len(), deferred.len()), (50, 50));
        assert!(moved.iter().all(|&row| txns[row as usize - 1] % 2 == 1));
        assert_eq!(asked, 10, "one question per txn");
    }

    #[test]
    fn a_seal_recheck_asks_again_when_a_slot_is_taken() {
        assert_eq!(
            recheck(&[3, 259, 4, 260, 3, 259]),
            (vec![1, 5], vec![2, 3, 4, 6], 6)
        );
    }

    #[test]
    fn a_publish_keeps_what_an_earlier_claim_left_in_an_entry() {
        use crate::core::DataType;
        use crate::storage::traits::ColdChange;

        let schema = crate::core::SchemaBuilder::new("keep")
            .column("id", DataType::Integer, false, true)
            .column("v", DataType::Integer, true, false)
            .build();
        let store = Arc::new(VersionStore::with_visibility_checker(
            "keep".to_string(),
            schema,
            Arc::new(ReadCommittedChecker),
        ));
        let row = |id: i64, v: i64| Row::from(vec![Value::from(id), Value::from(v)]);
        let mut txn = TransactionVersionStore::new(Arc::clone(&store), 5);
        // Each row claimed twice, so its entry is shared
        for id in [1, 2] {
            txn.track_external_claim(id);
            txn.track_external_claim(id);
        }
        let mut plan = PlannedUpdate::default();
        plan.cold.push(ColdChange {
            row_id: 1,
            old_row: row(1, 0),
            new_row: row(1, 7),
        });
        plan.hot.push((2, row(2, 8), RowVersion::new(3, row(2, 0))));
        let layout = txn.check_planned(&plan).unwrap();
        txn.publish_planned(&mut plan, layout);

        let ws = txn.write_set.as_ref().unwrap();
        let sealed = ws.get(1).unwrap();
        assert_eq!(
            (sealed.shared, sealed.sealed),
            (true, true),
            "the sealed row's entry lost its sharing"
        );
        assert_eq!(
            sealed.read_version.as_ref().map(|version| &version.data),
            Some(&row(1, 0)),
            "the sealed row's entry does not hold the volume's copy"
        );
        let hot = ws.get(2).unwrap();
        assert_eq!(
            (hot.shared, hot.sealed),
            (true, false),
            "the hot row's entry was replaced"
        );
        assert!(
            hot.read_version.is_none(),
            "the hot row's entry was replaced"
        );
    }

    /// A unique index of its own kind that adds a batch one entry at a time,
    /// in order or, with `.2`, from its end, fails its second add, and
    /// refuses to remove an entry it does not hold
    struct RefusingIndex(crate::storage::index::BTreeIndex, AtomicUsize, bool);

    impl Index for RefusingIndex {
        fn name(&self) -> &str {
            self.0.name()
        }
        fn add(&self, values: &[Value], row_id: i64, ref_id: i64) -> Result<(), Error> {
            if self.1.fetch_add(1, Ordering::Relaxed) == 1 {
                return Err(Error::internal("refused"));
            }
            self.0.add(values, row_id, ref_id)
        }
        fn add_batch_slice(&self, entries: &[(i64, &[Value])]) -> Result<(), Error> {
            let mut add = |&(row_id, values): &(i64, &[Value])| self.add(values, row_id, row_id);
            if self.2 {
                entries.iter().rev().try_for_each(&mut add)
            } else {
                entries.iter().try_for_each(&mut add)
            }
        }
        fn remove(&self, values: &[Value], row_id: i64, ref_id: i64) -> Result<(), Error> {
            if !self.0.get_row_ids_equal(values).contains(&row_id) {
                return Err(Error::internal("not held"));
            }
            self.0.remove(values, row_id, ref_id)
        }
        fn column_ids(&self) -> &[i32] {
            self.0.column_ids()
        }
        fn column_names(&self) -> &[String] {
            self.0.column_names()
        }
        fn data_types(&self) -> &[crate::core::DataType] {
            self.0.data_types()
        }
        fn rebound(&self, column_names: &[String], column_ids: &[i32]) -> Arc<dyn Index> {
            self.0.rebound(column_names, column_ids)
        }
        fn index_type(&self) -> crate::core::IndexType {
            self.0.index_type()
        }
        fn is_unique(&self) -> bool {
            true
        }
        fn find(&self, values: &[Value]) -> Result<Vec<crate::core::IndexEntry>, Error> {
            self.0.find(values)
        }
        fn find_range(
            &self,
            min: &[Value],
            max: &[Value],
            min_inclusive: bool,
            max_inclusive: bool,
        ) -> Result<Vec<crate::core::IndexEntry>, Error> {
            self.0.find_range(min, max, min_inclusive, max_inclusive)
        }
        fn find_with_operator(
            &self,
            op: crate::core::Operator,
            values: &[Value],
        ) -> Result<Vec<crate::core::IndexEntry>, Error> {
            self.0.find_with_operator(op, values)
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// A commit whose batch an index refuses part way takes out the entries
    /// that batch added before the refusal
    #[test]
    fn a_batch_an_index_refuses_part_way_leaves_none_of_its_entries() {
        use crate::core::DataType;

        for from_end in [false, true] {
            let schema = crate::core::SchemaBuilder::new("refused")
                .column("id", DataType::Integer, false, true)
                .column("v", DataType::Integer, true, false)
                .build();
            let store = Arc::new(VersionStore::with_visibility_checker(
                "refused".to_string(),
                schema,
                Arc::new(ReadCommittedChecker),
            ));
            let index = Arc::new(RefusingIndex(
                crate::storage::index::BTreeIndex::new(
                    "v_refusing".to_string(),
                    "refused".to_string(),
                    1,
                    "v".to_string(),
                    DataType::Integer,
                    true,
                ),
                AtomicUsize::new(0),
                from_end,
            ));
            store.add_index(
                "v_refusing".to_string(),
                Arc::clone(&index) as Arc<dyn Index>,
            );
            let mut txn = TransactionVersionStore::new(Arc::clone(&store), 1);
            for (id, v) in [(1i64, 10i64), (2, 20)] {
                txn.put(id, Row::from(vec![Value::from(id), Value::from(v)]), false)
                    .unwrap();
            }
            assert!(txn.commit().is_err());
            for v in [10i64, 20] {
                assert!(
                    index.find(&[Value::from(v)]).unwrap().is_empty(),
                    "from the end: {from_end}, {v}"
                );
            }
        }
    }

    /// A put-back refused by an entry no commit takes out (an index that
    /// failed to remove it) gives up instead of waiting for it
    #[test]
    fn a_put_back_refused_by_an_entry_left_behind_gives_up() {
        use crate::core::DataType;

        let schema = crate::core::SchemaBuilder::new("left")
            .column("id", DataType::Integer, false, true)
            .column("v", DataType::Integer, true, false)
            .build();
        let store = VersionStore::with_visibility_checker(
            "left".to_string(),
            schema,
            Arc::new(ReadCommittedChecker),
        );
        let index: Arc<dyn Index> = Arc::new(crate::storage::index::BTreeIndex::new(
            "v_left".to_string(),
            "left".to_string(),
            1,
            "v".to_string(),
            DataType::Integer,
            true,
        ));
        store.add_index("v_left".to_string(), Arc::clone(&index));
        store.set_index_identity("v_left", 7);
        let key = [Value::from(70)];
        index.add(&key, 4, 4).unwrap();
        let mut removals = Removals::new(5);
        removals.push_row(7, 3, smallvec::smallvec![Value::from(70)]);
        let started = std::time::Instant::now();
        store.restore_removed_key(&*index, &key, 3, Some(&removals));
        assert!(started.elapsed() >= RESTORE_WAIT);
        assert_eq!(index.get_row_ids_equal(&key).as_slice(), [4]);
    }

    /// A commit that applied its versions and then failed its marker takes
    /// them back: a delete leaves the row visible and counted, an update
    /// leaves the version before, a created row leaves the store
    #[test]
    fn a_failed_commit_takes_its_versions_back() {
        use crate::core::DataType;

        let schema = crate::core::SchemaBuilder::new("undo")
            .column("id", DataType::Integer, false, true)
            .column("v", DataType::Integer, true, false)
            .build();
        let store = Arc::new(VersionStore::with_visibility_checker(
            "undo".to_string(),
            schema,
            Arc::new(ReadCommittedChecker),
        ));
        let mut seed = TransactionVersionStore::new(Arc::clone(&store), 1);
        for (id, v) in [(1i64, 10i64), (2, 20)] {
            seed.put(id, Row::from(vec![Value::from(id), Value::from(v)]), false)
                .unwrap();
        }
        seed.commit().unwrap();
        assert_eq!(store.committed_row_count(), 2);

        let row = |id: i64| {
            store
                .get_visible_version(id, 99.into())
                .map(|version| version.data.get(1).cloned())
        };

        // Delete row 1 and update row 2, then take it back
        let mut txn = TransactionVersionStore::new(Arc::clone(&store), 2);
        txn.put(1, Row::new(), true).unwrap();
        txn.put(
            2,
            Row::from(vec![Value::from(2i64), Value::from(99i64)]),
            false,
        )
        .unwrap();
        // A transaction's commit, which gives the store its sequence first
        txn.note_commit_seq(1);
        txn.commit().unwrap();
        assert_eq!(store.committed_row_count(), 1, "one deleted");
        txn.undo_publication();
        assert_eq!(store.committed_row_count(), 2, "the count is what it was");
        assert_eq!(
            row(1),
            Some(Some(Value::from(10i64))),
            "the delete is undone"
        );
        assert_eq!(
            row(2),
            Some(Some(Value::from(20i64))),
            "the update is undone"
        );
        assert_eq!(
            store
                .get_all_visible_rows_cached(99.into(), Deadline::NONE)
                .unwrap()
                .len(),
            2,
            "the arena agrees"
        );

        // A created row leaves with its commit
        let mut txn = TransactionVersionStore::new(Arc::clone(&store), 3);
        txn.put(
            3,
            Row::from(vec![Value::from(3i64), Value::from(30i64)]),
            false,
        )
        .unwrap();
        txn.note_commit_seq(2);
        txn.commit().unwrap();
        assert_eq!(store.committed_row_count(), 3);
        txn.undo_publication();
        assert_eq!(
            store.committed_row_count(),
            2,
            "the created row is not counted"
        );
        assert_eq!(row(3), None, "the created row is gone");

        // At every chain depth, past the history limit included, a failed
        // delete restores the last committed update
        let mut txn_id = 10;
        for update in 1..=25i64 {
            let mut txn = TransactionVersionStore::new(Arc::clone(&store), txn_id);
            txn.put(
                2,
                Row::from(vec![Value::from(2i64), Value::from(100 + update)]),
                false,
            )
            .unwrap();
            txn.commit().unwrap();
            txn_id += 1;
            let mut txn = TransactionVersionStore::new(Arc::clone(&store), txn_id);
            txn.put(2, Row::new(), true).unwrap();
            txn.note_commit_seq(txn_id);
            txn.commit().unwrap();
            txn_id += 1;
            assert_eq!(store.committed_row_count(), 1);
            txn.undo_publication();
            assert_eq!(store.committed_row_count(), 2, "after update {update}");
            assert_eq!(
                row(2),
                Some(Some(Value::from(100 + update))),
                "after update {update} the last committed update is the head again"
            );
        }
    }

    /// The row a store claims after its undo let the claims go is let go
    /// at its end, held or written, as is the one the undo released already
    #[test]
    fn a_claim_taken_after_an_undo_goes_at_the_end() {
        use crate::core::DataType;

        let schema = crate::core::SchemaBuilder::new("undo_claims")
            .column("id", DataType::Integer, false, true)
            .column("v", DataType::Integer, true, false)
            .build();
        let store = Arc::new(VersionStore::with_visibility_checker(
            "undo_claims".to_string(),
            schema,
            Arc::new(ReadCommittedChecker),
        ));
        let mut seed = TransactionVersionStore::new(Arc::clone(&store), 1);
        for id in 1..=3i64 {
            seed.put(id, Row::from(vec![Value::from(id), Value::from(id)]), false)
                .unwrap();
        }
        seed.commit().unwrap();
        let row = |id: i64| Row::from(vec![Value::from(id), Value::from(id * 10)]);

        // Each by a transaction of its own: a hold and a write clear the
        // undo's mark at a place of their own
        for (txn_id, held) in [(2, true), (4, false)] {
            let mut txn = TransactionVersionStore::new(Arc::clone(&store), txn_id);
            txn.put(1, row(1), false).unwrap();
            txn.undo_publication();
            if held {
                assert!(txn.hold_claim(2, false).unwrap());
            } else {
                txn.put(2, row(2), false).unwrap();
            }
            assert!(store.try_claim_row(2, 9).is_err(), "held: {held}");
            txn.rollback();
            drop(txn);
            for id in 1..=3 {
                assert!(store.try_claim_row(id, 9).is_ok(), "held: {held}, row {id}");
                store.release_row_claim(id, 9);
            }
        }
    }

    /// `compute_grouped_aggregates` is public and its signature allows an
    /// empty aggregate list. The executor never asks for one, but the contract
    /// does, and it used to answer with a group per distinct key and no
    /// aggregate values.
    #[test]
    fn test_grouped_aggregates_with_no_aggregates() {
        use crate::core::DataType;

        let schema = crate::core::SchemaBuilder::new("no_aggs")
            .column("id", DataType::Integer, false, true)
            .column("k", DataType::Integer, true, false)
            .build();

        let store = Arc::new(VersionStore::with_visibility_checker(
            "no_aggs".to_string(),
            schema,
            Arc::new(ReadCommittedChecker),
        ));

        let mut txn = TransactionVersionStore::new(Arc::clone(&store), 1);
        for (id, k) in [(1i64, 10i64), (2, 10), (3, 20)] {
            txn.put(id, Row::from(vec![Value::from(id), Value::from(k)]), false)
                .unwrap();
        }
        txn.commit().unwrap();

        let results = store
            .compute_grouped_aggregates(2.into(), &[GroupBy::column(1)], &[], Deadline::NONE)
            .unwrap()
            .expect("arena path should handle an empty aggregate list")
            .into_rows()
            .unwrap();

        let mut keys: Vec<i64> = results
            .iter()
            .map(|(_, row)| match row.get(0) {
                Some(Value::Integer(k)) => *k,
                other => panic!("unexpected group value {other:?}"),
            })
            .collect();
        keys.sort();

        assert_eq!(keys, vec![10, 20]);
        assert!(results.iter().all(|(_, row)| row.len() == 1));
    }

    #[cfg(feature = "test-failpoints")]
    #[test]
    fn test_multi_column_grouped_pass_stops_soon_after_a_commit_begins_publishing() {
        use crate::core::DataType;

        let schema = crate::core::SchemaBuilder::new("multi_stop")
            .column("id", DataType::Integer, false, true)
            .column("a", DataType::Integer, true, false)
            .column("b", DataType::Integer, true, false)
            .build();
        let store = Arc::new(VersionStore::with_visibility_checker(
            "multi_stop".to_string(),
            schema,
            Arc::new(ReadCommittedChecker),
        ));
        let mut txn = TransactionVersionStore::new(Arc::clone(&store), 1);
        for id in 1..=5000i64 {
            let row = Row::from(vec![
                Value::from(id),
                Value::from(id % 3),
                Value::from(id % 5),
            ]);
            txn.put(id, row, false).unwrap();
        }
        txn.commit().unwrap();

        let hold = std::rc::Rc::new(std::cell::RefCell::new(None));
        let (publisher, handle) = (Arc::clone(&store), std::rc::Rc::clone(&hold));
        crate::test_failpoints::on_grouped_slot(100, move || {
            *handle.borrow_mut() = Some(publisher.begin_publish(0));
        });
        let results = store
            .compute_grouped_aggregates(
                2.into(),
                &[GroupBy::column(1), GroupBy::column(2)],
                &[(AggregateOp::CountStar, AggregateInput::Column(0))],
                Deadline::NONE,
            )
            .unwrap();
        let after = crate::test_failpoints::grouped_slots_after_hook();
        drop(hold.borrow_mut().take().expect("the pass reached the slot"));
        assert!(results.is_none(), "a pass a commit published into answers");
        let after = after.expect("the multi-column pass reached the slot");
        assert!(
            after <= 1024,
            "the pass went on for {after} slots after the commit began publishing"
        );
    }

    #[test]
    fn test_row_version_creation() {
        let row = Row::from(vec![Value::from(1), Value::from("test")]);
        let version = RowVersion::new(1, row);

        assert_eq!(version.txn_id, 1);
        assert!(!version.is_deleted());
        assert!(version.create_time > 0);
    }

    #[test]
    fn test_row_version_deleted() {
        let row = Row::from(vec![Value::from(1)]);
        let version = RowVersion::new_deleted(1, row);

        assert!(version.is_deleted());
        assert_eq!(version.deleted_at_txn_id, 1);
    }

    use crate::core::SchemaBuilder;

    fn test_schema() -> Schema {
        SchemaBuilder::new("test_table").build()
    }

    #[test]
    fn a_key_taken_and_given_up_again_keeps_one_row_entered() {
        use crate::core::types::DataType;
        use crate::storage::index::HashIndex;
        let store = Arc::new(VersionStore::new("t".to_string(), test_schema()));
        let index = Arc::new(HashIndex::new(
            "t_u".to_string(),
            "t".to_string(),
            vec!["u".to_string()],
            vec![1],
            vec![DataType::Integer],
            true,
            0,
        ));
        store.add_index("t_u".to_string(), index.clone());
        let mut txn = TransactionVersionStore::new(Arc::clone(&store), 1);
        txn.track_keys();
        let key = [Value::from(1i64)];
        for row_id in 1..=50 {
            assert_eq!(txn.claim_key(&*index, &key, row_id).unwrap(), None);
            let row = Row::from(vec![Value::from(row_id), Value::from(1i64)]);
            txn.put(row_id, row.clone(), false).unwrap();
            txn.put(row_id, row, true).unwrap();
        }
        let tracking = txn.tracking.as_deref().unwrap();
        let entered: usize = (tracking.local_keys[0].1.by_hash.values())
            .map(|rows| rows.len())
            .sum();
        assert_eq!(entered, 1, "rows entered for the key");
    }

    #[test]
    fn a_row_moved_off_a_key_and_back_stays_entered_once() {
        use crate::core::types::DataType;
        use crate::storage::index::HashIndex;
        let store = Arc::new(VersionStore::new("t".to_string(), test_schema()));
        let index = Arc::new(HashIndex::new(
            "t_u".to_string(),
            "t".to_string(),
            vec!["u".to_string()],
            vec![1],
            vec![DataType::Integer],
            true,
            0,
        ));
        store.add_index("t_u".to_string(), index.clone());
        let mut txn = TransactionVersionStore::new(Arc::clone(&store), 1);
        txn.track_keys();
        let row = |id: i64, u: i64| Row::from(vec![Value::from(id), Value::from(u)]);
        txn.put(1, row(1, -1), false).unwrap();
        txn.put(2, row(2, 2), false).unwrap();
        for _ in 0..50 {
            for (id, u) in [(1, 1), (2, -1), (2, 2), (1, -1)] {
                txn.put(id, row(id, u), false).unwrap();
            }
            for (id, u) in [(1, -1), (2, 2)] {
                assert_eq!(txn.claim_key(&*index, &[Value::from(u)], id).unwrap(), None);
            }
        }
        let tracking = txn.tracking.as_deref().unwrap();
        let held = tracking.local_keys[0].1.by_hash[&key_hash(&[Value::from(-1i64)])].len();
        assert_eq!(held, 1, "rows entered for key -1");
    }

    #[test]
    fn a_holder_met_again_after_moving_back_stays_entered_once() {
        use crate::core::types::DataType;
        use crate::storage::index::HashIndex;
        let store = Arc::new(VersionStore::new("t".to_string(), test_schema()));
        let index = Arc::new(HashIndex::new(
            "t_u".to_string(),
            "t".to_string(),
            vec!["u".to_string()],
            vec![1],
            vec![DataType::Integer],
            true,
            0,
        ));
        store.add_index("t_u".to_string(), index.clone());
        let mut txn = TransactionVersionStore::new(Arc::clone(&store), 1);
        txn.track_keys();
        let row = |id: i64, u: i64| Row::from(vec![Value::from(id), Value::from(u)]);
        txn.put(1, row(1, 1), false).unwrap();
        txn.put(2, row(2, 2), false).unwrap();
        for new_row in 101..151 {
            for (id, u) in [(1, 1), (2, -1), (2, 2), (1, -1)] {
                txn.put(id, row(id, u), false).unwrap();
            }
            let met = txn.claim_key(&*index, &[Value::from(-1i64)], new_row);
            assert_eq!(met.unwrap(), Some(1), "holder of -1");
        }
        let tracking = txn.tracking.as_deref().unwrap();
        let held = tracking.local_keys[0].1.by_hash[&key_hash(&[Value::from(-1i64)])].len();
        assert_eq!(held, 1, "rows entered for key -1");
    }

    #[test]
    fn statements_that_fail_on_one_key_leave_each_row_entered_once() {
        use crate::core::types::DataType;
        use crate::storage::index::HashIndex;
        let store = Arc::new(VersionStore::new("t".to_string(), test_schema()));
        let index = Arc::new(HashIndex::new(
            "t_u".to_string(),
            "t".to_string(),
            vec!["u".to_string()],
            vec![1],
            vec![DataType::Integer],
            true,
            0,
        ));
        store.add_index("t_u".to_string(), index.clone());
        let mut txn = TransactionVersionStore::new(Arc::clone(&store), 1);
        txn.track_keys();
        let row = |id: i64, u: i64| Row::from(vec![Value::from(id), Value::from(u)]);
        for id in 1..=3 {
            txn.put(id, row(id, id), false).unwrap();
        }
        for _ in 0..50 {
            let cut = crate::storage::mvcc::timestamp::last_write_order();
            for id in 1..=3 {
                txn.put(id, row(id, -1), false).unwrap();
            }
            let met = txn.claim_key(&*index, &[Value::from(-1i64)], 1).unwrap();
            assert!(met.is_some(), "a holder of -1 besides row 1");
            txn.rollback_to_timestamp_with_pending(cut, &[]);
        }
        let tracking = txn.tracking.as_deref().unwrap();
        let entered: usize = (tracking.local_keys[0].1.by_hash.values())
            .map(|rows| rows.len())
            .sum();
        assert!(entered <= 3, "rows entered: {entered}");
    }

    /// The layout admission sees is the one the transaction's rows are held
    /// in, whatever handle holds the store: a handle under another layout
    /// that takes it, as a commit does, and a store filled before its cell
    #[test]
    fn admission_sees_the_layout_the_rows_are_held_in() {
        let store = Arc::new(VersionStore::new("t".to_string(), test_schema()));
        let cell = TxnTableStore::new(TransactionVersionStore::new(Arc::clone(&store), 1));
        cell.write_for(0)
            .put(1, Row::from(vec![Value::from(1i64)]), false)
            .unwrap();
        let newer = cell.write_for(1);
        assert!(cell.admit(&store, 1).is_err(), "held by a newer handle");
        drop(newer);
        let settling = cell.write_store();
        assert!(
            cell.admit(&store, 1).is_err(),
            "held to commit or roll back"
        );
        drop(settling);

        let mut filled = TransactionVersionStore::new(Arc::clone(&store), 2);
        filled
            .put(2, Row::from(vec![Value::from(2i64)]), false)
            .unwrap();
        let cell = TxnTableStore::new(filled);
        assert!(cell.admit(&store, 1).is_err(), "filled before its cell");
    }

    #[test]
    fn test_version_store_auto_increment() {
        let store = VersionStore::new("test_table".to_string(), test_schema());

        assert_eq!(store.get_auto_increment_counter(), 0);
        assert_eq!(store.try_next_auto_increment_id(), Some(1));
        assert_eq!(store.try_next_auto_increment_id(), Some(2));
        assert_eq!(store.get_auto_increment_counter(), 2);
    }

    #[test]
    fn test_version_store_set_auto_increment() {
        let store = VersionStore::new("test_table".to_string(), test_schema());

        assert!(store.set_auto_increment_counter(10));
        assert_eq!(store.get_auto_increment_counter(), 10);

        // Should not go backwards
        assert!(!store.set_auto_increment_counter(5));
        assert_eq!(store.get_auto_increment_counter(), 10);

        // Should update if higher
        assert!(store.set_auto_increment_counter(20));
        assert_eq!(store.get_auto_increment_counter(), 20);
    }

    #[test]
    fn test_version_store_add_and_get() {
        let checker = Arc::new(TestVisibilityChecker::new());
        let store =
            VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

        let row = Row::from(vec![Value::from(42)]);
        let version = RowVersion::new(1, row);

        store.add_version(100, version);

        // Transaction 2 should see version from transaction 1
        let visible = store.get_visible_version(100, 2.into());
        assert!(visible.is_some());
        assert_eq!(visible.unwrap().txn_id, 1);
    }

    #[test]
    fn a_timed_read_of_ids_charges_the_versions_a_chain_passes() {
        // The head, of transaction 5, is unseen by transaction 3: reaching
        // the version of transaction 1 passes one version, the last of a beat
        let checker = Arc::new(TestVisibilityChecker::new());
        let store = Arc::new(VersionStore::with_visibility_checker(
            "test_table".to_string(),
            test_schema(),
            checker,
        ));
        store.add_version(100, RowVersion::new(1, Row::from(vec![Value::from(1)])));
        store.add_version(100, RowVersion::new(5, Row::from(vec![Value::from(5)])));
        let mut ids = crate::core::RowIdVec::new();
        ids.push(100);
        let mut read = store.hot_ids(ids).unwrap();
        read.unpaid = CHARGE_BEAT - 1;
        let mut out = RowVec::new();
        let deadline = Deadline::after_ms(3_600_000);
        let schema = test_schema();
        read.fill(3.into(), &schema, &mut out, 1, deadline, |_| Ok(true))
            .unwrap();
        assert_eq!(out.iter().map(|(id, _)| *id).collect::<Vec<_>>(), [100]);
        assert_eq!(read.unpaid, 0);
    }

    #[test]
    fn test_version_store_visibility() {
        let checker = Arc::new(TestVisibilityChecker::new());
        let store =
            VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

        // Add version from transaction 5
        let row = Row::from(vec![Value::from(42)]);
        let version = RowVersion::new(5, row);
        store.add_version(100, version);

        // Transaction 3 should NOT see version from transaction 5
        let visible = store.get_visible_version(100, 3.into());
        assert!(visible.is_none());

        // Transaction 5 should see its own version
        let visible = store.get_visible_version(100, 5.into());
        assert!(visible.is_some());

        // Transaction 10 should see version from transaction 5
        let visible = store.get_visible_version(100, 10.into());
        assert!(visible.is_some());
    }

    #[test]
    fn test_version_store_deleted_row() {
        let checker = Arc::new(TestVisibilityChecker::new());
        let store =
            VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

        // Add version from transaction 1
        let row = Row::from(vec![Value::from(42)]);
        let version = RowVersion::new(1, row.clone());
        store.add_version(100, version);

        // Delete in transaction 2
        let deleted_version = RowVersion::new_deleted(2, row);
        store.add_version(100, deleted_version);

        // Transaction 1 should still see the row (delete not visible)
        let visible = store.get_visible_version(100, 1.into());
        assert!(visible.is_some());

        // Transaction 3 should NOT see the deleted row
        let visible = store.get_visible_version(100, 3.into());
        assert!(visible.is_none());
    }

    #[test]
    fn test_version_store_row_ids() {
        let store = VersionStore::new("test_table".to_string(), test_schema());

        let row = Row::from(vec![Value::from(1)]);
        store.add_version(100, RowVersion::new(1, row.clone()));
        store.add_version(200, RowVersion::new(1, row.clone()));
        store.add_version(300, RowVersion::new(1, row));

        let row_ids = store.get_all_row_ids();
        assert_eq!(row_ids.len(), 3);
        assert!(row_ids.contains(&100));
        assert!(row_ids.contains(&200));
        assert!(row_ids.contains(&300));
    }

    #[test]
    fn test_version_store_close() {
        let store = VersionStore::new("test_table".to_string(), test_schema());

        assert!(!store.is_closed());
        store.close();
        assert!(store.is_closed());

        // Operations should be no-ops when closed
        let row = Row::from(vec![Value::from(1)]);
        store.add_version(100, RowVersion::new(1, row));
        assert_eq!(store.row_count(), 0);
    }

    #[test]
    fn test_transaction_version_store_basic() {
        let checker = Arc::new(TestVisibilityChecker::new());
        let store = Arc::new(VersionStore::with_visibility_checker(
            "test_table".to_string(),
            test_schema(),
            checker,
        ));

        let mut tvs = TransactionVersionStore::new(store, 1);

        // Put a new row
        let row = Row::from(vec![Value::from(42)]);
        tvs.put(100, row, false).unwrap();

        // Should see it locally
        assert!(tvs.has_locally_seen(100));
        let got = tvs.get(100);
        assert!(got.is_some());
    }

    #[test]
    fn test_transaction_version_store_commit() {
        let checker = Arc::new(TestVisibilityChecker::new());
        let store = Arc::new(VersionStore::with_visibility_checker(
            "test_table".to_string(),
            test_schema(),
            checker,
        ));

        let mut tvs = TransactionVersionStore::new(Arc::clone(&store), 1);

        // Put a new row
        let row = Row::from(vec![Value::from(42)]);
        tvs.put(100, row, false).unwrap();

        // Commit
        tvs.commit().unwrap();

        // Should be visible in parent store now
        let visible = store.get_visible_version(100, 2.into());
        assert!(visible.is_some());
    }

    #[test]
    fn test_delete_in_a_store_without_a_checker_commits() {
        checkerless_delete_releases_unique_key(|store| {
            let mut second = TransactionVersionStore::new(Arc::clone(store), 2);
            second.put(1, Row::new(), true).unwrap();
            second.commit().unwrap();
            1
        });
    }

    #[test]
    fn batch_delete_without_a_checker_releases_the_unique_key() {
        checkerless_delete_releases_unique_key(|store| {
            let mut second = TransactionVersionStore::new(Arc::clone(store), 2);
            second
                .put_batch_deleted([(1, Row::new()), (2, Row::new())].into_iter().collect())
                .unwrap();
            second.commit().unwrap();
            2
        });
    }

    #[test]
    fn mark_deleted_without_a_checker_releases_the_unique_key() {
        checkerless_delete_releases_unique_key(|store| {
            store.mark_deleted(1, 2);
            1
        });
    }

    fn checkerless_delete_releases_unique_key(delete: impl FnOnce(&Arc<VersionStore>) -> i32) {
        let schema = SchemaBuilder::new("test_table")
            .column("id", DataType::Integer, false, true)
            .column("k", DataType::Integer, false, false)
            .build();
        let store = Arc::new(VersionStore::new("test_table", schema));
        let index = Arc::new(crate::storage::index::BTreeIndex::new(
            "k_unique".to_string(),
            "test_table".to_string(),
            1,
            "k".to_string(),
            DataType::Integer,
            true,
        ));
        store.add_index("k_unique".to_string(), index.clone());
        let row = |id| Row::from(vec![Value::from(id), Value::from(7i64)]);
        let key = [Value::from(7i64)];
        let mut first = TransactionVersionStore::new(Arc::clone(&store), 1);
        first.put(1, row(1i64), false).unwrap();
        first
            .put(
                2,
                Row::from(vec![Value::from(2i64), Value::from(8i64)]),
                false,
            )
            .unwrap();
        first.commit().unwrap();
        assert_eq!(index.get_row_ids_equal(&key).as_slice(), &[1]);

        let cleaned = delete(&store);
        let before_gc = index.get_row_ids_equal(&key);
        assert_eq!(
            store.cleanup_deleted_rows(std::time::Duration::ZERO),
            cleaned
        );
        let after_gc = index.get_row_ids_equal(&key);
        let mut third = TransactionVersionStore::new(Arc::clone(&store), 3);
        third.put(3, row(3i64), false).unwrap();
        let reinsert = third.commit();
        assert!(
            before_gc.is_empty() && after_gc.is_empty() && reinsert.is_ok(),
            "old membership before GC: {before_gc:?}, after GC: {after_gc:?}; new PK commit: {reinsert:?}"
        );
        assert_eq!(index.get_row_ids_equal(&key).as_slice(), &[3]);
    }

    /// A delete added straight to the store leaves the indexes to its caller:
    /// reclaiming the row keeps its UNIQUE entry, and taking the delete back
    /// finds the row by its key again
    #[test]
    fn a_delete_added_directly_leaves_its_index_entry_to_the_caller() {
        let schema = SchemaBuilder::new("test_table")
            .column("id", DataType::Integer, false, true)
            .column("k", DataType::Integer, false, false)
            .build();
        let deleted = || RowVersion {
            txn_id: 2,
            deleted_at_txn_id: 2,
            data: Row::new(),
            create_time: 0,
        };
        type Delete = fn(&VersionStore, RowVersion) -> Option<Applied>;
        let deletes: [(&str, Delete); 3] = [
            ("add_version", |store, version| {
                store.add_version(1, version);
                None
            }),
            ("add_version_single", |store, version| {
                Some(store.add_version_single(1, version, None).unwrap())
            }),
            ("add_versions_batch", |store, version| {
                store
                    .add_versions_batch(vec![(1, version)], None)
                    .unwrap()
                    .pop()
            }),
        ];
        for (name, delete) in deletes {
            let store = Arc::new(VersionStore::new("test_table", schema.clone()));
            let index = Arc::new(crate::storage::index::BTreeIndex::new(
                "k_unique".to_string(),
                "test_table".to_string(),
                1,
                "k".to_string(),
                DataType::Integer,
                true,
            ));
            store.add_index("k_unique".to_string(), index.clone());
            let key = [Value::from(7i64)];
            let mut first = TransactionVersionStore::new(Arc::clone(&store), 1);
            first
                .put(
                    1,
                    Row::from(vec![Value::from(1i64), Value::from(7i64)]),
                    false,
                )
                .unwrap();
            first.commit().unwrap();

            let applied = delete(&store, deleted());
            assert_eq!(index.get_row_ids_equal(&key).as_slice(), &[1], "{name}");
            if let Some(applied) = applied {
                store.unpublish_version(&applied, 2);
                let head = store.head_for_delete(1, crate::executor::Deadline::NONE);
                assert!(
                    matches!(head, Ok(Some(ref v)) if v.txn_id == 1 && !v.is_deleted()),
                    "{name}: undone to {head:?}"
                );
                assert_eq!(index.get_row_ids_equal(&key).as_slice(), &[1], "{name}");
                delete(&store, deleted());
            }
            assert_eq!(
                store.cleanup_deleted_rows(std::time::Duration::ZERO),
                1,
                "{name}"
            );
            assert_eq!(index.get_row_ids_equal(&key).as_slice(), &[1], "{name}");
        }
    }

    #[test]
    fn test_transaction_version_store_rollback() {
        let checker = Arc::new(TestVisibilityChecker::new());
        let store = Arc::new(VersionStore::with_visibility_checker(
            "test_table".to_string(),
            test_schema(),
            checker,
        ));

        let mut tvs = TransactionVersionStore::new(Arc::clone(&store), 1);

        // Put a new row
        let row = Row::from(vec![Value::from(42)]);
        tvs.put(100, row, false).unwrap();

        // Rollback
        tvs.rollback();

        // Should NOT be visible in parent store
        let visible = store.get_visible_version(100, 2.into());
        assert!(visible.is_none());
    }

    #[test]
    fn test_version_history_limit_drop() {
        let checker = Arc::new(TestVisibilityChecker::new());
        let mut store =
            VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

        // Set a small limit for testing
        store.set_max_version_history(3);

        let row_id = 100;

        // Add 5 versions to the same row
        // v1: depth=1, v2: depth=2, v3: depth=3
        // v4: depth=4 > 3, triggers drop -> depth=2
        // v5: depth=3
        for txn_id in 1..=5 {
            let row = Row::from(vec![Value::from(txn_id)]);
            let version = RowVersion::new(txn_id, row);
            store.add_version(row_id, version);
        }

        // After 5 versions with limit 3:
        // v4 triggered drop (4 > 3), so chain was: v4 -> v3 -> None (depth=2)
        // v5 added: v5 -> v4 -> v3 -> None (depth=3)
        let versions = store.versions.read().clone();
        let entry = versions.get(row_id).expect("Row should exist");

        // Count actual chain length
        let chain_depth = count_chain_depth(entry);

        // Chain depth should be at most limit + 1 (oscillates between 2 and limit+1)
        assert!(
            chain_depth <= 4,
            "Chain depth {} exceeds limit+1",
            chain_depth
        );
    }

    #[test]
    fn test_a_met_key_in_a_store_without_a_checker_stays_a_violation() {
        let store = Arc::new(VersionStore::new("test_table", test_schema()));
        let mut first = TransactionVersionStore::new(Arc::clone(&store), 1);
        first
            .put(1, Row::from(vec![Value::from(42)]), false)
            .unwrap();
        first.commit().unwrap();
        let second = TransactionVersionStore::new(Arc::clone(&store), 2);
        assert!(second.open_holder(1, None).is_none());
    }

    #[test]
    fn test_version_history_drop_cycles() {
        let checker = Arc::new(TestVisibilityChecker::new());
        let mut store =
            VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

        // Set limit to 5
        store.set_max_version_history(5);

        let row_id = 100;

        // Add 20 versions - drop should happen multiple times
        // Pattern: 1,2,3,4,5,6(drop->2),3,4,5,6(drop->2),...
        for txn_id in 1..=20 {
            let row = Row::from(vec![Value::from(txn_id)]);
            let version = RowVersion::new(txn_id, row);
            store.add_version(row_id, version);
        }

        // Verify chain is bounded (between 2 and limit+1)
        let versions = store.versions.read().clone();
        let entry = versions.get(row_id).expect("Row should exist");

        let mut count = 1;
        let mut current = entry.prev.as_ref();
        while let Some(prev) = current {
            count += 1;
            current = prev.prev.as_ref();
        }

        assert!(
            count <= 6,
            "Chain length {} exceeds limit+1 (6) after 20 updates",
            count
        );
        assert!(count >= 2, "Chain length {} should be at least 2", count);
    }

    #[test]
    fn test_version_history_unlimited() {
        let checker = Arc::new(TestVisibilityChecker::new());
        let mut store =
            VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

        // Set to unlimited (0)
        store.set_max_version_history(0);

        let row_id = 100;

        // Add 15 versions
        for txn_id in 1..=15 {
            let row = Row::from(vec![Value::from(txn_id)]);
            let version = RowVersion::new(txn_id, row);
            store.add_version(row_id, version);
        }

        // Count chain length - should be 15 (unlimited)
        let versions = store.versions.read().clone();
        let entry = versions.get(row_id).expect("Row should exist");

        let mut count = 1;
        let mut current = entry.prev.as_ref();
        while let Some(prev) = current {
            count += 1;
            current = prev.prev.as_ref();
        }

        assert_eq!(count, 15, "Unlimited mode should keep all 15 versions");
    }

    #[test]
    fn test_version_history_batch_drop() {
        let checker = Arc::new(TestVisibilityChecker::new());
        let mut store =
            VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

        // Set limit to 3
        store.set_max_version_history(3);

        let row_id = 100;

        // First add some versions individually (depth reaches 3)
        for txn_id in 1..=3 {
            let row = Row::from(vec![Value::from(txn_id)]);
            let version = RowVersion::new(txn_id, row);
            store.add_version(row_id, version);
        }

        // Now add more via batch - each will trigger drop when exceeding limit
        let batch: Vec<(i64, RowVersion)> = (4..=7)
            .map(|txn_id| {
                let row = Row::from(vec![Value::from(txn_id)]);
                (row_id, RowVersion::new(txn_id, row))
            })
            .collect();

        store.add_versions_batch(batch, None).unwrap();

        // Verify chain is bounded (at most limit+1)
        // Chain can be as short as 1 right after pruning (when new_depth > limit)
        let versions = store.versions.read().clone();
        let entry = versions.get(row_id).expect("Row should exist");

        let mut count = 1;
        let mut current = entry.prev.as_ref();
        while let Some(prev) = current {
            count += 1;
            current = prev.prev.as_ref();
        }

        assert!(
            count <= 4,
            "Chain length {} exceeds limit+1 (4) after batch",
            count
        );
        // With consistent logic: after 7 versions with limit 3,
        // the 7th version triggers pruning (depth 4 > 3), resulting in depth = 1
        assert!(count >= 1, "Chain length {} should be at least 1", count);
    }

    #[test]
    fn test_row_version_with_timestamp() {
        let row = Row::from(vec![Value::from(1)]);
        let timestamp = 12345678;
        let version = RowVersion::new_with_timestamp(1, row, timestamp);

        assert_eq!(version.txn_id, 1);
        assert_eq!(version.create_time, timestamp);
        assert!(!version.is_deleted());
    }

    #[test]
    fn test_row_version_debug_display() {
        let row = Row::from(vec![Value::from(42)]);
        let version = RowVersion::new(1, row);

        let debug = format!("{:?}", version);
        assert!(debug.contains("RowVersion"));
        assert!(debug.contains("txn_id: 1"));
        assert!(debug.contains("create_time"));

        let display = format!("{}", version);
        assert!(display.contains("TxnID: 1"));
        assert!(display.contains("CreateTime"));
    }

    #[test]
    fn test_write_set_entry_clone() {
        let row = Row::from(vec![Value::from(1)]);
        let version = RowVersion::new(1, row);

        let entry = WriteSetEntry {
            read_version: Some(version),
            sealed: false,
            shared: false,
        };

        let cloned = entry.clone();
        assert!(cloned.read_version.is_some());

        // Test with None
        let empty_entry = WriteSetEntry {
            read_version: None,
            sealed: false,
            shared: false,
        };
        let cloned_empty = empty_entry.clone();
        assert!(cloned_empty.read_version.is_none());
    }

    #[test]
    fn test_aggregate_op() {
        // Test equality
        assert_eq!(AggregateOp::Count, AggregateOp::Count);
        assert_ne!(AggregateOp::Count, AggregateOp::Sum);

        // Test all variants
        let ops = [
            AggregateOp::Count,
            AggregateOp::Sum,
            AggregateOp::Min,
            AggregateOp::Max,
            AggregateOp::Avg,
        ];

        for op in ops {
            let debug = format!("{:?}", op);
            assert!(!debug.is_empty());

            // Test Clone and Copy
            let copied = op;
            #[allow(clippy::clone_on_copy)]
            let cloned = op.clone();
            assert_eq!(copied, cloned);
        }
    }

    #[test]
    fn test_version_store_with_capacity() {
        let store = VersionStore::with_capacity("test_table".to_string(), test_schema(), None, 100);

        assert_eq!(store.table_name(), "test_table");
        assert_eq!(store.row_count(), 0);
    }

    #[test]
    fn test_version_store_quick_check_row_existence() {
        let store = VersionStore::new("test_table".to_string(), test_schema());

        // Row doesn't exist
        assert!(!store.quick_check_row_existence(100));

        // Add a row
        let row = Row::from(vec![Value::from(42)]);
        let version = RowVersion::new(1, row);
        store.add_version(100, version);

        // Row exists
        assert!(store.quick_check_row_existence(100));
        assert!(!store.quick_check_row_existence(200));
    }

    #[test]
    fn test_version_store_get_visible_versions_batch() {
        let checker = Arc::new(TestVisibilityChecker::new());
        let store =
            VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

        // Add rows
        for i in 1..=5 {
            let row = Row::from(vec![Value::from(i * 10)]);
            let version = RowVersion::new(1, row);
            store.add_version(i, version);
        }

        // Batch query
        let row_ids = vec![1, 3, 5, 99]; // 99 doesn't exist
        let results = store.get_visible_versions_batch(&row_ids, 2.into());

        assert_eq!(results.len(), 3); // Only 1, 3, 5 exist
    }

    #[test]
    fn delete_batch_keeps_the_local_prefix_and_aligns_visible_writers() {
        let store = VersionStore::with_visibility_checker(
            "test_table".to_string(),
            test_schema(),
            Arc::new(TestVisibilityChecker::new()),
        );
        let mut rows = RowVec::from_vec(vec![(5, Row::from(vec![Value::from(5)]))]);
        let mut writers = vec![1, 99, -4];
        store
            .read_delete_batch::<false>(&mut writers, 9.into(), &mut rows, Deadline::NONE)
            .unwrap();
        assert!(writers.is_empty());
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].0, 5);

        for (id, writer) in [(1, 3), (-4, 7)] {
            store.add_version(
                id,
                RowVersion::new(writer, Row::from(vec![Value::from(id)])),
            );
        }
        for timed in [false, true] {
            let mut rows = RowVec::from_vec(vec![(5, Row::from(vec![Value::from(5)]))]);
            let mut writers = vec![1, 99, -4];
            if timed {
                store
                    .read_delete_batch::<true>(
                        &mut writers,
                        9.into(),
                        &mut rows,
                        Deadline::after_ms(3_600_000),
                    )
                    .unwrap();
            } else {
                store
                    .read_delete_batch::<false>(&mut writers, 9.into(), &mut rows, Deadline::NONE)
                    .unwrap();
            }
            assert_eq!(writers, [3, 7]);
            assert_eq!(
                rows.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
                [5, 1, -4]
            );
        }
    }

    #[test]
    fn test_version_store_count_visible_versions_batch() {
        let checker = Arc::new(TestVisibilityChecker::new());
        let store =
            VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

        // Add rows
        for i in 1..=5 {
            let row = Row::from(vec![Value::from(i)]);
            let version = RowVersion::new(1, row);
            store.add_version(i, version);
        }

        let count = store.count_visible_versions_batch(&[1, 2, 3, 99, 100], 2.into());
        assert_eq!(count, 3); // Only 1, 2, 3 exist
    }

    #[test]
    fn test_version_store_count_visible_rows() {
        let checker = Arc::new(TestVisibilityChecker::new());
        let store =
            VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

        assert_eq!(
            store.count_visible_rows(1.into(), Deadline::NONE).unwrap(),
            0
        );

        // Add rows
        for i in 1..=10 {
            let row = Row::from(vec![Value::from(i)]);
            let version = RowVersion::new(1, row);
            store.add_version(i, version);
        }

        assert_eq!(
            store.count_visible_rows(2.into(), Deadline::NONE).unwrap(),
            10
        );
    }

    #[test]
    fn test_version_store_mark_deleted() {
        let checker = Arc::new(TestVisibilityChecker::new());
        let store =
            VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

        // Add a row
        let row = Row::from(vec![Value::from(42)]);
        let version = RowVersion::new(1, row);
        store.add_version(100, version);

        // Mark it deleted
        store.mark_deleted(100, 2);

        // Transaction 1 should still see it
        assert!(store.get_visible_version(100, 1.into()).is_some());

        // Transaction 3 should not see deleted row
        assert!(store.get_visible_version(100, 3.into()).is_none());

        // Mark non-existent row as deleted (no-op)
        store.mark_deleted(999, 2);
    }

    #[test]
    fn test_version_store_get_visible_rows_with_limit() {
        let checker = Arc::new(TestVisibilityChecker::new());
        let store =
            VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

        // Add 20 rows
        for i in 1..=20 {
            let row = Row::from(vec![Value::from(i)]);
            let version = RowVersion::new(1, row);
            store.add_version(i, version);
        }

        // Get with limit (txn_id, limit, offset)
        let none = Deadline::NONE;
        let results = store
            .get_visible_rows_with_limit(2.into(), 5, 0, none)
            .unwrap();
        assert_eq!(results.len(), 5);

        // Test with offset
        let results_offset = store
            .get_visible_rows_with_limit(2.into(), 5, 10, none)
            .unwrap();
        assert_eq!(results_offset.len(), 5);
    }

    #[test]
    fn test_version_store_sum_column() {
        let checker = Arc::new(TestVisibilityChecker::new());
        let store =
            VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

        // Add rows with integer values
        for i in 1..=5 {
            let row = Row::from(vec![Value::from(i * 10)]);
            let version = RowVersion::new(1, row);
            store.add_version(i, version);
        }

        let sum = store.sum_column(2.into(), 0, Deadline::NONE).unwrap();
        assert_eq!(sum.sum().unwrap(), Value::Integer(150)); // 10 + 20 + 30 + 40 + 50
        assert_eq!(sum.count(), 5);
    }

    #[test]
    fn test_arena_sum_counts_values_of_another_type_than_the_column_declares() {
        use crate::core::DataType;

        let schema = crate::core::SchemaBuilder::new("mixed_sum")
            .column("id", DataType::Integer, false, true)
            .column("f", DataType::Float, true, false)
            .column("i", DataType::Integer, true, false)
            .build();
        let store = Arc::new(VersionStore::with_visibility_checker(
            "mixed_sum".to_string(),
            schema,
            Arc::new(ReadCommittedChecker),
        ));
        let mut txn = TransactionVersionStore::new(Arc::clone(&store), 1);
        let rows = [
            (Value::Integer(5), Value::Float(2.5)),
            (Value::Float(1.5), Value::Integer(4)),
            (Value::Null(DataType::Float), Value::Float(1.0)),
            (Value::Integer(1), Value::Null(DataType::Integer)),
        ];
        for (id, (f, i)) in rows.into_iter().enumerate() {
            let row = Row::from(vec![Value::from(id as i64 + 1), f, i]);
            txn.put(id as i64 + 1, row, false).unwrap();
        }
        txn.commit().unwrap();

        for (col, what) in [(1, "a FLOAT column"), (2, "an INTEGER column")] {
            let sum = store.sum_column(2.into(), col, Deadline::NONE).unwrap();
            assert_eq!(sum.sum().unwrap(), Value::Float(7.5), "{what}");
            assert_eq!(sum.count(), 3, "{what}");
        }
    }

    #[test]
    fn test_version_store_sum_column_with_floats() {
        let checker = Arc::new(TestVisibilityChecker::new());
        let store =
            VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

        // Add rows with float values
        let values = [1.5, 2.5, 3.5];
        for (i, v) in values.iter().enumerate() {
            let row = Row::from(vec![Value::from(*v)]);
            let version = RowVersion::new(1, row);
            store.add_version((i + 1) as i64, version);
        }

        let sum = store.sum_column(2.into(), 0, Deadline::NONE).unwrap();
        assert_eq!(sum.sum().unwrap(), Value::Float(7.5));
        assert_eq!(sum.count(), 3);
    }

    #[test]
    fn test_version_store_min_max_column() {
        let checker = Arc::new(TestVisibilityChecker::new());
        let store =
            VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

        // Add rows
        for i in [30, 10, 50, 20, 40] {
            let row = Row::from(vec![Value::from(i)]);
            let version = RowVersion::new(1, row);
            store.add_version(i, version);
        }

        let min = store.min_column(2.into(), 0, Deadline::NONE).unwrap();
        assert_eq!(min, Some(Value::from(10)));

        let max = store.max_column(2.into(), 0, Deadline::NONE).unwrap();
        assert_eq!(max, Some(Value::from(50)));
    }

    #[test]
    fn test_version_store_min_max_empty() {
        let store = VersionStore::new("test_table".to_string(), test_schema());

        let min = store.min_column(1.into(), 0, Deadline::NONE).unwrap();
        assert!(min.is_none());

        let max = store.max_column(1.into(), 0, Deadline::NONE).unwrap();
        assert!(max.is_none());
    }

    #[test]
    fn test_version_store_global_aggregates() {
        let checker = Arc::new(TestVisibilityChecker::new());
        let store =
            VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

        // Add rows
        for i in 1..=5 {
            let row = Row::from(vec![Value::from(i * 10)]);
            let version = RowVersion::new(1, row);
            store.add_version(i, version);
        }

        // Compute multiple aggregates at once
        let ops = [
            AggregateOp::Count,
            AggregateOp::Sum,
            AggregateOp::Min,
            AggregateOp::Max,
            AggregateOp::Avg,
        ]
        .map(|op| (op, AggregateInput::Column(0)));

        let rows = store
            .compute_grouped_aggregates(2.into(), &[], &ops, Deadline::NONE)
            .unwrap()
            .expect("the arena answers")
            .into_rows()
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(
            rows[0].1.as_slice(),
            &[
                Value::Integer(5),
                Value::Integer(150),
                Value::Integer(10),
                Value::Integer(50),
                Value::Float(30.0),
            ]
        );
    }

    #[test]
    fn test_version_store_row_claim() {
        let store = VersionStore::new("test_table".to_string(), test_schema());

        // Claim a row
        assert!(store.try_claim_row(100, 1).is_ok());

        // Same transaction can claim again
        assert!(store.try_claim_row(100, 1).is_ok());

        // Different transaction should fail
        assert!(store.try_claim_row(100, 2).is_err());

        // Release and another transaction can claim
        store.release_row_claim(100, 1);
        assert!(store.try_claim_row(100, 2).is_ok());
    }

    /// The head a delete reads is the row in the arena and the row a reader
    /// sees, after a publication is taken back and after a column cast
    #[test]
    fn a_delete_reads_the_head_the_arena_holds() {
        use crate::core::DataType;

        let schema = |v| {
            crate::core::SchemaBuilder::new("head")
                .column("id", DataType::Integer, false, true)
                .column("v", v, true, false)
                .build()
        };
        let store = Arc::new(VersionStore::with_visibility_checker(
            "head".to_string(),
            schema(DataType::Integer),
            Arc::new(ReadCommittedChecker),
        ));
        let same = |id: i64, v: Value| {
            let head = store.head_for_delete(id, Deadline::NONE).unwrap().unwrap();
            let idx = unpack_arena_idx(store.versions.read().get(id).unwrap().arena_idx).unwrap();
            let slot = store.arena.get_arc(idx).unwrap();
            let seen = store.get_visible_version(id, 99.into()).unwrap();
            assert_eq!(head.data.as_slice(), &slot[..], "row {id}");
            assert_eq!(head.data.as_slice(), seen.data.as_slice(), "row {id}");
            assert_eq!(head.data.get(1), Some(&v), "row {id}");
        };
        let mut seed = TransactionVersionStore::new(Arc::clone(&store), 1);
        for (id, v) in [(1i64, 10i64), (2, 20)] {
            seed.put(id, Row::from(vec![Value::from(id), Value::from(v)]), false)
                .unwrap();
        }
        seed.commit().unwrap();

        let mut txn = TransactionVersionStore::new(Arc::clone(&store), 2);
        txn.put(
            2,
            Row::from(vec![Value::from(2i64), Value::from(99i64)]),
            false,
        )
        .unwrap();
        txn.note_commit_seq(1);
        txn.commit().unwrap();
        same(2, Value::from(99i64));
        txn.undo_publication();
        same(2, Value::from(20i64));

        store.close_for_column_change();
        let cast = store
            .prepare_cast(1, CompactArc::new(schema(DataType::Float)), true, false)
            .unwrap();
        store.publish_cast(cast);
        store.open_after_column_change();
        same(1, Value::Float(10.0));
        same(2, Value::Float(20.0));
    }

    #[test]
    fn delete_checks_the_read_writer_before_the_claim() {
        let store = VersionStore::new("test_table".to_string(), test_schema());
        let check = |writer| store.verify_delete_version(1, 9, writer, Deadline::NONE);
        let rejected = |writer, expected| match check(writer) {
            Err(Error::WriteConflict { row_id, holder, .. }) => {
                assert_eq!(row_id, Some(1));
                assert_eq!(holder, expected);
            }
            other => panic!("expected a write conflict, got {other:?}"),
        };

        rejected(7, None);
        store.add_version(1, RowVersion::new(7, Row::from(vec![Value::from(1)])));
        rejected(7, None);

        store.try_claim_row(1, 11).unwrap();
        rejected(5, Some(7));
        rejected(7, Some(11));

        store.release_row_claim(1, 11);
        store.try_claim_row(1, 9).unwrap();
        check(7).unwrap();

        // A delete on the head is its newest change
        let deleted = RowVersion {
            deleted_at_txn_id: 8,
            ..RowVersion::new(7, Row::from(vec![Value::from(1)]))
        };
        store.add_version(1, deleted);
        rejected(7, Some(8));
    }

    /// A delete refused for a writer other than the one it read leaves no
    /// entry, version or claim for that row; the rows the call wrote before
    /// it and the transaction's earlier writes stay
    #[test]
    fn a_refused_delete_row_leaves_nothing_of_itself() {
        let store = Arc::new(VersionStore::with_visibility_checker(
            "test_table".to_string(),
            test_schema(),
            Arc::new(TestVisibilityChecker::new()),
        ));
        let row = |id: i64| Row::from(vec![Value::from(id)]);
        for id in 1..=3 {
            store.add_version(id, RowVersion::new(3, row(id)));
        }
        type State = (Vec<i64>, Vec<(i64, usize)>, Vec<(i64, i64)>);
        let state = |txn: &TransactionVersionStore| -> State {
            let mut entries: Vec<i64> =
                (txn.write_set.as_ref()).map_or_else(Vec::new, |set| set.keys().collect());
            entries.sort_unstable();
            let mut local: Vec<(i64, usize)> =
                (txn.local_versions.as_ref()).map_or_else(Vec::new, |all| {
                    all.iter()
                        .map(|(id, versions)| (id, versions.len()))
                        .collect()
                });
            local.sort_unstable();
            let mut claims: Vec<(i64, i64)> = (store.uncommitted_writes.read().iter())
                .map(|(id, owner)| (id, *owner))
                .collect();
            claims.sort_unstable();
            (entries, local, claims)
        };
        let conflict = |refused: Result<(), Error>| match refused {
            Err(Error::WriteConflict { row_id, holder, .. }) => (row_id, holder),
            other => panic!("expected a write conflict, got {other:?}"),
        };

        // Earlier writes: row 1 updated, row 5 a sealed row's claim
        let mut txn = TransactionVersionStore::new(Arc::clone(&store), 9);
        txn.put(1, row(1), false).unwrap();
        txn.track_external_claim(5);
        let before = state(&txn);
        assert_eq!(before.2, [(1, 9)]);

        // A scanned row read from writer 5 whose head is writer 3: refused
        // before its entry or version is written, its claim let go
        let refused = txn.put_deleted_read(2, row(2), 5, Deadline::NONE);
        assert_eq!(conflict(refused), (Some(2), Some(3)));
        assert_eq!(state(&txn), before);

        // A batch refused at its last row keeps the local row 1 and the hot
        // row 2 it wrote before; row 3 gets nothing
        let rows = [(1, row(1)), (2, row(2)), (3, row(3))].into_iter();
        let refused = txn.put_batch_deleted_iter(rows, Some((1, &[3, 5], Deadline::NONE)));
        assert_eq!(conflict(refused), (Some(3), Some(3)));
        let after: State = (vec![1, 2, 5], vec![(1, 2), (2, 1)], vec![(1, 9), (2, 9)]);
        assert_eq!(state(&txn), after);
        txn.rollback();

        // A row changed early is not written, nor are the rows after it,
        // which are only probed: a claim refused later is the error, else
        // the change
        for later_held in [true, false] {
            if later_held {
                store.try_claim_row(3, 11).unwrap();
            }
            let mut txn = TransactionVersionStore::new(Arc::clone(&store), 9);
            let rows = [(2, row(2)), (3, row(3))].into_iter();
            let refused = txn.put_batch_deleted_iter(rows, Some((0, &[5, 3], Deadline::NONE)));
            let expected = match later_held {
                true => (Some(3), Some(11)),
                false => (Some(2), Some(3)),
            };
            assert_eq!(conflict(refused), expected);
            let held = match later_held {
                true => vec![(3, 11)],
                false => vec![],
            };
            assert_eq!(state(&txn), (vec![], vec![], held));
            store.release_row_claim(3, 11);
        }

        // A newer version the delete cannot see yet is a change too: the
        // newest version is checked, not the one visible
        store.add_version(3, RowVersion::new(20, row(3)));
        let mut txn = TransactionVersionStore::new(Arc::clone(&store), 9);
        let rows = [(3, row(3))].into_iter();
        let refused = txn.put_batch_deleted_iter(rows, Some((0, &[3], Deadline::NONE)));
        assert_eq!(conflict(refused), (Some(3), Some(20)));
        assert_eq!(state(&txn), (vec![], vec![], vec![]));
    }

    #[test]
    fn delete_read_lock_respects_an_expired_deadline() {
        let lock = RwLock::new(());
        let _held = lock.write();
        let deadline = Deadline::at(Some(crate::common::time_compat::Instant::now()));
        assert!(matches!(
            read_for_delete(&lock, deadline),
            Err(Error::QueryCancelled)
        ));
    }

    #[test]
    fn test_version_store_index_operations() {
        use crate::core::types::DataType;
        use crate::storage::index::HashIndex;

        let store = VersionStore::new("test_table".to_string(), test_schema());

        // No indexes initially
        assert!(!store.index_exists("idx_test"));
        assert!(store.list_indexes().is_empty());

        // Add an index with all required parameters
        let index = Arc::new(HashIndex::new(
            "idx_test".to_string(),
            "test_table".to_string(),
            vec!["test_col".to_string()],
            vec![0],
            vec![DataType::Integer],
            false,
            0,
        ));
        store.add_index("idx_test".to_string(), index);

        assert!(store.index_exists("idx_test"));
        assert_eq!(store.list_indexes().len(), 1);

        // Get index
        assert!(store.get_index("idx_test").is_some());
        assert!(store.get_index("nonexistent").is_none());

        // Get by column
        assert!(store.get_index_by_column("test_col").is_some());

        // Remove index
        let removed = store.remove_index("idx_test");
        assert!(removed.is_some());
        assert!(!store.index_exists("idx_test"));
    }

    #[test]
    fn test_version_store_apply_recovered_version() {
        let store = VersionStore::new("test_table".to_string(), test_schema());

        // Apply a recovered version
        let row = Row::from(vec![Value::from(42)]);
        let version = RowVersion::new(1, row);
        store.apply_recovered_version(100, version);

        assert_eq!(store.row_count(), 1);
        assert!(store.quick_check_row_existence(100));
    }

    #[test]
    fn test_version_store_schema_operations() {
        let store = VersionStore::new("test_table".to_string(), test_schema());

        // Get schema
        let schema = store.schema();
        assert_eq!(schema.table_name, "test_table");

        // Modify schema through mutable reference
        {
            let schema_guard = store.schema_mut();
            // Just verify we can get mutable access
            assert_eq!(schema_guard.table_name, "test_table");
        }
    }

    #[test]
    fn test_version_store_visibility_checker_setter() {
        let mut store = VersionStore::new("test_table".to_string(), test_schema());

        // Set a new visibility checker
        let checker = Arc::new(TestVisibilityChecker::new());
        store.set_visibility_checker(checker);

        // Verify it works with the new checker
        let row = Row::from(vec![Value::from(42)]);
        let version = RowVersion::new(1, row);
        store.add_version(100, version);

        let visible = store.get_visible_version(100, 2.into());
        assert!(visible.is_some());
    }

    #[test]
    fn test_transaction_version_store_update() {
        let checker = Arc::new(TestVisibilityChecker::new());
        let store = Arc::new(VersionStore::with_visibility_checker(
            "test_table".to_string(),
            test_schema(),
            checker,
        ));

        // Add a row first
        let row = Row::from(vec![Value::from(42)]);
        let version = RowVersion::new(1, row);
        store.add_version(100, version);

        // Start a new transaction and update
        let mut tvs = TransactionVersionStore::new(Arc::clone(&store), 2);

        // Update the row (is_delete = false for updates)
        let new_row = Row::from(vec![Value::from(99)]);
        tvs.put(100, new_row, false).unwrap();

        // Should see updated value locally
        let got = tvs.get(100);
        assert!(got.is_some());
        let data = got.unwrap();
        assert_eq!(data.get(0), Some(&Value::from(99)));

        // Commit
        tvs.commit().unwrap();

        // Updated value should be visible
        let visible = store.get_visible_version(100, 3.into());
        assert!(visible.is_some());
        assert_eq!(visible.unwrap().data.get(0), Some(&Value::from(99)));
    }

    #[test]
    fn test_transaction_version_store_delete() {
        let checker = Arc::new(TestVisibilityChecker::new());
        let store = Arc::new(VersionStore::with_visibility_checker(
            "test_table".to_string(),
            test_schema(),
            checker,
        ));

        // Add a row first
        let row = Row::from(vec![Value::from(42)]);
        let version = RowVersion::new(1, row);
        store.add_version(100, version);

        // Start a new transaction and delete
        let mut tvs = TransactionVersionStore::new(Arc::clone(&store), 2);

        // Delete the row by using put with is_delete=true
        let delete_row = Row::from(vec![Value::from(42)]);
        tvs.put(100, delete_row, true).unwrap(); // is_delete = true

        // Should see it as deleted locally
        let got = tvs.get(100);
        assert!(got.is_none());

        // Commit
        tvs.commit().unwrap();

        // Should not be visible after commit
        let visible = store.get_visible_version(100, 3.into());
        assert!(visible.is_none());
    }

    #[test]
    fn test_get_all_visible_rows() {
        let checker = Arc::new(TestVisibilityChecker::new());
        let store =
            VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

        // Add rows
        for i in 1..=5 {
            let row = Row::from(vec![Value::from(i * 10)]);
            let version = RowVersion::new(1, row);
            store.add_version(i, version);
        }

        let rows = store
            .get_all_visible_rows_cached(2.into(), Deadline::NONE)
            .unwrap();
        assert_eq!(rows.len(), 5);

        // Verify values
        let values: Vec<i64> = rows
            .iter()
            .map(|(_, row)| match row.get(0) {
                Some(Value::Integer(i)) => *i,
                _ => panic!("Expected integer"),
            })
            .collect();

        assert!(values.contains(&10));
        assert!(values.contains(&50));
    }

    #[test]
    fn test_get_all_visible_row_ids() {
        let checker = Arc::new(TestVisibilityChecker::new());
        let store =
            VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

        // Add rows
        for i in 1..=5 {
            let row = Row::from(vec![Value::from(i)]);
            let version = RowVersion::new(1, row);
            store.add_version(i, version);
        }

        let row_ids = store.get_all_visible_row_ids(2.into());
        assert_eq!(row_ids.len(), 5);
        assert!(row_ids.contains(&1));
        assert!(row_ids.contains(&5));
    }

    #[test]
    fn test_collect_rows_pk_ordered() {
        let checker = Arc::new(TestVisibilityChecker::new());
        let store =
            VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

        // Add rows in non-sequential order
        for i in [5, 3, 1, 4, 2] {
            let row = Row::from(vec![Value::from(i * 10)]);
            let version = RowVersion::new(1, row);
            store.add_version(i, version);
        }

        // Get rows in ascending PK order
        let rows = store.collect_rows_pk_ordered(2.into(), true, 3, 0);
        assert!(rows.is_some());
        let rows = rows.unwrap();
        assert_eq!(rows.len(), 3);

        // First 3 rows in ascending PK order should be row_ids 1, 2, 3
        // With values 10, 20, 30
        assert_eq!(rows[0].1.get(0), Some(&Value::from(10)));
        assert_eq!(rows[1].1.get(0), Some(&Value::from(20)));
        assert_eq!(rows[2].1.get(0), Some(&Value::from(30)));

        // Test descending order
        let rows_desc = store.collect_rows_pk_ordered(2.into(), false, 3, 0);
        assert!(rows_desc.is_some());
        let rows_desc = rows_desc.unwrap();
        assert_eq!(rows_desc.len(), 3);

        // First 3 rows in descending PK order should be row_ids 5, 4, 3
        // With values 50, 40, 30
        assert_eq!(rows_desc[0].1.get(0), Some(&Value::from(50)));
        assert_eq!(rows_desc[1].1.get(0), Some(&Value::from(40)));
        assert_eq!(rows_desc[2].1.get(0), Some(&Value::from(30)));

        // Test with offset
        let rows_offset = store.collect_rows_pk_ordered(2.into(), true, 2, 2);
        assert!(rows_offset.is_some());
        let rows_offset = rows_offset.unwrap();
        assert_eq!(rows_offset.len(), 2);
        // Skip first 2 (values 10, 20), get next 2 (values 30, 40)
        assert_eq!(rows_offset[0].1.get(0), Some(&Value::from(30)));
        assert_eq!(rows_offset[1].1.get(0), Some(&Value::from(40)));
    }

    #[test]
    fn test_count_visible() {
        let checker = Arc::new(TestVisibilityChecker::new());
        let store =
            VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

        assert_eq!(
            store.count_visible_rows(1.into(), Deadline::NONE).unwrap(),
            0
        );

        // Add rows
        for i in 1..=10 {
            let row = Row::from(vec![Value::from(i)]);
            let version = RowVersion::new(1, row);
            store.add_version(i, version);
        }

        assert_eq!(
            store.count_visible_rows(2.into(), Deadline::NONE).unwrap(),
            10
        );
    }

    // =========================================================================
    // Cleanup Tests
    // =========================================================================

    #[test]
    fn test_cleanup_deleted_rows_basic() {
        let checker = Arc::new(TestVisibilityChecker::new());
        let store =
            VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

        // Add 10 rows from transaction 1
        for i in 1..=10 {
            let row = Row::from(vec![Value::from(i)]);
            let version = RowVersion::new(1, row);
            store.add_version(i, version);
        }

        // Delete all rows in transaction 2
        for i in 1..=10 {
            let row = Row::from(vec![Value::from(i)]);
            let mut version = RowVersion::new(1, row);
            version.deleted_at_txn_id = 2;
            store.add_version(i, version);
        }

        // Cleanup with 0 retention (immediate)
        let cleaned = store.cleanup_deleted_rows(std::time::Duration::from_secs(0));

        // All 10 rows should be cleaned
        assert_eq!(cleaned, 10, "Expected 10 rows to be cleaned");

        // Verify versions map is empty
        assert_eq!(
            store.versions.read().len(),
            0,
            "Versions map should be empty"
        );
    }

    #[test]
    fn test_cleanup_respects_retention_period() {
        // Retention keeps history for AS OF, which the registry's log times
        let checker = Arc::new(crate::storage::mvcc::TransactionRegistry::new());
        let store =
            VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

        // Add and delete a row
        let row = Row::from(vec![Value::from(1)]);
        let version = RowVersion::new(1, row.clone());
        store.add_version(1, version);

        let mut deleted_version = RowVersion::new(1, row);
        deleted_version.deleted_at_txn_id = 2;
        store.add_version(1, deleted_version);

        // Cleanup with very long retention - should not clean
        let cleaned = store.cleanup_deleted_rows(std::time::Duration::from_secs(3600));
        assert_eq!(cleaned, 0, "Should not clean rows within retention period");

        // Verify row still exists
        assert_eq!(
            store.versions.read().len(),
            1,
            "Row should still exist in versions"
        );
    }

    #[test]
    fn test_cleanup_only_deleted_rows() {
        let checker = Arc::new(TestVisibilityChecker::new());
        let store =
            VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

        // Add 5 rows, delete only 3
        for i in 1..=5 {
            let row = Row::from(vec![Value::from(i)]);
            let version = RowVersion::new(1, row);
            store.add_version(i, version);
        }

        // Delete rows 1, 3, 5
        for i in [1, 3, 5] {
            let row = Row::from(vec![Value::from(i)]);
            let mut version = RowVersion::new(1, row);
            version.deleted_at_txn_id = 2;
            store.add_version(i, version);
        }

        // Cleanup
        let cleaned = store.cleanup_deleted_rows(std::time::Duration::from_secs(0));

        assert_eq!(cleaned, 3, "Should clean only 3 deleted rows");
        assert_eq!(
            store.versions.read().len(),
            2,
            "2 non-deleted rows should remain"
        );
    }

    #[test]
    fn test_cleanup_arena_memory_released() {
        let checker = Arc::new(TestVisibilityChecker::new());
        let store =
            VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

        // Add rows with data
        for i in 1..=5 {
            let row = Row::from(vec![Value::from(i), Value::text(format!("data_{}", i))]);
            let version = RowVersion::new(1, row);
            store.add_version(i, version);
        }

        // Record initial arena length
        let initial_arena_len = store.arena.len();
        assert_eq!(initial_arena_len, 5);

        // Delete all rows
        for i in 1..=5 {
            let row = Row::from(vec![Value::from(i), Value::text(format!("data_{}", i))]);
            let mut version = RowVersion::new(1, row);
            version.deleted_at_txn_id = 2;
            store.add_version(i, version);
        }

        // Cleanup
        let cleaned = store.cleanup_deleted_rows(std::time::Duration::from_secs(0));
        assert_eq!(cleaned, 5);

        // Arena slots should be cleared (data replaced with empty)
        // The slots remain but data is released
        let guard = store.arena.read_guard();
        for i in 0..5 {
            // Cleared slots have row_id = 0
            assert_eq!(guard.meta()[i].row_id, 0, "Slot {} should be cleared", i);
            // Data should be empty
            assert!(
                guard.data()[i].is_empty(),
                "Slot {} data should be empty",
                i
            );
        }
    }

    #[test]
    fn test_cleanup_does_not_remove_reinserted_row() {
        // Regression test for race condition: if a deleted row_id gets a new live
        // version committed between the cleanup snapshot and the removal pass,
        // cleanup must NOT remove the new live version.
        let checker = Arc::new(TestVisibilityChecker::new());
        let store =
            VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

        // Tx 1: insert row_id=100
        let row = Row::from(vec![Value::from(42)]);
        let version = RowVersion::new(1, row);
        store.add_version(100, version);

        // Tx 2: delete row_id=100
        let row = Row::from(vec![Value::from(42)]);
        let mut deleted = RowVersion::new(1, row);
        deleted.deleted_at_txn_id = 2;
        store.add_version(100, deleted);

        // Simulate the cleanup's first pass: snapshot and identify row for deletion
        assert!(store.versions.read().get(100).unwrap().version.is_deleted());

        // Now, BEFORE cleanup's removal pass, tx 3 re-inserts a live version at row_id=100
        let row = Row::from(vec![Value::from(99)]);
        let live_version = RowVersion::new(3, row);
        store.add_version(100, live_version);

        // The row should now be live (not deleted)
        assert!(!store.versions.read().get(100).unwrap().version.is_deleted());

        // Run cleanup — it should see the row is no longer deleted and skip it
        let cleaned = store.cleanup_deleted_rows(std::time::Duration::from_secs(0));
        assert_eq!(cleaned, 0, "Should not clean a row that was re-inserted");

        // Row must still exist with the new live value
        let versions = store.versions.read();
        let entry = versions.get(100);
        assert!(entry.is_some(), "Row 100 must still exist");
        let version = &entry.unwrap().version;
        assert!(!version.is_deleted(), "Row 100 must be live, not deleted");
        assert_eq!(
            version.data.get(0),
            Some(&Value::from(99)),
            "Row 100 must have the re-inserted value"
        );
    }

    #[test]
    fn test_cleanup_mixed_reinserted_and_deleted() {
        // Some rows are still deleted (should be cleaned), some were re-inserted (should be kept).
        let checker = Arc::new(TestVisibilityChecker::new());
        let store =
            VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

        // Insert and delete rows 1..=4
        for i in 1..=4 {
            let row = Row::from(vec![Value::from(i)]);
            store.add_version(i, RowVersion::new(1, row));
        }
        for i in 1..=4 {
            let row = Row::from(vec![Value::from(i)]);
            let mut del = RowVersion::new(1, row);
            del.deleted_at_txn_id = 2;
            store.add_version(i, del);
        }

        // Re-insert rows 2 and 4 with new values (simulating concurrent commit)
        for &i in &[2, 4] {
            let row = Row::from(vec![Value::from(i * 100)]);
            store.add_version(i, RowVersion::new(3, row));
        }

        // Cleanup should only remove rows 1 and 3 (still deleted)
        let cleaned = store.cleanup_deleted_rows(std::time::Duration::from_secs(0));
        assert_eq!(cleaned, 2, "Should clean only rows 1 and 3");

        let versions = store.versions.read();
        assert!(versions.get(1).is_none(), "Row 1 should be removed");
        assert!(versions.get(3).is_none(), "Row 3 should be removed");
        assert!(versions.get(2).is_some(), "Row 2 should still exist");
        assert!(versions.get(4).is_some(), "Row 4 should still exist");

        // Verify re-inserted values
        assert_eq!(
            versions.get(2).unwrap().version.data.get(0),
            Some(&Value::from(200))
        );
        assert_eq!(
            versions.get(4).unwrap().version.data.get(0),
            Some(&Value::from(400))
        );
    }

    #[test]
    fn test_descending_order_returns_correct_version_under_snapshot_isolation() {
        let checker = Arc::new(TestVisibilityChecker::new());
        let store =
            VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

        // Tx 1: insert row_id=1 with value=100, row_id=2 with value=200
        let row1 = Row::from(vec![Value::from(100)]);
        store.add_version(1, RowVersion::new(1, row1));
        let row2 = Row::from(vec![Value::from(200)]);
        store.add_version(2, RowVersion::new(1, row2));

        // Tx 3: update row_id=1 with new value=999
        // This creates a version chain: HEAD(txn=3, val=999) -> prev(txn=1, val=100)
        let updated_row = Row::from(vec![Value::from(999)]);
        store.add_version(1, RowVersion::new(3, updated_row));

        // Viewer txn_id=2: sees txn<=2, so sees txn=1 but NOT txn=3
        // Expected: row_id=1 should have value=100, row_id=2 should have value=200

        // Ascending order — materializes during iteration (should be correct)
        let asc = store
            .collect_rows_pk_ordered(2.into(), true, 100, 0)
            .unwrap();
        assert_eq!(asc.len(), 2, "Should see 2 rows ascending");
        // row_id=1 should have the original value (100), NOT the update (999)
        let (rid1, data1) = &asc[0];
        assert_eq!(*rid1, 1);
        assert_eq!(
            data1.get(0),
            Some(&Value::from(100)),
            "Ascending: row_id=1 should have original value 100, not updated 999"
        );

        // Descending order
        let desc = store
            .collect_rows_pk_ordered(2.into(), false, 100, 0)
            .unwrap();
        assert_eq!(desc.len(), 2, "Should see 2 rows descending");
        // row_id=1 is at index 1 in descending order (row_id=2 comes first)
        let (rid1_desc, data1_desc) = &desc[1];
        assert_eq!(*rid1_desc, 1);
        assert_eq!(
            data1_desc.get(0),
            Some(&Value::from(100)),
            "Descending: row_id=1 should have original value 100, not updated 999"
        );
    }

    #[test]
    fn test_pack_arena_idx_no_overflow() {
        // Verify that NonZeroU64 handles all valid indices correctly without overflow

        // Case 1: Small index
        let small = 100usize;
        let packed = pack_arena_idx(small);
        assert!(packed.is_some());
        assert_eq!(unpack_arena_idx(packed), Some(small));

        // Case 2: Max u32 value (previously caused issues with NonZeroU32)
        let max_u32 = u32::MAX as usize;
        let packed_u32 = pack_arena_idx(max_u32);
        assert!(packed_u32.is_some());
        assert_eq!(unpack_arena_idx(packed_u32), Some(max_u32));

        // Case 3: Beyond u32::MAX (previously caused corruption with NonZeroU32)
        let beyond_u32 = u32::MAX as usize + 1;
        let packed_beyond = pack_arena_idx(beyond_u32);
        assert!(packed_beyond.is_some());
        assert_eq!(unpack_arena_idx(packed_beyond), Some(beyond_u32)); // Now correct!

        // Case 4: Large index (5 billion - would have corrupted with u32)
        let large = 5_000_000_000usize;
        let packed_large = pack_arena_idx(large);
        assert!(packed_large.is_some());
        assert_eq!(unpack_arena_idx(packed_large), Some(large)); // Now correct!

        // Case 5: Zero index
        let zero = 0usize;
        let packed_zero = pack_arena_idx(zero);
        assert!(packed_zero.is_some());
        assert_eq!(unpack_arena_idx(packed_zero), Some(zero));

        assert_eq!(unpack_arena_idx(None), None);
    }

    #[test]
    fn test_unique_constraint_swap() {
        use crate::core::DataType;
        use crate::storage::index::HashIndex;

        // Setup: Table with unique index on column 'u' (index 1)
        let schema = crate::core::SchemaBuilder::new("test_swap")
            .column("id", DataType::Integer, false, true) // nullable=false, pk=true
            .column("u", DataType::Integer, true, false) // nullable=true, pk=false
            .build();

        let checker = Arc::new(TestVisibilityChecker::new());
        let store = Arc::new(VersionStore::with_visibility_checker(
            "test_swap".to_string(),
            schema.clone(),
            checker,
        ));

        // Create Unique Hash Index on 'u'
        let index = Arc::new(HashIndex::new(
            "idx_u".to_string(),
            "test_swap".to_string(),
            vec!["u".to_string()],
            vec![1],
            vec![DataType::Integer],
            true, // is_unique
            0,
        ));
        store.add_index("idx_u".to_string(), index);

        // Initial data: (1, 10), (2, 20)
        let mut txn1 = TransactionVersionStore::new(Arc::clone(&store), 1);
        txn1.put(1, Row::from(vec![Value::from(1), Value::from(10)]), false)
            .unwrap();
        txn1.put(2, Row::from(vec![Value::from(2), Value::from(20)]), false)
            .unwrap();
        txn1.commit().unwrap();

        // Swap: (1, 20), (2, 10) in Single Transaction
        let mut txn2 = TransactionVersionStore::new(Arc::clone(&store), 2);

        // Update row 1: 10 -> 20 (conflict with row 2's old value)
        txn2.put(1, Row::from(vec![Value::from(1), Value::from(20)]), false)
            .unwrap();

        // Update row 2: 20 -> 10 (taking row 1's old value)
        txn2.put(2, Row::from(vec![Value::from(2), Value::from(10)]), false)
            .unwrap();

        // Commit should succeed
        let result = txn2.commit();
        assert!(result.is_ok(), "Commit failed: {:?}", result.err());

        // Verify values
        let v1_new = store.get_visible_version(1, 3.into()).unwrap();
        assert_eq!(v1_new.data.get(1).unwrap(), &Value::from(20));

        let v2_new = store.get_visible_version(2, 3.into()).unwrap();
        assert_eq!(v2_new.data.get(1).unwrap(), &Value::from(10));
    }

    #[test]
    fn test_unique_constraint_performance_bulk_update() {
        use crate::core::DataType;
        use crate::storage::index::HashIndex;
        use std::time::Instant;

        // Setup: Table with unique index on column 'u' (index 1)
        let schema = crate::core::SchemaBuilder::new("test_perf")
            .column("id", DataType::Integer, false, true) // nullable=false, pk=true
            .column("u", DataType::Integer, true, false) // nullable=true, pk=false
            .build();

        let checker = Arc::new(TestVisibilityChecker::new());
        let store = Arc::new(VersionStore::with_visibility_checker(
            "test_perf".to_string(),
            schema.clone(),
            checker,
        ));

        // Create Unique Hash Index on 'u'
        let index = Arc::new(HashIndex::new(
            "idx_u".to_string(),
            "test_perf".to_string(),
            vec!["u".to_string()],
            vec![1],
            vec![DataType::Integer],
            true, // is_unique
            0,
        ));
        store.add_index("idx_u".to_string(), index);

        let row_count = 30000;
        let mut txn1 = TransactionVersionStore::new(Arc::clone(&store), 1);
        for i in 0..row_count {
            txn1.put(
                i as i64,
                Row::from(vec![Value::from(i), Value::from(i)]),
                false,
            )
            .unwrap();
        }
        txn1.commit().unwrap();

        let mut txn2 = TransactionVersionStore::new(Arc::clone(&store), 2);
        // Bulk update: shift every value by 1 (e.g., 0->1, 1->2, ... 4999->5000)
        // This will cause every row to conflict with the next one's old value
        for i in 0..row_count {
            txn2.put(
                i as i64,
                Row::from(vec![Value::from(i), Value::from(i + 1)]),
                false,
            )
            .unwrap();
        }

        let start = Instant::now();
        txn2.commit().unwrap();
        let duration = start.elapsed();
        println!("Commit time for {} rows: {:?}", row_count, duration);

        // If it's O(N^2), 30000 rows would take several seconds.
        // If it's O(N), it should be < 200ms normally.
        // Coverage instrumentation (llvm-cov) adds ~2-3x overhead, so use 2000ms.
        assert!(
            duration.as_millis() < 2000,
            "Performance regression detected! Commit took {:?}",
            duration
        );
    }

    /// Verify that truncate_all() holds uncommitted_writes(W) during the
    /// entire check-and-clear sequence, preventing the TOCTOU race where
    /// a concurrent try_claim_row() could add a claim between the check
    /// and the clear.
    ///
    /// With the fix, truncate_all() holds uncommitted_writes(W) for the
    /// entire duration, so any concurrent try_claim_row() blocks until
    /// truncate completes — at which point truncate has already cleared
    /// the table and the UPDATE will operate on a clean state.
    #[test]
    fn test_truncate_blocks_concurrent_claims() {
        use std::sync::{Arc, Barrier};
        use std::thread;

        let checker = Arc::new(TestVisibilityChecker::new());
        let store = Arc::new(VersionStore::with_visibility_checker(
            "test_table".to_string(),
            test_schema(),
            checker,
        ));

        // Setup: 10 committed rows
        for i in 1..=10 {
            let row = Row::from(vec![Value::from(i)]);
            store.add_version(i, RowVersion::new(1, row));
        }
        assert_eq!(store.committed_row_count.load(Ordering::Relaxed), 10);

        // Pre-claim a row to simulate an in-progress UPDATE
        store
            .try_claim_row(5, 99)
            .expect("claim should succeed on fresh store");

        // truncate_all must fail because uncommitted_writes is not empty
        let result = store.truncate_all();
        assert!(
            result.is_err(),
            "truncate must fail when uncommitted writes exist"
        );

        // Verify data was NOT destroyed
        assert_eq!(
            store.committed_row_count.load(Ordering::Relaxed),
            10,
            "row count must be unchanged after failed truncate"
        );
        assert_eq!(store.versions.read().len(), 10);

        // Release the claim, then truncate should succeed
        store.release_row_claim(5, 99);
        let count = store.truncate_all().expect("truncate should succeed now");
        assert_eq!(count, 10);
        assert!(store.versions.read().is_empty());
        assert!(store.uncommitted_writes.read().is_empty());

        // Concurrent test: truncate holds the lock, blocking try_claim_row
        // Insert fresh data for next round
        for i in 1..=5 {
            let row = Row::from(vec![Value::from(i)]);
            store.add_version(i, RowVersion::new(1, row));
        }
        // Force committed_row_count to reflect the 5 rows
        store.committed_row_count.store(5, Ordering::Relaxed);

        let barrier = Arc::new(Barrier::new(2));
        let store2 = Arc::clone(&store);
        let barrier2 = Arc::clone(&barrier);

        // Thread: try to claim a row concurrently with truncate
        let handle = thread::spawn(move || {
            barrier2.wait();
            // This will either:
            // a) Execute BEFORE truncate's lock → claim succeeds, truncate sees
            //    non-empty uncommitted_writes → truncate fails (correct!)
            // b) Execute AFTER truncate's lock → claim succeeds on empty store
            //    (correct, no data to corrupt)
            store2.try_claim_row(3, 200)
        });

        barrier.wait();
        let truncate_result = store.truncate_all();
        let claim_result = handle.join().unwrap();

        // Both operations complete without panic.
        // Either truncate succeeded (claim was after) or failed (claim was before).
        // In no case should a ghost row appear.
        if truncate_result.is_ok() {
            // Truncate completed first — table is empty, claim is on empty store
            assert!(store.versions.read().is_empty() || store.versions.read().len() <= 1);
        } else {
            // Claim was first — truncate correctly rejected
            assert!(claim_result.is_ok());
        }
    }

    fn registry_store(
        history: usize,
    ) -> (
        Arc<crate::storage::mvcc::registry::TransactionRegistry>,
        VersionStore,
    ) {
        let registry = Arc::new(crate::storage::mvcc::registry::TransactionRegistry::new());
        let mut store = VersionStore::with_visibility_checker(
            "t".to_string(),
            test_schema(),
            Arc::clone(&registry) as Arc<dyn VisibilityChecker>,
        );
        store.set_max_version_history(history);
        (registry, store)
    }

    /// Row 1's version by a new transaction, published and left committing
    fn publish(
        registry: &crate::storage::mvcc::registry::TransactionRegistry,
        store: &VersionStore,
        deleted: bool,
    ) -> i64 {
        let (txn_id, _) = registry.begin_transaction();
        registry.start_commit(txn_id);
        let version = RowVersion {
            txn_id,
            deleted_at_txn_id: if deleted { txn_id } else { 0 },
            data: Row::from(vec![Value::from(txn_id)]),
            create_time: 0,
        };
        store.add_version_single(1, version, None).unwrap();
        txn_id
    }

    #[test]
    fn a_trim_keeps_the_version_a_view_reads_below_a_commit_it_excludes() {
        let (registry, mut store) = registry_store(10);
        let first = publish(&registry, &store, false);
        registry.complete_commit(first);
        let excluded = publish(&registry, &store, false);
        let view = registry.capture_view();
        registry.complete_commit(excluded);
        store.set_max_version_history(1);
        store.trim_history_past_limit();
        assert_eq!(store.chain_entries(), 1, "the view's version was trimmed");
        drop(view);
        store.trim_history_past_limit();
        assert_eq!(store.chain_entries(), 0, "the trim keeps it after the view");
    }

    #[test]
    fn a_retention_cleanup_keeps_the_version_a_view_reads_below_a_commit_it_excludes() {
        let (registry, store) = registry_store(10);
        let first = publish(&registry, &store, false);
        registry.complete_commit(first);
        let excluded = publish(&registry, &store, false);
        let view = registry.capture_view();
        registry.complete_commit(excluded);
        store.cleanup_old_previous_versions_with_retention(std::time::Duration::ZERO);
        assert_eq!(store.chain_entries(), 1, "the view's version was removed");
        drop(view);
        store.cleanup_old_previous_versions_with_retention(std::time::Duration::ZERO);
        assert_eq!(
            store.chain_entries(),
            0,
            "the cleanup keeps it after the view"
        );
    }

    #[test]
    fn a_new_head_keeps_the_history_a_view_reads_past_the_head_it_replaces() {
        let (registry, store) = registry_store(2);
        let first = publish(&registry, &store, false);
        registry.complete_commit(first);
        let excluded = publish(&registry, &store, false);
        let view = registry.capture_view();
        registry.complete_commit(excluded);
        let newer = publish(&registry, &store, false);
        registry.complete_commit(newer);
        assert_eq!(store.chain_entries(), 2, "the view's version was cut");
        drop(view);
        let last = publish(&registry, &store, false);
        registry.complete_commit(last);
        assert_eq!(store.chain_entries(), 1, "past the limit with no reader");
    }

    #[test]
    fn a_deleted_row_stays_while_its_delete_commits() {
        let (registry, store) = registry_store(10);
        let first = publish(&registry, &store, false);
        registry.complete_commit(first);
        let delete = publish(&registry, &store, true);
        store.cleanup_deleted_rows(std::time::Duration::ZERO);
        assert!(
            store.has_committed_row(1),
            "removed while its delete commits"
        );
        registry.complete_commit(delete);
        store.cleanup_deleted_rows(std::time::Duration::ZERO);
        assert!(
            !store.has_committed_row(1),
            "kept after its delete completed"
        );
    }

    #[test]
    fn a_deleted_row_stays_while_a_view_excludes_its_delete() {
        let (registry, store) = registry_store(10);
        let first = publish(&registry, &store, false);
        registry.complete_commit(first);
        let delete = publish(&registry, &store, true);
        let view = registry.capture_view();
        registry.complete_commit(delete);
        store.cleanup_deleted_rows(std::time::Duration::ZERO);
        assert!(
            store.has_committed_row(1),
            "removed while the view reads it"
        );
        drop(view);
        store.cleanup_deleted_rows(std::time::Duration::ZERO);
        assert!(!store.has_committed_row(1), "kept after the view");
    }

    #[test]
    fn gc_clears_a_slots_identity_under_the_versions_lock() {
        let checker = Arc::new(TestVisibilityChecker::new());
        let store = Arc::new(VersionStore::with_visibility_checker(
            "test_table".to_string(),
            test_schema(),
            checker,
        ));
        store.add_version(1, RowVersion::new(1, Row::from(vec![Value::from(1)])));
        let mut deleted = RowVersion::new(1, Row::from(vec![Value::from(1)]));
        deleted.deleted_at_txn_id = 2;
        store.add_version(1, deleted);

        let held = Arc::new(std::sync::Mutex::new(None));
        let (seen, gc_store) = (held.clone(), store.clone());
        crate::test_failpoints::after_arena_meta_cleared(move || {
            *seen.lock().unwrap() = Some(gc_store.versions.try_write().is_none());
        });
        assert_eq!(store.cleanup_deleted_rows(std::time::Duration::ZERO), 1);
        assert_eq!(
            *held.lock().unwrap(),
            Some(true),
            "cleared after the unlock"
        );
    }

    #[test]
    fn gc_releases_no_slot_a_truncate_gave_a_new_row() {
        let checker = Arc::new(TestVisibilityChecker::new());
        let store = Arc::new(VersionStore::with_visibility_checker(
            "test_table".to_string(),
            test_schema(),
            checker,
        ));
        store.add_version(1, RowVersion::new(1, Row::from(vec![Value::from(1)])));
        let mut deleted = RowVersion::new(1, Row::from(vec![Value::from(1)]));
        deleted.deleted_at_txn_id = 2;
        store.add_version(1, deleted);

        // The new row takes the reclaimed row's slot between the versions
        // lock and the release of the slots
        let gc_store = store.clone();
        crate::test_failpoints::after_gc_rows_removed(move || {
            gc_store.truncate_all().unwrap();
            gc_store.add_version(5, RowVersion::new(3, Row::from(vec![Value::from(5)])));
        });
        assert_eq!(store.cleanup_deleted_rows(std::time::Duration::ZERO), 1);
        store.add_version(6, RowVersion::new(3, Row::from(vec![Value::from(6)])));

        let arena = store.arena.read_guard();
        let rows: Vec<(i64, usize)> = arena
            .meta()
            .iter()
            .zip(arena.data())
            .map(|(meta, data)| (meta.row_id, data.len()))
            .collect();
        assert_eq!(rows, [(5, 1), (6, 1)], "a new row's slot was released");
    }
}
