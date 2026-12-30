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

use std::sync::atomic::Ordering;
use std::sync::Arc;

use crate::common::deadline::{Deadline, DeadlineSite, CHARGE_BEAT};
use crate::common::CompactArc;
use crate::core::types::DataType;
use crate::core::{SumAccumulator, Value, NULL_VALUE};
use crate::expr::argument::{ArgumentProgram, ArgumentRun, ExpressionBatch};
use crate::functions::aggregate::{
    CallTemplate, ColumnsKey, CompiledAggregate, GroupKey, GroupedAggregates,
};
use crate::functions::scalar::TimeBucket;
use crate::functions::AggregateOrder;

use super::read::{HeadsPass, ReaderChecker};
use super::{Reader, VersionChainEntry, VersionStore, VisibilityChecker};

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

impl VersionStore {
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
        crate::storage::failpoints::volume::note_read("vs.sum_column");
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
        crate::storage::failpoints::volume::note_read("vs.min_column");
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
        crate::storage::failpoints::volume::note_read("vs.max_column");
        self.column_extreme(reader, col_idx, CompiledAggregate::max(), deadline)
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
        crate::storage::failpoints::volume::note_read("vs.compute_grouped_aggregates");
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
        let _held = crate::storage::held::HeldLock::enter();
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
                crate::storage::failpoints::mvcc::grouped_slot_reached(idx);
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
