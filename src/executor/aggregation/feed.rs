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

#[cfg(feature = "parallel")]
use rayon::prelude::*;
// SmallVec removed - Vec is faster due to spilled() check overhead in hot loops

use crate::common::deadline::DeadlineSite;
use crate::common::{CompactArc, CompactVec, KeyMap, StringMap};
use crate::core::{Result, Row, RowVec, Value};
use crate::executor::context::ExecutionContext;
use crate::executor::prepared_select::PreparedCalls;
use crate::executor::utils::{build_column_index_map, shown_name};
use crate::expr::compiler::RowAliases;
use crate::expr::once::held_or_compile;
use crate::expr::program::{Program, SharedProgram};
use crate::expr::vm::{ExecuteContext, ExprVM, SubqueryExecutor};
use crate::functions::aggregate::{
    CallTemplate, ColumnsKey, CompiledAggregate, GroupKey, GroupedAggregates,
};
use crate::parser::ast::*;
use crate::parser::expr_key::ExprKey;
use crate::parser::text::split_qualified;

use super::calls::{CallInputs, Modifiers, SqlAggregateFunction, COUNT_STAR};
use super::grouping::{
    aggregate_alias_key, aggregate_group_key, group_by_item_key, grouping_items, repeated_columns,
    ungrouped_column, GroupByItem,
};
use super::projection::{compile_over_source, slot_params};
use super::Executor;

/// What a prepared statement holds for a run of its calls: the calls, and
/// its source columns by name
#[derive(Clone, Copy, Default)]
pub(crate) struct HeldNames<'a> {
    pub calls: Option<&'a PreparedCalls>,
    pub map: Option<&'a StringMap<usize>>,
}

/// Represents a grouping set for ROLLUP/CUBE operations
/// Each grouping set specifies which columns are active (included in grouping)
/// For ROLLUP(a, b), we get: [true, true], [true, false], [false, false]
#[derive(Clone, Debug)]
struct GroupingSet {
    /// For each GROUP BY column, whether it's included in this grouping level
    /// If false, the column value will be NULL in the output (rolled up)
    active_columns: Vec<bool>,
}

/// Rows at which an aggregation whose calls all merge splits its input
const PARALLEL_ROWS: usize = 100_000;

/// One GROUP BY item as each row is read for it
#[derive(Clone, Debug)]
enum KeyItem {
    Column(usize),
    Program(SharedProgram),
}

/// A group key's items within the key of every item, for a grouping set
struct Picked<'a> {
    key: &'a [Value],
    picks: &'a [usize],
}

impl GroupKey for Picked<'_> {
    #[inline(always)]
    fn width(&self) -> usize {
        self.picks.len()
    }
    #[inline(always)]
    fn at(&self, i: usize) -> &Value {
        &self.key[self.picks[i]]
    }
}

/// What runs one part of the rows a source hands over in parts
pub(in crate::executor) type PartRun<'a> = dyn FnMut(&[(i64, Row)]) -> Result<()> + 'a;

/// What hands an aggregation its rows one at a time, each borrowed until
/// the next is asked for
pub(in crate::executor) trait RowSource {
    /// The next row; None once every row was handed over
    fn next_row(&mut self) -> Result<Option<&Row>>;

    /// Every row left, taken at once; their ids are not read
    fn held(self) -> Result<RowVec>;

    /// Every row left, handed to `run` in parts, each run before the next
    /// is read; by default all of them as one part
    fn each_part(self, run: &mut PartRun<'_>) -> Result<()>
    where
        Self: Sized,
    {
        run(&self.held()?)
    }
}

/// The rows an aggregation reads: held at once, which a large input feeds
/// on the thread pool, or handed over one at a time, with about how many
/// there are; the feed takes those at once when it splits them
pub(in crate::executor) enum FeedInput<'r, S> {
    Rows(&'r [(i64, Row)]),
    Each(S, usize),
}

/// A table's scanner as a source of rows, its error raised at the end
pub(in crate::executor) struct ScannedRows<'s>(
    pub(in crate::executor) &'s mut dyn crate::storage::traits::Scanner,
);

impl RowSource for ScannedRows<'_> {
    fn next_row(&mut self) -> Result<Option<&Row>> {
        if self.0.next() {
            return Ok(Some(self.0.row()));
        }
        match self.0.err() {
            Some(err) => Err(err.clone()),
            None => Ok(None),
        }
    }

    fn held(self) -> Result<RowVec> {
        let mut rows = RowVec::with_capacity(self.0.estimated_count().unwrap_or(64));
        while self.0.next() {
            rows.push((0, self.0.take_row()));
        }
        match self.0.err() {
            Some(err) => Err(err.clone()),
            None => Ok(rows),
        }
    }
}

/// The VM and key buffer one pass over rows reuses
#[derive(Default)]
struct FeedState {
    vm: Option<ExprVM>,
    key: Vec<Value>,
}

/// What each row a pass feeds reads beside itself, taken once for the pass:
/// the statement's parameters and transaction, and the blocks answering its
/// subqueries
#[derive(Clone, Copy)]
struct RowReads<'b> {
    params: &'b [Value],
    transaction_id: Option<u64>,
    blocks: Option<&'b dyn SubqueryExecutor>,
}

impl<'b> RowReads<'b> {
    fn of(ctx: &'b ExecutionContext, blocks: Option<&'b dyn SubqueryExecutor>) -> Self {
        Self {
            params: ctx.params(),
            transaction_id: ctx.transaction_id(),
            blocks,
        }
    }

    #[inline(always)]
    fn exec<'a>(self, row: &'a Row) -> ExecuteContext<'a>
    where
        'b: 'a,
    {
        ExecuteContext::new(row).with_run(self.params, self.transaction_id, self.blocks)
    }
}

/// What an aggregation reads from each input row, compiled once over the
/// input's columns: the group key, and each call's column or inputs
#[derive(Clone, Debug)]
pub(crate) struct CompiledFeed {
    inputs: Vec<CallInputs>,
    /// Each call's column; None for COUNT(*) and an argument expression
    columns: Vec<Option<usize>>,
    items: Vec<KeyItem>,
    /// The key's columns, when every item is a column
    key_columns: Option<Vec<usize>>,
    /// Whether a row runs a program, which the parallel split does not
    programs: bool,
}

/// The input's aliased slots and, for a held plan, its compiled feed.
#[derive(Debug, Default)]
pub(crate) struct HeldFeed {
    compiled: Option<std::sync::OnceLock<CompiledFeed>>,
    aliases: RowAliases,
}

impl HeldFeed {
    pub(crate) fn new() -> Self {
        Self::of(RowAliases::default(), true)
    }

    pub(crate) fn of(aliases: RowAliases, cache: bool) -> Self {
        Self {
            compiled: cache.then(std::sync::OnceLock::new),
            aliases,
        }
    }
}

/// The feed of one execution's aggregation
struct RowFeed<'a> {
    aggregations: &'a [SqlAggregateFunction],
    feed: std::borrow::Cow<'a, CompiledFeed>,
}

impl std::ops::Deref for RowFeed<'_> {
    type Target = CompiledFeed;

    fn deref(&self) -> &CompiledFeed {
        &self.feed
    }
}

impl<'a> RowFeed<'a> {
    /// The feed of `aggregations` grouped by `group_items`, the keys `stmt`
    /// writes, over `columns`, for this execution of `ctx`'s statement: its
    /// subqueries run as the statement's `blocks`, each set they read tested
    /// in place, and what reads a parameter folds it. A plan's `held` feed
    /// is compiled once, and bound to each execution
    #[allow(clippy::too_many_arguments)]
    fn new(
        aggregations: &'a [SqlAggregateFunction],
        group_items: &[GroupByItem],
        stmt: Option<&SelectStatement>,
        columns: &[String],
        col_index_map: &StringMap<usize>,
        ctx: &ExecutionContext,
        (blocks, held): (Option<&dyn SubqueryExecutor>, Option<&'a HeldFeed>),
    ) -> Result<Self> {
        let registry = crate::functions::registry::global_registry();
        let aliases = held
            .map(|held| &held.aliases)
            .filter(|aliases| !aliases.is_empty());
        let feed = match held.and_then(|held| held.compiled.as_ref()) {
            Some(held) => {
                let compiled = held_or_compile(held, || {
                    let repeated = repeated_columns(columns);
                    let at = (group_items, stmt, col_index_map, &repeated[..]);
                    CompiledFeed::compile(aggregations, at, aliases, |expr| {
                        let source = (columns, &repeated[..], aliases);
                        compile_over_source(expr, source, registry, blocks.is_some(), None)
                    })
                })?;
                compiled.bound(slot_params(ctx, blocks), blocks)
            }
            None => {
                let repeated = repeated_columns(columns);
                let at = (group_items, stmt, col_index_map, &repeated[..]);
                std::borrow::Cow::Owned(CompiledFeed::compile(aggregations, at, aliases, |expr| {
                    let program = compile_over_source(
                        expr,
                        (columns, &repeated, aliases),
                        registry,
                        blocks.is_some(),
                        Some(slot_params(ctx, blocks)),
                    )?;
                    Ok(blocks
                        .and_then(|blocks| blocks.bind_members(&program))
                        .unwrap_or(program))
                })?)
            }
        };
        Ok(Self { aggregations, feed })
    }
}

impl CompiledFeed {
    /// The feed of `aggregations` grouped by `group_items`, the keys `stmt`
    /// writes, over the columns `col_index_map` finds, a key naming one of the
    /// `repeated` columns ambiguous, each program made by `compile`
    fn compile(
        aggregations: &[SqlAggregateFunction],
        (group_items, stmt, col_index_map, repeated): (
            &[GroupByItem],
            Option<&SelectStatement>,
            &StringMap<usize>,
            &[usize],
        ),
        aliases: Option<&RowAliases>,
        compile: impl Fn(&Expression) -> Result<SharedProgram>,
    ) -> Result<Self> {
        // A column a name reads by the map, refused when another carries its name
        let unique = |idx: usize, name: &str| match repeated.contains(&idx) {
            true => Err(super::prepared_select::ambiguous_column(&shown_name(name))),
            false => Ok(aliases.map_or(idx, |aliases| aliases.physical(idx))),
        };
        let items = group_items
            .iter()
            .enumerate()
            .map(|(at, item)| {
                Ok(match item {
                    GroupByItem::Column(name) => {
                        match Executor::lookup_column_index(&name.to_lowercase(), col_index_map) {
                            Some(idx) => KeyItem::Column(unique(idx, name)?),
                            // No column binds it, nor another alias
                            None if stmt.is_some_and(|s| {
                                aggregate_alias_key(
                                    grouping_items(s).get(at).copied(),
                                    &s.columns,
                                    false,
                                )
                            }) =>
                            {
                                return Err(aggregate_group_key())
                            }
                            None => {
                                return Err(ungrouped_column(&match split_qualified(name) {
                                    Some((table, column)) => format!("{table}.{column}"),
                                    None => name.clone(),
                                }))
                            }
                        }
                    }
                    GroupByItem::Expression { expr, .. } => KeyItem::Program(compile(expr)?),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let key_columns = items
            .iter()
            .map(|item| match item {
                KeyItem::Column(idx) => Some(*idx),
                _ => None,
            })
            .collect::<Option<Vec<_>>>();
        let programs = key_columns.is_none()
            || !aggregations
                .iter()
                .all(|a| a.answered_with(Modifiers::DISTINCT.and(Modifiers::EXTRA_ARGS)));
        let inputs = CallInputs::compile_with(aggregations, &compile)?;
        let columns = aggregations
            .iter()
            .map(|agg| {
                if agg.column == "*" || agg.expression.is_some() {
                    return Ok(None);
                }
                match Executor::lookup_column_index(&agg.column_lower, col_index_map) {
                    Some(idx) => Ok(Some(unique(idx, &agg.column)?)),
                    // A qualified name its source lacks
                    None if split_qualified(&agg.column).is_some() => {
                        Err(ungrouped_column(&shown_name(&agg.column)))
                    }
                    None => Err(crate::core::Error::ColumnNotFound(agg.column.clone())),
                }
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            inputs,
            columns,
            items,
            key_columns,
            programs,
        })
    }

    /// This feed with each program bound to `params` and to the sets
    /// `blocks` hold for the execution; itself when there is nothing to bind
    fn bound(
        &self,
        params: &[Value],
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> std::borrow::Cow<'_, Self> {
        if params.is_empty() && blocks.is_none() {
            return std::borrow::Cow::Borrowed(self);
        }
        let bind = |program: &SharedProgram| {
            let program = Program::bound(program.clone(), params);
            blocks
                .and_then(|blocks| blocks.bind_members(&program))
                .unwrap_or(program)
        };
        let first = self.programs().enumerate().find_map(|(at, program)| {
            let held = bind(program);
            (!CompactArc::ptr_eq(&held, program)).then_some((at, held))
        });
        let Some((at, held)) = first else {
            return std::borrow::Cow::Borrowed(self);
        };
        let mut bound = self.clone();
        let mut slots = bound.programs_mut().skip(at);
        if let Some(slot) = slots.next() {
            *slot = held;
        }
        for slot in slots {
            *slot = bind(slot);
        }
        std::borrow::Cow::Owned(bound)
    }

    /// Every program of the feed: each call's inputs, then the key's
    fn programs(&self) -> impl Iterator<Item = &SharedProgram> {
        let inputs = self.inputs.iter().flat_map(|inputs| {
            (inputs.filter.iter())
                .chain(&inputs.argument)
                .chain(&inputs.args)
                .chain(&inputs.order)
        });
        inputs.chain(self.items.iter().filter_map(|item| match item {
            KeyItem::Program(program) => Some(program),
            KeyItem::Column(_) => None,
        }))
    }

    /// Every program of the feed, in the order `programs` hands them over
    fn programs_mut(&mut self) -> impl Iterator<Item = &mut SharedProgram> {
        let inputs = self.inputs.iter_mut().flat_map(|inputs| {
            (inputs.filter.iter_mut())
                .chain(&mut inputs.argument)
                .chain(&mut inputs.args)
                .chain(&mut inputs.order)
        });
        inputs.chain(self.items.iter_mut().filter_map(|item| match item {
            KeyItem::Program(program) => Some(program),
            KeyItem::Column(_) => None,
        }))
    }
}

impl<'a> RowFeed<'a> {
    /// Reads every item of the row's key into `key`
    fn read_key(&self, row: &Row, exec: &ExecuteContext<'_>, state: &mut FeedState) -> Result<()> {
        state.key.clear();
        for item in &self.items {
            let value = match item {
                KeyItem::Column(idx) => row.get(*idx).cloned().unwrap_or_else(Value::null_unknown),
                KeyItem::Program(program) => state
                    .vm
                    .get_or_insert_with(ExprVM::new)
                    .execute(program, exec)?,
            };
            state.key.push(value);
        }
        Ok(())
    }

    /// Feeds the row to the runs of every call in its group
    #[inline]
    fn feed(
        &self,
        runs: &mut [CompiledAggregate],
        row: &Row,
        exec: &ExecuteContext<'_>,
        vm: &mut Option<ExprVM>,
    ) -> Result<()> {
        for (i, run) in runs.iter_mut().enumerate() {
            let column = match self.columns[i] {
                Some(idx) => row.get(idx),
                None => Some(&COUNT_STAR),
            };
            self.inputs[i].feed(run, column, vm, exec, &self.aggregations[i])?;
        }
        Ok(())
    }

    /// `feed` when no call runs a program: each call reads its column
    #[inline(always)]
    fn feed_columns(&self, runs: &mut [CompiledAggregate], row: &Row) {
        for (run, column) in runs.iter_mut().zip(&self.columns) {
            match column {
                Some(idx) => {
                    if let Some(value) = row.get(*idx) {
                        run.accumulate(value);
                    }
                }
                None => run.accumulate(&COUNT_STAR),
            }
        }
    }

    /// `run_one` when no program runs: the key is `columns` of the row
    #[inline(always)]
    fn run_columns(&self, groups: &mut GroupedAggregates, row: &Row, columns: &[usize]) {
        let key = ColumnsKey {
            values: row.as_slice(),
            columns,
        };
        if let Some(group) = groups.group(&key) {
            self.feed_columns(groups.aggregates(group), row);
        }
    }

    /// Runs one row into its group
    #[inline]
    fn run_one(
        &self,
        groups: &mut GroupedAggregates,
        row: &Row,
        reads: &RowReads<'_>,
        state: &mut FeedState,
    ) -> Result<()> {
        if let (false, Some(columns)) = (self.programs, &self.key_columns) {
            self.run_columns(groups, row, columns);
            return Ok(());
        }
        let exec = reads.exec(row);
        let group = match &self.key_columns {
            Some(columns) => groups.group(&ColumnsKey {
                values: row.as_slice(),
                columns,
            }),
            None => {
                self.read_key(row, &exec, state)?;
                groups.group(state.key.as_slice())
            }
        };
        match group {
            Some(group) => self.feed(groups.aggregates(group), row, &exec, &mut state.vm),
            None => Ok(()),
        }
    }

    /// Whether `run_rows` splits an input of `rows` rows over the thread
    /// pool: a large one whose calls all merge and run no program
    fn splits(&self, groups: &GroupedAggregates, rows: usize) -> bool {
        cfg!(feature = "parallel") && rows >= PARALLEL_ROWS && !self.programs && groups.can_merge()
    }

    /// Runs every row into its group, its subqueries answered by `blocks`;
    /// a large input whose calls all merge is split, and its parts merge in
    /// input order
    fn run_rows(
        &self,
        groups: &mut GroupedAggregates,
        rows: &[(i64, Row)],
        ctx: &ExecutionContext,
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<()> {
        #[cfg(feature = "parallel")]
        if self.splits(groups, rows.len()) {
            let chunk_size = (rows.len() / rayon::current_num_threads()).max(1000);
            let (params, transaction_id) = (ctx.params(), ctx.transaction_id());
            let deadline = ctx.deadline_of_call();
            let parts: Vec<GroupedAggregates> = rows
                .par_chunks(chunk_size)
                .map(|chunk| {
                    let mut part = groups.empty_like();
                    let mut state = FeedState::default();
                    let reads = RowReads {
                        params,
                        transaction_id,
                        blocks: None,
                    };
                    for (_, row) in chunk {
                        deadline.charge(DeadlineSite::Aggregate, 1)?;
                        self.run_one(&mut part, row, &reads, &mut state)?;
                    }
                    Ok(part)
                })
                .collect::<Result<_>>()?;
            // A part whose FLOAT sum could pass the range on the way, merged
            // or alone, adds its rows in order instead; rounding near the
            // limit stays order-dependent, as the docs say
            let reads = RowReads {
                params,
                transaction_id,
                blocks: None,
            };
            let mut state = FeedState::default();
            for (part, chunk) in parts.into_iter().zip(rows.chunks(chunk_size)) {
                if groups.merges_in_order(&part) {
                    groups.merge(part);
                    continue;
                }
                for (_, row) in chunk {
                    ctx.charge(DeadlineSite::Aggregate, 1)?;
                    self.run_one(groups, row, &reads, &mut state)?;
                }
            }
            return Ok(());
        }
        if let (false, Some(columns)) = (self.programs, &self.key_columns) {
            if columns.is_empty() {
                if let Some(group) = groups.group(&[] as &[Value]) {
                    let runs = groups.aggregates(group);
                    for (_, row) in rows {
                        ctx.charge(DeadlineSite::Aggregate, 1)?;
                        self.feed_columns(runs, row);
                    }
                }
                return Ok(());
            }
            for (_, row) in rows {
                ctx.charge(DeadlineSite::Aggregate, 1)?;
                self.run_columns(groups, row, columns);
            }
            return Ok(());
        }
        let mut state = FeedState::default();
        let reads = RowReads::of(ctx, blocks);
        for (_, row) in rows {
            ctx.charge(DeadlineSite::Aggregate, 1)?;
            self.run_one(groups, row, &reads, &mut state)?;
        }
        Ok(())
    }

    /// Runs into its group every row `source` hands over, as `run_rows`
    /// does a slice's, one at a time
    fn run_each(
        &self,
        groups: &mut GroupedAggregates,
        ctx: &ExecutionContext,
        blocks: Option<&dyn SubqueryExecutor>,
        mut source: impl RowSource,
    ) -> Result<()> {
        if let (false, Some(columns)) = (self.programs, &self.key_columns) {
            if columns.is_empty() {
                let Some(group) = groups.group(&[] as &[Value]) else {
                    return Ok(());
                };
                let runs = groups.aggregates(group);
                while let Some(row) = source.next_row()? {
                    ctx.charge(DeadlineSite::Aggregate, 1)?;
                    self.feed_columns(runs, row);
                }
                return Ok(());
            }
            while let Some(row) = source.next_row()? {
                ctx.charge(DeadlineSite::Aggregate, 1)?;
                self.run_columns(groups, row, columns);
            }
            return Ok(());
        }
        let mut state = FeedState::default();
        let reads = RowReads::of(ctx, blocks);
        while let Some(row) = source.next_row()? {
            ctx.charge(DeadlineSite::Aggregate, 1)?;
            self.run_one(groups, row, &reads, &mut state)?;
        }
        Ok(())
    }

    /// Runs every row of `input` into its group: held rows as `run_rows`
    /// does, rows handed over one at a time as `run_each` does, unless the
    /// feed splits them, which takes them at once
    fn run_input(
        &self,
        groups: &mut GroupedAggregates,
        input: FeedInput<'_, impl RowSource>,
        ctx: &ExecutionContext,
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<()> {
        match input {
            FeedInput::Rows(rows) => self.run_rows(groups, rows, ctx, blocks),
            FeedInput::Each(source, rows) if self.splits(groups, rows) => {
                source.each_part(&mut |part| self.run_rows(groups, part, ctx, blocks))
            }
            FeedInput::Each(source, _) => self.run_each(groups, ctx, blocks, source),
        }
    }

    /// Runs every row into its group in each grouping set, `picks` naming
    /// the key items each set groups by, its subqueries answered by `blocks`
    fn run_sets(
        &self,
        sets: &mut [GroupedAggregates],
        picks: &[Vec<usize>],
        input: FeedInput<'_, impl RowSource>,
        ctx: &ExecutionContext,
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<()> {
        let mut state = FeedState::default();
        let reads = RowReads::of(ctx, blocks);
        match input {
            FeedInput::Rows(rows) => {
                for (_, row) in rows {
                    ctx.charge(DeadlineSite::Aggregate, 1)?;
                    self.run_set_row(sets, picks, row, &reads, &mut state)?;
                }
            }
            FeedInput::Each(mut source, _) => {
                while let Some(row) = source.next_row()? {
                    ctx.charge(DeadlineSite::Aggregate, 1)?;
                    self.run_set_row(sets, picks, row, &reads, &mut state)?;
                }
            }
        }
        Ok(())
    }

    /// Runs one row into its group in each grouping set
    #[inline(always)]
    fn run_set_row(
        &self,
        sets: &mut [GroupedAggregates],
        picks: &[Vec<usize>],
        row: &Row,
        reads: &RowReads<'_>,
        state: &mut FeedState,
    ) -> Result<()> {
        let exec = reads.exec(row);
        self.read_key(row, &exec, state)?;
        for (groups, picks) in sets.iter_mut().zip(picks) {
            let key = Picked {
                key: &state.key,
                picks,
            };
            if let Some(group) = groups.group(&key) {
                self.feed(groups.aggregates(group), row, &exec, &mut state.vm)?;
            }
        }
        Ok(())
    }
}

impl Executor {
    /// How every group runs each of the calls
    fn call_templates(&self, aggregations: &[SqlAggregateFunction]) -> Result<Vec<CallTemplate>> {
        aggregations
            .iter()
            .map(|agg| agg.template(crate::functions::global_registry()))
            .collect()
    }

    /// Execute global aggregation (no GROUP BY): the one group of the
    /// grouped path, there with no rows
    pub(super) fn execute_global_aggregation(
        &self,
        aggregations: &[SqlAggregateFunction],
        input: FeedInput<'_, impl RowSource>,
        (columns, held): (&[String], HeldNames<'_>),
        ctx: &ExecutionContext,
        run: (Option<&dyn SubqueryExecutor>, Option<&HeldFeed>),
    ) -> Result<(Vec<String>, RowVec)> {
        let rows = self.global_row(aggregations, (columns, held.map), ctx, run, input)?;
        // The names held for the calls alone are the output's
        let result_columns = match held.calls.and_then(|calls| calls.alone.as_ref()) {
            Some(_) => Vec::new(),
            None => aggregations.iter().map(|a| a.get_column_name()).collect(),
        };
        Ok((result_columns, rows))
    }

    /// Execute grouped aggregation (with GROUP BY). With `limit`, no group
    /// past the first `limit` is made, and their rows are not aggregated
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_grouped_aggregation(
        &self,
        aggregations: &[SqlAggregateFunction],
        group_by_items: &[GroupByItem],
        stmt: &SelectStatement,
        input: FeedInput<'_, impl RowSource>,
        columns: &[String],
        col_index_map: &StringMap<usize>,
        ctx: &ExecutionContext,
        limit: Option<usize>,
        (blocks, held): (Option<&dyn SubqueryExecutor>, Option<&HeldFeed>),
    ) -> Result<(Vec<String>, RowVec)> {
        let mut groups =
            GroupedAggregates::new(self.call_templates(aggregations)?, group_by_items.len());
        if let Some(limit) = limit {
            groups = groups.with_group_cap(limit);
        }
        RowFeed::new(
            aggregations,
            group_by_items,
            Some(stmt),
            columns,
            col_index_map,
            ctx,
            (blocks, held),
        )?
        .run_input(&mut groups, input, ctx, blocks)?;

        let mut result_columns: Vec<String> =
            self.resolve_group_by_column_names_new(group_by_items, columns, col_index_map);
        result_columns.extend(aggregations.iter().map(|a| a.get_column_name()));
        Ok((result_columns, groups.into_rows()?))
    }

    /// Execute ROLLUP/CUBE aggregation
    ///
    /// ROLLUP(a, b, c) generates grouping sets:
    ///   (a, b, c) - most detailed
    ///   (a, b)    - subtotal for a, b
    ///   (a)       - subtotal for a
    ///   ()        - grand total
    ///
    /// CUBE(a, b) generates all combinations:
    ///   (a, b), (a), (b), ()
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_rollup_aggregation(
        &self,
        aggregations: &[SqlAggregateFunction],
        group_by_items: &[GroupByItem],
        input: FeedInput<'_, impl RowSource>,
        columns: &[String],
        col_index_map: &StringMap<usize>,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        (blocks, held): (Option<&dyn SubqueryExecutor>, Option<&HeldFeed>),
    ) -> Result<(Vec<String>, RowVec)> {
        // Generate grouping sets based on modifier type
        let grouping_sets = match &stmt.group_by.modifier {
            GroupByModifier::Rollup => Self::generate_rollup_sets(group_by_items.len()),
            GroupByModifier::Cube => Self::generate_cube_sets(group_by_items.len()),
            GroupByModifier::GroupingSets(sets) => {
                Self::generate_explicit_grouping_sets(sets, group_by_items)
            }
            GroupByModifier::None => {
                // Shouldn't happen, but handle it
                vec![GroupingSet {
                    active_columns: vec![true; group_by_items.len()],
                }]
            }
        };

        let feed = RowFeed::new(
            aggregations,
            group_by_items,
            Some(stmt),
            columns,
            col_index_map,
            ctx,
            (blocks, held),
        )?;
        let picks: Vec<Vec<usize>> = grouping_sets
            .iter()
            .map(|set| {
                set.active_columns
                    .iter()
                    .enumerate()
                    .filter(|&(_, &active)| active)
                    .map(|(i, _)| i)
                    .collect()
            })
            .collect();
        let mut sets = picks
            .iter()
            .map(|picks| {
                let calls = self.call_templates(aggregations)?;
                Ok(match picks.len() {
                    0 => GroupedAggregates::global(calls),
                    width => GroupedAggregates::new(calls, width),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        feed.run_sets(&mut sets, &picks, input, ctx, blocks)?;

        // Each group's items where its set groups by them and NULL where the
        // set rolls them up, then its aggregates, then the GROUPING flags
        let mut all_result_rows: RowVec = RowVec::new();
        let mut row_id = 0i64;
        for (grouping_set, groups) in grouping_sets.iter().zip(sets) {
            for (_, row) in groups.into_rows()? {
                let mut slots = row.into_values().into_iter();
                let mut row_values: CompactVec<Value> = CompactVec::with_capacity(
                    group_by_items.len() + aggregations.len() + group_by_items.len(),
                );
                for &is_active in &grouping_set.active_columns {
                    row_values.push(match is_active {
                        true => slots.next().unwrap_or_else(Value::null_unknown),
                        false => Value::null_unknown(),
                    });
                }
                row_values.extend(slots);
                for &is_active in &grouping_set.active_columns {
                    row_values.push(Value::Integer(if is_active { 0 } else { 1 }));
                }
                all_result_rows.push((row_id, Row::from_compact_vec(row_values)));
                row_id += 1;
            }
        }

        // Build result columns
        let mut result_columns: Vec<String> =
            self.resolve_group_by_column_names_new(group_by_items, columns, col_index_map);
        result_columns.extend(aggregations.iter().map(|a| a.get_column_name()));

        // Add hidden grouping flag columns for GROUPING() function support
        // These will be used by the projection phase and stripped from final output
        for i in 0..group_by_items.len() {
            result_columns.push(format!("__grouping_{}__", i));
        }

        Ok((result_columns, all_result_rows))
    }

    /// Generate grouping sets for ROLLUP
    /// ROLLUP(a, b, c) generates: (a,b,c), (a,b), (a), ()
    fn generate_rollup_sets(num_columns: usize) -> Vec<GroupingSet> {
        let mut sets = Vec::with_capacity(num_columns + 1);

        // From most specific to least specific (grand total)
        for active_count in (0..=num_columns).rev() {
            let mut active_columns = vec![false; num_columns];
            for item in active_columns.iter_mut().take(active_count) {
                *item = true;
            }
            sets.push(GroupingSet { active_columns });
        }

        sets
    }

    /// Generate grouping sets for CUBE
    /// CUBE(a, b) generates: (a,b), (a), (b), ()
    fn generate_cube_sets(num_columns: usize) -> Vec<GroupingSet> {
        let mut sets = Vec::with_capacity(1 << num_columns);

        // Generate all 2^n combinations
        for mask in (0..(1 << num_columns)).rev() {
            let mut active_columns = vec![false; num_columns];
            for (i, item) in active_columns.iter_mut().enumerate() {
                if mask & (1 << (num_columns - 1 - i)) != 0 {
                    *item = true;
                }
            }
            sets.push(GroupingSet { active_columns });
        }

        sets
    }

    /// Generate grouping sets from explicit GROUPING SETS clause
    /// GROUPING SETS ((a, b), (a), ()) generates exactly those three sets
    fn generate_explicit_grouping_sets(
        sets: &[Vec<Expression>],
        group_by_items: &[GroupByItem],
    ) -> Vec<GroupingSet> {
        let num_columns = group_by_items.len();
        let mut result = Vec::with_capacity(sets.len());

        let item_to_index: KeyMap<ExprKey, usize> = group_by_items
            .iter()
            .enumerate()
            .map(|(i, item)| (group_by_item_key(item), i))
            .collect();

        for set in sets {
            let mut active_columns = vec![false; num_columns];

            for expr in set {
                if let Some(&idx) = item_to_index.get(&ExprKey::of(expr)) {
                    active_columns[idx] = true;
                }
            }

            result.push(GroupingSet { active_columns });
        }

        result
    }

    /// The one group of `aggregations` over the rows of `input`, whose
    /// columns are `columns`, found by name through `held_map` when the
    /// statement holds one; the statement's `blocks` answer what the calls
    /// ask of each row
    pub(in crate::executor) fn global_row(
        &self,
        aggregations: &[SqlAggregateFunction],
        (columns, held_map): (&[String], Option<&StringMap<usize>>),
        ctx: &ExecutionContext,
        (blocks, held): (Option<&dyn SubqueryExecutor>, Option<&HeldFeed>),
        input: FeedInput<'_, impl RowSource>,
    ) -> Result<RowVec> {
        let built;
        let col_index_map = match held_map {
            Some(map) => map,
            None => {
                built = build_column_index_map(columns);
                &built
            }
        };
        let mut groups = GroupedAggregates::global(self.call_templates(aggregations)?);
        let feed = RowFeed::new(
            aggregations,
            &[],
            None,
            columns,
            col_index_map,
            ctx,
            (blocks, held),
        )?;
        feed.run_input(&mut groups, input, ctx, blocks)?;
        groups.into_rows()
    }
}
