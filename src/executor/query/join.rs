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

use crate::common::deadline::DeadlineSite;
use crate::common::names::eq_names;
use crate::common::CompactArc;
use crate::core::predicate::{kind, KeySide};
use crate::core::{DataType, Error, Result, Row, RowVec, Value, ValueSet};
use crate::executor::aggregation::{PartRun, RowSource};
use crate::executor::context::ExecutionContext;
use crate::executor::expression::{JoinFilter, RowFilter};
use crate::executor::hash_table::{computed_read, JoinHashTable};
use crate::executor::join_executor::{
    join_part_rows, JoinExecutor, JoinPath, JoinRows, JoinStream, LimitPlan, StatementRun,
    StreamingJoinRequest,
};
use crate::executor::operator::{Operator, QueryResultOperator};
use crate::executor::operators::hash_join::JoinType as OperatorJoinType;
use crate::executor::operators::index_nested_loop::{
    BatchIndexNestedLoopJoinOperator, IndexLookupStrategy, IndexNestedLoopJoinOperator,
    EQUALITY_CANDIDATE_CAP,
};
use crate::executor::operators::BloomFilterOperator;
use crate::executor::planned_join::{pick_index_join_side, JoinShape};
use crate::executor::prepared_join::{
    BuiltPrograms, JoinProgramKey, JoinSide, PreparedJoin, WhereSite,
};
use crate::executor::prepared_select::{Bound, JoinBlocks};
use crate::executor::query_cache::CompiledExecution;
use crate::executor::result::OrderLimitPath;
use crate::executor::row_count::{row_counts, rows_needed};
use crate::executor::utils::{
    add_table_qualifier, bare_name, column_kinds, combine_predicates_with_and,
    compute_join_projection, extract_base_column_name, extract_join_keys_and_residual,
    find_sole_column, flatten_and_predicates, get_table_alias_from_expr, index_join_residual,
    may_key_on_expressions, substitute_filter_column, takes_join_key,
};
use crate::executor::volatility::expression_volatility;
use crate::executor::Executor;
use crate::expr::compiler::{CompileContext, CompileError, ExprCompiler, Reference};
use crate::expr::program::SharedProgram;
use crate::expr::subquery::has_subqueries;
use crate::expr::vm::{ExprVM, SubqueryExecutor};
use crate::functions::{global_registry, Volatility};
use crate::optimizer::bloom::BloomFilterBuilder;
use crate::parser::ast::*;
use crate::parser::order_keys::{bind_order_key, OrderKey};
use crate::parser::reads::visit_column_refs;
use crate::parser::text::{dummy_token, qualified, split_qualified};
use crate::parser::token::{Position, Token, TokenType};
use crate::planner::join::LimitHash;
use crate::planner::QueryClassification;
use crate::storage::mvcc::version_store::LayoutToken;
use crate::storage::traits::result::ExecutorResult;
use crate::storage::traits::Engine;

use super::aliases::select_alias;
use super::grouped::FamilyParts;
use super::join_columns::{
    appended_merges, merged_columns, merged_side_rows, natural_join_condition, side_column,
    side_pairs,
};
use super::join_plan::{
    split_join_where, true_for_no_row, CteNames, ReductionPass, SemijoinReduction, SplitSide,
};
use super::join_read::{PreparedRows, PreparedSide, SideRead};
use super::layout::{ColumnSource, JoinOutput, LayoutSources, OutputLayout, SelectShape};
use super::semantic::CacheReadAhead;
use super::SelectResult;

/// A WHERE asked of joined rows, bound to what the statement's run holds
/// and bound again when a row reads a value it asks, so a value no row
/// reaches is never read
pub(super) struct JoinedWhere<'r, 'p> {
    filter: RowFilter,
    bound: Option<(Bound, &'r super::prepared_select::PreparedRunner<'p>)>,
    ctx: &'r ExecutionContext,
}

impl<'r, 'p> JoinedWhere<'r, 'p> {
    pub(super) fn new(
        program: SharedProgram,
        run: Option<&'r super::prepared_select::PreparedRunner<'p>>,
        ctx: &'r ExecutionContext,
    ) -> Self {
        let mut bound = run
            .filter(|_| program.has_subqueries())
            .map(|run| (run.bind(&program), run));
        let program = match bound.as_mut() {
            Some((bound, run)) => CompactArc::clone(run.current(bound)),
            None => program,
        };
        Self {
            filter: RowFilter::from_program(program).with_context(ctx),
            bound,
            ctx,
        }
    }

    pub(super) fn matches(
        &mut self,
        row: &Row,
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<bool> {
        let passed = self.filter.matches_checked_with(row, blocks)?;
        if let Some((bound, run)) = self.bound.as_mut()
            && run.rebound(bound)
        {
            let program = CompactArc::clone(run.current(bound));
            self.filter = RowFilter::from_program(program).with_context(self.ctx);
        }
        Ok(passed)
    }

    /// The run whose blocks the WHERE asks, when it holds a subquery
    fn asking(&self) -> Option<&'r super::prepared_select::PreparedRunner<'p>> {
        self.bound.as_ref().map(|(_, run)| *run)
    }
}

/// Whether `expr` gives its value for every row without an error: a column,
/// a literal, a parameter or a star, aliased or not
fn cannot_fail_value(expr: &Expression) -> bool {
    match expr {
        Expression::Aliased(aliased) => cannot_fail_value(&aliased.expression),
        Expression::Identifier(_)
        | Expression::QualifiedIdentifier(_)
        | Expression::Column(_)
        | Expression::IntegerLiteral(_)
        | Expression::FloatLiteral(_)
        | Expression::StringLiteral(_)
        | Expression::BooleanLiteral(_)
        | Expression::NullLiteral(_)
        | Expression::Parameter(_)
        | Expression::Star(_)
        | Expression::QualifiedStar(_) => true,
        _ => false,
    }
}

/// Whether every name in `expr`, at any depth the statement's name check
/// reaches, reads a column of `names`
fn names_bound(names: &CompileContext<'_>, expr: &Expression) -> bool {
    match names.reference(expr) {
        Some(reference) => matches!(reference, Reference::Column(_)),
        None => expr
            .try_for_each_child(&mut |child| names_bound(names, child).then_some(()).ok_or(()))
            .is_ok(),
    }
}

/// The values a NATURAL or USING join adds to each joined row: per full join
/// pair (left, right) its left value unless NULL, else its right one, then
/// the value at each place in `appended`
#[derive(Clone, Copy, Default)]
pub(super) struct MergedValues<'a> {
    pub(super) coalesced: &'a [(usize, usize)],
    pub(super) appended: &'a [usize],
}

impl MergedValues<'_> {
    pub(super) fn push_onto(&self, row: &mut Row) {
        for &(left, right) in self.coalesced {
            let value = match row.get(left) {
                Some(value) if !value.is_null() => value.clone(),
                _ => row.get(right).cloned().unwrap_or_else(Value::null_unknown),
            };
            row.push(value);
        }
        for &read in self.appended {
            let value = row.get(read).cloned().unwrap_or_else(Value::null_unknown);
            row.push(value);
        }
    }

    fn is_empty(&self) -> bool {
        self.coalesced.is_empty() && self.appended.is_empty()
    }
}

/// A join's rows as the join makes them, with the values `merged` adds,
/// those `where_` passes, asking its subqueries through `site`, read a part
/// at a time as an aggregation reads them, each charged against the deadline
pub(super) struct JoinedRows<'r, 'p> {
    stream: JoinStream<'r>,
    where_: Option<JoinedWhere<'r, 'p>>,
    site: Option<&'r dyn SubqueryExecutor>,
    ctx: &'r ExecutionContext,
    merged: MergedValues<'r>,
    row: Option<Row>,
    /// The run told the joined rows its WHERE asks, before its first ask
    counted: Option<&'r super::prepared_select::PreparedRunner<'p>>,
    /// The passed rows of the part read last, as `next_row` hands them out
    pending: Option<crate::core::row_vec::RowVecIter>,
    more: bool,
}

impl<'r, 'p> JoinedRows<'r, 'p> {
    pub(super) fn new(
        stream: JoinStream<'r>,
        (where_, site): (
            Option<JoinedWhere<'r, 'p>>,
            Option<&'r dyn SubqueryExecutor>,
        ),
        ctx: &'r ExecutionContext,
    ) -> Self {
        Self {
            stream,
            where_,
            site,
            ctx,
            merged: MergedValues::default(),
            row: None,
            counted: None,
            pending: None,
            more: true,
        }
    }

    fn merging(mut self, merged: MergedValues<'r>) -> Self {
        self.merged = merged;
        self
    }

    /// Tells the blocks its WHERE asks the joined rows before the first ask,
    /// as the gathered path does: their number when the join ends within a
    /// part, else none, which builds a keyed set rather than probing per row
    fn counting(mut self) -> Self {
        self.counted = self.where_.as_ref().and_then(JoinedWhere::asking);
        self
    }

    /// Into the empty `part`, the next part of joined rows the join fills,
    /// with the values `merged` adds, those the WHERE passes, each asked
    /// charged against the deadline; false once every row was made. The
    /// first part tells the counted run how many rows its WHERE asks
    fn fill_passed(&mut self, part: &mut RowVec) -> Result<bool> {
        let more = self.stream.fill(part, join_part_rows(), self.ctx)?;
        #[cfg(feature = "test-failpoints")]
        crate::executor::failpoints::join_part_held(part.len());
        if let Some(run) = self.counted.take() {
            run.ask_rows((!more).then_some(part.len()));
        }
        if !self.merged.is_empty() {
            for (_, row) in part.iter_mut() {
                self.merged.push_onto(row);
            }
        }
        if let Some(where_) = self.where_.as_mut() {
            let (ctx, site) = (self.ctx, self.site);
            let mut failed = None;
            part.retain(|(_, row)| {
                if failed.is_some() {
                    return false;
                }
                let asked = ctx.charge(DeadlineSite::JoinedRows, 1);
                asked
                    .and_then(|()| where_.matches(row, site))
                    .unwrap_or_else(|e| {
                        failed = Some(e);
                        false
                    })
            });
            if let Some(e) = failed {
                return Err(e);
            }
        }
        Ok(more)
    }
}

impl RowSource for JoinedRows<'_, '_> {
    fn next_row(&mut self) -> Result<Option<&Row>> {
        loop {
            if let Some((_, row)) = self.pending.as_mut().and_then(Iterator::next) {
                // The aggregation asks each row as it is handed out, so a
                // deadline passed while asking one stops the next
                self.ctx.charge(DeadlineSite::JoinedRows, 1)?;
                self.row = Some(row);
                return Ok(self.row.as_ref());
            }
            if !self.more {
                self.pending = None;
                return Ok(None);
            }
            let mut part = RowVec::new();
            self.more = self.fill_passed(&mut part)?;
            self.pending = Some(part.into_iter());
        }
    }

    fn held(mut self) -> Result<RowVec> {
        let mut rows = RowVec::new();
        let mut part = RowVec::new();
        loop {
            part.clear();
            let more = self.fill_passed(&mut part)?;
            rows.append(&mut part);
            if !more {
                return Ok(rows);
            }
        }
    }

    fn each_part(mut self, run: &mut PartRun<'_>) -> Result<()> {
        let mut part = RowVec::new();
        loop {
            part.clear();
            let more = self.fill_passed(&mut part)?;
            if !part.is_empty() {
                run(&part)?;
            }
            if !more {
                return Ok(());
            }
        }
    }
}

/// A later outer chunk continues the first only as a bounded fetch of the
/// same source in the same layout: a table function has no layout and
/// continues as itself, a table moved to another layout or name does not
pub(super) fn same_outer_source(
    outer: &Expression,
    first: Option<LayoutToken>,
    now: Option<LayoutToken>,
    bounded: bool,
) -> Result<()> {
    if bounded && now == first {
        return Ok(());
    }
    Err(Error::SchemaChanged {
        table: super::explain::extract_table_name(outer).unwrap_or_default(),
    })
}

/// The next left chunk of a GROUP BY + LIMIT join after `fetched` rows gave
/// `found` of the `want` groups: twice what the rate so far needs, from 32
/// rows up to three times those fetched
pub(super) fn next_left_chunk(fetched: usize, found: usize, want: usize) -> usize {
    let missing = want.saturating_sub(found);
    let estimate = match found {
        0 => usize::MAX,
        _ => ((missing as f64 * fetched as f64 / found as f64) * 2.0).ceil() as usize,
    };
    estimate.clamp(32, fetched.saturating_mul(3).max(32))
}

/// The left chunk a GROUP BY + LIMIT join reads: `cap` rows after the
/// `offset` the chunks before it read, the last of which was `boundary`
pub(super) struct LeftWindow {
    pub(super) offset: usize,
    pub(super) cap: usize,
    pub(super) boundary: Option<Row>,
}

#[derive(Clone, Copy, Default)]
pub(super) struct JoinReadMode {
    pub(super) apart: bool,
    pub(super) no_rows: bool,
    pub(super) zero_tvf_rows: bool,
}

fn has_join_tvf(expr: &Expression) -> bool {
    match expr {
        Expression::FunctionTableSource(_) => true,
        Expression::JoinSource(join) => has_join_tvf(&join.left) || has_join_tvf(&join.right),
        _ => false,
    }
}

impl Executor {
    /// Execute a JOIN source. A GROUP BY + LIMIT join reads its left side in
    /// chunks, each group from one left row: while the groups fall short of
    /// the ones the statement wants and a chunk came full, the next chunk is
    /// joined and its groups follow. Run `apart`, it and each join it holds
    /// keep both columns of a pair they merge
    pub(super) fn execute_join_source(
        &self,
        join_source: &JoinTableSource,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        classification: &std::sync::Arc<QueryClassification>,
        compiled: Option<&parking_lot::RwLock<CompiledExecution>>,
        mode: JoinReadMode,
    ) -> SelectResult {
        let reduction = std::cell::Cell::new(None);
        let mut window: Option<(LeftWindow, bool)> = None;
        // After a commit moved the chunks' boundary, under a snapshot that
        // keeps the rows
        let mut consistent_ctx = None;
        // The first chunk's columns, flag and shape, the groups so far and
        // the layout the chunks read the left table in
        type Head = (CompactArc<Vec<String>>, bool, Option<SelectShape>);
        let mut groups: Option<(Head, RowVec, Option<LayoutToken>)> = None;
        let mut fetched = 0usize;
        loop {
            let run_ctx = consistent_ctx.as_ref().unwrap_or(ctx);
            let sent = window.take();
            let asked = sent.as_ref().map_or(0, |(window, _)| window.cap);
            let output = self.execute_join_source_capped(
                join_source,
                stmt,
                run_ctx,
                classification,
                compiled,
                (sent, mode),
                &reduction,
            )?;
            let Some(pass) = reduction.take() else {
                return Ok(output);
            };
            if pass.moved {
                let all = fetched.saturating_add(asked);
                let in_transaction = self.active_transaction.lock().is_some();
                let cap = match in_transaction {
                    true => i64::MAX as usize,
                    false => {
                        let snapshot = self.new_statement_snapshot(
                            crate::core::IsolationLevel::SnapshotIsolation,
                            ctx.statement_view(),
                        )?;
                        consistent_ctx = Some(ctx.with_statement_snapshot(snapshot));
                        all.min(i64::MAX as usize)
                    }
                };
                let restart = LeftWindow {
                    offset: 0,
                    cap,
                    boundary: None,
                };
                window = Some((restart, consistent_ctx.is_some()));
                groups = None;
                fetched = 0;
                continue;
            }
            fetched = fetched.saturating_add(pass.read);
            let full = pass.bounded && pass.read == pass.cap;
            let (result, columns, flag, shape) = output;
            let (head, mut rows, token) = match groups.take() {
                // A first chunk that ends the read or gives enough groups is
                // the answer as it came
                None if !full || result.exact_len().is_some_and(|n| n >= pass.want) => {
                    return Ok((result, columns, flag, shape));
                }
                None => (
                    (columns, flag, shape),
                    Self::materialize_result(result, ctx.deadline_of_call())?,
                    pass.token,
                ),
                Some((head, mut rows, token)) => {
                    same_outer_source(&join_source.left, token, pass.token, true)?;
                    for (_, row) in Self::materialize_result(result, ctx.deadline_of_call())? {
                        rows.push((rows.len() as i64, row));
                    }
                    (head, rows, token)
                }
            };
            if !full || rows.len() >= pass.want {
                let (columns, flag, shape) = head;
                let result = ExecutorResult::with_arc_columns(CompactArc::clone(&columns), rows);
                return Ok((Box::new(result), columns, flag, shape));
            }
            let next = LeftWindow {
                offset: fetched,
                cap: next_left_chunk(fetched, rows.len(), pass.want).min(i64::MAX as usize),
                boundary: pass.last,
            };
            window = Some((next, consistent_ctx.is_some()));
            groups = Some((head, std::mem::take(&mut rows), token));
            #[cfg(feature = "test-failpoints")]
            crate::executor::failpoints::join_next_chunk();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_join_source_capped(
        &self,
        join_source: &JoinTableSource,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        classification: &std::sync::Arc<QueryClassification>,
        compiled: Option<&parking_lot::RwLock<CompiledExecution>>,
        (left_window, mode): (Option<(LeftWindow, bool)>, JoinReadMode),
        reduction: &std::cell::Cell<Option<ReductionPass>>,
    ) -> SelectResult {
        // classification is passed from caller to avoid redundant cache lookups
        let JoinReadMode { apart, no_rows, .. } = mode;

        // Get table aliases for filter pushdown
        let left_alias = get_table_alias_from_expr(&join_source.left);
        let right_alias = get_table_alias_from_expr(&join_source.right);

        // Determine join type early for filter pushdown decisions
        let join_type = join_source.join_type.to_uppercase();
        let left_schema = self.base_table_side_schema(&join_source.left, CteNames::Context(ctx));
        let right_schema = self.base_table_side_schema(&join_source.right, CteNames::Context(ctx));

        // The plan holds what the join compiles. A join whose ON and WHERE
        // subqueries the blocks run runs them so
        let on_subqueries = join_source.condition.as_deref().is_some_and(has_subqueries);
        let plan = compiled.and_then(|slot| self.prepared_join(slot, stmt, ctx));
        let block_sides = plan.as_ref().and_then(|plan| {
            plan.sides(|| self.join_side_schemas(join_source, ctx, true))
                .cloned()
        });
        let blocks_where = plan.as_ref().is_some_and(|plan| {
            plan.blocks_where(|| {
                self.join_blocks_family(
                    stmt,
                    join_source,
                    &join_type,
                    (left_alias.as_deref(), right_alias.as_deref()),
                    block_sides.as_ref(),
                )
                .is_ok()
            })
        });
        let on_condition: Option<&Expression> = join_source.condition.as_deref();
        let prepared = plan
            .as_deref()
            .filter(|_| (!classification.where_has_subqueries && !on_subqueries) || blocks_where);
        // The sides and the blocks read one snapshot, as correlated probes do
        let snapshot_ctx;
        let ctx = if blocks_where
            && ctx.statement_snapshot().is_none()
            && self.active_transaction.lock().is_none()
        {
            let snapshot =
                self.new_statement_snapshot(self.isolation_level(), ctx.statement_view())?;
            snapshot_ctx = ctx.with_statement_snapshot(snapshot);
            &snapshot_ctx
        } else {
            ctx
        };

        let where_for_join = stmt.where_clause.as_deref();
        // The WHERE split over the columns each side is read with, a joined
        // side's by its tables', as the plan holds it after its first run
        let held = plan.as_deref().and_then(PreparedJoin::held_filters);
        let fresh_split = held.is_none().then(|| {
            let sides = SplitSide::both(
                block_sides.as_ref(),
                [left_alias.as_deref(), right_alias.as_deref()],
                [left_schema.as_deref(), right_schema.as_deref()],
            );
            let (left, right, cross) = match where_for_join {
                Some(where_clause) => split_join_where(where_clause, sides, &join_type),
                None => (None, None, None),
            };
            [left, right, cross]
        });
        let unsplit = [None, None, None];
        let split = match held {
            Some(held) => &held.split,
            None => fresh_split.as_ref().unwrap_or(&unsplit),
        };
        // The statement's blocks, and the one run of them every site calls
        let blocks = match blocks_where {
            true => self.statement_blocks(
                prepared,
                stmt,
                (join_source, join_type.as_str()),
                split[2].as_ref(),
                [split[0].as_ref(), split[1].as_ref()],
                (left_alias.as_deref(), right_alias.as_deref()),
                block_sides.as_ref(),
                ctx,
            )?,
            false => None,
        };
        let where_split = split[0].is_some() || split[1].is_some();
        let built;
        let filters = match held {
            Some(held) => held,
            None => {
                let split = fresh_split.unwrap_or_default();
                let filters = Self::join_filters(split, blocks.as_deref(), join_source, &join_type);
                match plan.as_deref() {
                    Some(plan) => plan.hold_filters(filters),
                    None => {
                        built = filters;
                        &built
                    }
                }
            }
        };
        let [left_filter, right_filter] = &filters.sides;
        let [left_plain, right_plain] = &filters.plain;
        let cross_filter = &filters.cross;
        let on_condition = match &filters.on {
            Some(moved_on) => moved_on.as_ref(),
            None => on_condition,
        };
        // A side read as rows reads its conditions without a block; the
        // blocks ask those of its others that bind as it is read, and the
        // rest of the joined row with the WHERE's conditions on both sides
        let rows_sides = blocks
            .as_deref()
            .map_or([false; 2], |held| held.rows_sides());
        let joined = [&join_source.left, &join_source.right]
            .map(|side| matches!(**side, Expression::JoinSource(_)));
        // One the blocks read from its source asks them all
        let sourced = blocks
            .as_deref()
            .map_or([false; 2], |held| [0, 1].map(|i| held.side_sourced(i)));
        let reads_plain = [0, 1].map(|i| !joined[i] && rows_sides[i] && !sourced[i]);
        let side_plan = |side: usize| plan.as_deref().map(|plan| plan.side_plan(side));
        let bare_plan = |side: usize| plan.as_deref().map(|plan| plan.bare_side_plan(side));
        let blocks_run = match blocks.as_deref() {
            Some(blocks) => Some(self.join_runner(blocks, ctx)?.ok_or_else(|| {
                Error::internal("a table's columns changed while the statement prepared")
            })?),
            None => None,
        };
        let sites = match (blocks.as_deref(), blocks_run.as_ref()) {
            (Some(blocks), Some(run)) => StatementRun::sites(blocks, run),
            _ => None,
        };
        let statement_run = match (blocks.as_deref(), blocks_run.as_ref()) {
            (Some(blocks), Some(run)) => Some(StatementRun::new(blocks, run, sites.as_ref())),
            _ => None,
        };
        // A joined side whose merged pairs the blocks read apart has each pair
        // shown and named as the join's own, which only the standard path does
        let side_merged = blocks
            .as_deref()
            .is_some_and(|held| held.side_merges().next().is_some());
        // Run apart, the output shows both columns of each pair, as only the
        // standard path does; else one the blocks run reads every pair apart
        // and shows it merged
        let output_blocks = blocks.as_deref().filter(|_| !apart);
        let output_apart = !classification.has_aggregation
            && !classification.has_window_functions
            && output_blocks.is_some();
        let side_merged = side_merged && !output_apart;
        let zero_tvf_rows = cross_filter.is_none()
            && filters.on.is_none()
            && (mode.zero_tvf_rows
                || (stmt.limit.is_some()
                    && !classification.has_aggregation
                    && !classification.has_group_by
                    && !classification.has_window_functions
                    && !classification.has_distinct
                    && !classification.has_distinct_on
                    && row_counts(stmt, ctx).is_ok_and(|counts| counts.limit == Some(0))))
            && (has_join_tvf(&join_source.left) || has_join_tvf(&join_source.right));
        let left_read = SideRead {
            filter: match (sourced[0], reads_plain[0]) {
                (true, _) => None,
                (false, true) => left_plain.as_ref(),
                (false, false) => left_filter.as_ref(),
            },
            run: statement_run.map(|run| (run, 0)),
            plan: side_plan(0),
            bare: bare_plan(0),
            apart,
            zero_tvf_rows,
            read_ahead: CacheReadAhead::Off,
        };
        let right_read = SideRead {
            filter: match (sourced[1], reads_plain[1]) {
                (true, _) => None,
                (false, true) => right_plain.as_ref(),
                (false, false) => right_filter.as_ref(),
            },
            run: statement_run.map(|run| (run, 1)),
            plan: side_plan(1),
            bare: bare_plan(1),
            apart,
            zero_tvf_rows,
            read_ahead: CacheReadAhead::Off,
        };
        let where_blocks = statement_run.and_then(|run| run.site(false));
        let pair_blocks = statement_run.and_then(|run| run.site(true));
        // The result a held output builds, its blocks told how many rows ask
        let output_result = |output: &JoinOutput, rows: RowVec, applied: bool| {
            if let Some(run) = &blocks_run {
                run.ask_rows(Some(rows.len()));
            }
            Self::join_output_result(output, rows, applied, ctx, blocks_run.as_ref())
        };
        // A WHERE that keeps no row joins no rows whatever the join type; the
        // sides run with no rows only to name their columns
        let never = no_rows
            || where_for_join
                .as_ref()
                .filter(|_| !classification.where_has_subqueries)
                .is_some_and(|w| true_for_no_row(w, ctx, global_registry()));

        let shape = JoinShape {
            stmt,
            classification,
            join: join_source,
            condition: on_condition,
            join_type: &join_type,
            aliases: [left_alias.as_deref(), right_alias.as_deref()],
            filters: [left_filter.as_ref(), right_filter.as_ref()],
            cross_filter: cross_filter.as_ref(),
            rows_sides,
            blocks: statement_run.is_some(),
            ctes: CteNames::Context(ctx),
            sides: block_sides.as_ref(),
        };
        let planned;
        let join_plan = match prepared {
            Some(prepared) => prepared.join_plan(|| self.plan_join(&shape))?,
            None => {
                planned = self.plan_join(&shape)?;
                &planned
            }
        };
        // A GROUP BY + LIMIT reads the left side in a chunk, then the right
        // side narrowed by its keys
        let semijoin_limit = join_plan
            .reduction
            .as_ref()
            .and_then(|keys| Self::semijoin_reduction(stmt, &join_type, keys, Some(ctx)));

        let (left_rows, left_columns, right_rows, right_columns) = if never {
            // Not every side honours the filter or the limit, so its rows are
            // dropped and only its columns kept. The filter reads no column,
            // as a side knows only its own
            let none = Expression::BooleanLiteral(BooleanLiteral {
                token: dummy_token("FALSE", TokenType::Keyword),
                value: false,
            });
            // Each read as the blocks check it, without the side's own filter
            let columns_of = |expr: &Expression, side: SideRead<'_>| {
                let side = SideRead {
                    filter: None,
                    zero_tvf_rows: false,
                    ..side
                };
                self.read_join_side(expr, ctx, side, Some(&none), Some(0), 0)
                    .map(|(_, columns, _, _)| columns)
            };
            let (left_cols, right_cols) = match (statement_run, block_sides.as_ref()) {
                (Some(run), Some(sides)) => {
                    let reads = [
                        (&join_source.left, left_read),
                        (&join_source.right, right_read),
                    ];
                    for (i, (entry, side)) in reads.into_iter().enumerate() {
                        match (rows_sides[i], &**entry) {
                            // A table side still has the columns they were prepared over
                            (false, Expression::TableSource(ts)) => {
                                let schema = self.engine.get_table_schema(&ts.name.value_lower)?;
                                run.blocks.side_fits(i, &schema)?;
                            }
                            // Any other is read as the general path reads it, none of
                            // its conditions asked: a derived table to its last row
                            _ => {
                                let name = get_table_alias_from_expr(entry).unwrap_or_default();
                                let read = self.join_side_source_rows(
                                    run.blocks,
                                    i,
                                    (name.as_str(), ctx),
                                    (Some(0), 0),
                                    Some(&none),
                                )?;
                                if read.is_none() {
                                    let side = SideRead {
                                        filter: None,
                                        run: None,
                                        apart: side.apart || rows_sides[i],
                                        zero_tvf_rows: false,
                                        ..side
                                    };
                                    let rows =
                                        self.read_pruned_join_side(entry, ctx, side, &none)?;
                                    run.blocks.rows_fit(i, &name, rows.columns())?;
                                    if let Expression::SubquerySource(_) = &**entry {
                                        Self::materialize_result(rows, ctx.deadline_of_call())?;
                                    }
                                }
                            }
                        }
                    }
                    // Errors keep the qualifiers that the pushed filters strip.
                    if let Some(where_clause) = where_for_join {
                        run.blocks
                            .bind_joined(where_clause, &|id| select_alias(stmt, id))?;
                    }
                    let names = |side: &JoinSide| -> Vec<String> { side.column_texts().collect() };
                    (names(&sides[0]), names(&sides[1]))
                }
                _ => {
                    let left_cols = columns_of(&join_source.left, left_read)?;
                    let right_cols = columns_of(&join_source.right, right_read)?;
                    if let Some(where_clause) = &where_for_join {
                        let joined: Vec<String> =
                            left_cols.iter().chain(&right_cols).cloned().collect();
                        Self::bind_empty_where(stmt, where_clause, &joined)?;
                    }
                    (left_cols, right_cols)
                }
            };
            (
                CompactArc::new(Vec::new()),
                left_cols,
                CompactArc::new(Vec::new()),
                right_cols,
            )
        } else if let Some(plan) = semijoin_limit {
            // A later chunk goes on with the reduction an earlier one took
            let grouped_probe = join_plan.probes[0]
                .as_ref()
                .filter(|_| join_plan.grouped_index && left_window.is_none());
            if let Some(probe) = grouped_probe
                && let Some(result) = self.try_grouped_index_join(
                    stmt,
                    ctx,
                    join_source,
                    &join_type,
                    right_alias.as_deref(),
                    left_read,
                    right_filter.as_ref(),
                    cross_filter.as_ref(),
                    prepared,
                    (&plan, probe),
                )?
            {
                return Ok(result);
            }
            // Semi-join reduction for INNER/LEFT JOIN + GROUP BY: fetch the left
            // side with the limit, then the right side through an IN filter on
            // the join key (uses the index)
            let SemijoinReduction {
                cap,
                want,
                left_key_col,
                right_key_col,
                ..
            } = plan;
            let (window, consistent) = left_window.unwrap_or((
                LeftWindow {
                    offset: 0,
                    cap,
                    boundary: None,
                },
                false,
            ));
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::executor::failpoints::join_side_ran();
            let Some((left_result, left_cols, left_bounded, left_token)) =
                self.left_chunk(&join_source.left, ctx, left_read, &window, consistent)?
            else {
                reduction.set(Some(ReductionPass::moved()));
                let none = ExecutorResult::new(Vec::new(), RowVec::new());
                return Ok((Box::new(none), CompactArc::new(Vec::new()), false, None));
            };
            // A read after its boundary row goes on from where it stands
            let left_rows = match window.offset {
                0 => Self::materialize_result_arc(left_result, ctx.deadline_of_call())?,
                _ => CompactArc::new(
                    Self::materialize_result(left_result, ctx.deadline_of_call())?
                        .into_iter()
                        .map(|(_, row)| row)
                        .collect(),
                ),
            };
            let left_key_idx = find_sole_column(&left_key_col, &left_cols);
            let join_key_values: Vec<Value> = if let Some(idx) = left_key_idx {
                left_rows
                    .iter()
                    .filter_map(|row| row.get(idx).cloned())
                    .filter(|v| !v.is_null())
                    .collect()
            } else {
                Vec::new()
            };
            let keys_in = match join_key_values.is_empty() {
                true => None,
                false => self.build_in_filter_expression(&right_key_col, &join_key_values),
            };
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::executor::failpoints::join_side_ran();
            let right_read = SideRead {
                read_ahead: CacheReadAhead::Whole,
                ..right_read
            };
            let (right_result, right_cols, _, _) = self.read_join_side(
                &join_source.right,
                ctx,
                right_read,
                keys_in.as_ref(),
                None,
                0,
            )?;
            let right_rows = Self::materialize_result_arc(right_result, ctx.deadline_of_call())?;
            reduction.set(Some(ReductionPass {
                cap: window.cap,
                read: left_rows.len(),
                bounded: left_bounded,
                last: left_rows.last().cloned(),
                token: left_token,
                want,
                moved: false,
            }));
            (left_rows, left_cols, right_rows, right_cols)
        } else {
            // Check if we can use Index Nested Loop Join
            // This optimization avoids materializing the right side entirely.
            // The join is chosen alike whatever reads its rows: an aggregate
            // or a window takes the index join's rows as it takes the hash join's
            let pushed_limit = self.pushed_join_limit(stmt, Some(ctx), classification, &join_type);
            // An INNER join without a limit narrows its inner side by a table's
            // candidates only for an outer side found small once it runs
            let small_outer = pushed_limit.is_none() && join_type == "INNER";
            let picked = {
                let left_is_table = left_schema.is_some();
                let right_is_table = right_schema.is_some();
                // The probe a side offers, when this run takes it
                let probe = |side: usize, outer_materialized: bool| {
                    join_plan.probes[side].as_ref().and_then(|probe| {
                        let bounded = pushed_limit.is_some();
                        self.probe_strategy(probe, bounded, small_outer, outer_materialized)
                    })
                };
                pick_index_join_side(
                    &join_type,
                    right_is_table,
                    right_filter.is_some(),
                    left_filter.is_some(),
                    probe(0, !left_is_table),
                    || probe(1, !right_is_table),
                    || {
                        let sides = [&*join_source.left, &*join_source.right];
                        let filters = [left_filter.as_ref(), right_filter.as_ref()];
                        let shares =
                            self.join_side_shares(plan.as_deref(), sides, filters, ctx.params());
                        self.right_small_beside(sides, shares)
                    },
                    |(_, strategy, _, _)| matches!(strategy, IndexLookupStrategy::PrimaryKey),
                )
            };
            // A swapped join reads the right side as its outer, with its filter
            let (index_nl_info, nl_right_filter, swapped) = match picked {
                Some((info, true)) => (Some(info), left_filter.clone(), true),
                picked => (picked.map(|(info, _)| info), right_filter.clone(), false),
            };

            // A join the inner table stops answering leaves through the label
            // to the hash join below, with the side it ran and its context
            let mut prepared_side: Option<PreparedSide> = None;
            let mut prepared_ctx: Option<ExecutionContext> = None;
            // The small outer's keys the inner side's read is narrowed by
            let mut inner_keys: Option<Expression> = None;
            'index_nl: {
                let Some((table_name, lookup_strategy, inner_col, outer_col)) = index_nl_info
                else {
                    break 'index_nl;
                };
                let small_outer = small_outer
                    && matches!(lookup_strategy, IndexLookupStrategy::TableEquality { .. });
                // Index Nested Loop path: stream outer side for early termination
                // When swapped, execute right side as outer (with original right filter, now in outer_read)
                let outer_expr = if swapped {
                    &join_source.right
                } else {
                    &join_source.left
                };

                // JOIN KEY EQUIVALENCE OPTIMIZATION:
                // When right filter references the inner join key column, we can push an
                // equivalent filter to the outer side. This dramatically reduces iterations.
                //
                // Example: SELECT * FROM users u JOIN orders o ON u.id = o.user_id WHERE o.user_id IN (1,2,3)
                //
                // Without optimization: Scan ALL 10000 users, lookup orders for each, filter by user_id
                // With optimization: Scan only users with id IN (1,2,3), then lookup their orders
                //
                // The join condition u.id = o.user_id means:
                //   Filter "o.user_id IN (1,2,3)" is equivalent to "u.id IN (1,2,3)" for join results
                // A small outer keeps the filter the standard join gives it
                // The equivalence holds only for two keys of one type or both
                // numbers: a comparison reads a constant against each by its own type
                let same_family = || {
                    let column_type = |expr: &Expression, column: &str| {
                        let name = bare_name(column);
                        self.base_table_side_schema(expr, CteNames::Context(ctx))
                            .and_then(|schema| schema.get_column_type(name))
                    };
                    let inner_expr = if swapped {
                        &join_source.left
                    } else {
                        &join_source.right
                    };
                    match (
                        column_type(inner_expr, &inner_col),
                        column_type(outer_expr, &outer_col),
                    ) {
                        (Some(inner), Some(outer)) => {
                            inner == outer || (inner.is_numeric() && outer.is_numeric())
                        }
                        _ => false,
                    }
                };
                // The inner filter's conjuncts a subquery holds stay with the
                // blocks that read them on their own side
                let transferable = nl_right_filter.as_ref().and_then(|right_f| {
                    combine_predicates_with_and(
                        flatten_and_predicates(right_f)
                            .into_iter()
                            .filter(|pred| !has_subqueries(pred))
                            .collect(),
                    )
                });
                let outer_extra = if small_outer {
                    None
                } else if let Some(ref right_f) = transferable {
                    // Only a filter whose one column is the inner key holds on the outer key
                    let key = extract_base_column_name(&inner_col);
                    let (mut refs, mut is_key) = (0, false);
                    let read = visit_column_refs(right_f, &mut |column| {
                        refs += 1;
                        is_key = match column {
                            Expression::Identifier(id) => id.value_lower == key.as_str(),
                            Expression::QualifiedIdentifier(q) => {
                                q.name.value_lower == key.as_str()
                            }
                            _ => false,
                        };
                    });
                    let key_alone = read && refs == 1 && is_key;
                    if key_alone && same_family() {
                        // Create equivalent filter for outer side by substituting the column
                        substitute_filter_column(right_f, &inner_col, &outer_col)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let outer_read = if swapped { right_read } else { left_read };

                // The limit the join is bounded by, decided with the strategy
                let join_limit = pushed_limit;

                // The outer side is fetched in chunks: the first one is the limit
                // plus an eighth of slack, so the odd outer row without a match
                // needs no second fetch, and the join below fetches more when it
                // stops short. Only a plain table takes the limit and can be
                // fetched again from an offset; the fetch says whether it did.
                // One snapshot serves every outer fetch and the inner probes
                // Read committed is the cheap default; snapshot isolation costs
                // about two microseconds per join, so it is taken only when a
                // continuation finds that a commit moved rows under it
                let mut snapshot = match ctx.statement_snapshot() {
                    Some(snapshot) => snapshot.clone(),
                    None => {
                        self.new_statement_snapshot(self.isolation_level(), ctx.statement_view())?
                    }
                };
                let mut ctx_join = ctx.with_statement_snapshot(snapshot.clone());
                if small_outer {
                    #[cfg(any(test, feature = "test-failpoints"))]
                    crate::executor::failpoints::join_side_ran();
                    let (result, columns, _, _) =
                        self.read_join_side(outer_expr, &ctx_join, outer_read, None, None, 0)?;
                    // A small outer's keys narrow the inner side to the rows
                    // its candidates name; the standard join runs either way
                    let rows = match PreparedRows::read_small(result)? {
                        PreparedRows::Shared(rows) => {
                            let inner_alias = if swapped {
                                left_alias.as_deref().unwrap_or(&table_name)
                            } else {
                                right_alias.as_deref().unwrap_or(&table_name)
                            };
                            let inner_schema = if swapped {
                                left_schema.as_deref()
                            } else {
                                right_schema.as_deref()
                            };
                            let inner_type = |column: &str| {
                                inner_schema.and_then(|s| s.get_column_type(bare_name(column)))
                            };
                            // A literal list for the IN list path: integer keys narrow
                            // any column, others only one of their own type, NaN none
                            let mut members_of = |(inner_col, outer_col): &(String, String)| {
                                let idx = find_sole_column(outer_col, &columns)?;
                                let inner_type = inner_type(inner_col);
                                let mut seen = ValueSet::default();
                                let mut keys = Vec::new();
                                for key in rows.iter().filter_map(|row| row.get(idx)) {
                                    let narrows = match key {
                                        Value::Null(_) => continue,
                                        Value::Integer(_) => true,
                                        Value::Text(_) => inner_type == Some(DataType::Text),
                                        Value::Float(f) => {
                                            !f.is_nan() && inner_type == Some(DataType::Float)
                                        }
                                        Value::Timestamp(_) => {
                                            inner_type == Some(DataType::Timestamp)
                                        }
                                        _ => false,
                                    };
                                    if !narrows {
                                        return None;
                                    }
                                    if seen.insert(key.clone()) {
                                        keys.push(key.clone());
                                    }
                                }
                                Self::in_list_expression(side_column(inner_alias, inner_col), &keys)
                            };
                            // Each key pair of the ON narrows by its own list; a
                            // pair whose keys narrow nothing leaves the others
                            let probe = join_plan.probes[usize::from(swapped)].as_ref();
                            let pairs = probe.map(|probe| &probe.keys[..]).unwrap_or_default();
                            let mut members: Vec<Expression> =
                                pairs.iter().filter_map(&mut members_of).collect();
                            // The rows an index over the pairs' columns names for
                            // the outer keys go first, read by their keys
                            let named = self.tuple_members(
                                (&snapshot, ctx),
                                &table_name,
                                inner_alias,
                                pairs,
                                &rows,
                                &columns,
                            )?;
                            if let Some(named) = named {
                                members.insert(0, named);
                            }
                            if let Some(members) = combine_predicates_with_and(members) {
                                inner_keys = Some(members);
                                #[cfg(any(test, feature = "test-failpoints"))]
                                crate::executor::failpoints::small_outer_joined();
                            }
                            PreparedRows::Shared(rows)
                        }
                        rows => rows,
                    };
                    prepared_side = Some(PreparedSide {
                        rows,
                        columns,
                        is_right: swapped,
                    });
                    prepared_ctx = Some(ctx_join);
                    break 'index_nl;
                }
                // The inner table opens before the outer side is read, so one
                // whose index is no longer the planned one joins by hash with
                // nothing read twice
                #[cfg(feature = "test-failpoints")]
                if statement_run.is_some() {
                    crate::executor::failpoints::join_side_opening();
                }
                let Some(inner_table) = self.index_join_inner(
                    &snapshot,
                    ctx,
                    &table_name,
                    &lookup_strategy,
                    &inner_col,
                    None,
                )?
                else {
                    break 'index_nl;
                };
                // An explicit transaction reads through its own transaction, whose
                // isolation may let a commit move rows between two fetches, so
                // the outer side is fetched whole there
                let in_explicit_transaction = self.active_transaction.lock().is_some();
                let mut outer_limit = if in_explicit_transaction {
                    None
                } else {
                    join_limit.map(|l| {
                        let l = l as usize;
                        l.saturating_add(l / 16).max(100)
                    })
                };

                // Execute outer side with limit optimization for true early
                // termination; without a limit the join below collects every
                // joined row, reading the outer side whole. The blocks are
                // asked the outer side's rows, which a read in steps only bounds
                let outer_read = SideRead {
                    read_ahead: match (outer_limit, &blocks_run) {
                        (Some(_), None) => CacheReadAhead::FirstRows,
                        _ => CacheReadAhead::for_consumer(join_limit.is_none()),
                    },
                    ..outer_read
                };
                #[cfg(any(test, feature = "test-failpoints"))]
                crate::executor::failpoints::join_side_ran();
                let (outer_result, outer_cols, outer_bounded, outer_token) = self.read_join_side(
                    outer_expr,
                    &ctx_join,
                    outer_read,
                    outer_extra.as_ref(),
                    outer_limit,
                    0,
                )?;
                if !outer_bounded {
                    outer_limit = None;
                }

                // The outer key's column; a name more than one column could
                // mean leaves the join to the hash join below
                let outer_key_idx = find_sole_column(&outer_col, &outer_cols);

                if let Some(outer_idx) = outer_key_idx {
                    let inner_token = inner_table.layout_token();
                    let inner_schema = inner_table.schema();
                    if let Some(run) = statement_run {
                        run.blocks
                            .side_fits(usize::from(!swapped), &inner_table.schema_arc())?;
                    }
                    // The WHERE's conditions on the inner table, fetched through
                    // when its scan takes them whole, else asked with the residual
                    let inner_taken = match statement_run {
                        Some(run) => self.join_side_filter(
                            run.blocks,
                            run.run,
                            usize::from(!swapped),
                            &*inner_table,
                            &ctx_join,
                        )?,
                        None => None,
                    };
                    let taken = inner_taken.is_some();
                    #[cfg(feature = "test-failpoints")]
                    if taken {
                        crate::executor::failpoints::inner_fetch_filtered();
                    }

                    // Build inner columns list (qualified)
                    // When swapped, inner table alias is the original left alias
                    let inner_alias = if swapped {
                        left_alias.as_deref().unwrap_or(&table_name)
                    } else {
                        right_alias.as_deref().unwrap_or(&table_name)
                    };
                    let inner_cols: Vec<String> = inner_schema
                        .columns
                        .iter()
                        .map(|col| qualified(inner_alias, &col.name))
                        .collect();

                    // Joined rows read the sides in the statement's order
                    let (left_cols, right_cols) = if swapped {
                        (&inner_cols, &outer_cols)
                    } else {
                        (&outer_cols, &inner_cols)
                    };
                    let all_columns = {
                        let mut all = left_cols.clone();
                        all.extend(right_cols.iter().cloned());
                        all
                    };

                    // The probe answers one equality out of the ON clause, so
                    // the whole clause is asked of each pair it returns, next
                    // to the filter the WHERE put on the inner table. The
                    // operator asks it where the pair is formed, so a pair it
                    // turns away leaves an outer row still unmatched. The
                    // filter is built per pass since the operator owns it
                    // The inner key column, checked on each fetched row in
                    // place of the equality the residual filter leaves out
                    let inner_key_idx = inner_cols
                        .iter()
                        .position(|c| eq_names(bare_name(c), &inner_col));
                    #[cfg(feature = "test-failpoints")]
                    crate::executor::failpoints::join_inner_opened();
                    // The program is held with the plan, by the key equality
                    // it leaves out and the columns it reads
                    let compile_residual = || -> Result<BuiltPrograms> {
                        // With the statement's blocks, the clauses they
                        // rewrote, over the scope's names for each side
                        let (on, outer_names, inner_names, inner_filter) = match blocks.as_deref() {
                            Some(blocks) => {
                                let (outer, inner) = match swapped {
                                    true => (&blocks.right, &blocks.left),
                                    false => (&blocks.left, &blocks.right),
                                };
                                let inner_filter = match taken {
                                    true => None,
                                    false => blocks.sides[usize::from(!swapped)].clone(),
                                };
                                (blocks.on.as_ref(), outer, inner, inner_filter)
                            }
                            None => (
                                on_condition,
                                &outer_cols,
                                &inner_cols,
                                nl_right_filter
                                    .as_ref()
                                    .map(|rf| add_table_qualifier(rf, inner_alias)),
                            ),
                        };
                        // The equality the probe answers is left out, so
                        // only the rest of the clause is asked of each pair
                        let rest = on.and_then(|on| match swapped {
                            true => index_join_residual(
                                on,
                                inner_names,
                                outer_names,
                                (inner_key_idx, Some(outer_idx)),
                            ),
                            false => index_join_residual(
                                on,
                                outer_names,
                                inner_names,
                                (Some(outer_idx), inner_key_idx),
                            ),
                        });
                        let combined = match (rest, inner_filter) {
                            (Some(on), Some(f)) => Some(Expression::Infix(InfixExpression::new(
                                Token::new(TokenType::Operator, "AND", Position::default()),
                                Box::new(on),
                                "AND".to_string(),
                                Box::new(f),
                            ))),
                            (Some(on), None) => Some(on),
                            (None, Some(f)) => Some(f),
                            (None, None) => None,
                        };
                        combined
                            .map(|expr| match blocks.as_deref() {
                                Some(blocks) => blocks.compile(&expr, true, global_registry()),
                                None => super::aggregation::compile_over_pair(
                                    &expr, left_cols, right_cols,
                                ),
                            })
                            .into_iter()
                            .collect()
                    };
                    let build_residual_filter = || -> Result<Option<JoinFilter>> {
                        let read = |programs: &[SharedProgram]| {
                            programs.first().map(|p| {
                                JoinFilter::from_program(CompactArc::clone(p)).with_context(ctx)
                            })
                        };
                        Ok(match &prepared {
                            Some(prepared) => prepared.programs(
                                |held| {
                                    matches!(held, JoinProgramKey::IndexResidual {
                                        swapped: s, outer_col: oc, inner_col: ic,
                                        outer_cols: ocs, inner_cols: ics, inner_taken: t,
                                    } if *s == swapped && *oc == outer_col && *ic == inner_col
                                        && *ocs == outer_cols && *ics == inner_cols && *t == taken)
                                },
                                || JoinProgramKey::IndexResidual {
                                    swapped,
                                    outer_col: outer_col.clone(),
                                    inner_col: inner_col.clone(),
                                    outer_cols: outer_cols.clone(),
                                    inner_cols: inner_cols.clone(),
                                    inner_taken: taken,
                                },
                                compile_residual,
                                read,
                            )?,
                            None => read(&compile_residual()?),
                        })
                    };

                    // Execute Index Nested Loop Join using operators
                    // Use batch version for NO LIMIT (reduces lock overhead from O(N) to O(1))
                    // Use streaming version for LIMIT queries (supports early termination)

                    let op_join_type = OperatorJoinType::parse(&join_type);

                    // Try to push projection into the join operator for ~2.3x speedup
                    // Eligibility: no cross filter, no ORDER BY, DISTINCT ON keys
                    // the projection carries, no aggregation/window, simple
                    // column references only
                    // Note: JoinProjection uses ColumnSource enum to preserve SELECT column order
                    // regardless of whether the join was swapped (outer/inner assignment)
                    let projection_pushdown = if cross_filter.is_none()
                        && stmt.order_by.is_empty()
                        && !classification.has_aggregation
                        && !classification.has_window_functions
                    {
                        compute_join_projection(&stmt.columns, &outer_cols, &inner_cols)
                    } else {
                        None
                    };
                    // Where each projected column comes from in the joined
                    // row, for DISTINCT ON to read the projected rows by
                    let pushdown_sources: Option<LayoutSources> = projection_pushdown
                        .as_ref()
                        .filter(|_| !stmt.distinct_on.is_empty())
                        .map(|proj| {
                            use crate::executor::operators::index_nested_loop::ColumnSource as Side;
                            proj.columns
                                .iter()
                                .enumerate()
                                .map(|(item, side)| ColumnSource {
                                    item: Some(item),
                                    input: Some(match (*side, swapped) {
                                        (Side::Outer(idx), false) | (Side::Inner(idx), true) => idx,
                                        (Side::Outer(idx), true) => inner_cols.len() + idx,
                                        (Side::Inner(idx), false) => outer_cols.len() + idx,
                                    }),
                                })
                                .collect()
                        });
                    let projection_pushdown = projection_pushdown.filter(|_| {
                        pushdown_sources.as_ref().is_none_or(|sources| {
                            stmt.distinct_on
                                .iter()
                                .all(|key| match bind_order_key(key, stmt) {
                                    OrderKey::Ordinal(_) => true,
                                    key => OutputLayout::position_over(sources, &all_columns, &key)
                                        .is_some(),
                                })
                        })
                    });

                    // A cross-table WHERE filter counts toward LIMIT, so it is
                    // applied per joined row rather than after collection
                    let mut cross_row_filter = match cross_filter {
                        Some(cross) => Some(JoinedWhere::new(
                            self.join_where(
                                prepared,
                                WhereSite::IndexJoin,
                                stmt,
                                cross,
                                &all_columns,
                                blocks.as_deref(),
                            )?,
                            blocks_run.as_ref(),
                            ctx,
                        )),
                        None => None,
                    };
                    if let Some(run) = &blocks_run {
                        run.ask_rows(outer_result.estimated_count());
                    }
                    // An aggregate reads the joined rows in parts as the join
                    // makes them, under the general path's conditions; the
                    // blocks were told the rows they ask before the join
                    let parts_shape = classification.has_aggregation && !(side_merged && !apart);
                    let family = match parts_shape {
                        true => match self.parts_family(
                            plan.as_deref(),
                            (stmt, classification),
                            ctx,
                            &all_columns,
                            (left_cols.len(), blocks.as_deref(), side_merged),
                        )? {
                            // A merge here keeps the gathered path
                            FamilyParts::Blocks(_, Some(_)) => FamilyParts::Gathered,
                            family => family,
                        },
                        false => FamilyParts::Gathered,
                    };
                    let in_parts = parts_shape && family.in_parts();
                    let family = family.held().0;
                    let mut result_rows = RowVec::new();
                    // Whether the join kept the rows its ORDER BY's top-N holds
                    let mut joined_top = false;
                    // A primary key join without a limit fetches its rows in one
                    // batch; an index lookup streams, which costs less than the
                    // batch's key maps for it
                    let batch = join_limit.is_none()
                        && matches!(lookup_strategy, IndexLookupStrategy::PrimaryKey);
                    if !batch {
                        // Streaming INL for early termination with LIMIT. When the
                        // joined rows stop short of the limit and the outer chunk
                        // was full, the next pass continues with the outer rows
                        // after the chunk, sized from the match rate so far
                        let mut outer_result = outer_result;
                        let mut inner_table = Some(inner_table);
                        let mut fetched = 0usize;
                        let mut consistent = false;
                        loop {
                            let outer_op: Box<dyn Operator> =
                                Box::new(QueryResultOperator::new(outer_result, outer_cols.len()));
                            let table = match inner_table.take() {
                                Some(table) => table,
                                None => match self.index_join_inner(
                                    &snapshot,
                                    ctx,
                                    &table_name,
                                    &lookup_strategy,
                                    &inner_col,
                                    Some(inner_token),
                                )? {
                                    Some(table) => table,
                                    // The rows joined so far are dropped too
                                    None => break 'index_nl,
                                },
                            };
                            JoinPath::IndexNestedLoop.taken();
                            let mut op = IndexNestedLoopJoinOperator::new(
                                outer_op,
                                table,
                                inner_cols.len(),
                                op_join_type,
                                outer_idx,
                                lookup_strategy.clone(),
                                build_residual_filter()?,
                            )
                            .with_inner_key(inner_key_idx)
                            .with_blocks(pair_blocks)
                            .with_deadline(ctx.deadline_of_call());
                            if let Some(Some(filter)) = &inner_taken {
                                op = op.with_inner_filter(filter.clone_box());
                            }
                            if swapped {
                                op = op.with_outer_on_right();
                            }
                            // A swap is chosen by estimates; a probe past the
                            // cap a join without a limit fills shows one wrong
                            let keeps_outer = swapped && join_limit.is_none();
                            if keeps_outer {
                                op = op.with_probe_cap(EQUALITY_CANDIDATE_CAP);
                            }
                            if let Some(ref proj) = projection_pushdown {
                                op = op.with_projection(proj.columns.clone());
                            }
                            // With no limit, no probe cap and the inner key known,
                            // the join never falls back, so no row read is undone
                            if in_parts
                                && join_limit.is_none()
                                && !keeps_outer
                                && inner_key_idx.is_some()
                            {
                                let stream = JoinStream::of_index(op)?;
                                let where_ = (cross_row_filter, where_blocks);
                                let source = JoinedRows::new(stream, where_, ctx);
                                return self.aggregate_joined(
                                    plan.as_deref(),
                                    stmt,
                                    ctx,
                                    source,
                                    &all_columns,
                                    (classification, family),
                                );
                            }
                            Self::collect_join_rows(
                                &mut op,
                                join_limit,
                                cross_row_filter.as_mut(),
                                where_blocks,
                                &mut result_rows,
                            )?;
                            // A probe the inner table could not answer: the rows
                            // joined so far are dropped, and the whole join runs
                            // once more on the hash path
                            if op.needs_fallback() {
                                // A join that kept its outer rows hands them on, so
                                // its outer side is read once
                                if keeps_outer {
                                    let rows = op.take_outer_rows();
                                    drop(op);
                                    prepared_side = Some(PreparedSide {
                                        rows: PreparedRows::Shared(CompactArc::new(rows)),
                                        columns: outer_cols.clone(),
                                        is_right: swapped,
                                    });
                                    prepared_ctx = Some(ctx_join.clone());
                                }
                                break 'index_nl;
                            }
                            let lim = join_limit.unwrap_or(0) as usize;
                            let cap = match outer_limit {
                                Some(cap) if op.outer_rows_seen() == cap => cap,
                                _ => break,
                            };
                            if result_rows.len() >= lim {
                                break;
                            }
                            let boundary = op.last_outer_row().cloned();
                            fetched = fetched.saturating_add(cap);
                            let missing = lim - result_rows.len();
                            let rate = result_rows.len() as f64 / fetched as f64;
                            let estimate = if rate > 0.0 {
                                ((missing as f64 / rate) * 2.0).ceil() as usize
                            } else {
                                usize::MAX
                            };
                            let next = estimate.clamp(32, fetched.saturating_mul(3));
                            outer_limit = Some(next);
                            #[cfg(feature = "test-failpoints")]
                            crate::executor::failpoints::join_next_chunk();
                            if consistent {
                                let (more, _, bounded, token) = self.read_join_side(
                                    outer_expr,
                                    &ctx_join,
                                    outer_read,
                                    outer_extra.as_ref(),
                                    Some(next),
                                    fetched,
                                )?;
                                same_outer_source(outer_expr, outer_token, token, bounded)?;
                                outer_result = more;
                                continue;
                            }
                            // Under read committed a commit may have moved rows before
                            // the boundary. Fetch one row of overlap: when it is still
                            // the row the chunk ended on, the rows after it are the
                            // continuation; otherwise the join restarts on snapshot
                            // isolation, where the chunks line up by construction
                            let (mut more, _, bounded, token) = self.read_join_side(
                                outer_expr,
                                &ctx_join,
                                outer_read,
                                outer_extra.as_ref(),
                                Some(next + 1),
                                fetched - 1,
                            )?;
                            same_outer_source(outer_expr, outer_token, token, bounded)?;
                            let unmoved = more.next()
                                && boundary
                                    .as_ref()
                                    .is_some_and(|row| row.as_slice() == more.row().as_slice());
                            if unmoved {
                                outer_result = more;
                                continue;
                            }
                            snapshot = self.new_statement_snapshot(
                                crate::core::IsolationLevel::SnapshotIsolation,
                                ctx.statement_view(),
                            )?;
                            ctx_join = ctx.with_statement_snapshot(snapshot.clone());
                            consistent = true;
                            result_rows.clear();
                            outer_limit = Some(fetched.saturating_add(next));
                            fetched = 0;
                            let (restarted, _, bounded, token) = self.read_join_side(
                                outer_expr,
                                &ctx_join,
                                outer_read,
                                outer_extra.as_ref(),
                                outer_limit,
                                0,
                            )?;
                            same_outer_source(outer_expr, outer_token, token, bounded)?;
                            outer_result = restarted;
                        }
                    } else {
                        // Batch INL for NO LIMIT - single batch fetch, O(1) lock overhead
                        let outer_op: Box<dyn Operator> =
                            Box::new(QueryResultOperator::new(outer_result, outer_cols.len()));
                        JoinPath::BatchIndexNestedLoop.taken();
                        let mut op = BatchIndexNestedLoopJoinOperator::new(
                            outer_op,
                            inner_table,
                            inner_cols.len(),
                            op_join_type,
                            outer_idx,
                            lookup_strategy.clone(),
                            build_residual_filter()?,
                        )
                        .with_inner_key(inner_key_idx)
                        .with_blocks(pair_blocks)
                        .with_deadline(ctx.deadline_of_call());
                        if let Some(Some(filter)) = inner_taken {
                            op = op.with_inner_filter(filter);
                        }
                        if swapped {
                            op = op.with_outer_on_right();
                        }
                        if let Some(ref proj) = projection_pushdown {
                            op = op.with_projection(proj.columns.clone());
                        }
                        if in_parts {
                            let stream = JoinStream::of_index_batch(op)?;
                            let where_ = (cross_row_filter, where_blocks);
                            let source = JoinedRows::new(stream, where_, ctx);
                            return self.aggregate_joined(
                                plan.as_deref(),
                                stmt,
                                ctx,
                                source,
                                &all_columns,
                                (classification, family),
                            );
                        }
                        // An ORDER BY the join answers under a LIMIT or OFFSET
                        // keeps only the rows its top-N holds as they are made
                        let conditioned = cross_row_filter.is_some() || op.filters_pairs();
                        let bounds = Self::join_top_bounds(
                            stmt,
                            classification,
                            ctx,
                            (&all_columns, blocks.as_deref()),
                            conditioned,
                        );
                        let top = bounds.and_then(|bounds| {
                            let mut keep = |programs: &[SharedProgram]| -> Result<RowVec> {
                                op.open()?;
                                let rows = Self::top_joined_rows(
                                    |row| op.next_joined_into(row),
                                    cross_row_filter.as_mut(),
                                    where_blocks,
                                    programs,
                                    &stmt.order_by,
                                    bounds,
                                    ctx,
                                )?;
                                op.close()?;
                                Ok(rows)
                            };
                            // A key that does not compile leaves the rows to the sort
                            let held = blocks.as_deref();
                            Self::join_order_programs(prepared, held, stmt, &all_columns, |p| {
                                keep(p)
                            })
                            .ok()
                        });
                        match top {
                            Some(rows) => {
                                result_rows = rows?;
                                // A sort runs to its end; a deadline it outlasted fails it after
                                ctx.check_deadline()?;
                                joined_top = true;
                            }
                            None => Self::collect_join_rows(
                                &mut op,
                                None,
                                cross_row_filter.as_mut(),
                                where_blocks,
                                &mut result_rows,
                            )?,
                        }
                    }

                    let mut final_rows = result_rows;

                    // Check for aggregation/window functions that need special handling
                    let has_agg = classification.has_aggregation;
                    let has_window = classification.has_window_functions;

                    // Apply ORDER BY if present, where the join orders its
                    // rows. An ORDER BY expression the join-local evaluator
                    // cannot resolve (SELECT aliases, positions) also defers
                    // ordering to the standard path. Rows the join kept as
                    // it made them are ordered already, LIMIT and OFFSET applied
                    let mut order_limit_applied = joined_top;
                    if joined_top {
                        OrderLimitPath::JoinIndexSort.taken();
                    }
                    if !joined_top && Self::join_sorts_rows(stmt, classification) {
                        // Compute sort keys and indices; compile and
                        // evaluation errors both defer to the standard path
                        let counts = row_counts(stmt, ctx)?;
                        let offset = counts.offset;
                        let limit = counts.limit.unwrap_or(usize::MAX);
                        let bounded = offset > 0 || limit != usize::MAX;
                        // The joined rows' places in the order: under a LIMIT
                        // or OFFSET, those the statement's top-N keeps past the
                        // offset, each kept with its keys and its place last
                        let order_of = |programs: &[SharedProgram]| -> Option<Vec<usize>> {
                            let mut vm = ExprVM::new();
                            if bounded {
                                let order: Vec<(Option<usize>, bool, Option<bool>)> =
                                    (stmt.order_by.iter().enumerate())
                                        .map(|(at, ob)| (Some(at), ob.ascending, ob.nulls_first))
                                        .collect();
                                let compare = move |a: &Row, b: &Row| {
                                    Self::compare_rows_with_indices(a, b, &order)
                                };
                                let mut top = super::result::TopN::new(compare, limit, offset);
                                // A row the top-N does not keep lends its storage
                                let mut spare: Vec<Value> = Vec::new();
                                for (at, (_, row)) in final_rows.iter().enumerate() {
                                    let exec = super::aggregation::slot_context(row, ctx);
                                    let mut keys = std::mem::take(&mut spare);
                                    keys.clear();
                                    for p in programs {
                                        keys.push(vm.execute(p, &exec).ok()?);
                                    }
                                    keys.push(Value::Integer(at as i64));
                                    let keyed = Row::from_values(keys);
                                    if !top.admits(&keyed) {
                                        spare = keyed.into_values();
                                    } else if let Some(dropped) = top.push(keyed) {
                                        spare = dropped.into_values();
                                    }
                                }
                                let place = |keyed: &Row| match keyed.get(programs.len()) {
                                    Some(Value::Integer(at)) => Some(*at as usize),
                                    _ => None,
                                };
                                return top.into_rows().iter().map(place).collect();
                            }
                            let mut sort_keys: Vec<Vec<Value>> =
                                Vec::with_capacity(final_rows.len());
                            for (_, row) in final_rows.iter() {
                                let exec = super::aggregation::slot_context(row, ctx);
                                let mut keys = Vec::with_capacity(programs.len());
                                for p in programs {
                                    keys.push(vm.execute(p, &exec).ok()?);
                                }
                                sort_keys.push(keys);
                            }
                            // The shared NULL-aware comparator, the standard path's
                            let mut indices: Vec<usize> = (0..final_rows.len()).collect();
                            indices.sort_unstable_by(|&a, &b| {
                                Self::compare_by_sort_keys_impl(
                                    &sort_keys[a],
                                    &sort_keys[b],
                                    &stmt.order_by,
                                    stmt.order_by.len(),
                                )
                            });
                            Some(indices)
                        };
                        ctx.charge(DeadlineSite::Sort, final_rows.len())?;
                        let ordered = Self::join_order_programs(
                            prepared,
                            blocks.as_deref(),
                            stmt,
                            &all_columns,
                            order_of,
                        );
                        // A sort runs to its end; a deadline it outlasted fails it after
                        ctx.check_deadline()?;
                        if let Ok(Some(indices)) = ordered {
                            // Sorted here, and LIMIT/OFFSET applied below, so
                            // the standard path must not apply OFFSET again
                            order_limit_applied = true;

                            // The top-N's rows move; without a limit the whole
                            // order is applied in place instead of deep-cloning
                            // every joined row
                            if bounded {
                                OrderLimitPath::JoinIndexSort.taken();
                                final_rows = indices
                                    .into_iter()
                                    .map(|i| {
                                        (final_rows[i].0, std::mem::take(&mut final_rows[i].1))
                                    })
                                    .collect();
                            } else {
                                // In-place cycle-based permutation (same
                                // pattern as the single-table ORDER BY path)
                                let n = final_rows.len();
                                let mut indices = indices;
                                for start in 0..n {
                                    if indices[start] == start || indices[start] == usize::MAX {
                                        continue;
                                    }
                                    let mut current = start;
                                    loop {
                                        let target = indices[current];
                                        if target == start {
                                            indices[current] = usize::MAX;
                                            break;
                                        }
                                        final_rows.swap(current, target);
                                        indices[current] = usize::MAX;
                                        current = target;
                                    }
                                }
                            }
                        }
                    }

                    let merging = blocks
                        .as_deref()
                        .filter(|_| side_merged && !apart && projection_pushdown.is_none());
                    if has_agg || has_window {
                        let laid_out = blocks.as_deref().filter(|_| projection_pushdown.is_none());
                        return self.grouped_join_select(
                            plan.as_deref(),
                            stmt,
                            ctx,
                            classification,
                            (final_rows, all_columns),
                            |columns, rows| merged_side_rows(stmt, merging, columns, rows),
                            (left_cols.len(), laid_out),
                        );
                    }
                    let (all_columns, final_rows) =
                        merged_side_rows(stmt, merging, all_columns, final_rows);
                    let held = if projection_pushdown.is_some() {
                        None
                    } else {
                        self.held_join_output(
                            prepared,
                            stmt,
                            &all_columns,
                            order_limit_applied,
                            output_blocks,
                        )?
                    };
                    if let Some(output) = held.as_deref().and_then(Option::as_ref) {
                        return output_result(output, final_rows, order_limit_applied);
                    } else if let Some(proj) = projection_pushdown {
                        // Projection was pushed down - rows are already projected
                        let output_columns = CompactArc::new(proj.output_columns);
                        let result = ExecutorResult::with_arc_columns(
                            CompactArc::clone(&output_columns),
                            final_rows,
                        );
                        return Ok((
                            Box::new(result),
                            output_columns,
                            order_limit_applied,
                            SelectShape::laid_out(pushdown_sources.map(|sources| OutputLayout {
                                input_columns: CompactArc::new(all_columns),
                                sources,
                                bound: None,
                            })),
                        ));
                    } else if !order_limit_applied
                        && self.order_by_needs_extra_columns(stmt, &all_columns)
                    {
                        // Ordering left to the standard path keeps the ORDER BY
                        // and DISTINCT ON columns the SELECT does not hold
                        let (projected_rows, extra_names, layout) = self
                            .project_rows_with_order_by(
                                &stmt.columns,
                                &stmt.order_by,
                                &stmt.distinct_on,
                                stmt.table_expr.as_deref(),
                                final_rows,
                                &CompactArc::new(all_columns.clone()),
                                None,
                                ctx,
                            )?;
                        let mut output_columns =
                            self.get_output_column_names(&stmt.columns, &all_columns, None);
                        output_columns.extend(extra_names);
                        let output_columns = CompactArc::new(output_columns);
                        let result = ExecutorResult::with_arc_columns(
                            CompactArc::clone(&output_columns),
                            projected_rows,
                        );
                        return Ok((
                            Box::new(result),
                            output_columns,
                            false,
                            SelectShape::laid_out(Some(layout)),
                        ));
                    } else {
                        // Project rows according to SELECT expressions
                        let projected_rows = self.project_rows_with_alias(
                            &stmt.columns,
                            final_rows,
                            &all_columns,
                            None,
                        )?;
                        let output_columns = CompactArc::new(self.get_output_column_names(
                            &stmt.columns,
                            &all_columns,
                            None,
                        ));

                        // Return with projected results
                        let result = ExecutorResult::with_arc_columns(
                            CompactArc::clone(&output_columns),
                            projected_rows,
                        );
                        let layout = Self::output_layout(stmt, &all_columns, None);
                        return Ok((
                            Box::new(result),
                            output_columns,
                            order_limit_applied,
                            SelectShape::laid_out(layout),
                        ));
                    }
                }
            }

            // =================================================================
            // STREAMING HASH JOIN OPTIMIZATION
            // =================================================================
            // For queries with small LIMIT, use streaming execution to avoid
            // materializing the probe side. This enables true early termination.
            //
            // Eligibility:
            // - LIMIT ≤ 100 (small limit benefits from early termination)
            // - INNER JOIN (simpler, no NULL padding needed)
            // - Has equality keys, or no condition at all (every pair joins)
            // - No ORDER BY, GROUP BY, aggregation (would negate early termination)
            // - No window function, which only the standard path evaluates
            // - No DISTINCT, which reads every joined row before the LIMIT
            // - No cross-table predicates (applied after join)

            // OFFSET rows are skipped after collection, so the early-termination
            // budget is LIMIT + OFFSET, for a LIMIT of at most 100
            let streaming = match join_plan.limit_hash {
                Some(pairs) => row_counts(stmt, ctx).ok().and_then(|counts| {
                    let limit = counts.limit.filter(|limit| *limit <= 100)?;
                    let sides = [&*join_source.left, &*join_source.right];
                    let filters = [left_filter.as_ref(), right_filter.as_ref()];
                    let shares =
                        self.join_side_shares(plan.as_deref(), sides, filters, ctx.params());
                    let build_left = self.limit_hash_builds_left(sides, shares);
                    #[cfg(feature = "test-failpoints")]
                    crate::executor::failpoints::limit_hash_built(build_left);
                    // The probe is read ahead only where it streams through
                    // a hash key: else the join may stop at its first row
                    let small_probe = limit > 0
                        && counts.offset == 0
                        && pairs == LimitHash::Keyed
                        && match (on_condition, left_alias.as_deref(), right_alias.as_deref()) {
                            (Some(cond), Some(left), Some(right)) => {
                                takes_join_key(cond, [left, right])
                            }
                            _ => false,
                        };
                    Some((
                        limit.saturating_add(counts.offset),
                        build_left,
                        pairs,
                        small_probe,
                    ))
                }),
                None => None,
            };

            // Use streaming path if eligible; sides it ran but could not join
            // by hash go on to the standard path
            let streamed = 'streaming: {
                let Some((limit, build_left, pairs, small_probe)) = streaming else {
                    break 'streaming None;
                };
                // Every pair joining, the build side reads no more than the limit
                let build_limit = (pairs == LimitHash::EveryPair).then_some(limit);
                let (left_limit, right_limit) = match build_left {
                    true => (build_limit, None),
                    false => (None, build_limit),
                };
                // The build side is read whole below unless cut at the
                // limit, the probe side as it streams
                let policy = |build: bool| {
                    if !build && small_probe {
                        CacheReadAhead::SmallProbe
                    } else if build && build_limit.is_none() {
                        CacheReadAhead::Whole
                    } else {
                        CacheReadAhead::FirstRows
                    }
                };
                let left_read = SideRead {
                    read_ahead: policy(build_left),
                    ..left_read
                };
                let right_read = SideRead {
                    read_ahead: policy(!build_left),
                    ..right_read
                };
                let limit = limit as u64;
                // Execute both sides
                #[cfg(any(test, feature = "test-failpoints"))]
                crate::executor::failpoints::join_side_ran();
                let (left_result, left_cols, left_bounded, _) =
                    self.read_join_side(&join_source.left, ctx, left_read, None, left_limit, 0)?;

                #[cfg(any(test, feature = "test-failpoints"))]
                crate::executor::failpoints::join_side_ran();
                let (right_result, right_cols, right_bounded, _) =
                    self.read_join_side(&join_source.right, ctx, right_read, None, right_limit, 0)?;

                // Extract join keys BEFORE moving columns (uses original left/right positions)
                let (left_key_indices, right_key_indices, _) = if let Some(cond) = on_condition {
                    extract_join_keys_and_residual(cond, &left_cols, &right_cols)
                } else {
                    (Vec::new(), Vec::new(), Vec::new())
                };

                // Build combined columns (always left-first for consistent output schema)
                let mut all_cols = left_cols.clone();
                all_cols.extend(right_cols.iter().cloned());

                // Materialize the smaller side as build, stream the larger as
                // probe; a build side whose read did not take the limit is cut
                // as it is collected
                let build = |result, bounded: bool| match build_limit {
                    Some(cap) if !bounded => Self::first_rows(result, cap),
                    _ => Self::materialize_result_arc(result, ctx.deadline_of_call()),
                };
                let (build_rows, build_cols, probe_result, probe_cols, build_is_left) =
                    if build_left {
                        let build = build(left_result, left_bounded)?;
                        (build, left_cols, right_result, right_cols, true)
                    } else {
                        let build = build(right_result, right_bounded)?;
                        (build, right_cols, left_result, left_cols, false)
                    };
                #[cfg(feature = "test-failpoints")]
                crate::executor::failpoints::limit_hash_build_read(build_rows.len());

                // Map key indices based on which side is build
                let (build_key_indices, probe_key_indices) = if build_is_left {
                    (left_key_indices, right_key_indices)
                } else {
                    (right_key_indices, left_key_indices)
                };

                // A key pair where a number may meet a TEXT is no hash key.
                // A base table side's schema says what it holds, else the
                // build rows do. One key over a build column of one family
                // has a probe key of the other answered as it streams; any
                // other such pair has the probe read whole and joined by
                // the standard path
                let (build_expr, probe_expr) = if build_is_left {
                    (&join_source.left, &join_source.right)
                } else {
                    (&join_source.right, &join_source.left)
                };
                let build_schema = self.base_table_side_schema(build_expr, CteNames::Context(ctx));
                let probe_schema = self.base_table_side_schema(probe_expr, CteNames::Context(ctx));

                // A build side key expression that meets a probe column joins
                // the hash keys, computed once per build row
                let mut limit_plan = match on_condition {
                    Some(cond) if may_key_on_expressions(cond) => {
                        Some(Box::new(JoinExecutor::new().limit_keys(
                            (&build_rows, &build_cols, build_schema.as_ref()),
                            (&probe_cols, probe_schema.as_ref()),
                            build_is_left,
                            (cond, &join_type),
                            ctx,
                            (prepared, statement_run),
                        )?))
                    }
                    _ => None,
                };
                let keyed =
                    |plan: &Option<Box<LimitPlan>>| matches!(plan.as_deref(), Some((_, Some(_))));

                // Skip bloom filter for small LIMIT queries - the overhead of building
                // a bloom filter for thousands of rows isn't worth it when we only
                // need a few results. With streaming + early termination, we don't
                // probe many rows anyway.
                let skip_bloom_for_small_limit = limit <= 500;
                ctx.charge(DeadlineSite::HashJoin, build_rows.len())?;
                let wants_bloom = build_rows.len() >= 100
                    && !build_key_indices.is_empty()
                    && !skip_bloom_for_small_limit;
                let new_bloom = || {
                    BloomFilterBuilder::new(
                        "join_key".to_string(),
                        "build".to_string(),
                        build_rows.len(),
                    )
                };
                // One key no schema types: the pass that builds its hash table
                // tells what the build column holds
                let typed = |idx: usize| {
                    let name = bare_name(&build_cols[idx]);
                    build_schema
                        .as_ref()
                        .and_then(|s| s.get_column_type(name))
                        .is_some()
                };
                let one_key_built = match build_key_indices.as_slice() {
                    &[build_idx] if !keyed(&limit_plan) && !typed(build_idx) => {
                        let mut builder = wants_bloom.then(new_bloom);
                        let (table, kinds) =
                            JoinHashTable::build_one_key(&build_rows, build_idx, builder.as_mut());
                        Some((table, builder, kinds))
                    }
                    _ => None,
                };
                let mut cross_key = None;
                let mut unverified = false;
                for (&build_idx, &probe_idx) in build_key_indices.iter().zip(&probe_key_indices) {
                    let build = match &one_key_built {
                        Some((_, _, kinds)) => *kinds,
                        None => column_kinds(
                            &build_rows,
                            &build_cols,
                            build_schema.as_deref(),
                            build_idx,
                        ),
                    };
                    if build & (kind::TEXT | kind::READ_FROM_TEXT) == 0 {
                        continue;
                    }
                    let probe_column = &probe_cols[probe_idx];
                    let name = bare_name(probe_column);
                    let crosses = probe_schema
                        .as_ref()
                        .and_then(|s| s.get_column_type(name))
                        .is_none_or(|probe| kind::crosses(build, kind::of_type(probe)));
                    match KeySide::of_kinds(build) {
                        Some(side) if crosses && build_key_indices.len() == 1 => {
                            cross_key = Some(side);
                        }
                        _ if crosses => unverified = true,
                        _ => {}
                    }
                }
                if (cross_key.is_some() || unverified) && keyed(&limit_plan) {
                    limit_plan = None;
                }
                if unverified {
                    let probe_rows =
                        Self::materialize_result_arc(probe_result, ctx.deadline_of_call())?;
                    break 'streaming Some(if build_is_left {
                        (build_rows, build_cols, probe_rows, probe_cols)
                    } else {
                        (probe_rows, probe_cols, build_rows, build_cols)
                    });
                }

                // Convert probe side to streaming operator
                let probe_source: Box<dyn Operator> =
                    Box::new(QueryResultOperator::new(probe_result, probe_cols.len()));

                // Build hash table and bloom filter together in a single pass
                // This avoids iterating build_rows twice (once for bloom, once for hash table)
                // A probe key the comparison reads as another type would miss
                // a bloom filter of the build keys as they are
                let (bloom_filter, pre_built_hash_table) =
                    if let Some((analysis, Some(keys))) = limit_plan.as_deref() {
                        let build_keys = match build_is_left {
                            true => &analysis.left_key_indices,
                            false => &analysis.right_key_indices,
                        };
                        let read = computed_read(Some(keys));
                        (
                            None,
                            Some(JoinHashTable::build_read(&build_rows, build_keys, &read)),
                        )
                    } else if let Some((table, builder, _)) = one_key_built {
                        let bloom = builder
                            .filter(|_| cross_key.is_none())
                            .map(BloomFilterBuilder::build)
                            .filter(|bf| bf.is_effective());
                        (bloom, Some(table))
                    } else if wants_bloom && cross_key.is_none() {
                        let mut builder = new_bloom();
                        // Single-pass: build hash table and populate bloom filter
                        let hash_table = JoinHashTable::build_with_bloom(
                            &build_rows,
                            &build_key_indices,
                            &mut builder,
                        );
                        let bf = builder.build();
                        let bloom = if bf.is_effective() { Some(bf) } else { None };
                        (bloom, Some(hash_table))
                    } else if !build_key_indices.is_empty() {
                        // No bloom filter, but still pre-build hash table
                        let hash_table = JoinHashTable::build(&build_rows, &build_key_indices);
                        (None, Some(hash_table))
                    } else {
                        (None, None)
                    };

                // Wrap probe with bloom filter if available
                let probe_source: Box<dyn Operator> = match bloom_filter {
                    Some(bf) if !probe_key_indices.is_empty() => Box::new(
                        BloomFilterOperator::new(probe_source, bf, probe_key_indices)
                            .with_deadline(ctx.deadline_of_call()),
                    ),
                    _ => probe_source,
                };

                #[cfg(feature = "test-failpoints")]
                crate::executor::failpoints::limit_hash_keyed(match limit_plan.as_deref() {
                    Some((analysis, Some(_))) => analysis.left_key_indices.len(),
                    _ => build_key_indices.len(),
                });

                // Execute streaming hash join
                let join_executor = JoinExecutor::new();
                let streaming_request = StreamingJoinRequest {
                    build_rows,
                    build_columns: &build_cols,
                    probe_source,
                    probe_columns: probe_cols.clone(),
                    condition: on_condition,
                    join_type: &join_type,
                    build_is_left,
                    limit: Some(limit),
                    ctx,
                    pre_built_hash_table,
                    cross_key,
                    prepared,
                    blocks: statement_run,
                    analysis: limit_plan,
                };

                #[cfg(any(test, feature = "test-failpoints"))]
                crate::executor::failpoints::streaming_join_streamed();
                let join_result = join_executor.execute_streaming(streaming_request)?;
                let merging = blocks.as_deref().filter(|_| side_merged && !apart);
                let (all_cols, joined_rows) =
                    merged_side_rows(stmt, merging, all_cols, join_result.rows);
                let held =
                    self.held_join_output(prepared, stmt, &all_cols, false, output_blocks)?;
                if let Some(output) = held.as_deref().and_then(Option::as_ref) {
                    return output_result(output, joined_rows, false);
                }

                // Project and return results
                let projected_rows =
                    self.project_rows_with_alias(&stmt.columns, joined_rows, &all_cols, None)?;
                let output_columns =
                    CompactArc::new(self.get_output_column_names(&stmt.columns, &all_cols, None));

                let result = ExecutorResult::with_arc_columns(
                    CompactArc::clone(&output_columns),
                    projected_rows,
                );
                return Ok((Box::new(result), output_columns, false, None));
            };

            // =================================================================
            // STANDARD PATH: Materialize both sides
            // =================================================================

            if let Some(sides) = streamed {
                sides
            } else {
                // Execute both sides; a side the index join already ran is taken
                // as it left it, and the other side is read in the same context
                let side_ctx = prepared_ctx.as_ref().unwrap_or(ctx);
                let deadline = ctx.deadline_of_call();
                let run_side =
                    |expr: &Expression, read: SideRead<'_>, keys: Option<&Expression>| {
                        #[cfg(any(test, feature = "test-failpoints"))]
                        crate::executor::failpoints::join_side_ran();
                        let read = SideRead {
                            read_ahead: CacheReadAhead::Whole,
                            ..read
                        };
                        let (result, columns, _, _) =
                            self.read_join_side(expr, side_ctx, read, keys, None, 0)?;
                        Ok::<_, Error>((Self::materialize_result_arc(result, deadline)?, columns))
                    };
                match prepared_side.take() {
                    Some(PreparedSide {
                        rows,
                        columns,
                        is_right: true,
                    }) => {
                        let (left_rows, left_cols) =
                            run_side(&join_source.left, left_read, inner_keys.as_ref())?;
                        (left_rows, left_cols, rows.into_rows(deadline)?, columns)
                    }
                    Some(PreparedSide {
                        rows,
                        columns,
                        is_right: false,
                    }) => {
                        let (right_rows, right_cols) =
                            run_side(&join_source.right, right_read, inner_keys.as_ref())?;
                        (rows.into_rows(deadline)?, columns, right_rows, right_cols)
                    }
                    None => {
                        let (left_rows, left_cols) = run_side(&join_source.left, left_read, None)?;
                        let (right_rows, right_cols) =
                            run_side(&join_source.right, right_read, None)?;
                        (left_rows, left_cols, right_rows, right_cols)
                    }
                }
            }
        };

        // Combine column names (qualified with table aliases)
        let mut all_columns = left_columns.clone();
        all_columns.extend(right_columns.clone());

        // A joined side whose pairs the blocks hold apart keys a merge with its
        // own merged column, the one each of its pairs reads, the only one of
        // their columns named bare
        let keyed_left: std::borrow::Cow<'_, [String]> =
            match blocks.as_deref().filter(|_| side_merged && !apart) {
                Some(held) => {
                    let mut named = left_columns.clone();
                    let left_width = left_columns.len();
                    let merges = || held.side_merges().filter(|&(l, ..)| l < left_width);
                    for (left, right, read) in merges() {
                        for at in [left, right, read] {
                            if split_qualified(&named[at]).is_none() {
                                named[at] = format!("\u{0}merged#{at}");
                            }
                        }
                    }
                    for (left, ..) in merges() {
                        let read = held.side_merged_at(left);
                        named[read] = bare_name(&left_columns[read]).to_string();
                    }
                    std::borrow::Cow::Owned(named)
                }
                None => std::borrow::Cow::Borrowed(&left_columns),
            };

        // Handle NATURAL JOIN or USING clause by automatically finding common columns
        let natural_join_condition = natural_join_condition(
            &join_type,
            join_source,
            &keyed_left,
            &right_columns,
            |right, i| {
                let name = if right {
                    &right_columns[i]
                } else {
                    &keyed_left[i]
                };
                Expression::Identifier(Identifier::new(
                    Token::new(TokenType::Identifier, name.clone(), Position::default()),
                    name.clone(),
                ))
            },
        );

        // Destructure the tuple: (condition, excluded_column_indices, column_renames)
        let (natural_join_cond, mut excluded_column_indices, mut join_col_renames, pairs) =
            natural_join_condition;
        // A full join's merged columns follow the sides', each under its bare name
        let width = all_columns.len();
        let coalesced: smallvec::SmallVec<[(usize, usize); 1]> = (pairs.iter())
            .filter(|p| p.2 >= width)
            .map(|&(left, right, _)| (left, right))
            .collect();
        all_columns.extend(
            (join_col_renames.iter())
                .filter(|(_, read, _)| *read >= width)
                .map(|(_, _, name)| name.clone()),
        );
        // Run apart, it keeps both columns of each pair it merges
        if apart || output_apart {
            excluded_column_indices.clear();
            join_col_renames.clear();
        }
        let side_names = match blocks.as_deref().filter(|_| side_merged && !apart) {
            Some(held) => {
                let lists = (&mut excluded_column_indices, &mut join_col_renames);
                side_pairs(stmt, held, &all_columns, lists)
            }
            None => Vec::new(),
        };
        // Shown merged, a bare name reads only the column at the end of each
        // chain of merges, its sides' held apart and its own
        if !apart {
            let held = blocks.as_deref().filter(|_| side_merged);
            let side = held.into_iter().flat_map(JoinBlocks::side_merges);
            let merges: smallvec::SmallVec<[(usize, usize, usize); 2]> =
                side.chain(pairs.iter().copied()).collect();
            let end = |mut at: usize| {
                for &(left, right, read) in &merges {
                    if at == left || at == right {
                        at = read;
                    }
                }
                at
            };
            for &(left, right, read) in &merges {
                for at in [left, right, read].into_iter().filter(|&at| end(at) != at) {
                    if split_qualified(&all_columns[at]).is_none() {
                        all_columns[at] = format!("\u{0}merged#{at}");
                    }
                }
            }
        }

        // Use natural join condition if present, otherwise use explicit
        // condition, whose subqueries were read at the top of the function
        let effective_condition = natural_join_cond.as_ref().or(on_condition);

        // =================================================================
        // Execute JOIN using streaming JoinExecutor
        // =================================================================
        // JoinExecutor handles:
        // - Algorithm selection (Hash Join, Merge Join, Nested Loop)
        // - Build/probe side optimization for hash joins
        // - Merge join for pre-sorted inputs
        // - Residual filter application (non-equality conditions)
        // - Early termination with LIMIT

        // Compute LIMIT for early termination pushdown
        // Safe to push when: no ORDER BY, no GROUP BY/aggregation, no window
        // function or DISTINCT, which read every joined row, no FULL OUTER
        let can_push_limit = !join_type.contains("FULL")
            && !classification.has_order_by
            && cross_filter.is_none()
            && !classification.has_group_by
            && !classification.has_aggregation
            && !classification.has_window_functions
            && !stmt.distinct
            && stmt.distinct_on.is_empty();

        let join_limit = if can_push_limit {
            // OFFSET rows are skipped after collection, so early termination
            // must gather LIMIT + OFFSET rows
            rows_needed(stmt, ctx).map(|rows| rows as u64)
        } else {
            None
        };

        // Apply remaining WHERE clause if present (after filter pushdown)
        // IMPORTANT: When predicates were pushed to left/right (left_filter or right_filter is Some),
        // we should ONLY apply cross_filter (predicates that reference both tables).
        // If cross_filter is None and any pushdown happened, we don't need post-join filtering.
        // Only use stmt.where_clause when NO pushdown happened at all.
        let did_any_pushdown = where_split;
        let effective_where = if did_any_pushdown {
            // Pushdown happened - only apply cross predicates (if any)
            cross_filter.as_ref()
        } else {
            // No pushdown - apply full WHERE clause
            where_for_join
        };

        // A grouped statement that reads the joined rows as the join makes
        // them, with no star over merged columns, aggregates them in parts as
        // they are made, its windows run over its groups
        let shows_star = (stmt.columns.iter()).any(|c| matches!(c, Expression::Star(_)));
        let parts_shape = classification.has_aggregation
            && !(shows_star
                && !(excluded_column_indices.is_empty() && join_col_renames.is_empty()));
        let merged = !(coalesced.is_empty()
            && excluded_column_indices.is_empty()
            && join_col_renames.is_empty()
            && side_names.is_empty());
        let family = match parts_shape {
            true => self.parts_family(
                plan.as_deref(),
                (stmt, classification),
                ctx,
                &all_columns,
                (left_columns.len(), blocks.as_deref(), merged),
            )?,
            false => FamilyParts::Gathered,
        };
        let in_parts = parts_shape && family.in_parts();
        // The family over the blocks reads each pair apart, as gathered
        let family_blocks = blocks
            .as_deref()
            .filter(|_| matches!(family, FamilyParts::Blocks(..)));
        let apart_family = family_blocks.is_some();
        let appended: smallvec::SmallVec<[usize; 1]> = match (in_parts, family_blocks) {
            (true, Some(held)) => held.merged_copies(stmt, classification),
            (true, None) => (appended_merges(&all_columns, &join_col_renames))
                .map(|(_, read, _)| *read)
                .collect(),
            (false, _) => smallvec::SmallVec::new(),
        };

        // Execute join using JoinExecutor (takes ownership of rows), each row
        // made with room for the merged columns it adds
        let join_executor = JoinExecutor::with_room(coalesced.len() + appended.len());
        // An unread function must not make the other side look unmatched.
        let (left_rows, right_rows) = if zero_tvf_rows {
            (CompactArc::new(Vec::new()), CompactArc::new(Vec::new()))
        } else {
            (left_rows, right_rows)
        };
        let join_request = super::join_executor::JoinRequest {
            left_rows,
            right_rows,
            left_columns: &keyed_left,
            right_columns: &right_columns,
            condition: effective_condition,
            join_type: &join_type,
            limit: join_limit,
            ctx,
            left_schema: self.base_table_side_schema(&join_source.left, CteNames::Context(ctx)),
            right_schema: self.base_table_side_schema(&join_source.right, CteNames::Context(ctx)),
            prepared,
            blocks: statement_run,
        };

        let (mut result_rows, stream) = match in_parts {
            true => match join_executor.execute_each(join_request)? {
                JoinRows::Held(rows) => (rows, None),
                JoinRows::Streamed(stream) => (RowVec::new(), Some(stream)),
            },
            false => (join_executor.execute(join_request)?.rows, None),
        };
        if !coalesced.is_empty() {
            let merged = MergedValues {
                coalesced: &coalesced,
                appended: &[],
            };
            for (_, row) in result_rows.iter_mut() {
                merged.push_onto(row);
            }
        }

        if let Some(stream) = stream {
            let where_ = match effective_where {
                Some(where_expr) => {
                    let program = self.join_where(
                        prepared,
                        WhereSite::AfterJoin,
                        stmt,
                        where_expr,
                        &all_columns,
                        blocks.as_deref(),
                    )?;
                    Some(JoinedWhere::new(program, blocks_run.as_ref(), ctx))
                }
                None => None,
            };
            let merged = MergedValues {
                coalesced: &coalesced,
                appended: &appended,
            };
            let source = JoinedRows::new(stream, (where_, where_blocks), ctx)
                .merging(merged)
                .counting();
            let (family, named) = family.held();
            let mut columns = all_columns;
            if !apart_family {
                let bare: Vec<String> = appended_merges(&columns, &join_col_renames)
                    .map(|(_, _, name)| name.clone())
                    .collect();
                columns.extend(bare);
                for (at, name) in side_names {
                    columns[at] = name;
                }
            }
            let columns = named.unwrap_or(&columns);
            let run = (&**classification, family);
            return self.aggregate_joined(plan.as_deref(), stmt, ctx, source, columns, run);
        }

        // Apply WHERE clause if present
        let filtered_rows = if let Some(where_expr) = effective_where {
            // Its subqueries run as the plan's blocks
            let program = self.join_where(
                prepared,
                WhereSite::AfterJoin,
                stmt,
                where_expr,
                &all_columns,
                blocks.as_deref(),
            )?;
            let mut where_filter = JoinedWhere::new(program, blocks_run.as_ref(), ctx);
            if let Some(run) = &blocks_run {
                run.ask_rows(Some(result_rows.len()));
            }
            let mut filtered = RowVec::with_capacity(result_rows.len());
            for (id, row) in result_rows {
                if where_filter.matches(&row, where_blocks)? {
                    filtered.push((id, row));
                }
            }
            filtered
        } else {
            result_rows
        };

        let merged = (&excluded_column_indices[..], &join_col_renames[..]);
        let merge = |all_columns: Vec<String>, rows| {
            let (mut columns, rows) = merged_columns(stmt, &all_columns, rows, merged);
            for (at, name) in side_names {
                columns[at] = name;
            }
            (columns, rows)
        };
        if classification.has_aggregation || classification.has_window_functions {
            return self.grouped_join_select(
                plan.as_deref(),
                stmt,
                ctx,
                classification,
                (filtered_rows, all_columns),
                merge,
                (left_columns.len(), blocks.as_deref()),
            );
        }
        let (final_columns, final_rows) = merge(all_columns, filtered_rows);

        let held = self.held_join_output(prepared, stmt, &final_columns, false, output_blocks)?;
        if let Some(output) = held.as_deref().and_then(Option::as_ref) {
            return output_result(output, final_rows, false);
        }

        // Check if ORDER BY or DISTINCT ON references columns not in SELECT
        let join_needs_extra_columns = self.order_by_needs_extra_columns(stmt, &final_columns);

        // Project rows according to SELECT expressions
        let (projected_rows, output_columns, layout) = if join_needs_extra_columns {
            // Use projection that preserves extra ORDER BY / DISTINCT ON columns
            let (projected_rows, extra_names, layout) = self.project_rows_with_order_by(
                &stmt.columns,
                &stmt.order_by,
                &stmt.distinct_on,
                stmt.table_expr.as_deref(),
                final_rows,
                &CompactArc::new(final_columns.clone()),
                None,
                ctx,
            )?;
            let mut output_columns =
                self.get_output_column_names(&stmt.columns, &final_columns, None);
            output_columns.extend(extra_names);
            (
                projected_rows,
                CompactArc::new(output_columns),
                Some(layout),
            )
        } else {
            let projected_rows =
                self.project_rows_with_alias(&stmt.columns, final_rows, &final_columns, None)?;
            // Determine output column names
            // Note: For JOIN results, columns are already qualified (e.g., "a.id", "b.id"),
            // so we pass None for table_alias - the prefix matching will work
            let output_columns =
                CompactArc::new(self.get_output_column_names(&stmt.columns, &final_columns, None));
            let layout = Self::output_layout(stmt, &final_columns, None);
            (projected_rows, output_columns, layout)
        };

        let result =
            ExecutorResult::with_arc_columns(CompactArc::clone(&output_columns), projected_rows);
        Ok((
            Box::new(result),
            output_columns,
            false,
            SelectShape::laid_out(layout),
        ))
    }

    /// Runs a join operator to completion or to `limit` rows. The cross-table
    /// filter is applied per row so filtered rows never count toward the limit.
    fn collect_join_rows(
        join_op: &mut dyn Operator,
        limit: Option<u64>,
        mut cross: Option<&mut JoinedWhere<'_, '_>>,
        blocks: Option<&dyn SubqueryExecutor>,
        out: &mut RowVec,
    ) -> Result<()> {
        join_op.open()?;
        while let Some(row_ref) = join_op.next()? {
            let row = row_ref.into_owned();
            if let Some(filter) = cross.as_deref_mut()
                && !filter.matches(&row, blocks)?
            {
                continue;
            }
            out.push((out.len() as i64, row));
            if limit.is_some_and(|lim| out.len() >= lim as usize) {
                break;
            }
        }
        join_op.close()
    }

    /// Whether a join orders its rows itself: an ORDER BY, without an
    /// aggregate or window function, which order after aggregating and so
    /// see the untruncated rows, without DISTINCT, which merges rows before
    /// the LIMIT counts them, and without a key reading the output (an
    /// ordinal, or a name bound to an alias's column), which only the
    /// standard path holds
    fn join_sorts_rows(stmt: &SelectStatement, classification: &QueryClassification) -> bool {
        let reads_output = stmt.order_by.iter().any(|ob| {
            matches!(
                bind_order_key(&ob.expression, stmt),
                OrderKey::Ordinal(_) | OrderKey::Item(_)
            )
        });
        !classification.has_aggregation
            && !classification.has_window_functions
            && !reads_output
            && !stmt.distinct
            && stmt.distinct_on.is_empty()
            && !stmt.order_by.is_empty()
    }

    /// What `read` makes of the programs of `stmt`'s ORDER BY keys over the
    /// joined rows' `columns`, held by the `prepared` join when there is one;
    /// Err when a key does not compile. A joined side's merged column is not
    /// among `columns` by its bare name, so over a side's merge the keys are
    /// bound by `held`'s joined scope instead, as the standard path's names
    /// are, and a SELECT item naming what that scope does not answer is Err
    /// too; the programs held, the names are not checked again
    fn join_order_programs<R>(
        prepared: Option<&PreparedJoin>,
        held: Option<&JoinBlocks>,
        stmt: &SelectStatement,
        columns: &[String],
        read: impl FnOnce(&[SharedProgram]) -> R,
    ) -> Result<R> {
        // No programs when a key's names or a subquery refuse it, which the
        // same plan and columns decide again on every run; a refusal a
        // function registered later may lift is not held
        let compile = || -> Result<Option<BuiltPrograms>> {
            let registry = global_registry();
            let scoped = held.filter(|held| held.sides_merge());
            let compile_ctx = match scoped {
                Some(_) => CompileContext::bound(registry),
                None => CompileContext::new(columns, registry),
            };
            let unbound = |held: &JoinBlocks| {
                (stmt.columns.iter()).any(|item| held.bind_joined(item, &|_| false).is_err())
            };
            if scoped.is_some_and(unbound) {
                return Ok(None);
            }
            let alias = |id: &Identifier| select_alias(stmt, id);
            let mut programs = BuiltPrograms::new();
            for ob in &stmt.order_by {
                // A subquery runs only in a prepared plan, never here
                if has_subqueries(&ob.expression) {
                    return Ok(None);
                }
                let Ok(key) =
                    (scoped.map(|held| held.bind_joined(&ob.expression, &alias))).transpose()
                else {
                    return Ok(None);
                };
                match ExprCompiler::new(&compile_ctx)
                    .compile(key.as_ref().unwrap_or(&ob.expression))
                {
                    Ok(program) => programs.push(CompactArc::new(program)),
                    Err(CompileError::ColumnNotFound(_) | CompileError::Ambiguous(_)) => {
                        return Ok(None)
                    }
                    // A function registered later may compile on the next run
                    Err(e) => return Err(Error::internal(format!("Compile error: {}", e))),
                }
            }
            Ok(Some(programs))
        };
        let refused = || Error::internal("ORDER BY keys the join does not compile");
        match prepared {
            // Keys the names refuse are held as no programs, so a run again
            // leaves the rows to the sort unasked
            Some(prepared) => prepared
                .programs(
                    |held| matches!(held, JoinProgramKey::OrderKeys { columns: held } if held == columns),
                    || JoinProgramKey::OrderKeys {
                        columns: columns.to_vec(),
                    },
                    || compile().map(Option::unwrap_or_default),
                    |programs| (!programs.is_empty()).then(|| read(programs)),
                )?
                .ok_or_else(refused),
            None => compile()?.map(|programs| read(&programs)).ok_or_else(refused),
        }
    }

    /// The LIMIT and OFFSET under which a join keeps only the rows its
    /// top-N holds as it makes them, from the joined rows' `columns`. A LIMIT
    /// bounds them; with an OFFSET alone every row would be kept. The rows
    /// it lets go are gone, so a key that fails cannot hand them to the
    /// standard path as a sort over every row does; there the SELECT list
    /// and keys run row by row after every row's conditions. A failing key
    /// is the statement's error only where nothing else can fail first: no
    /// SELECT item, no name of an item or key that no joined column answers,
    /// no condition on the joined rows (`conditioned` tells), so a key that
    /// may fail beside them, or that draws per call, leaves the rows to that
    /// sort
    fn join_top_bounds(
        stmt: &SelectStatement,
        classification: &QueryClassification,
        ctx: &ExecutionContext,
        (columns, held): (&[String], Option<&JoinBlocks>),
        conditioned: bool,
    ) -> Option<(usize, usize)> {
        if !Self::join_sorts_rows(stmt, classification) {
            return None;
        }
        // An error here is the standard path's, after the rows
        let counts = row_counts(stmt, ctx).ok()?;
        let limit = counts.limit?;
        let bounds = (limit, counts.offset);
        let keys = || stmt.order_by.iter().map(|ob| &ob.expression);
        if keys().all(cannot_fail_value) {
            return Some(bounds);
        }
        if conditioned || !stmt.columns.iter().all(cannot_fail_value) {
            return None;
        }
        // A key drawing per call is drawn again by the sort over every row
        // after its error, which may then give rows
        let registry = global_registry();
        if keys().any(|key| expression_volatility(key, registry) == Volatility::PerCall) {
            return None;
        }
        // Over a side's merge the keys' programs are bound by the joined
        // scope, which checks the items' and keys' names once, with them
        if held.is_some_and(JoinBlocks::sides_merge) {
            return Some(bounds);
        }
        let names = CompileContext::new(columns, registry);
        let mut every = stmt.columns.iter().chain(keys());
        every
            .all(|expr| names_bound(&names, expr))
            .then_some(bounds)
    }

    /// The rows of the opened join `next` writes that the statement's top-N
    /// keeps past `offset`, at most `limit`, by the keys `programs` compute
    /// in the order of `order_by`, each row first asked `cross`; a row the
    /// top-N lets go lends its storage to the next row. A key's error is the
    /// statement's
    #[allow(clippy::too_many_arguments)]
    fn top_joined_rows(
        mut next: impl FnMut(&mut Row) -> Result<bool>,
        mut cross: Option<&mut JoinedWhere<'_, '_>>,
        blocks: Option<&dyn SubqueryExecutor>,
        programs: &[SharedProgram],
        order_by: &[OrderByExpression],
        (limit, offset): (usize, usize),
        ctx: &ExecutionContext,
    ) -> Result<RowVec> {
        let order: Vec<(Option<usize>, bool, Option<bool>)> = (order_by.iter().enumerate())
            .map(|(at, ob)| (Some(at), ob.ascending, ob.nulls_first))
            .collect();
        let compare = move |a: &Row, b: &Row| Self::compare_rows_with_indices(a, b, &order);
        let mut top = super::result::TopN::new(compare, limit, offset);
        // The rows kept, each with its place among the joined rows, in the
        // slot its keys name after them; a slot let go is taken again
        let mut held: Vec<(i64, Row)> = Vec::new();
        let mut free: Vec<usize> = Vec::new();
        let slot_of = |keyed: &Row| match keyed.get(programs.len()) {
            Some(Value::Integer(slot)) => *slot as usize,
            _ => usize::MAX,
        };
        let mut vm = ExprVM::new();
        let mut row = Row::new();
        let mut spare: Vec<Value> = Vec::new();
        let mut joined = 0usize;
        while next(&mut row)? {
            let place = joined as i64;
            joined += 1;
            if let Some(filter) = cross.as_deref_mut()
                && !filter.matches(&row, blocks)?
            {
                continue;
            }
            let mut keys = std::mem::take(&mut spare);
            keys.clear();
            let exec = super::aggregation::slot_context(&row, ctx);
            for program in programs {
                // A deadline the keys outlasted comes before their error, as
                // after a sort over every row
                let key = vm.execute(program, &exec);
                keys.push(key.map_err(|e| ctx.check_deadline().err().unwrap_or(e))?);
            }
            let slot = free.last().copied().unwrap_or(held.len());
            keys.push(Value::Integer(slot as i64));
            let keyed = Row::from_values(keys);
            if !top.admits(&keyed) {
                spare = keyed.into_values();
                continue;
            }
            match free.pop() {
                Some(slot) => {
                    held[slot].0 = place;
                    std::mem::swap(&mut held[slot].1, &mut row);
                }
                None => held.push((place, std::mem::take(&mut row))),
            }
            if let Some(dropped) = top.push(keyed) {
                free.push(slot_of(&dropped));
                spare = dropped.into_values();
            }
        }
        ctx.charge(DeadlineSite::Sort, joined)?;
        let mut rows = RowVec::new();
        for keyed in top.into_rows() {
            if let Some((place, row)) = held.get_mut(slot_of(&keyed)) {
                rows.push((*place, std::mem::take(row)));
            }
        }
        Ok(rows)
    }
}
