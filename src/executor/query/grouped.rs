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

use std::sync::Arc;

use crate::common::names::eq_names;
use crate::common::{CompactArc, SmartString};
use crate::core::{Error, Result, Row, RowVec, Value};
use crate::executor::aggregation::{FeedInput, RowSource};
use crate::executor::context::ExecutionContext;
use crate::executor::expression::JoinFilter;
use crate::executor::join_executor::JoinPath;
use crate::executor::operator::{Operator, QueryResultOperator};
use crate::executor::operators::hash_join::JoinType as OperatorJoinType;
use crate::executor::operators::index_nested_loop::IndexNestedLoopJoinOperator;
use crate::executor::prepared_join::{PreparedJoin, WhereSite};
use crate::executor::prepared_select::JoinBlocks;
use crate::executor::pushdown;
use crate::executor::utils::{
    add_table_qualifier, bare_name, combine_predicates_with_and, find_sole_column,
    get_table_alias_from_expr, index_join_residual,
};
use crate::executor::window::WindowOutput;
use crate::executor::Executor;
use crate::expr::subquery::has_subqueries;
use crate::expr::vm::{ExprVM, SubqueryExecutor};
use crate::functions::global_registry;
use crate::parser::ast::*;
use crate::parser::text::qualified;
use crate::planner::join::IndexProbe;
use crate::planner::QueryClassification;
use crate::storage::traits::result::ExecutorResult;

use super::join::{
    next_left_chunk, same_outer_source, JoinedRows, JoinedWhere, LeftWindow, MergedValues,
};
use super::join_columns::merged_names;
use super::join_plan::{CteNames, SemijoinReduction};
use super::join_read::SideRead;
use super::layout::{OutputLayout, SelectShape};
use super::{SelectOutput, SelectResult};

/// How a joined statement reaching the grouped family reads its joined rows
pub(super) enum FamilyParts {
    /// Outside the family's reach, in parts as any aggregate
    Outside,
    /// Gathered, as the family runs over held rows
    Gathered,
    /// In parts when its grouped blocks, held with the plan, can run, over
    /// the joined rows' names as the gathered family reads them, when a merge
    /// names them otherwise
    Blocks(
        Arc<Option<super::prepared_select::PreparedGrouped>>,
        Option<Arc<Vec<String>>>,
    ),
}

impl FamilyParts {
    pub(super) fn in_parts(&self) -> bool {
        match self {
            Self::Outside => true,
            Self::Gathered => false,
            Self::Blocks(held, _) => held.is_some(),
        }
    }

    /// The grouped blocks, and the names they read when a merge renames them
    pub(super) fn held(
        &self,
    ) -> (
        Option<&super::prepared_select::PreparedGrouped>,
        Option<&[String]>,
    ) {
        match self {
            Self::Blocks(held, names) => (held.as_ref().as_ref(), names.as_deref().map(|n| &n[..])),
            _ => (None, None),
        }
    }
}

impl Executor {
    /// The aggregation and window functions of `stmt` over a source's rows,
    /// the one dispatch every source hands its rows to: GROUP BY and then
    /// the windows over the groups, the windows alone, or the aggregation
    /// alone, whose layout `aggregate_layout` builds from its columns; the
    /// calls fed by the `held` feed when a plan holds one
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn group_and_window_rows(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        classification: &QueryClassification,
        rows: RowVec,
        columns: &[String],
        aggregate_layout: impl FnOnce(&[String]) -> Option<OutputLayout>,
        held: Option<&super::aggregation::HeldFeed>,
    ) -> Result<WindowOutput> {
        match (
            classification.has_aggregation,
            classification.has_window_functions,
        ) {
            (true, true) => {
                let input = FeedInput::<JoinedRows<'_, '_>>::Rows(&rows);
                self.execute_aggregation_then_windows(stmt, ctx, input, columns, held)
            }
            (false, true) => self.execute_select_with_window_functions(stmt, ctx, &rows, columns),
            _ => {
                let result =
                    self.execute_select_with_aggregation(stmt, ctx, rows, columns, held)?;
                let layout = aggregate_layout(result.columns());
                Ok((result, layout))
            }
        }
    }

    /// `group_and_window_rows` as the SELECT's output, its layout over the
    /// input `columns` named under `table_alias`, fed by the `held` feed
    #[allow(clippy::too_many_arguments)]
    pub(super) fn grouped_select(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        classification: &QueryClassification,
        rows: RowVec,
        columns: &[String],
        table_alias: Option<&str>,
        held: Option<&super::aggregation::HeldFeed>,
    ) -> SelectResult {
        let layout = |out: &[String]| Self::result_layout(stmt, columns, table_alias, out);
        let (result, layout) =
            self.group_and_window_rows(stmt, ctx, classification, rows, columns, layout, held)?;
        let columns = CompactArc::new(result.columns().to_vec());
        Ok((result, columns, false, SelectShape::laid_out(layout)))
    }

    /// A join's aggregate over the rows of `source`, of `columns`, read in
    /// parts as the join makes them: through the grouped blocks `family` of
    /// the statement's family, else its calls fed by programs the `plan`
    /// holds, its windows, as `classification` says, run over its groups
    pub(super) fn aggregate_joined(
        &self,
        plan: Option<&PreparedJoin>,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        source: JoinedRows<'_, '_>,
        columns: &[String],
        (classification, family): (
            &QueryClassification,
            Option<&super::prepared_select::PreparedGrouped>,
        ),
    ) -> SelectResult {
        if let Some(held) = family {
            let input = FeedInput::Each(source, usize::MAX);
            return self.grouped_family_output(held, stmt, ctx, input, columns);
        }
        let feed = plan.map(|plan| plan.feed(columns));
        if classification.has_window_functions {
            let input = FeedInput::Each(source, usize::MAX);
            let (result, layout) =
                self.execute_aggregation_then_windows(stmt, ctx, input, columns, feed.as_deref())?;
            let names = CompactArc::new(result.columns().to_vec());
            return Ok((result, names, false, SelectShape::laid_out(layout)));
        }
        let result = self.aggregate_each(stmt, ctx, source, columns, feed.as_deref())?;
        let layout = Self::result_layout(stmt, columns, None, result.columns());
        let names = CompactArc::new(result.columns().to_vec());
        Ok((result, names, false, SelectShape::laid_out(layout)))
    }

    /// A join's grouped output over its joined `rows` of `columns`, each
    /// merged pair apart, the first `left_width` its left side's as read:
    /// through the grouped blocks when the statement belongs to their family,
    /// held with the `plan`, over the scope its `blocks` laid out when it has
    /// them; else over the rows `merge` shows, as any grouped statement, its
    /// calls fed by programs the `plan` holds
    #[allow(clippy::too_many_arguments)]
    pub(super) fn grouped_join_select(
        &self,
        plan: Option<&PreparedJoin>,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        classification: &QueryClassification,
        (rows, columns): (RowVec, Vec<String>),
        merge: impl FnOnce(Vec<String>, RowVec) -> (Vec<String>, RowVec),
        (left_width, blocks): (usize, Option<&JoinBlocks>),
    ) -> SelectResult {
        let in_family = self.in_grouped_family(plan, stmt, classification);
        let apart = blocks.filter(|_| in_family);
        let mut merge = Some(merge);
        let (columns, rows) = match apart {
            Some(blocks) => {
                let copies = blocks.merged_copies(stmt, classification);
                let mut rows = rows;
                if !copies.is_empty() {
                    let merged = MergedValues {
                        coalesced: &[],
                        appended: &copies,
                    };
                    for (_, row) in rows.iter_mut() {
                        merged.push_onto(row);
                    }
                }
                (Self::apart_names(columns, blocks, &copies), rows)
            }
            None => match merge.take() {
                Some(merge) => merge(columns, rows),
                None => (columns, rows),
            },
        };
        if in_family {
            let held =
                self.grouped_family_blocks(plan, stmt, ctx, &columns, (left_width, blocks))?;
            if let Some(held) = held.as_ref() {
                let input = FeedInput::<JoinedRows<'_, '_>>::Rows(&rows);
                return self.grouped_family_output(held, stmt, ctx, input, &columns);
            }
        }
        let (columns, rows) = match merge {
            Some(merge) => merge(columns, rows),
            None => (columns, rows),
        };
        let feed = plan.map(|plan| plan.feed(&columns));
        let held = feed.as_deref();
        self.grouped_select(stmt, ctx, classification, rows, &columns, None, held)
    }

    /// The names of joined rows of `columns`, each pair `blocks` merges
    /// apart, that hold `copies` after them: a merged column's bare name is
    /// its copy's, else the column's it reads, as the blocks bind it
    fn apart_names(mut columns: Vec<String>, blocks: &JoinBlocks, copies: &[usize]) -> Vec<String> {
        if copies.is_empty() {
            return merged_names(columns, blocks.merges());
        }
        for &at in copies {
            columns.push(columns[at].clone());
        }
        merged_names(columns, &blocks.merges_with(copies))
    }

    /// How a joined `stmt` of the grouped family reads the joined rows of
    /// `columns`: in parts through its grouped blocks, over the names the
    /// gathered family reads, each pair its `blocks` merge apart; gathered
    /// when it is out of the family, or a `merged` column has no blocks
    pub(super) fn parts_family(
        &self,
        plan: Option<&PreparedJoin>,
        (stmt, classification): (&SelectStatement, &QueryClassification),
        ctx: &ExecutionContext,
        columns: &[String],
        (left_width, blocks, merged): (usize, Option<&JoinBlocks>, bool),
    ) -> Result<FamilyParts> {
        if !Self::grouped_family_reach(stmt, classification) {
            return Ok(FamilyParts::Outside);
        }
        if (merged && blocks.is_none()) || !self.in_grouped_family(plan, stmt, classification) {
            return Ok(FamilyParts::Gathered);
        }
        let names = blocks.filter(|held| !held.merges().is_empty()).map(|held| {
            let name = || {
                let copies = held.merged_copies(stmt, classification);
                Self::apart_names(columns.to_vec(), held, &copies)
            };
            match plan {
                Some(plan) => plan.apart_names(columns, name),
                None => Arc::new(name()),
            }
        });
        let read = names.as_deref().map_or(columns, |names| &names[..]);
        let held = self.grouped_family_blocks(plan, stmt, ctx, read, (left_width, blocks))?;
        Ok(FamilyParts::Blocks(held, names))
    }

    /// Whether the joined `stmt`, as `classification` says, runs through the
    /// grouped blocks of its family, decided once with the `plan`
    fn in_grouped_family(
        &self,
        plan: Option<&PreparedJoin>,
        stmt: &SelectStatement,
        classification: &QueryClassification,
    ) -> bool {
        Self::grouped_family_reach(stmt, classification) && {
            let decide = || self.grouped_family(stmt).is_ok();
            plan.map_or_else(decide, |plan| plan.grouped(decide))
        }
    }

    /// The grouped blocks of the joined `stmt` over its joined `columns`, the
    /// first `left_width` its left side's, held with the `plan`, over the
    /// scope its `blocks` laid out when it has them; none when they cannot run
    fn grouped_family_blocks(
        &self,
        plan: Option<&PreparedJoin>,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        columns: &[String],
        (left_width, blocks): (usize, Option<&JoinBlocks>),
    ) -> Result<Arc<Option<super::prepared_select::PreparedGrouped>>> {
        let build = || {
            let mut leaves = Vec::new();
            let mut left_leaves = 0;
            if let Some(Expression::JoinSource(join)) = stmt.table_expr.as_deref() {
                self.join_leaves(&join.left, ctx, &mut leaves);
                left_leaves = leaves.len();
                self.join_leaves(&join.right, ctx, &mut leaves);
            }
            let sides = (left_leaves, left_width);
            self.prepare_grouped_join(stmt, columns, (&leaves, sides), blocks, ctx)
        };
        match plan {
            Some(plan) => plan.grouped_blocks(columns, ctx.params().len(), build),
            None => Ok(Arc::new(build()?)),
        }
    }

    /// The output of the joined `stmt` through its grouped blocks `held`,
    /// over the joined rows of `columns` held or read as they come in `input`
    fn grouped_family_output(
        &self,
        held: &super::prepared_select::PreparedGrouped,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        input: FeedInput<'_, impl RowSource>,
        columns: &[String],
    ) -> SelectResult {
        let run = self.grouped_runner(held, ctx)?.ok_or_else(|| {
            Error::internal("a table's columns changed while the statement prepared")
        })?;
        let held_run = (held, Self::branch_bound(stmt, ctx));
        let (result, names, applied, mut shape) =
            self.group_held_rows(held_run, &run, ctx, input, columns, |out| {
                Self::result_layout(&held.stmt, columns, None, out)
            })?;
        // The rows were laid out by the items the stars were written out in,
        // each of which stands for the item it comes from
        if let (Some(items), Some(shape)) = (held.star_items(), shape.as_mut()) {
            shape.written_from(items, stmt.columns.len());
        }
        Self::with_late_keys(held, &run, (result, names, applied, shape), ctx)
    }

    /// Each source the join `expr` reads, left to right, with its column
    /// names when known before the join reads it, a table's or a CTE's, and
    /// their count, also known for a derived table selecting no star and a
    /// VALUES list
    fn join_leaves(
        &self,
        expr: &Expression,
        ctx: &ExecutionContext,
        leaves: &mut Vec<super::prepared_select::JoinLeaf>,
    ) {
        if let Expression::JoinSource(join) = expr {
            self.join_leaves(&join.left, ctx, leaves);
            self.join_leaves(&join.right, ctx, leaves);
            return;
        }
        let columns = match expr {
            Expression::TableSource(ts) => match ctx.get_cte_by_lower(&ts.name.value_lower) {
                Some((columns, _)) => Some(columns.to_vec()),
                None => self
                    .base_table_side_schema(expr, CteNames::Context(ctx))
                    .map(|schema| schema.column_names_arc().to_vec()),
            },
            _ => None,
        };
        let width = match expr {
            _ if columns.is_some() => columns.as_ref().map(Vec::len),
            Expression::SubquerySource(ss) => {
                let items = &ss.subquery.columns;
                let star = |c: &Expression| {
                    matches!(c, Expression::Star(_) | Expression::QualifiedStar(_))
                };
                (!items.iter().any(star)).then_some(items.len())
            }
            Expression::ValuesSource(values) => values.rows.first().map(Vec::len),
            _ => None,
        };
        leaves.push(super::prepared_select::JoinLeaf {
            name: get_table_alias_from_expr(expr).map(|name| name.to_lowercase()),
            columns,
            width,
        });
    }

    /// The rows of `columns` in `input` grouped as `held` prepared them,
    /// asking the `run`'s blocks, as many groups as `bound` when it is a set
    /// operation's branch
    fn group_held_rows(
        &self,
        (held, bound): (
            &super::prepared_select::PreparedGrouped,
            super::prepared_select::BranchBound,
        ),
        run: &super::prepared_select::PreparedRunner<'_>,
        ctx: &ExecutionContext,
        input: FeedInput<'_, impl RowSource>,
        columns: &[String],
        layout: impl FnOnce(&[String]) -> Option<OutputLayout>,
    ) -> SelectResult {
        let slots_ctx;
        let ctx = match held.reads_run_slots() {
            true => {
                slots_ctx = ctx
                    .with_slot_params(run.params().unwrap_or_default().iter().cloned().collect());
                &slots_ctx
            }
            false => ctx,
        };
        let (result, windows) = self.grouped_rows((held, bound), run, input, columns, ctx)?;
        // The windows lay out their own rows
        let layout = match held.classification.has_window_functions {
            true => windows,
            false => layout(result.columns()),
        };
        let columns = CompactArc::new(result.columns().to_vec());
        Ok((result, columns, false, SelectShape::laid_out(layout)))
    }

    /// A grouped statement whose subqueries run as `grouped` prepared them:
    /// over a source's rows, or a table's, the runner's aggregation asking
    /// the blocks of each group
    pub(super) fn execute_prepared_grouped(
        &self,
        grouped: super::prepared_select::GroupedRun<'_>,
        branch: &SelectStatement,
        ctx: &ExecutionContext,
    ) -> SelectResult {
        let held = Arc::clone(&grouped.held);
        let held = &*held;
        let run = self.grouped_runner(held, ctx)?.ok_or_else(|| {
            Error::internal("a table's columns changed while the statement prepared")
        })?;
        let held_run = (held, Self::branch_bound(branch, ctx));
        let output = self.grouped_output(held_run, &run, grouped, ctx)?;
        Self::with_late_keys(held, &run, output, ctx)
    }

    /// The rows a set operation needs from `branch`, its first branch as the
    /// general path runs it, which carries that bound as its LIMIT; a
    /// statement of its own holds its LIMIT in the prepared one
    fn branch_bound(
        branch: &SelectStatement,
        ctx: &ExecutionContext,
    ) -> super::prepared_select::BranchBound {
        (!branch.set_operations.is_empty()).then(|| super::row_count::rows_needed(branch, ctx))
    }

    /// `output`, the rows the run `run` of `held` returned, with each late key
    /// written into its column of every row, which a sort reads whole anyway
    fn with_late_keys(
        held: &super::prepared_select::PreparedGrouped,
        run: &super::prepared_select::PreparedRunner<'_>,
        output: SelectOutput,
        ctx: &ExecutionContext,
    ) -> SelectResult {
        let Some(late) = held.late_keys() else {
            return Ok(output);
        };
        let (result, columns, applied, shape) = output;
        let mut rows = Self::materialize_result(result, ctx.deadline_of_call())?;
        late.fill(run, &mut rows, ctx)?;
        let result = ExecutorResult::with_arc_columns(CompactArc::clone(&columns), rows);
        Ok((Box::new(result), columns, applied, shape))
    }

    /// The rows the grouped run `run` of `held` returns, its groups as many
    /// as `bound` when it is a set operation's branch
    fn grouped_output(
        &self,
        (held, bound): (
            &super::prepared_select::PreparedGrouped,
            super::prepared_select::BranchBound,
        ),
        run: &super::prepared_select::PreparedRunner<'_>,
        grouped: super::prepared_select::GroupedRun<'_>,
        ctx: &ExecutionContext,
    ) -> SelectResult {
        // A value read once for the statement reads its run slot as a parameter
        let slots_ctx;
        let ctx = match held.reads_run_slots() {
            true => {
                slots_ctx = ctx
                    .with_slot_params(run.params().unwrap_or_default().iter().cloned().collect());
                &slots_ctx
            }
            false => ctx,
        };
        let alias = grouped.scope_name().map(SmartString::from);
        if let Some(((result, layout), columns)) =
            self.grouped_over_source((held, bound), run, grouped, ctx)?
        {
            let output = CompactArc::new(result.columns().to_vec());
            // The windows lay out their own rows
            let layout = match held.classification.has_window_functions {
                true => layout,
                false => {
                    Self::shared_result_layout(&held.stmt, &columns, alias.as_deref(), &output)
                }
            };
            return Ok((result, output, false, SelectShape::laid_out(layout)));
        }
        let Some(Expression::TableSource(table_source)) = held.stmt.table_expr.as_deref() else {
            return Err(Error::internal("a grouped statement without its table"));
        };
        #[cfg(feature = "test-failpoints")]
        crate::executor::failpoints::grouped_table_opening();
        let name = &table_source.name.value_lower;
        let table = self.prepared_table(name, ctx, None)?;
        held.table_fits(&table.schema_arc())?;
        let (result, layout) = self.grouped_table((held, bound), run, &*table, ctx)?;
        let columns = CompactArc::new(result.columns().to_vec());
        // The windows lay out their own rows
        let layout = match held.classification.has_window_functions {
            true => layout,
            false => {
                let names = held.read_names(table.schema());
                let alias = table_source.alias.as_ref().map_or(name, |a| &a.value_lower);
                Self::shared_result_layout(&held.stmt, &names, Some(alias), &columns)
            }
        };
        Ok((result, columns, false, SelectShape::laid_out(layout)))
    }

    /// A GROUP BY + LIMIT join whose groups are the left rows: the right side
    /// is probed per left row through its index, each group is folded as the
    /// joined rows stream past, HAVING runs on the group at once, and the
    /// scan stops after LIMIT + OFFSET groups. Nothing is materialised or
    /// hashed and the answer is complete by construction. None when the shape
    /// needs something this path does not do; the caller then reduces and
    /// hashes as before.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_grouped_index_join(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        join_source: &JoinTableSource,
        join_type: &str,
        right_alias: Option<&str>,
        left: SideRead<'_>,
        right_filter: Option<&Expression>,
        cross_filter: Option<&Expression>,
        prepared: Option<&PreparedJoin>,
        (plan, probe): (&SemijoinReduction, &IndexProbe),
    ) -> Result<Option<SelectOutput>> {
        // The statement's blocks run the filters' subqueries, on each site
        let run = left.run.map(|(run, _)| run);
        let filters_have_subquery = run.is_none()
            && [left.filter, right_filter, cross_filter]
                .into_iter()
                .flatten()
                .any(Self::filter_has_subquery);
        let Some((aggregations, group_names)) = self.grouped_index_join_applies(
            stmt,
            join_type,
            join_source.condition.as_deref(),
            right_filter.is_some(),
            filters_have_subquery,
            Some(ctx),
        )?
        else {
            return Ok(None);
        };
        let Some((table_name, lookup_strategy, inner_key_col, outer_key_col)) =
            self.probe_strategy(probe, true, false, false)
        else {
            return Ok(None);
        };

        // One transaction for the outer fetches and the inner probes; inside an
        // explicit transaction the outer side is read whole
        let mut snapshot = match ctx.statement_snapshot() {
            Some(snapshot) => snapshot.clone(),
            None => self.new_statement_snapshot(self.isolation_level(), ctx.statement_view())?,
        };
        let mut ctx_join = ctx.with_statement_snapshot(snapshot.clone());
        // Opened before the outer side is read, so an index no longer the
        // planned one leaves the reduction nothing read twice
        let Some(inner_table) = self.index_join_inner(
            &snapshot,
            ctx,
            &table_name,
            &lookup_strategy,
            &inner_key_col,
            None,
        )?
        else {
            return Ok(None);
        };
        // The outer side is the left table, read whole row: its columns are
        // named from its schema, so every column below is found before it is
        // read, and a read under another schema is a schema change
        let (Expression::TableSource(left_ts), Some(left_schema)) = (
            join_source.left.as_ref(),
            self.base_table_side_schema(&join_source.left, CteNames::Context(ctx)),
        ) else {
            return Ok(None);
        };
        let left_alias = left_ts
            .alias
            .as_ref()
            .unwrap_or(&left_ts.name)
            .value
            .as_str();
        let outer_cols: Vec<String> = left_schema
            .columns
            .iter()
            .map(|col| qualified(left_alias, &col.name))
            .collect();
        let Some(outer_key_idx) = find_sole_column(&outer_key_col, &outer_cols) else {
            return Ok(None);
        };
        if let Some(run) = run {
            run.blocks.side_fits(1, &inner_table.schema_arc())?;
        }
        let inner_token = inner_table.layout_token();
        let inner_alias = right_alias.unwrap_or(&table_name);
        let inner_cols: Vec<String> = inner_table
            .schema()
            .columns
            .iter()
            .map(|col| qualified(inner_alias, &col.name))
            .collect();
        // The inner key column, checked on each fetched row: the ids name the
        // rows the index held for the key, not the rows' keys now
        let inner_key_idx = inner_cols
            .iter()
            .position(|c| eq_names(bare_name(c), &inner_key_col));
        let outer_len = outer_cols.len();
        let mut all_columns = outer_cols;
        all_columns.extend(inner_cols.iter().cloned());

        // Where each group column and aggregate argument lives in the joined row
        let mut group_idx = Vec::with_capacity(group_names.len());
        for name in &group_names {
            match Self::find_column_index_by_name(name, &all_columns) {
                Some(idx) => group_idx.push(idx),
                None => return Ok(None),
            }
        }
        let mut agg_idx = Vec::with_capacity(aggregations.len());
        for agg in &aggregations {
            if agg.column == "*" {
                agg_idx.push(None);
            } else {
                match Self::find_column_index_by_name(&agg.column, &all_columns) {
                    Some(idx) => agg_idx.push(Some(idx)),
                    None => return Ok(None),
                }
            }
        }
        let in_explicit_transaction = self.active_transaction.lock().is_some();
        let mut outer_limit = if in_explicit_transaction {
            None
        } else {
            Some(plan.cap)
        };
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::executor::failpoints::join_side_ran();
        let (outer_result, outer_cols, outer_bounded, outer_token) =
            self.read_join_side(&join_source.left, &ctx_join, left, None, outer_limit, 0)?;
        if outer_cols[..] != all_columns[..outer_len] {
            return Err(Error::SchemaChanged {
                table: left_ts.name.value.to_string(),
            });
        }
        if !outer_bounded {
            outer_limit = None;
        }
        // Without a cross filter the operator builds only the columns the
        // groups and aggregates read
        let projection = if cross_filter.is_none() {
            use crate::executor::operators::index_nested_loop::ColumnSource;
            let mut sources: Vec<ColumnSource> = Vec::new();
            let mut place = |idx: usize| -> usize {
                let source = if idx < outer_cols.len() {
                    ColumnSource::Outer(idx)
                } else {
                    ColumnSource::Inner(idx - outer_cols.len())
                };
                match sources.iter().position(|s| *s == source) {
                    Some(at) => at,
                    None => {
                        sources.push(source);
                        sources.len() - 1
                    }
                }
            };
            for idx in group_idx.iter_mut() {
                *idx = place(*idx);
            }
            for idx in agg_idx.iter_mut().flatten() {
                *idx = place(*idx);
            }
            Some(sources)
        } else {
            None
        };
        let mut result_columns: Vec<String> = group_names.clone();
        for agg in &aggregations {
            result_columns.push(
                agg.alias
                    .clone()
                    .unwrap_or_else(|| agg.get_expression_name()),
            );
        }
        let having = match &stmt.having {
            Some(having) => {
                let group_items: Vec<crate::executor::aggregation::GroupByItem> = group_names
                    .iter()
                    .map(|name| crate::executor::aggregation::GroupByItem::Column(name.clone()))
                    .collect();
                let slots = crate::executor::aggregation::aggregate_slot_keys(
                    &group_items,
                    &aggregations,
                    &stmt.columns,
                );
                // Bound after compiling: a value that fails to fold, such as
                // an invalid pattern, errs only where the run reaches it
                let program = super::aggregation::compile_over_groups(
                    having,
                    (stmt, &result_columns),
                    global_registry(),
                    &slots,
                    false,
                    None,
                )?;
                Some(crate::expr::program::Program::bound(program, ctx.params()))
            }
            None => None,
        };
        let mut cross = match cross_filter {
            Some(cross) => {
                let blocks = run.map(|run| run.blocks);
                let program = self.join_where(
                    prepared,
                    WhereSite::IndexJoin,
                    stmt,
                    cross,
                    &all_columns,
                    blocks,
                )?;
                Some(JoinedWhere::new(program, run.map(|run| run.run), ctx))
            }
            None => None,
        };
        let cross_blocks = run.and_then(|run| run.site(false));
        let pair_blocks = run.and_then(|run| run.site(true));
        // A right-side filter the storage layer takes whole runs inside the
        // inner fetch, built once so every chunk sees the same predicate; a
        // partial or refused one stays a residual on the joined row
        let inner_filter = right_filter
            .filter(|rf| run.is_none() || !has_subqueries(rf))
            .and_then(|rf| {
                let rf = crate::executor::utils::strip_table_qualifier(rf, inner_alias);
                match pushdown::try_pushdown(&rf, inner_table.schema(), Some(ctx)) {
                    (Some(expr), false) => Some(expr),
                    _ => None,
                }
            });
        // The probe answers one equality, so the rest of the ON clause and a
        // right-side filter the fetch did not take are asked of each pair;
        // with the statement's blocks, the clauses they rewrote
        let (on, outer_names, inner_names, right) = match run {
            Some(run) => (
                run.blocks.on.as_ref(),
                &run.blocks.left,
                &run.blocks.right,
                run.blocks.sides[1].clone(),
            ),
            None => (
                join_source.condition.as_deref(),
                &outer_cols,
                &inner_cols,
                right_filter.map(|rf| add_table_qualifier(rf, inner_alias)),
            ),
        };
        let residual = combine_predicates_with_and(
            on.and_then(|on| {
                // The left side is the outer one here
                index_join_residual(
                    on,
                    outer_names,
                    inner_names,
                    (Some(outer_key_idx), inner_key_idx),
                )
            })
            .into_iter()
            .chain(right.filter(|_| inner_filter.is_none()))
            .collect(),
        );
        let build_residual_filter = || {
            residual
                .as_ref()
                .map(|expr| match run {
                    Some(run) => run
                        .blocks
                        .compile(expr, true, global_registry())
                        .map(|p| JoinFilter::from_program(p).with_context(ctx)),
                    None => super::aggregation::compile_over_pair(expr, &outer_cols, &inner_cols)
                        .map(|p| JoinFilter::from_program(p).with_context(ctx)),
                })
                .transpose()
        };
        let mut funcs: Vec<crate::functions::aggregate::AggregateState> =
            Vec::with_capacity(aggregations.len());
        for agg in &aggregations {
            funcs.push(
                agg.state(global_registry())
                    .ok_or_else(|| Error::internal(format!("aggregate {} vanished", agg.name)))?,
            );
        }
        let count_star = Value::Integer(1);
        let op_join_type = OperatorJoinType::parse(join_type);
        let want = plan.want;
        let failed = crate::executor::aggregation::extra_args_failure(&aggregations);

        // Fold one finished group into an output row; true when HAVING kept it
        let finish = |first: &Row,
                      funcs: &mut [crate::functions::aggregate::AggregateState],
                      groups: &mut RowVec|
         -> Result<bool> {
            if let Some(error) = failed {
                return Err(error.clone());
            }
            let mut values = Vec::with_capacity(result_columns.len());
            for &idx in &group_idx {
                values.push(first.get(idx).cloned().unwrap_or_else(Value::null_unknown));
            }
            for func in funcs.iter() {
                values.push(func.result()?);
            }
            let row = Row::from_values(values);
            if let Some(having) = &having {
                thread_local! {
                    static VM: std::cell::RefCell<ExprVM> = std::cell::RefCell::new(ExprVM::new());
                }
                let exec = super::aggregation::slot_context(&row, ctx);
                // A function HAVING calls may run such a join again on this thread
                let passes = VM.with(|vm| match vm.try_borrow_mut() {
                    Ok(mut vm) => vm.execute_bool_checked(having, &exec),
                    Err(_) => ExprVM::new().execute_bool_checked(having, &exec),
                })?;
                if !passes {
                    return Ok(false);
                }
            }
            groups.push((groups.len() as i64, row));
            Ok(true)
        };

        let mut groups = RowVec::new();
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
                    &inner_key_col,
                    Some(inner_token),
                )? {
                    Some(table) => table,
                    None => return Ok(None),
                },
            };
            JoinPath::GroupedIndexJoin.taken();
            let mut op = IndexNestedLoopJoinOperator::new(
                outer_op,
                table,
                inner_cols.len(),
                op_join_type,
                outer_key_idx,
                lookup_strategy.clone(),
                build_residual_filter()?,
            )
            .with_inner_key(inner_key_idx)
            .with_blocks(pair_blocks)
            .with_deadline(ctx.deadline_of_call());
            if let Some(filter) = &inner_filter {
                op = op.with_inner_filter(filter.clone());
            }
            if let Some(sources) = &projection {
                op = op.with_projection(sources.clone());
            }
            op.open()?;
            // The group columns cover the left primary key, so a change in them
            // is a new left row
            let mut current: Option<Row> = None;
            let mut enough = false;
            while let Some(row_ref) = op.next()? {
                let row = row_ref.into_owned();
                if let Some(cross) = cross.as_mut()
                    && !cross.matches(&row, cross_blocks)?
                {
                    continue;
                }
                let new_group = match &current {
                    Some(first) => group_idx.iter().any(|&idx| first.get(idx) != row.get(idx)),
                    None => true,
                };
                if new_group {
                    if let Some(first) = current.take()
                        && finish(&first, &mut funcs, &mut groups)?
                        && groups.len() >= want
                    {
                        enough = true;
                        break;
                    }
                    for func in funcs.iter_mut() {
                        func.reset();
                    }
                    current = Some(row.clone());
                }
                for (i, func) in funcs.iter_mut().enumerate() {
                    let value = match agg_idx[i] {
                        Some(idx) => row.get(idx),
                        None => Some(&count_star),
                    };
                    if let Some(value) = value {
                        func.accumulate(value);
                    }
                }
            }
            if !enough && let Some(first) = current.take() {
                finish(&first, &mut funcs, &mut groups)?;
            }
            op.close()?;
            // A probe the inner table could not answer: the groups so far are
            // no answer, and the caller reduces and hashes instead
            if op.needs_fallback() {
                return Ok(None);
            }
            if enough || groups.len() >= want {
                break;
            }
            let cap = match outer_limit {
                Some(cap) if op.outer_rows_seen() == cap => cap,
                _ => break,
            };
            let boundary = op.last_outer_row().cloned();
            fetched = fetched.saturating_add(cap);
            let next = next_left_chunk(fetched, groups.len(), want);
            outer_limit = Some(next);
            #[cfg(feature = "test-failpoints")]
            crate::executor::failpoints::join_next_chunk();
            let window = LeftWindow {
                offset: fetched,
                cap: next,
                boundary,
            };
            if let Some((more, _, bounded, token)) =
                self.left_chunk(&join_source.left, &ctx_join, left, &window, consistent)?
            {
                same_outer_source(&join_source.left, outer_token, token, bounded)?;
                outer_result = more;
                continue;
            }
            snapshot = self.new_statement_snapshot(
                crate::core::IsolationLevel::SnapshotIsolation,
                ctx.statement_view(),
            )?;
            ctx_join = ctx.with_statement_snapshot(snapshot.clone());
            consistent = true;
            groups.clear();
            outer_limit = Some(fetched.saturating_add(next));
            fetched = 0;
            let (restarted, _, bounded, token) =
                self.read_join_side(&join_source.left, &ctx_join, left, None, outer_limit, 0)?;
            same_outer_source(&join_source.left, outer_token, token, bounded)?;
            outer_result = restarted;
        }

        let (final_columns, final_rows) = self.apply_post_aggregation_expressions(
            stmt,
            ctx,
            &all_columns,
            &aggregations,
            result_columns,
            groups,
            None,
        )?;
        let mut rows = final_rows.into_vec();
        rows.drain(..plan.offset.min(rows.len()));
        rows.truncate(plan.limit);
        let columns = CompactArc::new(final_columns);
        let result =
            ExecutorResult::with_arc_columns(CompactArc::clone(&columns), RowVec::from_vec(rows));
        Ok(Some((Box::new(result), columns, true, None)))
    }
}
