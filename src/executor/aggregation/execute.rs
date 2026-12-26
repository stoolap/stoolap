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
use crate::common::{KeyMap, StringMap};
use crate::core::{Result, RowVec, Value};
use crate::executor::context::ExecutionContext;
use crate::executor::expr_key::ExprKey;
use crate::executor::expression::{ExprVM, SubqueryExecutor};
use crate::executor::result::ExecutorResult;
use crate::executor::utils::build_column_index_map;
use crate::executor::window::{HeldWindow, WindowOutput};
use crate::parser::ast::*;
use crate::storage::traits::QueryResult;

use super::calls::SqlAggregateFunction;
use super::feed::{FeedInput, HeldFeed, HeldNames, RowSource, ScannedRows};
use super::grouping::{aggregate_slot_keys, ungrouped_column, ungrouped_read, GroupByItem};
use super::projection::{
    compile_over_groups, has_group_by, run_context, slot_params, statement_grouping_calls,
    AggregateSlots,
};
use super::{AggregatePath, Executor};

impl Executor {
    /// Execute SELECT with aggregation (GROUP BY support), the calls fed by
    /// the `held` feed when a plan holds one
    pub(crate) fn execute_select_with_aggregation(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        base_rows: RowVec,
        base_columns: &[String],
        held: Option<&HeldFeed>,
    ) -> Result<Box<dyn QueryResult>> {
        let input = FeedInput::<ScannedRows<'_>>::Rows(&base_rows);
        self.select_aggregate(stmt, ctx, input, base_columns, held)
    }

    /// `execute_select_with_aggregation` over the rows `source` hands over,
    /// read in its parts whenever the feed splits its rows
    pub(in crate::executor) fn aggregate_each(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        source: impl RowSource,
        base_columns: &[String],
        held: Option<&HeldFeed>,
    ) -> Result<Box<dyn QueryResult>> {
        let input = FeedInput::Each(source, usize::MAX);
        self.select_aggregate(stmt, ctx, input, base_columns, held)
    }

    fn select_aggregate(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        input: FeedInput<'_, impl RowSource>,
        base_columns: &[String],
        held: Option<&HeldFeed>,
    ) -> Result<Box<dyn QueryResult>> {
        // Parse aggregations and group by columns
        let (aggregations, _non_agg_columns) = self.parse_aggregations(stmt, Some(ctx))?;
        self.aggregate_input(
            AggregatePath::General,
            (stmt, stmt),
            (&aggregations, HeldNames::default()),
            ctx,
            input,
            base_columns,
            (None, held),
        )
    }

    /// `stmt`'s groups of `aggregations` over the rows of `input`, whose
    /// columns are `base_columns`: one group, its GROUP BY's or its grouping
    /// sets', those its HAVING keeps, ended by `path` as every path ends
    #[allow(clippy::too_many_arguments)]
    pub(in crate::executor) fn aggregate_input(
        &self,
        path: AggregatePath,
        (stmt, written_stmt): (&SelectStatement, &SelectStatement),
        (aggregations, names): (&[SqlAggregateFunction], HeldNames<'_>),
        ctx: &ExecutionContext,
        input: FeedInput<'_, impl RowSource>,
        base_columns: &[String],
        (blocks, held): (Option<&dyn SubqueryExecutor>, Option<&HeldFeed>),
    ) -> Result<Box<dyn QueryResult>> {
        let run = (blocks, held);
        let read = (base_columns, names);
        let (columns, rows, group_by_columns) =
            self.aggregate_groups(stmt, aggregations, ctx, input, read, run)?;
        let held = names.calls;
        self.finish_aggregation(
            path,
            AggregateSlots {
                stmt,
                written_stmt,
                aggregations,
                group_by_count: group_by_columns.len(),
                source_columns: base_columns,
                blocks,
                alone: held.and_then(|calls| calls.alone.as_ref()),
                held,
            },
            ctx,
            columns,
            rows,
        )
    }

    /// Whether `stmt`'s LIMIT bounds the groups the hash grouping makes: no
    /// ORDER BY, HAVING, DISTINCT or window function reads past the first
    pub(in crate::executor) fn limit_caps_groups(stmt: &SelectStatement) -> bool {
        stmt.limit.is_some()
            && stmt.order_by.is_empty()
            && stmt.having.is_none()
            && !stmt.distinct
            && !super::query_classification::get_classification(stmt).has_window_functions
    }

    /// `stmt`'s groups of `aggregations` over the rows of `input`, whose
    /// columns are `base_columns`: one group, its GROUP BY's or its grouping
    /// sets', those its HAVING keeps, with their columns and the group items
    #[allow(clippy::type_complexity)]
    fn aggregate_groups(
        &self,
        stmt: &SelectStatement,
        aggregations: &[SqlAggregateFunction],
        ctx: &ExecutionContext,
        input: FeedInput<'_, impl RowSource>,
        (base_columns, names): (&[String], HeldNames<'_>),
        run: (Option<&dyn SubqueryExecutor>, Option<&HeldFeed>),
    ) -> Result<(Vec<String>, RowVec, Vec<GroupByItem>)> {
        let blocks = run.0;
        let group_by_columns = self.parse_group_by(stmt, base_columns)?;

        // OFFSET is applied after aggregation, so the groups it skips must be
        // built too: the pushed limit is LIMIT + OFFSET
        let aggregation_limit = if Self::limit_caps_groups(stmt) {
            super::row_count::rows_needed(stmt, ctx)
        } else {
            None
        };

        // Build result
        // The global group finds its columns itself
        let built;
        let col_index_map = match names.map {
            Some(map) => map,
            None if group_by_columns.is_empty() => {
                built = StringMap::default();
                &built
            }
            None => {
                built = build_column_index_map(base_columns);
                &built
            }
        };
        let (result_columns, result_rows) = if group_by_columns.is_empty() {
            // Global aggregation (no GROUP BY)
            let read = (base_columns, names);
            self.execute_global_aggregation(aggregations, input, read, ctx, run)?
        } else if stmt.group_by.modifier != GroupByModifier::None {
            // ROLLUP or CUBE aggregation
            self.execute_rollup_aggregation(
                aggregations,
                &group_by_columns,
                input,
                base_columns,
                col_index_map,
                stmt,
                ctx,
                run,
            )?
        } else {
            // Regular grouped aggregation - pass limit for early termination
            self.execute_grouped_aggregation(
                aggregations,
                &group_by_columns,
                stmt,
                input,
                base_columns,
                col_index_map,
                ctx,
                aggregation_limit,
                run,
            )?
        };

        let groups = (group_by_columns.as_slice(), aggregations);
        let having_rows =
            self.having_groups(stmt, groups, ctx, (&result_columns, result_rows), blocks)?;
        // The kept groups ask the output's blocks, through windows too
        if let Some(blocks) = blocks {
            blocks.rows_asking(having_rows.len());
        }
        Ok((result_columns, having_rows, group_by_columns))
    }

    /// The groups of `rows`, slot rows of `columns` holding the group items
    /// and then `aggregations`, that `stmt`'s HAVING keeps: all without one
    pub(in crate::executor) fn having_groups(
        &self,
        stmt: &SelectStatement,
        (group_by_columns, aggregations): (&[GroupByItem], &[SqlAggregateFunction]),
        ctx: &ExecutionContext,
        (columns, rows): (&[String], RowVec),
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<RowVec> {
        let Some(having) = stmt.having.as_deref() else {
            return Ok(rows);
        };
        // Each group asks the HAVING's blocks
        if let Some(blocks) = blocks {
            blocks.rows_asking(rows.len());
        }
        // HAVING reads every group item, aggregate and GROUPING() flag from its slot
        let mut slots = aggregate_slot_keys(group_by_columns, aggregations, &stmt.columns);
        let flags_held = stmt.group_by.modifier != GroupByModifier::None;
        let groups = (group_by_columns, aggregations.len());
        self.bind_grouping_flags(stmt, groups, &mut slots, flags_held);
        let tmp_result = Box::new(ExecutorResult::new(columns.to_vec(), rows));
        let mut having_result =
            self.apply_having(tmp_result, (stmt, having), columns, &slots, ctx, blocks)?;

        // Collect rows after HAVING filter
        let mut filtered_rows = RowVec::new();
        let mut row_id = 0i64;
        while having_result.next() {
            filtered_rows.push((row_id, having_result.take_row()));
            row_id += 1;
        }
        Ok(filtered_rows)
    }

    /// Aggregate the rows of `input`, held or read as they come, then run the
    /// window functions over the aggregate's output, the calls fed by the
    /// `held` feed when a plan holds one
    pub(in crate::executor) fn execute_aggregation_then_windows(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        input: FeedInput<'_, impl RowSource>,
        base_columns: &[String],
        held: Option<&HeldFeed>,
    ) -> Result<WindowOutput> {
        let (aggregations, _) = self.parse_aggregations(stmt, Some(ctx))?;
        let path = AggregatePath::General;
        let run = (None, held, None);
        self.windows_over_groups(path, stmt, &aggregations, ctx, input, base_columns, run)
    }

    /// The window functions of `stmt` over its groups of `aggregations`,
    /// grouped from the rows of `input` as any aggregation groups them, and
    /// each GROUPING() call read from its group's flag; `path` grouped them,
    /// the windows' programs those `windows` keeps for the statement
    #[allow(clippy::too_many_arguments)]
    pub(in crate::executor) fn windows_over_groups(
        &self,
        path: AggregatePath,
        stmt: &SelectStatement,
        aggregations: &[SqlAggregateFunction],
        ctx: &ExecutionContext,
        input: FeedInput<'_, impl RowSource>,
        base_columns: &[String],
        (blocks, held, windows): (
            Option<&dyn SubqueryExecutor>,
            Option<&HeldFeed>,
            Option<&HeldWindow>,
        ),
    ) -> Result<WindowOutput> {
        let run = (blocks, held);
        let read = (base_columns, HeldNames::default());
        let (mut columns, mut rows, items) =
            self.aggregate_groups(stmt, aggregations, ctx, input, read, run)?;
        let mut slots = aggregate_slot_keys(&items, aggregations, &stmt.columns);
        let item_names = columns.get(..items.len()).unwrap_or_default();
        Self::bind_group_columns(stmt, base_columns, &items, item_names, &mut slots);
        if let Some(name) = ungrouped_read(stmt, &items, base_columns, true) {
            return Err(ungrouped_column(&name));
        }
        // A plain GROUP BY's groups hold every item: a GROUPING() call the
        // windows read reads a flag of 0 each group carries for it here
        let mut flags_held = stmt.group_by.modifier != GroupByModifier::None;
        if !flags_held && has_group_by(stmt) && !statement_grouping_calls(stmt).is_empty() {
            debug_assert_eq!(columns.len(), items.len() + aggregations.len());
            for at in 0..items.len() {
                columns.push(format!("__grouping_{at}__"));
            }
            for (_, row) in rows.iter_mut() {
                for _ in 0..items.len() {
                    row.push(Value::Integer(0));
                }
            }
            flags_held = true;
        }
        let groups = (&items[..], aggregations.len());
        self.bind_grouping_flags(stmt, groups, &mut slots, flags_held);
        path.taken();
        self.execute_select_with_window_functions_over_groups(
            stmt,
            ctx,
            (&rows, &columns),
            &slots,
            (blocks, windows),
        )
    }

    /// Apply HAVING clause to aggregated results
    #[allow(clippy::too_many_arguments)]
    fn apply_having(
        &self,
        result: Box<dyn QueryResult>,
        (stmt, having): (&SelectStatement, &Expression),
        columns: &[String],
        slots: &KeyMap<ExprKey, usize>,
        ctx: &ExecutionContext,
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<Box<dyn QueryResult>> {
        // Materialize the result
        let mut rows = RowVec::new();
        let mut result = result;
        let mut row_id = 0i64;
        while result.next() {
            rows.push((row_id, result.take_row()));
            row_id += 1;
        }

        let having_filter = compile_over_groups(
            having,
            (stmt, columns),
            crate::functions::registry::global_registry(),
            slots,
            blocks.is_some(),
            Some(slot_params(ctx, blocks)),
        )?;
        let mut filtered_rows = RowVec::new();
        let mut new_id = 0i64;
        let mut vm = ExprVM::new();
        for (_, row) in rows {
            ctx.charge(DeadlineSite::Aggregate, 1)?;
            if vm.execute_bool_checked(&having_filter, &run_context(&row, ctx, blocks))? {
                filtered_rows.push((new_id, row));
                new_id += 1;
            }
        }

        Ok(Box::new(ExecutorResult::new(
            columns.to_vec(),
            filtered_rows,
        )))
    }
}
