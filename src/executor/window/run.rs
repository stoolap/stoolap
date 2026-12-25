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

//! The reads of a windowed statement's rows and the runs over them

use super::*;

/// A window result, with the layout its ORDER BY reads when it has one
pub(crate) type WindowOutput = (Box<dyn QueryResult>, Option<OutputLayout>);

/// What a window index read gives: the rows, sorted or grouped as it read
/// them, or a partition-at-a-time read's whole answer
pub(crate) enum WindowRows {
    Answer(Box<dyn QueryResult>),
    Rows(
        RowVec,
        Option<WindowPreSortedState>,
        Option<WindowPreGroupedState>,
    ),
}

impl Executor {
    /// The index read the window functions of `stmt`, reading every row of
    /// a table of `schema`, take where `indexed` says a column has an index:
    /// grouped by the one PARTITION BY column every window shares, else in
    /// the order of the first window's one ORDER BY column when it holds no
    /// NULL. A statement whose subqueries run as `blocks` reads no partition
    /// at a time
    pub(crate) fn window_read(
        stmt: &SelectStatement,
        schema: &crate::core::Schema,
        indexed: impl Fn(&str) -> bool,
        blocks: bool,
    ) -> Option<crate::planner::WindowRead> {
        use crate::planner::WindowRead;
        let pk_columns = schema.primary_key_columns();
        let is_pk = |lower: &str| pk_columns.len() == 1 && pk_columns[0].name_lower == lower;
        let distinct = stmt.distinct || !stmt.distinct_on.is_empty();
        if let Some(column) = Self::extract_window_partition_info(stmt) {
            if !is_pk(&column.to_lowercase()) && !indexed(&column) {
                return None;
            }
            let lazy = stmt.order_by.is_empty()
                && !distinct
                && !blocks
                && stmt.limit.is_some()
                && !Self::windows_hold_subquery(stmt);
            let column = SmartString::from(column.as_str());
            return Some(WindowRead::Partitions { column, lazy });
        }
        let (column, ascending) = Self::extract_window_order_info(stmt)?;
        let lower = column.to_lowercase();
        // The index orders NULLs its own way, so only a column without them
        // gives rows the window takes as sorted
        let no_nulls = is_pk(&lower)
            || schema
                .columns
                .iter()
                .any(|c| c.name_lower == lower && !c.nullable);
        if !no_nulls || !is_pk(&lower) && !indexed(&column) {
            return None;
        }
        let limited = stmt.order_by.is_empty()
            && !distinct
            && Self::is_window_safe_for_limit_pushdown(stmt, &column, ascending);
        let column = SmartString::from(column.as_str());
        Some(WindowRead::Ordered {
            column,
            ascending,
            limited,
        })
    }

    /// The rows `read` takes of `table`, holding `columns`, for the window
    /// functions of `stmt`, by its `plan` or one made now holding the
    /// programs `held` keeps, or a partition-at-a-time read's whole answer;
    /// None when the table cannot read them so in this run. A row decoded
    /// from a volume reads only the columns `needed` marks
    pub(crate) fn read_window_rows(
        &self,
        read: &crate::planner::WindowRead,
        (stmt, plan, held): (
            &SelectStatement,
            Option<&WindowPlan<'_>>,
            Option<&HeldWindow>,
        ),
        ctx: &ExecutionContext,
        table: &dyn Table,
        (columns, needed): (&[String], Option<&[bool]>),
    ) -> Result<Option<WindowRows>> {
        use crate::planner::WindowRead;
        match read {
            WindowRead::Partitions { column, lazy } => {
                if let Some(limit) = lazy.then(|| Self::fetch_limit(stmt, ctx)).flatten() {
                    let made;
                    let plan = match plan {
                        Some(plan) => plan,
                        None => {
                            made = self.window_plan(
                                std::borrow::Cow::Borrowed(stmt),
                                (columns, columns.len(), stmt.columns.len()),
                                &KeyMap::default(),
                                (ctx, None, held),
                            )?;
                            &made
                        }
                    };
                    let answer = self.execute_select_with_window_functions_lazy_partition(
                        plan, ctx, table, columns, column, limit,
                    )?;
                    if let Some(answer) = answer {
                        return Ok(Some(WindowRows::Answer(answer)));
                    }
                }
                let deadline = ctx.deadline_of_call();
                let grouped = table.collect_rows_grouped_by_partition(column, needed, deadline)?;
                let Some(grouped) = grouped else {
                    return Ok(None);
                };
                let mut rows = RowVec::new();
                let mut partitions = Vec::new();
                for (_, partition) in grouped {
                    let start = rows.len();
                    rows.extend(partition);
                    partitions.push((start..rows.len()).collect());
                }
                let grouped = WindowPreGroupedState {
                    partitions,
                    partition_column: column.as_str().to_lowercase(),
                };
                Ok(Some(WindowRows::Rows(rows, None, Some(grouped))))
            }
            WindowRead::Ordered {
                column,
                ascending,
                limited,
            } => {
                let limit = limited
                    .then(|| Self::fetch_limit(stmt, ctx))
                    .flatten()
                    .unwrap_or(usize::MAX);
                let sorted = table.collect_rows_ordered_by_index(
                    column,
                    *ascending,
                    !*ascending,
                    limit,
                    0,
                    needed,
                    ctx.deadline_of_call(),
                )?;
                Ok(sorted.map(|rows| {
                    let sorted = WindowPreSortedState {
                        column: column.as_str().to_lowercase(),
                        ascending: *ascending,
                    };
                    WindowRows::Rows(rows, Some(sorted), None)
                }))
            }
        }
    }

    /// Window functions over `rows` of `columns`, read in the order or the
    /// partitions `sorted` or `grouped` says, the statement's subqueries
    /// answered by its `blocks`, its programs those `held` keeps for it
    pub(crate) fn window_over(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        (rows, columns): (&[(i64, Row)], &[String]),
        (sorted, grouped): (Option<WindowPreSortedState>, Option<WindowPreGroupedState>),
        run: (Option<&dyn SubqueryExecutor>, Option<&HeldWindow>),
    ) -> Result<WindowOutput> {
        self.execute_select_with_window_functions_internal(
            stmt,
            ctx,
            rows,
            columns,
            &KeyMap::default(),
            sorted,
            grouped,
            run,
        )
    }

    /// `window_over` by a plan prepared with the statement
    pub(crate) fn window_by_plan(
        &self,
        plan: &WindowPlan<'_>,
        ctx: &ExecutionContext,
        (rows, columns): (&[(i64, Row)], &[String]),
        order: (Option<WindowPreSortedState>, Option<WindowPreGroupedState>),
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<WindowOutput> {
        Self::named_window_failure(blocks, rows)?;
        self.run_window(
            plan,
            ctx,
            (rows, columns),
            &KeyMap::default(),
            order,
            blocks,
        )
    }

    /// The error a named window the `blocks` read raised, once the windows
    /// run over a row of `rows`
    fn named_window_failure(
        blocks: Option<&dyn SubqueryExecutor>,
        rows: &[(i64, Row)],
    ) -> Result<()> {
        match blocks.and_then(|b| b.window_failure()) {
            Some(e) if !rows.is_empty() => Err(e.clone()),
            _ => Ok(()),
        }
    }

    /// Window functions over the rows
    pub(crate) fn execute_select_with_window_functions(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        base_rows: &[(i64, Row)],
        base_columns: &[String],
    ) -> Result<WindowOutput> {
        self.execute_select_with_window_functions_internal(
            stmt,
            ctx,
            base_rows,
            base_columns,
            &KeyMap::default(),
            None,
            None,
            (None, None),
        )
    }

    /// Window functions over aggregated rows, whose group items and aggregates
    /// are found by identity at `group_slots`, their programs those `held`
    /// keeps for the statement
    pub(crate) fn execute_select_with_window_functions_over_groups(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        (base_rows, base_columns): (&[(i64, Row)], &[String]),
        group_slots: &KeyMap<ExprKey, usize>,
        run: (Option<&dyn SubqueryExecutor>, Option<&HeldWindow>),
    ) -> Result<WindowOutput> {
        self.execute_select_with_window_functions_internal(
            stmt,
            ctx,
            base_rows,
            base_columns,
            group_slots,
            None,
            None,
            run,
        )
    }

    /// Internal implementation with pre-sorted and pre-grouped state parameters
    #[allow(clippy::too_many_arguments)]
    fn execute_select_with_window_functions_internal(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        base_rows: &[(i64, Row)],
        base_columns: &[String],
        group_slots: &KeyMap<ExprKey, usize>,
        pre_sorted: Option<WindowPreSortedState>,
        pre_grouped: Option<WindowPreGroupedState>,
        (blocks, held): (Option<&dyn SubqueryExecutor>, Option<&HeldWindow>),
    ) -> Result<WindowOutput> {
        // A window over a row reads its named window's parts
        Self::named_window_failure(blocks, base_rows)?;
        // A window function in ORDER BY that the select list does not carry
        // is computed into a column of its own, named after it, which the
        // sort reads and the projection then drops
        let written_items = stmt.columns.len();
        let stmt = Self::with_hidden_order_by_windows(stmt);
        let visible_columns = base_columns.len();

        let plan = self.window_plan(
            stmt,
            (base_columns, visible_columns, written_items),
            group_slots,
            (ctx, blocks, held),
        )?;
        self.run_window(
            &plan,
            ctx,
            (base_rows, base_columns),
            group_slots,
            (pre_sorted, pre_grouped),
            blocks,
        )
    }

    /// The window functions of `plan` over `base_rows`, read in the order or
    /// the partitions `pre_sorted` or `pre_grouped` says, the statement's
    /// subqueries answered by its `blocks`
    fn run_window(
        &self,
        plan: &WindowPlan<'_>,
        ctx: &ExecutionContext,
        (base_rows, base_columns): (&[(i64, Row)], &[String]),
        group_slots: &KeyMap<ExprKey, usize>,
        (pre_sorted, pre_grouped): (Option<WindowPreSortedState>, Option<WindowPreGroupedState>),
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<WindowOutput> {
        let stmt = &*plan.stmt;
        let written_items = plan.written_items;
        let window_functions = &plan.window_functions;
        if window_functions.is_empty() {
            // No window functions found, return base result
            let mut rows = RowVec::with_capacity(base_rows.len());
            for (id, row) in base_rows.iter() {
                rows.push((*id, row.clone()));
            }
            let layout = (!stmt.order_by.is_empty() || !stmt.distinct_on.is_empty())
                .then(|| OutputLayout::of_input(base_columns));
            return Ok((
                Box::new(ExecutorResult::new(base_columns.to_vec(), rows)),
                layout,
            ));
        }

        // LIMIT pushdown for PARTITION BY queries, as the plan admits it
        if plan.streams
            && let Some(limit_val) = super::row_count::rows_needed(stmt, ctx)
            && limit_val > 0
        {
            // Streaming runs without an ORDER BY, which reads no layout
            let result = self.execute_select_with_window_functions_streaming(
                plan,
                ctx,
                base_rows,
                base_columns,
                group_slots,
                limit_val,
                blocks,
            )?;
            return Ok((result, None));
        }

        let col_index_map = &plan.col_index_map;

        // Step 1: Compute all window function values upfront
        // OPTIMIZATION: Use KeyMap for fastest lookups with trusted keys

        // OPTIMIZATION: Precompute ORDER BY values ONCE for each unique ORDER BY clause
        // This avoids redundant computation when multiple window functions share the same ORDER BY
        // We use a Vec for the cache since the number of unique ORDER BY clauses is typically small
        // NOTE: We use string representation for semantic comparison because PartialEq on expressions
        // compares token positions, making structurally identical expressions from different window
        // functions appear different.
        let mut order_by_cache: Vec<(OrderByKey, ColumnarOrderByValues)> = Vec::new();
        for wf in window_functions {
            if !wf.order_by.is_empty() {
                // Create a semantic key from the ORDER BY expressions (ignores token positions)
                let cache_key = &wf.order_key;
                // Check if this ORDER BY clause is already in the cache
                let already_cached = order_by_cache.iter().any(|(key, _)| key == cache_key);
                if !already_cached {
                    let precomputed = self.precompute_order_by_values(
                        wf,
                        base_rows,
                        base_columns,
                        col_index_map,
                        group_slots,
                        ctx,
                        blocks,
                    )?;
                    order_by_cache.push((cache_key.clone(), precomputed));
                }
            }
        }

        let mut window_value_map: StringMap<Vec<Value>> = StringMap::new();
        // Sorted partitions shared across window functions with the same
        // OVER clause (K functions pay one map build and one sort)
        let mut partition_cache: Vec<(OverClauseKey, SharedSortedPartitions)> = Vec::new();
        for wf in window_functions {
            ctx.charge(DeadlineSite::Window, base_rows.len())?;
            let window_values = self.compute_window_function(
                wf,
                base_rows,
                base_columns,
                col_index_map,
                group_slots,
                ctx,
                pre_sorted.as_ref(),
                pre_grouped.as_ref(),
                &order_by_cache,
                &mut partition_cache,
                blocks,
            )?;
            window_value_map.insert(wf.column_name.to_lowercase(), window_values);
        }

        // Step 2: Build output columns and rows based on the SELECT list
        // The result should respect the SELECT list order, not just append window functions
        let laid_out = !stmt.order_by.is_empty() || !stmt.distinct_on.is_empty();
        let select_items = &plan.select_items;
        let item_of = &plan.item_of;
        let result_columns: Vec<String> = select_items
            .iter()
            .map(|item| item.output_name.clone())
            .collect();

        // Step 3: Build result using COLUMNAR storage
        // OPTIMIZATION: Instead of allocating one Row per result row, we store data column-major
        // and use ColumnarResult which materializes rows lazily with a single reused buffer.
        // This reduces allocations from O(num_rows) to O(num_columns).
        let num_rows = base_rows.len();
        let extended_columns = &plan.extended_columns;
        let added_wf_names = &plan.added_wf_names;

        // Collect Expression items (with base_columns) and their indices
        let base_expr_items: Vec<(usize, &Expression)> = select_items
            .iter()
            .enumerate()
            .filter_map(|(i, item)| {
                if let SelectItemSource::Expression(expr) = &item.source {
                    Some((i, expr))
                } else {
                    None
                }
            })
            .collect();

        // Collect ExpressionWithWindow transformed expressions and their indices
        let ext_expr_items: Vec<(usize, &Expression)> = plan
            .transformed
            .iter()
            .enumerate()
            .filter_map(|(i, transformed)| transformed.as_ref().map(|t| (i, t)))
            .collect();

        // Pre-compile base expressions (Expression items with base_columns)
        // CRITICAL: Propagate compilation errors instead of silently producing NULLs
        let base_exprs: Vec<Expression> =
            base_expr_items.iter().map(|(_, e)| (*e).clone()).collect();
        let mut base_eval = if !base_exprs.is_empty() {
            Some(RowPrograms::compile(
                &base_exprs,
                base_columns,
                Some(group_slots),
                ctx,
                blocks,
                plan.held.as_ref().map(|held| &*held.base),
            )?)
        } else {
            None
        };

        // Pre-compile extended expressions (ExpressionWithWindow with extended_columns)
        // CRITICAL: Propagate compilation errors instead of silently producing NULLs
        let ext_exprs: Vec<Expression> = ext_expr_items.iter().map(|(_, e)| (*e).clone()).collect();
        let mut ext_eval = if !ext_exprs.is_empty() {
            Some(RowPrograms::compile(
                &ext_exprs,
                extended_columns,
                Some(group_slots),
                ctx,
                blocks,
                plan.held.as_ref().map(|held| &*held.ext),
            )?)
        } else {
            None
        };

        // OPTIMIZATION: Pre-allocate ext_values buffer for extended expressions
        let ext_values_capacity = if !ext_expr_items.is_empty() {
            base_rows.first().map_or(0, |r| r.1.len()) + added_wf_names.len()
        } else {
            0
        };
        // One row buffer reused for every evaluated row. Handing the buffer to
        // the Row and taking it back with `mem::take` left a zero-capacity
        // vector behind, so each row paid two allocations to rebuild it.
        let mut ext_row = Row::from_compact_vec(CompactVec::with_capacity(ext_values_capacity));
        let mut ext_results: Vec<Value> = Vec::with_capacity(ext_expr_items.len());
        let mut base_results: Vec<Value> = Vec::with_capacity(base_expr_items.len());

        // Number of output columns
        let num_items = select_items.len();

        // COLUMNAR STORAGE OPTIMIZATION: Build columns in column-major order
        // This is more cache-efficient than row-by-row iteration and enables
        // moving window function Vecs directly (zero-copy for window results).
        //
        // Phase 1: Build non-expression columns (WindowFunction, BaseColumn)
        // Phase 2: Fill expression columns row-by-row (requires evaluation)
        let mut column_data: Vec<Vec<Value>> = Vec::with_capacity(num_items);

        // Track which window functions are used in expressions (need to keep them)
        let wf_names_in_exprs: std::collections::HashSet<&str> =
            added_wf_names.iter().map(|s| s.as_str()).collect();

        // Phase 1: Build columns for WindowFunction and BaseColumn items
        // Expression columns get placeholder Vecs (filled in Phase 2)
        for item in select_items {
            match &item.source {
                SelectItemSource::WindowFunction(wf_name_lower) => {
                    // OPTIMIZATION: Move or clone the entire Vec at once
                    // If this window function is also used in an expression, we need to keep it
                    if wf_names_in_exprs.contains(wf_name_lower.as_str()) {
                        // Clone the entire Vec (more cache-efficient than element-by-element)
                        let values = window_value_map
                            .get(wf_name_lower)
                            .cloned()
                            .unwrap_or_else(|| vec![NULL_VALUE; num_rows]);
                        column_data.push(values);
                    } else {
                        // Move the Vec directly (zero-copy)
                        let values = window_value_map
                            .remove(wf_name_lower)
                            .unwrap_or_else(|| vec![NULL_VALUE; num_rows]);
                        column_data.push(values);
                    }
                }
                SelectItemSource::BaseColumn(base_col_idx) => {
                    // OPTIMIZATION: Build base column in one pass (column-wise)
                    let mut values = Vec::with_capacity(num_rows);
                    for (_, base_row) in base_rows {
                        values.push(base_row.get(*base_col_idx).cloned().unwrap_or(NULL_VALUE));
                    }
                    column_data.push(values);
                }
                SelectItemSource::Expression(_) | SelectItemSource::ExpressionWithWindow(_, _) => {
                    // Placeholder - will be filled in Phase 2
                    column_data.push(vec![NULL_VALUE; num_rows]);
                }
            }
        }

        // Phase 2: Fill expression columns row-by-row (requires evaluation)
        let has_expressions = !base_expr_items.is_empty() || !ext_expr_items.is_empty();
        if has_expressions {
            for (row_idx, (_, base_row)) in base_rows.iter().enumerate() {
                ctx.charge(DeadlineSite::Window, 1)?;
                // Evaluate base expressions and update their column values
                if let Some(ref mut eval) = base_eval {
                    eval.eval_into(base_row, &mut base_results)?;
                    for (eval_idx, (item_idx, _)) in base_expr_items.iter().enumerate() {
                        if eval_idx < base_results.len() {
                            column_data[*item_idx][row_idx] = base_results[eval_idx].clone();
                        }
                    }
                }

                // Evaluate extended expressions (if any) and update their column values
                if !ext_expr_items.is_empty()
                    && let Some(ref mut eval) = ext_eval
                {
                    ext_row.clear();
                    ext_row.extend_from_slice(base_row.as_slice());
                    for wf_name in added_wf_names {
                        let wf_value = window_value_map
                            .get(wf_name)
                            .and_then(|vals| vals.get(row_idx).cloned())
                            .unwrap_or(NULL_VALUE);
                        ext_row.push(wf_value);
                    }

                    ext_results.clear();
                    eval.eval_into(&ext_row, &mut ext_results)?;
                    for (eval_idx, (item_idx, _)) in ext_expr_items.iter().enumerate() {
                        if eval_idx < ext_results.len() {
                            column_data[*item_idx][row_idx] = ext_results[eval_idx].clone();
                        }
                    }
                }
            }
        }

        // Every input column ORDER BY reads that no output column copies is
        // carried for the sort, which the expected-column trim then drops
        let (mut result_columns, mut column_data) = (result_columns, column_data);
        let mut sources: super::query::LayoutSources = select_items
            .iter()
            .zip(item_of)
            .map(|(select_item, &item)| ColumnSource {
                item: (item < written_items).then_some(item),
                input: match select_item.source {
                    SelectItemSource::BaseColumn(idx) => Some(idx),
                    _ => (stmt.columns.get(item))
                        .and_then(|item| super::aggregation::item_slot(item, group_slots)),
                },
            })
            .collect();
        let bound = bound_sort_inputs(stmt, base_columns, group_slots);
        // A GROUPING() call or an aggregate ORDER BY or DISTINCT ON writes
        // reads its group's value from a column named after the call
        let calls = super::aggregation::sort_key_call_slots(stmt, group_slots);
        let inputs = order_by_inputs(stmt, base_columns, &bound).unwrap_or_else(|| {
            (0..base_columns.len())
                .filter(|idx| !calls.iter().any(|(_, slot)| slot == idx))
                .collect()
        });
        for idx in inputs {
            if sources.iter().any(|source| source.input == Some(idx)) {
                continue;
            }
            result_columns.push(base_columns[idx].clone());
            column_data.push(
                base_rows
                    .iter()
                    .map(|(_, row)| row.get(idx).cloned().unwrap_or_else(Value::null_unknown))
                    .collect(),
            );
            sources.push(ColumnSource {
                item: None,
                input: Some(idx),
            });
        }
        for (key, slot) in calls {
            result_columns.push(key.hidden_column_name());
            column_data.push(
                base_rows
                    .iter()
                    .map(|(_, row)| row.get(slot).cloned().unwrap_or_else(Value::null_unknown))
                    .collect(),
            );
            sources.push(ColumnSource {
                item: None,
                input: Some(slot),
            });
        }
        let layout = laid_out.then(|| OutputLayout {
            input_columns: crate::common::CompactArc::new(base_columns.to_vec()),
            sources,
            bound,
        });
        // The rows reach the statement's ORDER BY in row id order, which its
        // ties keep, whatever order the windows read them in
        if laid_out && group_slots.is_empty() && !base_rows.is_sorted_by_key(|(id, _)| *id) {
            let mut order: Vec<usize> = (0..num_rows).collect();
            order.sort_by_key(|&i| base_rows[i].0);
            // Each cycle of the order moved in place: row `k` takes row
            // `order[k]`'s values, in every column
            let mut placed = vec![false; num_rows];
            for start in 0..num_rows {
                let mut k = start;
                while !placed[k] {
                    placed[k] = true;
                    let from = order[k];
                    if from == start {
                        break;
                    }
                    for column in &mut column_data {
                        column.swap(k, from);
                    }
                    k = from;
                }
            }
        }

        // Return ColumnarResult which materializes rows lazily with zero per-row allocation
        Ok((
            Box::new(ColumnarResult::new(result_columns, column_data)),
            layout,
        ))
    }

    /// Streaming execution for window functions with LIMIT pushdown
    /// Processes partitions one at a time and stops early when LIMIT is reached
    #[allow(clippy::too_many_arguments)]
    fn execute_select_with_window_functions_streaming(
        &self,
        plan: &WindowPlan<'_>,
        ctx: &ExecutionContext,
        base_rows: &[(i64, Row)],
        base_columns: &[String],
        group_slots: &KeyMap<ExprKey, usize>,
        limit: usize,
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<Box<dyn QueryResult>> {
        let window_functions = &plan.window_functions[..];
        // Use the first window function with PARTITION BY for partitioning
        let primary_wf = window_functions
            .iter()
            .find(|wf| !wf.partition_by_exprs.is_empty())
            .unwrap(); // Safe: we checked has_partition_by before calling this

        let col_index_map = &plan.col_index_map;

        // Build partition map from the primary window function
        let partitions = Self::build_partition_map(
            primary_wf,
            base_rows,
            base_columns,
            col_index_map,
            group_slots,
            ctx,
            blocks,
        )?;

        // The plan's items: a streamed statement has no ORDER BY to lay out
        let select_items = &plan.select_items;
        let result_columns: Vec<String> =
            select_items.iter().map(|i| i.output_name.clone()).collect();

        // Precompute ORDER BY values once for each unique ORDER BY clause
        let mut order_by_cache: Vec<(OrderByKey, ColumnarOrderByValues)> = Vec::new();
        for wf in window_functions {
            if !wf.order_by.is_empty() {
                let cache_key = &wf.order_key;
                let already_cached = order_by_cache.iter().any(|(key, _)| key == cache_key);
                if !already_cached {
                    let precomputed = self.precompute_order_by_values(
                        wf,
                        base_rows,
                        base_columns,
                        col_index_map,
                        group_slots,
                        ctx,
                        blocks,
                    )?;
                    order_by_cache.push((cache_key.clone(), precomputed));
                }
            }
        }

        // Resolve window functions from registry
        let resolved_wfs: Vec<_> = window_functions
            .iter()
            .map(|wf| {
                let is_agg = global_registry().is_aggregate(&wf.name);
                let func = if is_agg {
                    None
                } else {
                    global_registry().get_window(&wf.name)
                };
                let mut args = CallArgs::of(wf, global_registry(), blocks);
                args.input = self.window_input(
                    wf,
                    base_rows,
                    base_columns,
                    col_index_map,
                    group_slots,
                    ctx,
                    blocks,
                )?;
                Ok((wf, func, is_agg, args))
            })
            .collect::<Result<_>>()?;

        // Precompute aggregate window functions once over all rows (not per partition)
        let mut precomputed_agg: StringMap<Vec<Value>> = StringMap::new();
        let mut streaming_partition_cache: Vec<(OverClauseKey, SharedSortedPartitions)> =
            Vec::new();
        for (wf, _, is_agg, args) in &resolved_wfs {
            if *is_agg {
                let cache_key = &wf.order_key;
                let precomputed_order_by = order_by_cache
                    .iter()
                    .find(|(key, _)| key == cache_key)
                    .map(|(_, v)| v);
                let agg_results = self.compute_aggregate_window_function(
                    wf,
                    base_rows,
                    base_columns,
                    col_index_map,
                    group_slots,
                    ctx,
                    None,
                    precomputed_order_by,
                    &mut streaming_partition_cache,
                    args,
                    blocks,
                )?;
                precomputed_agg.insert(wf.column_name.to_lowercase(), agg_results);
            }
        }

        // Process partitions one at a time, stopping when we have enough rows
        // A user-supplied limit can be i64::MAX; only pre-allocate up
        // to the rows that can actually be produced
        let mut result_rows = RowVec::with_capacity(limit.min(base_rows.len().max(16)));
        let mut result_row_id = 0i64;

        for row_indices in partitions {
            if result_rows.len() >= limit {
                break;
            }
            ctx.charge(DeadlineSite::Window, row_indices.len())?;

            // Compute window functions for this partition.
            let mut window_value_map: StringMap<Vec<Value>> = StringMap::new();

            for (wf, win_func_opt, is_agg, args) in &resolved_wfs {
                if *is_agg {
                    // Slice precomputed aggregate results for this partition
                    let key = wf.column_name.to_lowercase();
                    if let Some(all_results) = precomputed_agg.get(&key) {
                        let partition_vals: Vec<Value> = row_indices
                            .iter()
                            .map(|&i| all_results[i].clone())
                            .collect();
                        window_value_map.insert(key, partition_vals);
                    }
                } else if let Some(win_func) = win_func_opt {
                    let cache_key = &wf.order_key;
                    let precomputed_order_by = order_by_cache
                        .iter()
                        .find(|(key, _)| key == cache_key)
                        .map(|(_, v)| v);
                    let (sorted_values, sorted_indices) = self.compute_window_for_partition(
                        win_func.as_ref(),
                        wf,
                        base_rows,
                        row_indices.clone(),
                        precomputed_order_by,
                        base_columns,
                        col_index_map,
                        group_slots,
                        (ctx, blocks),
                        args,
                        false,
                    )?;
                    // Remap: sorted_values[pos] corresponds to row sorted_indices[pos].
                    // Build a vec indexed by position within row_indices using an O(n) index map.
                    let orig_to_local: KeyMap<usize, usize> = row_indices
                        .iter()
                        .enumerate()
                        .map(|(local, &orig)| (orig, local))
                        .collect();
                    let mut by_orig = vec![NULL_VALUE; row_indices.len()];
                    for (pos, &orig_idx) in sorted_indices.iter().enumerate() {
                        if let Some(&local) = orig_to_local.get(&orig_idx) {
                            by_orig[local] = sorted_values[pos].clone();
                        }
                    }
                    window_value_map.insert(wf.column_name.to_lowercase(), by_orig);
                }
            }

            // Precompile expression evaluators once per partition (not per row)
            enum CompiledItem<'a, 'p> {
                BaseColumn(usize),
                WindowFunction(&'a str),
                Expression(RowPrograms<'p>),
                ExpressionWithWindow(RowPrograms<'p>, Vec<&'a str>),
            }
            let num_items = select_items.len();
            let mut compiled_items: Vec<CompiledItem<'_, '_>> = Vec::with_capacity(num_items);
            for (at, item) in select_items.iter().enumerate() {
                let held = plan
                    .held
                    .as_ref()
                    .and_then(|held| held.items.get(at..at + 1));
                compiled_items.push(match &item.source {
                    SelectItemSource::BaseColumn(idx) => CompiledItem::BaseColumn(*idx),
                    SelectItemSource::WindowFunction(name) => {
                        CompiledItem::WindowFunction(name.as_str())
                    }
                    SelectItemSource::Expression(expr) => {
                        CompiledItem::Expression(RowPrograms::compile(
                            [expr],
                            base_columns,
                            Some(group_slots),
                            ctx,
                            blocks,
                            held,
                        )?)
                    }
                    SelectItemSource::ExpressionWithWindow(expr, wf_names) => {
                        let mut counter = 0;
                        let transformed =
                            Self::replace_windows_with_identifiers(expr, wf_names, &mut counter);
                        let mut ext_columns = base_columns.to_vec();
                        for wf_name in wf_names {
                            ext_columns.push(wf_name.clone());
                        }
                        let eval = RowPrograms::compile(
                            [&transformed],
                            &ext_columns,
                            Some(group_slots),
                            ctx,
                            blocks,
                            held,
                        )?;
                        let name_refs: Vec<&str> = wf_names.iter().map(|s| s.as_str()).collect();
                        CompiledItem::ExpressionWithWindow(eval, name_refs)
                    }
                });
            }

            let ext_capacity = base_rows.first().map_or(0, |r| r.1.len()) + 1;
            // Reused for every row, see the note on the other window path.
            let mut ext_row = Row::from_compact_vec(CompactVec::with_capacity(ext_capacity));

            // Output rows in partition order (row_indices order)
            for (local_pos, &orig_idx) in row_indices.iter().enumerate() {
                if result_rows.len() >= limit {
                    break;
                }
                ctx.charge(DeadlineSite::Window, 1)?;

                let base_row = &base_rows[orig_idx].1;
                let mut values: CompactVec<Value> = CompactVec::with_capacity(num_items);

                for ci in &mut compiled_items {
                    let value = match ci {
                        CompiledItem::BaseColumn(col_idx) => {
                            base_row.get(*col_idx).cloned().unwrap_or(NULL_VALUE)
                        }
                        CompiledItem::WindowFunction(wf_name_lower) => window_value_map
                            .get(*wf_name_lower)
                            .and_then(|vals| vals.get(local_pos).cloned())
                            .unwrap_or(NULL_VALUE),
                        CompiledItem::Expression(eval) => eval.eval(base_row)?,
                        CompiledItem::ExpressionWithWindow(eval, wf_name_refs) => {
                            ext_row.clear();
                            ext_row.extend_from_slice(base_row.as_slice());
                            for wf_name in wf_name_refs.iter() {
                                let wf_value = window_value_map
                                    .get(*wf_name)
                                    .and_then(|vals| vals.get(local_pos).cloned())
                                    .unwrap_or(NULL_VALUE);
                                ext_row.push(wf_value);
                            }
                            eval.eval(&ext_row)?
                        }
                    };
                    values.push(value);
                }
                result_rows.push((result_row_id, Row::from_compact_vec(values)));
                result_row_id += 1;
            }
        }

        Ok(Box::new(ExecutorResult::new(result_columns, result_rows)))
    }

    /// Lazy partition fetching for window functions with LIMIT pushdown
    /// Fetches partitions one at a time from the index and stops when LIMIT is reached
    /// This is the key optimization for PARTITION BY + LIMIT queries
    pub(crate) fn execute_select_with_window_functions_lazy_partition(
        &self,
        plan: &WindowPlan<'_>,
        ctx: &ExecutionContext,
        table: &dyn Table,
        base_columns: &[String],
        partition_col: &str,
        limit: usize,
    ) -> Result<Option<Box<dyn QueryResult>>> {
        let window_functions = &plan.window_functions;
        if window_functions.is_empty() {
            return Ok(None);
        }

        let col_index_map = &plan.col_index_map;
        // Rows read straight from the table: nothing aggregated precedes the window
        let group_slots = KeyMap::default();

        // Resolve window functions from registry
        let mut resolved_wfs: Vec<_> = window_functions
            .iter()
            .map(|wf| {
                let is_agg = global_registry().is_aggregate(&wf.name);
                let func = if is_agg {
                    None
                } else {
                    global_registry().get_window(&wf.name)
                };
                (wf, func, is_agg, CallArgs::of(wf, global_registry(), None))
            })
            .collect();

        // The plan's items: a partition-at-a-time read has no ORDER BY to lay out
        let select_items = &plan.select_items;
        let result_columns: Vec<String> =
            select_items.iter().map(|i| i.output_name.clone()).collect();

        // Get partition values from the index (lazy iteration key!)
        let partition_values =
            match table.get_partition_values(partition_col, ctx.deadline_of_call())? {
                Some(values) => values,
                None => return Ok(None),
            };
        // A read whose last charge read no clock is checked once more
        ctx.check_deadline()?;

        // Process partitions one at a time, stopping when we have enough rows
        // Process partitions one at a time, stopping when we have enough
        // rows. A user-supplied limit can be i64::MAX, so cap the
        // pre-allocation; rows are fetched lazily per partition
        let mut result_rows = RowVec::with_capacity(limit.min(4096));
        let mut result_row_id = 0i64;

        for partition_value in partition_values {
            if result_rows.len() >= limit {
                break;
            }

            // Fetch rows for this partition only (KEY OPTIMIZATION!); a
            // table that cannot answer for one leaves the query to the scan
            let deadline = ctx.deadline_of_call();
            let partition_rows = match table.get_rows_for_partition_value(
                partition_col,
                &partition_value,
                deadline,
            )? {
                Some(rows) => rows,
                None => return Ok(None),
            };

            if partition_rows.is_empty() {
                continue;
            }
            ctx.charge(DeadlineSite::Window, partition_rows.len())?;

            // Precompute ORDER BY values for each unique ORDER BY clause
            let mut order_by_cache: Vec<(OrderByKey, ColumnarOrderByValues)> = Vec::new();
            for wf in window_functions {
                if !wf.order_by.is_empty() {
                    let cache_key = &wf.order_key;
                    let already_cached = order_by_cache.iter().any(|(key, _)| key == cache_key);
                    if !already_cached {
                        let precomputed = self.precompute_order_by_values(
                            wf,
                            &partition_rows,
                            base_columns,
                            col_index_map,
                            &group_slots,
                            ctx,
                            None,
                        )?;
                        order_by_cache.push((cache_key.clone(), precomputed));
                    }
                }
            }

            // Compute ALL window functions for this partition.
            // Values are stored keyed by local position within row_indices.
            let row_indices: Vec<usize> = (0..partition_rows.len()).collect();
            let mut window_value_map: StringMap<Vec<Value>> = StringMap::new();
            // Per-partition rows: the shared cache would key on the OVER
            // clause while indices differ per partition, so keep it local
            let mut lazy_partition_cache: Vec<(OverClauseKey, SharedSortedPartitions)> = Vec::new();

            for (wf, win_func_opt, is_agg, args) in &mut resolved_wfs {
                let cache_key = &wf.order_key;
                let precomputed_order_by = order_by_cache
                    .iter()
                    .find(|(key, _)| key == cache_key)
                    .map(|(_, v)| v);
                args.input = self.window_input(
                    wf,
                    &partition_rows,
                    base_columns,
                    col_index_map,
                    &group_slots,
                    ctx,
                    None,
                )?;

                if *is_agg {
                    let agg_results = self.compute_aggregate_window_function(
                        wf,
                        &partition_rows,
                        base_columns,
                        col_index_map,
                        &group_slots,
                        ctx,
                        None,
                        precomputed_order_by,
                        &mut lazy_partition_cache,
                        args,
                        None,
                    )?;
                    // agg_results is already indexed by local row index
                    window_value_map.insert(wf.column_name.to_lowercase(), agg_results);
                } else if let Some(win_func) = win_func_opt {
                    let (sorted_values, sorted_indices) = self.compute_window_for_partition(
                        win_func.as_ref(),
                        wf,
                        &partition_rows,
                        row_indices.clone(),
                        precomputed_order_by,
                        base_columns,
                        col_index_map,
                        &group_slots,
                        (ctx, None),
                        args,
                        false,
                    )?;
                    // Remap from sorted order to local row order
                    let mut by_local = vec![NULL_VALUE; row_indices.len()];
                    for (pos, &local_idx) in sorted_indices.iter().enumerate() {
                        by_local[local_idx] = sorted_values[pos].clone();
                    }
                    window_value_map.insert(wf.column_name.to_lowercase(), by_local);
                }
            }

            // Precompile expression evaluators once per partition (not per row)
            enum CompiledItemLazy<'a, 'p> {
                BaseColumn(usize),
                WindowFunction(&'a str),
                Expression(RowPrograms<'p>),
                ExpressionWithWindow(RowPrograms<'p>, Vec<&'a str>),
            }
            let num_items = select_items.len();
            let mut compiled_items: Vec<CompiledItemLazy<'_, '_>> = Vec::with_capacity(num_items);
            for (at, item) in select_items.iter().enumerate() {
                let held = plan
                    .held
                    .as_ref()
                    .and_then(|held| held.items.get(at..at + 1));
                compiled_items.push(match &item.source {
                    SelectItemSource::BaseColumn(idx) => CompiledItemLazy::BaseColumn(*idx),
                    SelectItemSource::WindowFunction(name) => {
                        CompiledItemLazy::WindowFunction(name.as_str())
                    }
                    SelectItemSource::Expression(expr) => CompiledItemLazy::Expression(
                        RowPrograms::compile([expr], base_columns, None, ctx, None, held)?,
                    ),
                    SelectItemSource::ExpressionWithWindow(expr, wf_names) => {
                        let mut counter = 0;
                        let transformed =
                            Self::replace_windows_with_identifiers(expr, wf_names, &mut counter);
                        let mut ext_columns = base_columns.to_vec();
                        for wf_name in wf_names {
                            ext_columns.push(wf_name.clone());
                        }
                        let eval = RowPrograms::compile(
                            [&transformed],
                            &ext_columns,
                            None,
                            ctx,
                            None,
                            held,
                        )?;
                        let name_refs: Vec<&str> = wf_names.iter().map(|s| s.as_str()).collect();
                        CompiledItemLazy::ExpressionWithWindow(eval, name_refs)
                    }
                });
            }

            // Reused for every row, see the note on the other window path.
            let mut ext_row = Row::from_compact_vec(CompactVec::with_capacity(
                partition_rows.first().map_or(0, |r| r.1.len()) + 1,
            ));

            // Output rows in partition order
            for (local_pos, &row_idx) in row_indices.iter().enumerate() {
                if result_rows.len() >= limit {
                    break;
                }
                ctx.charge(DeadlineSite::Window, 1)?;

                let (_, base_row) = &partition_rows[row_idx];
                let mut values: CompactVec<Value> = CompactVec::with_capacity(num_items);

                for ci in &mut compiled_items {
                    let val = match ci {
                        CompiledItemLazy::BaseColumn(col_idx) => {
                            base_row.get(*col_idx).cloned().unwrap_or(NULL_VALUE)
                        }
                        CompiledItemLazy::WindowFunction(wf_name_lower) => window_value_map
                            .get(*wf_name_lower)
                            .and_then(|vals| vals.get(local_pos).cloned())
                            .unwrap_or(NULL_VALUE),
                        CompiledItemLazy::Expression(eval) => eval.eval(base_row)?,
                        CompiledItemLazy::ExpressionWithWindow(eval, wf_name_refs) => {
                            ext_row.clear();
                            ext_row.extend_from_slice(base_row.as_slice());
                            for wf_name in wf_name_refs.iter() {
                                let wf_value = window_value_map
                                    .get(*wf_name)
                                    .and_then(|vals| vals.get(local_pos).cloned())
                                    .unwrap_or(NULL_VALUE);
                                ext_row.push(wf_value);
                            }
                            eval.eval(&ext_row)?
                        }
                    };
                    values.push(val);
                }
                result_rows.push((result_row_id, Row::from_compact_vec(values)));
                result_row_id += 1;
            }
        }
        // A read whose last charge read no clock is checked once more
        ctx.check_deadline()?;

        Ok(Some(Box::new(ExecutorResult::new(
            result_columns,
            result_rows,
        ))))
    }
}
