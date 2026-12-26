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

//! Aggregate calls computed over a window

use super::*;

/// Stack constant for COUNT(*) accumulation by reference
const COUNT_ONE: Value = Value::Integer(1);

/// The value a window aggregate reads from one row: its argument column,
/// the argument expression evaluated up front, or one per row for COUNT(*)
#[inline(always)]
fn window_argument_value<'a>(
    rows: &'a [(i64, Row)],
    idx: usize,
    arg_col_idx: Option<usize>,
    expression_values: &'a [Value],
) -> &'a Value {
    if let Some(col_idx) = arg_col_idx {
        rows[idx].1.get(col_idx).unwrap_or(&NULL_VALUE)
    } else if !expression_values.is_empty() {
        &expression_values[idx]
    } else {
        &COUNT_ONE
    }
}

/// What a window aggregate reads at each row it accumulates
#[derive(Clone, Copy)]
struct AggregateInput<'a> {
    rows: &'a [(i64, Row)],
    column: Option<usize>,
    values: &'a [Value],
    /// The keys the call's own ORDER BY gives each row, when it orders its input
    keys: Option<&'a [Vec<Value>]>,
    /// The arguments after the first of each row, `width` to a row, when
    /// they are read for each row
    args: &'a [Value],
    width: usize,
}

/// Accumulates the rows of `frame`
#[inline(always)]
fn accumulate_frame(
    agg_func: &mut crate::functions::aggregate::AggregateState,
    frame: &[usize],
    input: AggregateInput,
) {
    let AggregateInput {
        rows,
        column,
        values,
        ..
    } = input;
    match (input.width, input.keys) {
        (0, None) => {
            for &idx in frame {
                agg_func.accumulate(window_argument_value(rows, idx, column, values));
            }
        }
        (0, Some(keys)) => {
            for &idx in frame {
                let value = window_argument_value(rows, idx, column, values);
                agg_func.accumulate_with_sort_key(value, keys[idx].clone());
            }
        }
        (width, keys) => {
            for &idx in frame {
                let value = window_argument_value(rows, idx, column, values);
                let args = &input.args[idx * width..][..width];
                agg_func.accumulate_with_args(value, args, keys.map(|keys| keys[idx].clone()));
            }
        }
    }
}

impl Executor {
    /// The aggregate's argument per row, NULL where its FILTER rejects the
    /// row, and whether it keeps each row; a held plan's FILTER program in
    /// `held`, a group item or aggregate read from its slot in `slots`
    #[allow(clippy::too_many_arguments)]
    fn window_filtered_values(
        &self,
        (filter, held): (&Expression, Option<&[HeldProgram]>),
        rows: &[(i64, Row)],
        (columns, slots): (&[String], &KeyMap<ExprKey, usize>),
        ctx: &ExecutionContext,
        arg_col_idx: Option<usize>,
        expression_values: &[Value],
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<(Vec<Value>, Vec<bool>)> {
        let mut eval = RowPrograms::compile([filter], columns, Some(slots), ctx, blocks, held)?;
        let mut values = Vec::with_capacity(rows.len());
        let mut kept = Vec::with_capacity(rows.len());
        for (idx, (_, row)) in rows.iter().enumerate() {
            ctx.charge(DeadlineSite::Window, 1)?;
            let keeps = condition_truth(&eval.eval(row)?)? == Some(true);
            values.push(if keeps {
                window_argument_value(rows, idx, arg_col_idx, expression_values).clone()
            } else {
                Value::null_unknown()
            });
            kept.push(keeps);
        }
        Ok((values, kept))
    }

    /// The running state of an aggregate window call, built as every
    /// aggregate path builds it; `ordered` when the call's ORDER BY keys are fed
    fn window_aggregate_state(
        &self,
        wf_info: &WindowFunctionInfo,
        ordered: bool,
    ) -> Result<crate::functions::aggregate::AggregateState> {
        let order_by: &[OrderByExpression] = if ordered { &wf_info.call_order_by } else { &[] };
        Self::aggregate_state(
            global_registry(),
            &wf_info.name,
            wf_info.is_distinct,
            &wf_info.extra_args,
            order_by,
        )
        .ok_or_else(|| Error::NotSupported(format!("Unknown aggregate function: {}", wf_info.name)))
    }

    /// The keys the call's own ORDER BY gives each row, empty without one or
    /// for an aggregate that does not order its input; a group item or
    /// aggregate read from its slot in `slots`
    fn window_call_sort_keys(
        &self,
        wf_info: &WindowFunctionInfo,
        rows: &[(i64, Row)],
        (columns, slots): (&[String], &KeyMap<ExprKey, usize>),
        ctx: &ExecutionContext,
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<Vec<Vec<Value>>> {
        if wf_info.call_order_by.is_empty()
            || !global_registry()
                .get_aggregate(&wf_info.name)
                .is_some_and(|f| f.supports_order_by())
        {
            return Ok(Vec::new());
        }
        let mut evals = RowPrograms::compile(
            wf_info.call_order_by.iter().map(|order| &order.expression),
            columns,
            Some(slots),
            ctx,
            blocks,
            wf_info.held.as_ref().map(|held| &*held.call_order),
        )?;
        let mut sort_keys = Vec::with_capacity(rows.len());
        for (_, row) in rows {
            ctx.charge(DeadlineSite::Window, 1)?;
            let mut key = Vec::with_capacity(wf_info.call_order_by.len());
            evals.eval_into(row, &mut key)?;
            sort_keys.push(key);
        }
        Ok(sort_keys)
    }

    /// Compute aggregate function as window function (SUM, COUNT, AVG, MIN, MAX)
    /// cached_order_by: Optional precomputed ORDER BY values from cache to avoid redundant computation
    #[allow(clippy::too_many_arguments)]
    pub(super) fn compute_aggregate_window_function(
        &self,
        wf_info: &WindowFunctionInfo,
        rows: &[(i64, Row)],
        columns: &[String],
        col_index_map: &StringMap<usize>,
        group_slots: &KeyMap<ExprKey, usize>,
        ctx: &ExecutionContext,
        pre_sorted: Option<&WindowPreSortedState>,
        cached_order_by: Option<&ColumnarOrderByValues>,
        partition_cache: &mut Vec<(OverClauseKey, SharedSortedPartitions)>,
        args: &CallArgs,
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<Vec<Value>> {
        // Check if this is COUNT(*) - Star expression means count all rows
        let is_count_star =
            !wf_info.arguments.is_empty() && matches!(wf_info.arguments[0], Expression::Star(_));

        // Get the column index for the aggregate argument
        let mut arg_col_idx: Option<usize> = if !wf_info.arguments.is_empty() && !is_count_star {
            self.resolve_column_index(&wf_info.arguments[0], col_index_map, group_slots)
        } else {
            // COUNT(*) has no arguments or Star expression
            None
        };

        // Check if the argument is an expression that needs evaluation
        // This handles cases like SUM(val * 2) or SUM(SUM(val)) in grouped results
        // But NOT for COUNT(*) which should just count rows
        let has_expression_arg =
            !wf_info.arguments.is_empty() && !is_count_star && arg_col_idx.is_none();

        // Pre-compute expression values for all rows if needed
        let mut expression_values: Vec<Value> = if has_expression_arg {
            let held = wf_info.held.as_ref().map(|held| &held.argument[..]);
            let mut eval = RowPrograms::compile(
                &wf_info.arguments[..1],
                columns,
                Some(group_slots),
                ctx,
                blocks,
                held,
            )?;
            rows.iter()
                .map(|(_, row)| {
                    ctx.charge(DeadlineSite::Window, 1)?;
                    eval.eval(row)
                })
                .collect::<Result<_>>()?
        } else {
            vec![]
        };

        // A FILTER hides a row by handing the aggregate a NULL, which every
        // aggregate skips, so the frames below read one plain value column
        let mut kept = Vec::new();
        if let Some(filter) = wf_info.filter.as_deref() {
            (expression_values, kept) = self.window_filtered_values(
                (filter, wf_info.held.as_ref().map(|held| &held.filter[..])),
                rows,
                (columns, group_slots),
                ctx,
                arg_col_idx,
                &expression_values,
                blocks,
            )?;
            arg_col_idx = None;
        }

        // The keys the call's own ORDER BY gives each row, empty without one
        let sort_keys =
            self.window_call_sort_keys(wf_info, rows, (columns, group_slots), ctx, blocks)?;
        let keys: Option<&[Vec<Value>]> = (!sort_keys.is_empty()).then_some(&sort_keys);

        // The arguments after the first of each row, when read for each row;
        // NULL at a row the FILTER rejects, which reads none
        let later = match wf_info.row_args {
            true => wf_info.arguments.get(1..).unwrap_or_default(),
            false => &[],
        };
        let mut row_args = Vec::with_capacity(rows.len() * later.len());
        if !later.is_empty() {
            let held = wf_info.held.as_ref().map(|held| &*held.args);
            let mut evals =
                RowPrograms::compile(later, columns, Some(group_slots), ctx, blocks, held)?;
            let mut read = Vec::with_capacity(later.len());
            for (idx, (_, row)) in rows.iter().enumerate() {
                ctx.charge(DeadlineSite::Window, 1)?;
                match kept.get(idx) {
                    Some(false) => read.resize(later.len(), Value::null_unknown()),
                    _ => evals.eval_into(row, &mut read)?,
                }
                row_args.append(&mut read);
            }
        }
        let input = AggregateInput {
            rows,
            column: arg_col_idx,
            values: &expression_values,
            keys,
            args: &row_args,
            width: later.len(),
        };

        // Use precomputed ORDER BY values from cache if available
        let empty_order_by = ColumnarOrderByValues {
            columns: vec![],
            ascending: vec![],
            nulls_first: vec![],
            num_rows: 0,
        };
        let order_by_values: &ColumnarOrderByValues = cached_order_by.unwrap_or(&empty_order_by);

        // Check if we can skip sorting (index optimization)
        // Only applies when there's no PARTITION BY (single partition)
        let skip_sorting =
            wf_info.partition_by_exprs.is_empty() && self.check_rows_presorted(wf_info, pre_sorted);

        // Resolve partitions once per distinct OVER clause (map build and
        // per-partition sort shared across window functions). The
        // presorted-by-index path keeps unsorted indices, so it bypasses
        // the shared cache
        let owned_partitions: Option<Vec<Vec<usize>>> = if skip_sorting {
            Some(Self::build_partition_map(
                wf_info,
                rows,
                columns,
                col_index_map,
                group_slots,
                ctx,
                blocks,
            )?)
        } else {
            None
        };
        let shared_partitions = match &owned_partitions {
            Some(_) => None,
            None => Some(self.shared_sorted_partitions(
                wf_info,
                rows,
                columns,
                col_index_map,
                group_slots,
                ctx,
                None,
                cached_order_by,
                partition_cache,
                blocks,
            )?),
        };
        // Borrow the shared entry instead of cloning the index vectors
        let partitions: &[Vec<usize>] = match (&owned_partitions, &shared_partitions) {
            (Some(owned), _) => owned,
            (None, Some(shared)) => shared,
            (None, None) => &[],
        };

        // Compute aggregate for each partition
        // OPTIMIZATION: Use Option<Value> with vec![None; n] - None is just a discriminant
        // (no data to clone), much faster than vec![NULL_VALUE; n] which clones ~32 byte Values
        // No row, no frame offset evaluates
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(error) = &wf_info.extra_error {
            return Err(error.clone());
        }
        let frame = Frame::read(wf_info, args, (ctx, blocks))?;
        let mut results: Vec<Option<Value>> = vec![None; rows.len()];

        for row_indices in partitions.iter() {
            let row_indices = row_indices.as_slice();
            ctx.charge(DeadlineSite::Window, row_indices.len())?;
            // Partitions from the shared cache arrive pre-sorted
            if !wf_info.order_by.is_empty() || wf_info.frame.is_some() {
                let frames = PartitionFrames::new(&frame, row_indices, order_by_values);

                // Get aggregate function ONCE, reuse with reset() for each row
                let mut agg_func = self.window_aggregate_state(wf_info, keys.is_some())?;

                // O(n) incremental accumulation instead of O(n²) reset when
                // the frame only grows; DISTINCT needs the full set
                if frame.only_grows() && !wf_info.is_distinct {
                    // O(n) incremental path: frame start is always 0, only end grows.
                    // Accumulate new values as frame_end advances, never reset.
                    let mut prev_end = 0usize;
                    for (i, &row_idx) in row_indices.iter().enumerate() {
                        let frame_end = frames.bounds(&frame, i).1;

                        // Accumulate only the new values since prev_end
                        accumulate_frame(&mut agg_func, &row_indices[prev_end..frame_end], input);
                        if frame_end > prev_end {
                            prev_end = frame_end;
                        }
                        results[row_idx] = Some(agg_func.result()?);
                    }
                } else {
                    for (i, &row_idx) in row_indices.iter().enumerate() {
                        // Reset aggregate state for new frame computation
                        agg_func.reset();
                        let (frame_start, frame_end) = frames.bounds(&frame, i);
                        ctx.charge(
                            DeadlineSite::Window,
                            frame_end.saturating_sub(frame_start) + 1,
                        )?;

                        // Accumulate values within the frame
                        accumulate_frame(
                            &mut agg_func,
                            &row_indices[frame_start..frame_end],
                            input,
                        );
                        results[row_idx] = Some(agg_func.result()?);
                    }
                } // end of else (non-incremental path)
            } else {
                // Without ORDER BY or a frame, compute aggregate over entire partition
                let mut agg_func = self.window_aggregate_state(wf_info, keys.is_some())?;

                // Accumulate all values in the partition
                accumulate_frame(&mut agg_func, row_indices, input);
                let aggregate_result = agg_func.result()?;

                // Assign the same aggregate result to all rows in the partition
                for &row_idx in row_indices {
                    results[row_idx] = Some(aggregate_result.clone());
                }
            }
        }

        // Unwrap all values (all indices should have been written)
        Ok(results
            .into_iter()
            .map(|opt| opt.unwrap_or(NULL_VALUE))
            .collect())
    }
}
