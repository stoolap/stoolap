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

//! The value of a window call at each row, computed partition by partition

use super::*;

/// Wrapper for parallel writes to disjoint indices in a Vec<Value>.
///
/// SAFETY INVARIANT: Each index must be written by at most one thread.
/// In window function computation, each partition writes to its own row indices,
/// which are guaranteed to be disjoint (each row belongs to exactly one partition).
struct ParallelVec {
    ptr: *mut Value,
    len: usize,
}

// SAFETY: ParallelVec is Send because we only write to disjoint indices
// and Value is Send. Each partition writes to its own indices.
unsafe impl Send for ParallelVec {}

// SAFETY: ParallelVec is Sync because parallel writes to disjoint indices
// don't race with each other. Each row index belongs to exactly one partition.
unsafe impl Sync for ParallelVec {}

impl ParallelVec {
    /// Create from a mutable Vec reference.
    /// The Vec must not be accessed through other references while ParallelVec exists.
    #[inline]
    fn new(vec: &mut Vec<Value>) -> Self {
        Self {
            ptr: vec.as_mut_ptr(),
            len: vec.len(),
        }
    }

    /// Write a value at the given index.
    /// SAFETY: No two threads may write to the same index concurrently.
    #[inline]
    fn write(&self, idx: usize, value: Value) {
        debug_assert!(idx < self.len, "index out of bounds");
        // SAFETY: Caller guarantees no concurrent writes to the same index.
        // In window functions, each partition writes to disjoint row indices.
        unsafe {
            *self.ptr.add(idx) = value;
        }
    }
}

impl Executor {
    /// Compute window function values for all rows
    /// pre_sorted: Optional info about whether rows are already sorted by an indexed column
    /// pre_grouped: Optional pre-grouped partitions from index (avoids hash-based grouping)
    /// order_by_cache: Precomputed ORDER BY values cache (keyed by semantic string representation)
    #[allow(clippy::too_many_arguments)]
    pub(super) fn compute_window_function(
        &self,
        wf_info: &WindowFunctionInfo,
        rows: &[(i64, Row)],
        columns: &[String],
        col_index_map: &StringMap<usize>,
        group_slots: &KeyMap<ExprKey, usize>,
        ctx: &ExecutionContext,
        pre_sorted: Option<&WindowPreSortedState>,
        pre_grouped: Option<&WindowPreGroupedState>,
        order_by_cache: &[(OrderByKey, ColumnarOrderByValues)],
        partition_cache: &mut Vec<(OverClauseKey, SharedSortedPartitions)>,
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<Vec<Value>> {
        // Check if this is an aggregate function used as window function
        let is_aggregate = global_registry().is_aggregate(&wf_info.name);

        if is_aggregate {
            // Handle aggregate functions as window functions (SUM, COUNT, AVG, etc.)
            // Look up precomputed ORDER BY values from cache using semantic key
            let cache_key = &wf_info.order_key;
            let cached_order_by = order_by_cache
                .iter()
                .find(|(key, _)| key == cache_key)
                .map(|(_, v)| v);
            return self.compute_aggregate_window_function(
                wf_info,
                rows,
                columns,
                col_index_map,
                group_slots,
                ctx,
                pre_sorted,
                cached_order_by,
                partition_cache,
                &CallArgs::of(wf_info, global_registry(), blocks),
                blocks,
            );
        }

        // Get the window function from registry
        let window_func = global_registry().get_window(&wf_info.name).ok_or_else(|| {
            Error::NotSupported(format!("Unknown window function: {}", wf_info.name))
        })?;

        // Look up precomputed ORDER BY values from cache using semantic key
        let precomputed_order_by: Option<&ColumnarOrderByValues> = if !wf_info.order_by.is_empty() {
            let cache_key = &wf_info.order_key;
            order_by_cache
                .iter()
                .find(|(key, _)| key == cache_key)
                .map(|(_, v)| v)
        } else {
            None
        };

        // Resolve partitions once per distinct OVER clause: the map build
        // and the per-partition sort are shared across window functions
        let partitions = self.shared_sorted_partitions(
            wf_info,
            rows,
            columns,
            col_index_map,
            group_slots,
            ctx,
            pre_grouped,
            precomputed_order_by,
            partition_cache,
            blocks,
        )?;

        // No row, no frame offset evaluates
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let mut args = CallArgs::of(wf_info, global_registry(), blocks);
        args.input = self.window_input(
            wf_info,
            rows,
            columns,
            col_index_map,
            group_slots,
            ctx,
            blocks,
        )?;
        let frame = Frame::read(wf_info, &args, (ctx, blocks))?;

        // If there's no partitioning, all rows form one partition
        if wf_info.partition_by_exprs.is_empty() {
            // Pre-allocate results array and use direct-writing variant
            let mut results: Vec<Value> = vec![NULL_VALUE; rows.len()];

            self.compute_window_for_partition_direct(
                &*window_func,
                wf_info,
                rows,
                partitions[0].clone(),
                true,
                precomputed_order_by,
                columns,
                col_index_map,
                group_slots,
                (ctx, blocks),
                &frame,
                &args,
                &mut results,
            )?;

            return Ok(results);
        }

        // Compute window function for each partition
        // Use parallel execution for large number of partitions
        let partition_count = partitions.len();
        let use_parallel = partition_count >= 10 && rows.len() >= 1000 && !args.reads_blocks();

        if use_parallel {
            // Parallel execution: process partitions concurrently
            // MEMORY OPTIMIZATION: Use ParallelVec for direct writes to disjoint indices.
            // This eliminates:
            //   1. Per-partition Vec<Value> allocation from compute_window_for_partition
            //   2. The final .collect() mapping step
            // Each partition writes to its own row indices (guaranteed disjoint).
            let mut results: Vec<Value> = vec![NULL_VALUE; rows.len()];
            let parallel_results = ParallelVec::new(&mut results);
            let programs = args.programs((columns, group_slots), (ctx, blocks))?;

            // An argument holding a REGEXP is copied once per thread, not per job
            #[cfg(feature = "parallel")]
            let held_state = |program: Option<&Program>| {
                program
                    .filter(|program| program.holds_thread_state())
                    .map(Program::worker_copy)
            };
            #[cfg(feature = "parallel")]
            let min_len = match [programs.count, programs.default]
                .into_iter()
                .flatten()
                .any(Program::holds_thread_state)
            {
                true => partitions.len().div_ceil(rayon::current_num_threads()),
                false => 1,
            };
            #[cfg(feature = "parallel")]
            let iter_result = partitions
                .par_iter()
                .with_min_len(min_len)
                .try_for_each_init(
                    || (held_state(programs.count), held_state(programs.default)),
                    |(count, default), row_indices| -> Result<()> {
                        let programs = ArgPrograms {
                            count: count.as_ref().or(programs.count),
                            default: default.as_ref().or(programs.default),
                        };
                        // Direct writing: each partition writes to its own indices
                        self.compute_window_for_partition_parallel(
                            &*window_func,
                            wf_info,
                            rows,
                            row_indices.clone(),
                            true,
                            precomputed_order_by,
                            col_index_map,
                            group_slots,
                            ctx,
                            &frame,
                            &args,
                            programs,
                            &parallel_results,
                        )
                    },
                );
            #[cfg(not(feature = "parallel"))]
            let iter_result = partitions.iter().try_for_each(|row_indices| -> Result<()> {
                // Direct writing: each partition writes to its own indices
                self.compute_window_for_partition_parallel(
                    &*window_func,
                    wf_info,
                    rows,
                    row_indices.clone(),
                    true,
                    precomputed_order_by,
                    col_index_map,
                    group_slots,
                    ctx,
                    &frame,
                    &args,
                    programs,
                    &parallel_results,
                )
            });
            iter_result?;

            // ParallelVec is done, results are written in place
            Ok(results)
        } else {
            // Sequential execution for small partition counts
            // MEMORY OPTIMIZATION: Write directly to final results array instead of
            // creating per-partition Vec<Value> and then mapping back
            let mut results: Vec<Value> = vec![NULL_VALUE; rows.len()];

            for row_indices in partitions.iter() {
                // MEMORY OPTIMIZATION: Direct writing variant - writes to results in-place
                self.compute_window_for_partition_direct(
                    &*window_func,
                    wf_info,
                    rows,
                    row_indices.clone(),
                    true,
                    precomputed_order_by,
                    columns,
                    col_index_map,
                    group_slots,
                    (ctx, blocks),
                    &frame,
                    &args,
                    &mut results,
                )?;
            }

            Ok(results)
        }
    }

    /// Compute window function for a single partition
    /// Returns (results in sorted order, sorted row indices) to avoid re-sorting in the caller
    /// precomputed_order_by: Optional precomputed ORDER BY values for ALL rows (avoids recomputation)
    /// skip_sorting: If true, skip sorting (rows are already pre-sorted by index)
    ///
    /// MEMORY OPTIMIZATION: This function uses index-based value access instead of cloning
    /// values into intermediate Vec<Value> collections. For LEAD/LAG/FIRST_VALUE/LAST_VALUE,
    /// values are accessed directly from all_rows via indices. For RANK/DENSE_RANK, we use
    /// ColumnarOrderByValues::rows_equal() to compare ORDER BY values without cloning.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn compute_window_for_partition(
        &self,
        window_func: &dyn WindowFunction,
        wf_info: &WindowFunctionInfo,
        all_rows: &[(i64, Row)],
        mut row_indices: Vec<usize>,
        precomputed_order_by: Option<&ColumnarOrderByValues>,
        columns: &[String],
        col_index_map: &StringMap<usize>,
        group_slots: &KeyMap<ExprKey, usize>,
        (ctx, blocks): (&ExecutionContext, Option<&dyn SubqueryExecutor>),
        args: &CallArgs,
        skip_sorting: bool,
    ) -> Result<(Vec<Value>, Vec<usize>)> {
        // Empty fallback for when no precomputed values are provided
        let empty_order_by = ColumnarOrderByValues {
            columns: vec![],
            ascending: vec![],
            nulls_first: vec![],
            num_rows: 0,
        };
        let order_by_values = precomputed_order_by.unwrap_or(&empty_order_by);

        // Sort partition by ORDER BY if specified (skip if already pre-sorted by index)
        if !skip_sorting && !wf_info.order_by.is_empty() && !order_by_values.is_empty() {
            ctx.charge(DeadlineSite::Window, row_indices.len())?;
            Self::sort_by_order_values(&mut row_indices, order_by_values);
        }

        // Empty partition: nothing to compute, and no argument evaluates
        if row_indices.is_empty() {
            return Ok((Vec::new(), row_indices));
        }
        let frame = Frame::read(wf_info, args, (ctx, blocks))?;
        let mut results = Vec::with_capacity(row_indices.len());
        self.compute_sorted_partition(
            window_func,
            wf_info,
            &frame,
            args,
            args.programs((columns, group_slots), (ctx, blocks))?,
            all_rows,
            &row_indices,
            order_by_values,
            col_index_map,
            group_slots,
            (ctx, blocks),
            |_, value| results.push(value),
        )?;
        Ok((results, row_indices))
    }

    /// Computes a window function that is not an aggregate over one sorted,
    /// non-empty partition, handing each row index its value
    #[allow(clippy::too_many_arguments)]
    fn compute_sorted_partition(
        &self,
        window_func: &dyn WindowFunction,
        wf_info: &WindowFunctionInfo,
        frame: &Frame,
        args: &CallArgs,
        programs: ArgPrograms,
        all_rows: &[(i64, Row)],
        row_indices: &[usize],
        order_by_values: &ColumnarOrderByValues,
        col_index_map: &StringMap<usize>,
        group_slots: &KeyMap<ExprKey, usize>,
        (ctx, blocks): (&ExecutionContext, Option<&dyn SubqueryExecutor>),
        mut emit: impl FnMut(usize, Value),
    ) -> Result<()> {
        // OPTIMIZATION: Pre-compute column index for function argument
        let input = ValueInput {
            column: wf_info
                .arguments
                .first()
                .and_then(|arg| self.resolve_column_index(arg, col_index_map, group_slots)),
            values: &args.input,
        };

        // MEMORY OPTIMIZATION: Compute rank info directly from ColumnarOrderByValues
        // instead of cloning ORDER BY values into a Vec<Value>
        // This uses rows_equal() for O(n) comparison without allocating order_values
        let is_rank_function = matches!(
            wf_info.name.as_str(),
            "RANK" | "DENSE_RANK" | "PERCENT_RANK"
        );
        let is_rank = wf_info.name == "RANK";
        let rank_info = if is_rank_function && !order_by_values.is_empty() {
            Self::precompute_rank_info_columnar(row_indices, order_by_values)
        } else {
            vec![]
        };

        let partition_len = row_indices.len();
        let frames = PartitionFrames::new(frame, row_indices, order_by_values);

        let mut vm = ExprVM::new();
        let what = count_argument(&wf_info.name).map_or("", |(_, what)| what);
        let count_at = |vm: &mut ExprVM, row_idx: usize, min: i64| {
            args.count_value(
                programs,
                vm,
                &all_rows[row_idx].1,
                ((ctx, blocks), what, min),
            )
        };
        // NTILE reads its bucket count at the partition's first row; LAG and
        // LEAD's offset is one value there when it is one for the statement
        let once = match wf_info.name.as_str() {
            "NTILE" => Some(count_at(&mut vm, row_indices[0], 1)?.unwrap_or(1)),
            "LEAD" | "LAG" if args.count.is_none() => {
                Some(count_at(&mut vm, row_indices[0], 0)?.unwrap_or(1))
            }
            _ => None,
        };
        // NTH_VALUE's n, kept from the first frame that reads it when it is
        // one for the statement
        let mut nth_once: Option<Option<usize>> = None;

        for (i, &row_idx) in row_indices.iter().enumerate() {
            ctx.charge(DeadlineSite::Window, 1)?;
            // Handle special functions
            let value = match wf_info.name.as_str() {
                // MEMORY OPTIMIZATION: Access values directly from all_rows via indices
                // instead of cloning into partition_values Vec
                "LEAD" | "LAG" => Self::compute_lead_lag_indexed(
                    wf_info.name == "LEAD",
                    match once {
                        Some(offset) => offset,
                        None => count_at(&mut vm, row_idx, 0)?.unwrap_or(1),
                    },
                    args.default_value(programs, &mut vm, &all_rows[row_idx].1, (ctx, blocks))?,
                    all_rows,
                    row_indices,
                    input,
                    i,
                )?,
                "NTILE" => Self::compute_ntile(once.unwrap_or(1), partition_len, i),
                "RANK" | "DENSE_RANK" => Self::compute_rank_fast(is_rank, &rank_info, i),
                "FIRST_VALUE" | "LAST_VALUE" | "NTH_VALUE" => {
                    let (frame_start, frame_end) = frames.bounds(frame, i);

                    // MEMORY OPTIMIZATION: Access values directly via indices
                    match wf_info.name.as_str() {
                        "FIRST_VALUE" => self.compute_first_value_indexed(
                            all_rows,
                            row_indices,
                            input,
                            frame_start,
                            frame_end,
                        )?,
                        "LAST_VALUE" => self.compute_last_value_indexed(
                            all_rows,
                            row_indices,
                            input,
                            frame_start,
                            frame_end,
                        )?,
                        // NTH_VALUE's n evaluates only for a frame that is not empty
                        "NTH_VALUE" if frame_start >= frame_end => Value::null_unknown(),
                        "NTH_VALUE" => {
                            let n = match nth_once {
                                Some(n) => n,
                                None => {
                                    let n = count_at(&mut vm, row_idx, 1)?;
                                    if args.count.is_none() {
                                        nth_once = Some(n);
                                    }
                                    n
                                }
                            };
                            match n {
                                Some(n) => Self::compute_nth_value_indexed(
                                    n,
                                    all_rows,
                                    row_indices,
                                    input,
                                    frame_start,
                                    frame_end,
                                ),
                                None => Value::null_unknown(),
                            }
                        }
                        _ => unreachable!(),
                    }
                }
                "PERCENT_RANK" => {
                    // (rank - 1) / (n - 1) with rank from the O(n) precompute
                    if partition_len <= 1 {
                        Value::Float(0.0)
                    } else {
                        let rank = rank_info.get(i).map(|&(gs, _)| gs + 1).unwrap_or(1);
                        Value::Float((rank - 1) as f64 / (partition_len - 1) as f64)
                    }
                }
                // peer-group end / n from the O(n) precompute
                "CUME_DIST" => Value::Float(frames.peers[i].1 as f64 / partition_len as f64),
                _ => {
                    // ROW_NUMBER and other simple functions - no values needed
                    window_func.process(&[], &[], i)?
                }
            };
            emit(row_idx, value);
        }

        Ok(())
    }

    /// Direct-writing variant of compute_window_for_partition
    /// Writes results directly to the provided results array, avoiding per-partition Vec allocation
    ///
    /// MEMORY OPTIMIZATION: Instead of returning (Vec<Value>, Vec<usize>) and mapping back,
    /// this writes directly to results[orig_idx] for each computed value.
    #[allow(clippy::too_many_arguments)]
    fn compute_window_for_partition_direct(
        &self,
        window_func: &dyn WindowFunction,
        wf_info: &WindowFunctionInfo,
        all_rows: &[(i64, Row)],
        mut row_indices: Vec<usize>,
        already_sorted: bool,
        precomputed_order_by: Option<&ColumnarOrderByValues>,
        columns: &[String],
        col_index_map: &StringMap<usize>,
        group_slots: &KeyMap<ExprKey, usize>,
        (ctx, blocks): (&ExecutionContext, Option<&dyn SubqueryExecutor>),
        frame: &Frame,
        args: &CallArgs,
        results: &mut [Value],
    ) -> Result<()> {
        // Empty fallback for when no precomputed values are provided
        let empty_order_by = ColumnarOrderByValues {
            columns: vec![],
            ascending: vec![],
            nulls_first: vec![],
            num_rows: 0,
        };
        let order_by_values = precomputed_order_by.unwrap_or(&empty_order_by);

        // Sort partition by ORDER BY if specified (the shared-partition
        // cache hands in pre-sorted indices)
        if !already_sorted && !wf_info.order_by.is_empty() && !order_by_values.is_empty() {
            ctx.charge(DeadlineSite::Window, row_indices.len())?;
            Self::sort_by_order_values(&mut row_indices, order_by_values);
        }

        if row_indices.is_empty() {
            return Ok(());
        }
        // DIRECT WRITE: Write to original row position, avoiding the mapping step
        self.compute_sorted_partition(
            window_func,
            wf_info,
            frame,
            args,
            args.programs((columns, group_slots), (ctx, blocks))?,
            all_rows,
            &row_indices,
            order_by_values,
            col_index_map,
            group_slots,
            (ctx, blocks),
            |row_idx, value| results[row_idx] = value,
        )
    }

    /// Parallel-safe variant of compute_window_for_partition_direct.
    /// Uses ParallelVec for safe writes to disjoint indices from multiple threads.
    ///
    /// MEMORY OPTIMIZATION: Eliminates per-partition Vec<Value> allocation and the
    /// final mapping/collect step in parallel execution path.
    #[allow(clippy::too_many_arguments)]
    fn compute_window_for_partition_parallel(
        &self,
        window_func: &dyn WindowFunction,
        wf_info: &WindowFunctionInfo,
        all_rows: &[(i64, Row)],
        mut row_indices: Vec<usize>,
        already_sorted: bool,
        precomputed_order_by: Option<&ColumnarOrderByValues>,
        col_index_map: &StringMap<usize>,
        group_slots: &KeyMap<ExprKey, usize>,
        ctx: &ExecutionContext,
        frame: &Frame,
        args: &CallArgs,
        programs: ArgPrograms,
        results: &ParallelVec,
    ) -> Result<()> {
        // Empty fallback for when no precomputed values are provided
        let empty_order_by = ColumnarOrderByValues {
            columns: vec![],
            ascending: vec![],
            nulls_first: vec![],
            num_rows: 0,
        };
        let order_by_values = precomputed_order_by.unwrap_or(&empty_order_by);

        // Sort partition by ORDER BY if specified (the shared-partition
        // cache hands in pre-sorted indices)
        if !already_sorted && !wf_info.order_by.is_empty() && !order_by_values.is_empty() {
            ctx.charge(DeadlineSite::Window, row_indices.len())?;
            Self::sort_by_order_values(&mut row_indices, order_by_values);
        }

        if row_indices.is_empty() {
            return Ok(());
        }
        // DIRECT WRITE: Write to original row position using ParallelVec
        self.compute_sorted_partition(
            window_func,
            wf_info,
            frame,
            args,
            programs,
            all_rows,
            &row_indices,
            order_by_values,
            col_index_map,
            group_slots,
            (ctx, None),
            |row_idx, value| results.write(row_idx, value),
        )
    }

    /// Precompute rank information using ColumnarOrderByValues directly (no cloning)
    ///
    /// Returns a vector of (group_start, dense_rank) for each position in sorted_indices.
    /// Uses rows_equal() for O(n) comparison without allocating intermediate Vec<Value>.
    #[inline]
    fn precompute_rank_info_columnar(
        sorted_indices: &[usize],
        order_by: &ColumnarOrderByValues,
    ) -> Vec<(usize, i64)> {
        let n = sorted_indices.len();
        if n == 0 {
            return vec![];
        }

        let mut result = Vec::with_capacity(n);

        // First row: group starts at 0, dense_rank = 1
        result.push((0, 1));

        let mut current_group_start = 0;
        let mut current_dense_rank: i64 = 1;

        for i in 1..n {
            // Compare ORDER BY values of adjacent sorted rows without cloning
            if !order_by.rows_equal(sorted_indices[i - 1], sorted_indices[i]) {
                // New group starts
                current_group_start = i;
                current_dense_rank += 1;
            }
            result.push((current_group_start, current_dense_rank));
        }

        result
    }

    /// Compute LEAD or LAG using index-based access (no cloning).
    /// The offset and the current row's default are read by the caller;
    /// the default evaluates per row because it can reference row columns.
    fn compute_lead_lag_indexed(
        is_lead: bool,
        offset: usize,
        default_value: Value,
        all_rows: &[(i64, Row)],
        sorted_indices: &[usize],
        input: ValueInput<'_>,
        current_pos: usize,
    ) -> Result<Value> {
        // Calculate target position in sorted order
        let target_pos = if is_lead {
            current_pos.checked_add(offset)
        } else {
            // LAG
            current_pos.checked_sub(offset)
        };

        match target_pos {
            Some(pos) if pos < sorted_indices.len() => Ok(input
                .at(all_rows, sorted_indices[pos])
                .unwrap_or(default_value)),
            _ => Ok(default_value),
        }
    }

    /// Compute FIRST_VALUE using index-based access (no cloning)
    fn compute_first_value_indexed(
        &self,
        all_rows: &[(i64, Row)],
        sorted_indices: &[usize],
        input: ValueInput<'_>,
        frame_start: usize,
        frame_end: usize,
    ) -> Result<Value> {
        if frame_start >= frame_end || frame_start >= sorted_indices.len() {
            return Ok(Value::null_unknown());
        }
        Ok(input
            .at(all_rows, sorted_indices[frame_start])
            .unwrap_or_else(Value::null_unknown))
    }

    /// Compute LAST_VALUE using index-based access (no cloning)
    fn compute_last_value_indexed(
        &self,
        all_rows: &[(i64, Row)],
        sorted_indices: &[usize],
        input: ValueInput<'_>,
        frame_start: usize,
        frame_end: usize,
    ) -> Result<Value> {
        if frame_start >= frame_end || frame_end > sorted_indices.len() {
            return Ok(Value::null_unknown());
        }
        Ok(input
            .at(all_rows, sorted_indices[frame_end - 1])
            .unwrap_or_else(Value::null_unknown))
    }

    /// Compute NTH_VALUE using index-based access (no cloning); `n` counts
    /// from 1 within a frame that is not empty
    fn compute_nth_value_indexed(
        n: usize,
        all_rows: &[(i64, Row)],
        sorted_indices: &[usize],
        input: ValueInput<'_>,
        frame_start: usize,
        frame_end: usize,
    ) -> Value {
        if n > frame_end - frame_start {
            return Value::null_unknown();
        }
        input
            .at(all_rows, sorted_indices[frame_start + n - 1])
            .unwrap_or_else(Value::null_unknown)
    }

    /// Compute NTILE function; the bucket count is pre-resolved by the caller
    fn compute_ntile(n: usize, partition_size: usize, current_row: usize) -> Value {
        // NTILE divides rows into n buckets as evenly as possible.
        // If partition_size doesn't divide evenly by n, the first (partition_size % n)
        // buckets get one extra row.
        //
        // For example, NTILE(3) with 7 rows:
        // - base_size = 7 / 3 = 2 (rows per bucket)
        // - remainder = 7 % 3 = 1 (1 bucket gets an extra row)
        // - Bucket 1: rows 0, 1, 2 (3 rows - gets extra)
        // - Bucket 2: rows 3, 4 (2 rows)
        // - Bucket 3: rows 5, 6 (2 rows)

        if n >= partition_size {
            // More buckets than rows - each row gets its own bucket
            return Value::Integer((current_row + 1).min(n) as i64);
        }

        let base_size = partition_size / n;
        let remainder = partition_size % n;

        // Calculate which bucket this row belongs to
        // First 'remainder' buckets have (base_size + 1) rows
        // Remaining buckets have base_size rows
        let bucket = if current_row < remainder * (base_size + 1) {
            // Row is in one of the larger buckets
            current_row / (base_size + 1) + 1
        } else {
            // Row is in one of the smaller buckets
            let rows_in_larger_buckets = remainder * (base_size + 1);
            let row_in_smaller_section = current_row - rows_in_larger_buckets;
            remainder + row_in_smaller_section / base_size + 1
        };

        Value::Integer(bucket as i64)
    }

    /// Compute RANK or DENSE_RANK function using precomputed rank info.
    ///
    /// This is an O(1) lookup using the precomputed (group_start, dense_rank) tuple.
    #[inline]
    fn compute_rank_fast(is_rank: bool, rank_info: &[(usize, i64)], current_row: usize) -> Value {
        if rank_info.is_empty() || current_row >= rank_info.len() {
            return Value::Integer(1);
        }

        let (group_start, dense_rank) = rank_info[current_row];

        if is_rank {
            // RANK: 1-indexed position of first row in group
            Value::Integer((group_start + 1) as i64)
        } else {
            // DENSE_RANK: sequential group number
            Value::Integer(dense_rank)
        }
    }

    /// A value function's first argument for each of `rows` when it is not a
    /// column, read once ahead of the partitions; empty otherwise
    #[allow(clippy::too_many_arguments)]
    pub(super) fn window_input(
        &self,
        wf_info: &WindowFunctionInfo,
        rows: &[(i64, Row)],
        columns: &[String],
        col_index_map: &StringMap<usize>,
        group_slots: &KeyMap<ExprKey, usize>,
        ctx: &ExecutionContext,
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<Vec<Value>> {
        let reads_values = matches!(
            wf_info.name.as_str(),
            "LAG" | "LEAD" | "FIRST_VALUE" | "LAST_VALUE" | "NTH_VALUE"
        );
        let Some(arg) = wf_info.arguments.first().filter(|arg| {
            reads_values
                && !matches!(arg, Expression::Star(_))
                && self
                    .resolve_column_index(arg, col_index_map, group_slots)
                    .is_none()
        }) else {
            return Ok(Vec::new());
        };
        let held = wf_info.held.as_ref().map(|held| &held.argument[..]);
        let mut eval = RowPrograms::compile([arg], columns, Some(group_slots), ctx, blocks, held)?;
        rows.iter().map(|(_, row)| eval.eval(row)).collect()
    }
}
