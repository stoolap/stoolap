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

//! The partitions of a window's rows, and those calls share once sorted

use super::*;

/// Type alias for partition keys - stack-allocated for common case (up to 4 columns)
type PartitionKey = SmallVec<[Value; 4]>;

/// Partitions of row indices, each already sorted by its ORDER BY,
/// shared across window functions with the same OVER clause
pub(super) type SharedSortedPartitions = std::sync::Arc<Vec<Vec<usize>>>;

/// Pre-grouped state for window function PARTITION BY optimization
/// When rows are fetched grouped by an indexed partition column, we can skip hash-based grouping
#[derive(Clone)]
pub struct WindowPreGroupedState {
    /// Each partition's row indices, in the order the index gave them
    pub partitions: Vec<Vec<usize>>,
    /// The column name (lowercase) that the partition map was built from
    pub partition_column: String,
}

impl Executor {
    /// Resolve the sorted partitions for a window function's OVER clause,
    /// sharing the partition map build and the per-partition sort across
    /// window functions with identical PARTITION BY and ORDER BY
    #[allow(clippy::too_many_arguments)]
    pub(super) fn shared_sorted_partitions(
        &self,
        wf_info: &WindowFunctionInfo,
        rows: &[(i64, Row)],
        columns: &[String],
        col_index_map: &StringMap<usize>,
        group_slots: &KeyMap<ExprKey, usize>,
        ctx: &ExecutionContext,
        pre_grouped: Option<&WindowPreGroupedState>,
        order_by_values: Option<&ColumnarOrderByValues>,
        partition_cache: &mut Vec<(OverClauseKey, SharedSortedPartitions)>,
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<SharedSortedPartitions> {
        let shareable = self.over_clause_is_shareable(wf_info);
        let key = &wf_info.over_key;
        if shareable && let Some((_, cached)) = partition_cache.iter().find(|(k, _)| k == key) {
            return Ok(std::sync::Arc::clone(cached));
        }

        let mut partition_vec: Vec<Vec<usize>> = if wf_info.partition_by_exprs.is_empty() {
            vec![(0..rows.len()).collect()]
        } else if let Some(pg) = pre_grouped.filter(|pg| {
            wf_info.partition_by.len() == 1
                && wf_info.partition_by.len() == wf_info.partition_by_exprs.len()
                && wf_info.partition_by[0].to_lowercase() == pg.partition_column
        }) {
            pg.partitions.clone()
        } else {
            Self::build_partition_map(
                wf_info,
                rows,
                columns,
                col_index_map,
                group_slots,
                ctx,
                blocks,
            )?
        };

        if let Some(order_by) = order_by_values.filter(|v| !v.is_empty()) {
            for indices in partition_vec.iter_mut() {
                ctx.charge(DeadlineSite::Window, indices.len())?;
                Self::sort_by_order_values(indices, order_by);
            }
        }

        let shared: SharedSortedPartitions = std::sync::Arc::new(partition_vec);
        if shareable {
            partition_cache.push((key.clone(), std::sync::Arc::clone(&shared)));
        }
        Ok(shared)
    }

    /// Build partition map from PARTITION BY expressions.
    /// Handles both simple column references (fast path) and complex expressions like
    /// function calls (e.g., TIME_TRUNC('30m', timestamp)) evaluated per row.
    /// Partitions come in the order of their first rows, whatever the hash
    pub(super) fn build_partition_map(
        wf_info: &WindowFunctionInfo,
        rows: &[(i64, Row)],
        columns: &[String],
        col_index_map: &StringMap<usize>,
        group_slots: &KeyMap<ExprKey, usize>,
        ctx: &ExecutionContext,
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<Vec<Vec<usize>>> {
        let mut slots: KeyMap<PartitionKey, usize> = KeyMap::default();
        let mut partitions: Vec<Vec<usize>> = Vec::new();
        let mut add = |key: PartitionKey, i: usize| {
            let at = *slots.entry(key).or_insert_with(|| {
                partitions.push(Vec::new());
                partitions.len() - 1
            });
            partitions[at].push(i);
        };

        // Each key a column holds, by its name; none when a key is computed
        // or names no column, which the compiled path reports
        let partition_indices: Option<SmallVec<[usize; 4]>> =
            match wf_info.partition_by.len() == wf_info.partition_by_exprs.len() {
                true => wf_info
                    .partition_by_exprs
                    .iter()
                    .map(|expr| base_column(expr, col_index_map, group_slots))
                    .collect(),
                false => None,
            };

        if let Some(partition_indices) = partition_indices {
            for (i, (_, row)) in rows.iter().enumerate() {
                ctx.charge(DeadlineSite::Window, 1)?;
                let key: PartitionKey = partition_indices
                    .iter()
                    .map(|&idx| row.get(idx).cloned().unwrap_or_else(Value::null_unknown))
                    .collect();
                add(key, i);
            }
        } else {
            // Complex path: evaluate the expressions per row
            let mut eval = RowPrograms::compile(
                &wf_info.partition_by_exprs,
                columns,
                Some(group_slots),
                ctx,
                blocks,
                wf_info.held.as_ref().map(|held| &*held.partition),
            )?;
            let mut values = Vec::with_capacity(wf_info.partition_by_exprs.len());
            for (i, (_, row)) in rows.iter().enumerate() {
                ctx.charge(DeadlineSite::Window, 1)?;
                eval.eval_into(row, &mut values).map_err(|e| {
                    Error::internal(format!("Failed to evaluate PARTITION BY expression: {}", e))
                })?;
                let key: PartitionKey = values.drain(..).collect();
                add(key, i);
            }
        }

        Ok(partitions)
    }
}
