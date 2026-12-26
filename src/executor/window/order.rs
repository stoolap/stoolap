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

//! The values a window's ORDER BY gives each row, and the sort by them

use super::*;

/// Pre-sorted state for window function optimization
/// When rows are pre-sorted by an indexed column, we can skip sorting in window functions
#[derive(Clone, Debug)]
pub struct WindowPreSortedState {
    /// Column name that rows are sorted by (lowercase)
    pub column: String,
    /// Whether sorted in ascending order
    pub ascending: bool,
}

/// Columnar layout for ORDER BY values - optimized for sorting performance
///
/// Instead of `Vec<Vec<(Value, bool)>>` (row-oriented, N allocations for N rows),
/// this uses `Vec<Vec<Value>>` (column-oriented, K allocations for K ORDER BY columns).
///
/// Benefits:
/// - Reduces allocations from O(N) to O(K) where K = number of ORDER BY columns
/// - Stores ascending flags once per column instead of once per value
/// - Better cache locality when accessing sort keys across rows
#[derive(Clone, Debug)]
pub struct ColumnarOrderByValues {
    /// Column values: columns[col_idx][row_idx] = value
    pub(super) columns: Vec<Vec<Value>>,
    /// Ascending flags: one per ORDER BY column
    pub(super) ascending: Vec<bool>,
    /// Where NULLs sort, one per ORDER BY column: NULLS FIRST / LAST when
    /// given, otherwise last ascending and first descending
    pub(super) nulls_first: Vec<bool>,
    /// Number of rows
    pub(super) num_rows: usize,
}

impl ColumnarOrderByValues {
    /// Check if empty
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.num_rows == 0 || self.columns.is_empty()
    }

    /// Get number of columns
    #[inline]
    pub fn num_columns(&self) -> usize {
        self.columns.len()
    }

    /// Get value at (row, column)
    #[inline]
    pub fn get(&self, row_idx: usize, col_idx: usize) -> Option<&Value> {
        self.columns.get(col_idx).and_then(|col| col.get(row_idx))
    }

    /// Get first ORDER BY value for a row
    #[inline]
    pub fn get_first(&self, row_idx: usize) -> Option<&Value> {
        self.get(row_idx, 0)
    }

    /// Get ascending flag for column
    #[inline]
    pub fn is_ascending(&self, col_idx: usize) -> bool {
        self.ascending.get(col_idx).copied().unwrap_or(true)
    }

    /// Whether NULLs sort before non-NULL values in this column
    #[inline]
    pub fn nulls_first(&self, col_idx: usize) -> bool {
        self.nulls_first
            .get(col_idx)
            .copied()
            .unwrap_or_else(|| !self.is_ascending(col_idx))
    }

    /// Compare ORDER BY values of two rows for equality (without cloning)
    /// Returns true if all ORDER BY column values are equal
    #[inline]
    pub fn rows_equal(&self, row_a: usize, row_b: usize) -> bool {
        for col in &self.columns {
            let val_a = col.get(row_a);
            let val_b = col.get(row_b);
            match (val_a, val_b) {
                (Some(a), Some(b)) if a == b => continue,
                (None, None) => continue,
                _ => return false,
            }
        }
        true
    }
}

impl Executor {
    /// Precompute `wf`'s ORDER BY values for all rows using columnar layout
    /// Returns a ColumnarOrderByValues structure for cache-efficient sorting
    #[allow(clippy::too_many_arguments)]
    pub(super) fn precompute_order_by_values(
        &self,
        wf: &WindowFunctionInfo,
        rows: &[(i64, Row)],
        columns: &[String],
        col_index_map: &StringMap<usize>,
        group_slots: &KeyMap<ExprKey, usize>,
        ctx: &ExecutionContext,
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<ColumnarOrderByValues> {
        let order_by = &wf.order_by[..];
        let num_rows = rows.len();
        let num_cols = order_by.len();

        if num_cols == 0 || num_rows == 0 {
            return Ok(ColumnarOrderByValues {
                columns: vec![],
                ascending: vec![],
                nulls_first: vec![],
                num_rows: 0,
            });
        }

        // Extract ascending flags once (not per row!)
        let ascending_flags: Vec<bool> = order_by.iter().map(|ob| ob.ascending).collect();
        let nulls_first_flags: Vec<bool> = order_by
            .iter()
            .map(|ob| crate::core::value::nulls_first(ob.ascending, ob.nulls_first))
            .collect();

        // Each key a column holds, by its name; none when a key is computed
        // or names no column, which the compiled path reports
        let order_by_indices: Option<Vec<usize>> = order_by
            .iter()
            .map(|ob| base_column(&ob.expression, col_index_map, group_slots))
            .collect();

        // Pre-allocate columns with exact capacity
        let mut result_columns: Vec<Vec<Value>> = (0..num_cols)
            .map(|_| Vec::with_capacity(num_rows))
            .collect();

        if let Some(order_by_indices) = order_by_indices {
            // Extract values column by column for better cache locality
            for (col_idx, src_idx) in order_by_indices.iter().enumerate() {
                let col = &mut result_columns[col_idx];
                for (_, row) in rows {
                    col.push(
                        row.get(*src_idx)
                            .cloned()
                            .unwrap_or_else(Value::null_unknown),
                    );
                }
            }
        } else {
            // Extract order_by expressions
            let order_exprs: Vec<Expression> =
                order_by.iter().map(|ob| ob.expression.clone()).collect();

            // A group item or aggregate in ORDER BY reads its slot
            let mut eval = RowPrograms::compile(
                &order_exprs,
                columns,
                Some(group_slots),
                ctx,
                blocks,
                wf.held.as_ref().map(|held| &*held.order),
            )?;
            let mut values = Vec::with_capacity(num_cols);
            for (_, row) in rows {
                ctx.charge(DeadlineSite::Window, 1)?;
                eval.eval_into(row, &mut values)?;
                for (col_idx, value) in values.drain(..).enumerate() {
                    if col_idx < result_columns.len() {
                        result_columns[col_idx].push(value);
                    }
                }
            }
        }

        Ok(ColumnarOrderByValues {
            columns: result_columns,
            ascending: ascending_flags,
            nulls_first: nulls_first_flags,
            num_rows,
        })
    }

    /// Check if rows are already pre-sorted by the window ORDER BY column
    /// Returns true if we can skip sorting
    pub(super) fn check_rows_presorted(
        &self,
        wf_info: &WindowFunctionInfo,
        pre_sorted: Option<&WindowPreSortedState>,
    ) -> bool {
        let pre_sorted = match pre_sorted {
            Some(ps) => ps,
            None => return false,
        };

        // Only optimize if there's exactly one ORDER BY column (simple case)
        if wf_info.order_by.len() != 1 {
            return false;
        }

        let order_by = &wf_info.order_by[0];

        // Extract column name from ORDER BY expression
        let order_col = match &order_by.expression {
            Expression::Identifier(id) => id.value_lower.clone(),
            Expression::QualifiedIdentifier(qid) => qid.name.value_lower.clone(),
            _ => return false, // Complex expressions can't be pre-sorted
        };

        // Check if pre-sorted column matches and direction matches
        order_col == pre_sorted.column && order_by.ascending == pre_sorted.ascending
    }

    /// Sort row indices using precomputed ORDER BY values (columnar layout)
    pub(super) fn sort_by_order_values(
        row_indices: &mut [usize],
        order_by_values: &ColumnarOrderByValues,
    ) {
        if row_indices.len() < 2 || order_by_values.is_empty() {
            return;
        }

        // Check if single ORDER BY column (most common case) - use fast path
        let is_single_order_by = order_by_values.num_columns() == 1;

        if is_single_order_by {
            // Fast path: single ORDER BY column with type-specific comparison
            let ascending = order_by_values.is_ascending(0);
            let nulls_first = order_by_values.nulls_first(0);

            // Get direct reference to the column for cache-efficient access
            let col = &order_by_values.columns[0];

            // Detect column type from first non-null value (single pass)
            #[derive(Clone, Copy, PartialEq)]
            enum DetectedType {
                Unknown,
                Integer,
                Float,
                Mixed,
            }

            // A 100-row sample picks the candidate fast path; the typed
            // extractors bail to the generic sort when the type drifts
            // past the sample, so this is only a hint
            let mut detected = DetectedType::Unknown;
            for &idx in row_indices.iter().take(100) {
                if let Some(val) = col.get(idx) {
                    match val {
                        Value::Integer(_) => {
                            if detected == DetectedType::Unknown {
                                detected = DetectedType::Integer;
                            } else if detected != DetectedType::Integer {
                                detected = DetectedType::Mixed;
                                break;
                            }
                        }
                        Value::Float(_) => {
                            if detected == DetectedType::Unknown {
                                detected = DetectedType::Float;
                            } else if detected != DetectedType::Float {
                                detected = DetectedType::Mixed;
                                break;
                            }
                        }
                        Value::Null(_) => {
                            // Skip nulls, they're handled by unwrap_or in sort functions
                        }
                        _ => {
                            detected = DetectedType::Mixed;
                            break;
                        }
                    }
                }
            }

            match detected {
                DetectedType::Integer
                    if Self::sort_by_integer_key_columnar(
                        row_indices,
                        col,
                        ascending,
                        nulls_first,
                    ) =>
                {
                    return;
                }
                DetectedType::Float
                    if Self::sort_by_float_key_columnar(
                        row_indices,
                        col,
                        ascending,
                        nulls_first,
                    ) =>
                {
                    return;
                }
                _ => {}
            }
            // Mixed types, unknown, or drift past the sample - generic sort
            Self::sort_single_column_columnar(row_indices, col, ascending, nulls_first);
            return;
        }

        // Multi-column ORDER BY: use parallel sort for large partitions
        const PARALLEL_THRESHOLD: usize = 10_000;

        if row_indices.len() >= PARALLEL_THRESHOLD {
            #[cfg(feature = "parallel")]
            row_indices.par_sort_unstable_by(|&a, &b| {
                Self::compare_order_values_columnar(order_by_values, a, b)
            });
            #[cfg(not(feature = "parallel"))]
            row_indices.sort_unstable_by(|&a, &b| {
                Self::compare_order_values_columnar(order_by_values, a, b)
            });
        } else {
            row_indices.sort_unstable_by(|&a, &b| {
                Self::compare_order_values_columnar(order_by_values, a, b)
            });
        }
    }

    /// Compare two rows by their ORDER BY values (columnar layout)
    #[inline]
    fn compare_order_values_columnar(
        order_by_values: &ColumnarOrderByValues,
        a: usize,
        b: usize,
    ) -> Ordering {
        for col_idx in 0..order_by_values.num_columns() {
            let a_val = order_by_values.get(a, col_idx).filter(|v| !v.is_null());
            let b_val = order_by_values.get(b, col_idx).filter(|v| !v.is_null());
            let cmp = match (a_val, b_val) {
                (Some(av), Some(bv)) => {
                    let cmp = Self::compare_values_fast(av, bv);
                    if order_by_values.is_ascending(col_idx) {
                        cmp
                    } else {
                        cmp.reverse()
                    }
                }
                (None, None) => Ordering::Equal,
                (None, _) if order_by_values.nulls_first(col_idx) => Ordering::Less,
                (None, _) => Ordering::Greater,
                (_, None) if order_by_values.nulls_first(col_idx) => Ordering::Greater,
                (_, None) => Ordering::Less,
            };

            if cmp != Ordering::Equal {
                return cmp;
            }
        }
        Ordering::Equal
    }

    /// Value comparison for the window sort, ascending with NULL last
    #[inline]
    fn compare_values_fast(a: &Value, b: &Value) -> Ordering {
        crate::core::value::compare_order_key(Some(a), Some(b), true, None)
    }

    /// Ultra-fast sort for integer ORDER BY column (columnar layout)
    /// Returns false without touching row_indices when a non-Integer,
    /// non-NULL value appears (type drift past the detection sample)
    fn sort_by_integer_key_columnar(
        row_indices: &mut [usize],
        col: &[Value],
        ascending: bool,
        nulls_first: bool,
    ) -> bool {
        const PARALLEL_THRESHOLD: usize = 50_000;

        // OPTIMIZATION: Pre-extract sort keys to avoid bounds checking in the comparison hot path.
        // The sort comparator is called O(n log n) times, and each .get() does bounds checking.
        // By pre-extracting into a Vec<i64>, we pay O(k) allocation cost but get O(1) unchecked
        // access during sorting, which is a significant win for large partitions.
        //
        // We build a parallel array of (original_position, sort_key) and sort by key,
        // then extract the sorted positions back to row_indices.
        let n = row_indices.len();
        if n < 2 {
            return true;
        }

        // Pre-extract sort keys: O(k) where k = partition size.
        // NULL rows are kept out of band instead of using a sentinel key,
        // so a genuine i64::MAX row can never tie with NULLs and the hot
        // sort stays a bare-u64 comparison. The i64 -> u64 map is
        // order-preserving (flip the sign bit).
        let mut keyed: Vec<(usize, u64)> = Vec::with_capacity(n);
        let mut null_indices: Vec<usize> = Vec::new();
        for &idx in row_indices.iter() {
            match col.get(idx) {
                Some(Value::Integer(i)) => keyed.push((idx, (*i as u64) ^ (1u64 << 63))),
                Some(Value::Null(_)) | None => null_indices.push(idx),
                _ => return false, // type drift
            }
        }

        // Sort by pre-extracted key - no bounds checking in comparison!
        if n >= PARALLEL_THRESHOLD {
            if ascending {
                #[cfg(feature = "parallel")]
                keyed.par_sort_unstable_by_key(|&(_, key)| key);
                #[cfg(not(feature = "parallel"))]
                keyed.sort_unstable_by_key(|&(_, key)| key);
            } else {
                #[cfg(feature = "parallel")]
                keyed.par_sort_unstable_by_key(|&(_, key)| std::cmp::Reverse(key));
                #[cfg(not(feature = "parallel"))]
                keyed.sort_unstable_by_key(|&(_, key)| std::cmp::Reverse(key));
            }
        } else if ascending {
            keyed.sort_unstable_by_key(|&(_, key)| key);
        } else {
            keyed.sort_unstable_by_key(|&(_, key)| std::cmp::Reverse(key));
        }

        // Write back: NULLs strictly first or last, as the ORDER BY places them.
        // For floats this also fixes the old sentinel's misplacement of
        // NULLs before +inf and NaN
        let mut pos = 0;
        if nulls_first {
            for &idx in &null_indices {
                row_indices[pos] = idx;
                pos += 1;
            }
        }
        for (idx, _) in keyed {
            row_indices[pos] = idx;
            pos += 1;
        }
        if !nulls_first {
            for &idx in &null_indices {
                row_indices[pos] = idx;
                pos += 1;
            }
        }
        true
    }

    /// Fast sort for float ORDER BY column (columnar layout)
    /// Returns false without touching row_indices when a value that is
    /// neither Float nor NULL appears (type drift past the sample)
    fn sort_by_float_key_columnar(
        row_indices: &mut [usize],
        col: &[Value],
        ascending: bool,
        nulls_first: bool,
    ) -> bool {
        const PARALLEL_THRESHOLD: usize = 50_000;

        // OPTIMIZATION: Pre-extract sort keys to avoid bounds checking in the comparison hot path.
        // The sort comparator is called O(n log n) times, and each .get() does bounds checking.
        // By pre-extracting into a Vec<f64>, we pay O(k) allocation cost but get O(1) unchecked
        // access during sorting. For floats, we also use to_bits() to enable faster integer
        // comparison via sort_by_key instead of sort_by with a closure.
        let n = row_indices.len();
        if n < 2 {
            return true;
        }

        // Pre-extract sort keys as ordered bits for fast integer
        // comparison. The leading class separates NULLs from values, so a
        // genuine f64::MAX row can never tie with NULL rows; NaN keeps a
        // maximal key inside the value class (after all reals, before
        // NULLs, matching the generic comparator)
        let mut keyed: Vec<(usize, u64)> = Vec::with_capacity(n);
        let mut null_indices: Vec<usize> = Vec::new();
        for &idx in row_indices.iter() {
            match col.get(idx) {
                Some(Value::Float(f)) => {
                    let bits = if f.is_nan() {
                        u64::MAX // all NaNs equal, after every real
                    } else {
                        let b = f.to_bits();
                        // Flip sign bit and conditionally flip all bits
                        // for proper ordering
                        if (b & (1u64 << 63)) != 0 {
                            !b // Negative: flip all bits
                        } else {
                            b | (1u64 << 63) // Positive: set sign bit
                        }
                    };
                    keyed.push((idx, bits));
                }
                Some(Value::Null(_)) | None => null_indices.push(idx),
                _ => return false, // type drift
            }
        }

        // Sort by pre-extracted key - no bounds checking, pure integer comparison!
        if n >= PARALLEL_THRESHOLD {
            if ascending {
                #[cfg(feature = "parallel")]
                keyed.par_sort_unstable_by_key(|&(_, key)| key);
                #[cfg(not(feature = "parallel"))]
                keyed.sort_unstable_by_key(|&(_, key)| key);
            } else {
                #[cfg(feature = "parallel")]
                keyed.par_sort_unstable_by_key(|&(_, key)| std::cmp::Reverse(key));
                #[cfg(not(feature = "parallel"))]
                keyed.sort_unstable_by_key(|&(_, key)| std::cmp::Reverse(key));
            }
        } else if ascending {
            keyed.sort_unstable_by_key(|&(_, key)| key);
        } else {
            keyed.sort_unstable_by_key(|&(_, key)| std::cmp::Reverse(key));
        }

        // Write back: NULLs strictly first or last, as the ORDER BY places them.
        // For floats this also fixes the old sentinel's misplacement of
        // NULLs before +inf and NaN
        let mut pos = 0;
        if nulls_first {
            for &idx in &null_indices {
                row_indices[pos] = idx;
                pos += 1;
            }
        }
        for (idx, _) in keyed {
            row_indices[pos] = idx;
            pos += 1;
        }
        if !nulls_first {
            for &idx in &null_indices {
                row_indices[pos] = idx;
                pos += 1;
            }
        }
        true
    }

    /// Single column generic sort (columnar layout)
    fn sort_single_column_columnar(
        row_indices: &mut [usize],
        col: &[Value],
        ascending: bool,
        nulls_first: bool,
    ) {
        const PARALLEL_THRESHOLD: usize = 10_000;
        let compare = |&a: &usize, &b: &usize| -> Ordering {
            let a_val = col.get(a).filter(|v| !v.is_null());
            let b_val = col.get(b).filter(|v| !v.is_null());
            match (a_val, b_val) {
                (Some(a), Some(b)) => {
                    let cmp = Self::compare_values_fast(a, b);
                    if ascending {
                        cmp
                    } else {
                        cmp.reverse()
                    }
                }
                (None, None) => Ordering::Equal,
                (None, _) if nulls_first => Ordering::Less,
                (None, _) => Ordering::Greater,
                (_, None) if nulls_first => Ordering::Greater,
                (_, None) => Ordering::Less,
            }
        };

        if row_indices.len() >= PARALLEL_THRESHOLD {
            #[cfg(feature = "parallel")]
            row_indices.par_sort_unstable_by(compare);
            #[cfg(not(feature = "parallel"))]
            row_indices.sort_unstable_by(compare);
        } else {
            row_indices.sort_unstable_by(compare);
        }
    }
}
