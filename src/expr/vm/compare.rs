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

//! Comparisons of two values, and of a column with a constant of known type.

use super::values::{between_cell, truth};
use super::ExprVM;
use crate::core::predicate::{sql_compare, sql_eq};
use crate::core::value::{f64_eq, f64_ge, f64_gt, f64_le, f64_lt, f64_ne};
use crate::core::{condition_truth, DataType, Result, Value, NULL_VALUE};
use crate::expr::ops::Op;

impl ExprVM {
    // =========================================================================
    // HELPER METHODS
    // =========================================================================

    #[inline]
    /// The right operand of an AND met with its left: FALSE wins over UNKNOWN
    pub(crate) fn and(a: &Value, b: &Value) -> Result<Value> {
        Ok(match (condition_truth(a)?, condition_truth(b)?) {
            (Some(false), _) | (_, Some(false)) => Value::Boolean(false),
            (Some(true), Some(true)) => Value::Boolean(true),
            _ => Value::Null(DataType::Boolean),
        })
    }

    #[inline]
    pub(super) fn compare_values(
        &self,
        a: &Value,
        b: &Value,
        expected: std::cmp::Ordering,
    ) -> Value {
        // Two NULLs order equal so an index can hold them; asked whether one
        // is below or above the other, SQL answers that it does not know
        truth(sql_compare(a, b).map(|ord| ord == expected))
    }

    /// Answer `<=` or `>=`: `expected` is the strict half of the operator.
    #[inline]
    pub(super) fn compare_values_or_equal(
        &self,
        a: &Value,
        b: &Value,
        expected: std::cmp::Ordering,
    ) -> Value {
        truth(sql_compare(a, b).map(|ord| ord == expected || ord == std::cmp::Ordering::Equal))
    }

    // =========================================================================
    // INLINE COMPARISON HELPERS
    // These avoid the overhead of partial_cmp → compare → compare_same_type
    // for the common case of integer/float column vs constant comparisons.
    // =========================================================================

    /// A fused column comparison for a cell the numeric fast arms do not
    /// take, by the same rules as the general interpreter
    #[cold]
    pub(crate) fn fused_cell(op: &Op, cell: Option<&Value>) -> Option<bool> {
        let cell = cell.unwrap_or(&NULL_VALUE);
        let value = match op {
            Op::GtColumnConst(_, Value::Integer(t)) => Self::gt_int(cell, *t),
            Op::GtColumnConst(_, Value::Float(t)) => Self::gt_float(cell, *t),
            Op::LtColumnConst(_, Value::Integer(t)) => Self::lt_int(cell, *t),
            Op::LtColumnConst(_, Value::Float(t)) => Self::lt_float(cell, *t),
            Op::GeColumnConst(_, Value::Integer(t)) => Self::ge_int(cell, *t),
            Op::GeColumnConst(_, Value::Float(t)) => Self::ge_float(cell, *t),
            Op::LeColumnConst(_, Value::Integer(t)) => Self::le_int(cell, *t),
            Op::LeColumnConst(_, Value::Float(t)) => Self::le_float(cell, *t),
            Op::EqColumnConst(_, Value::Integer(v)) => Self::eq_int(cell, *v),
            Op::EqColumnConst(_, Value::Float(v)) => Self::eq_float(cell, *v),
            Op::NeColumnConst(_, Value::Integer(v)) => Self::ne_int(cell, *v),
            Op::NeColumnConst(_, Value::Float(v)) => Self::ne_float(cell, *v),
            Op::GtColumnConst(_, v) => truth(sql_compare(cell, v).map(|o| o.is_gt())),
            Op::LtColumnConst(_, v) => truth(sql_compare(cell, v).map(|o| o.is_lt())),
            Op::GeColumnConst(_, v) => truth(sql_compare(cell, v).map(|o| o.is_ge())),
            Op::LeColumnConst(_, v) => truth(sql_compare(cell, v).map(|o| o.is_le())),
            Op::EqColumnConst(_, v) => return sql_eq(cell, v),
            Op::NeColumnConst(_, v) => return sql_eq(cell, v).map(|eq| !eq),
            Op::BetweenColumnConst(_, low, high) => truth(between_cell(cell, low, high)),
            _ => return None,
        };
        // A comparison's answer is BOOLEAN or NULL, never an error
        condition_truth(&value).ok().flatten()
    }

    /// A cell that is not a number or NULL against a numeric constant, by the
    /// predicate comparison
    #[inline]
    fn text_against(
        col_val: &Value,
        constant: Value,
        holds: fn(std::cmp::Ordering) -> bool,
    ) -> Value {
        truth(sql_compare(col_val, &constant).map(holds))
    }

    /// Inline greater-than comparison for integer constant
    #[inline(always)]
    pub(super) fn gt_int(col_val: &Value, threshold: i64) -> Value {
        match col_val {
            Value::Integer(v) => Value::Boolean(*v > threshold),
            Value::Float(v) => Value::Boolean(crate::core::value::i64_lt_f64(threshold, *v)),
            Value::Null(_) => Value::Null(DataType::Boolean),
            _ => Self::text_against(col_val, Value::Integer(threshold), |o| o.is_gt()),
        }
    }

    /// Inline greater-than comparison for float constant
    #[inline(always)]
    pub(super) fn gt_float(col_val: &Value, threshold: f64) -> Value {
        match col_val {
            Value::Float(v) => Value::Boolean(f64_gt(*v, threshold)),
            Value::Integer(v) => Value::Boolean(crate::core::value::i64_gt_f64(*v, threshold)),
            Value::Null(_) => Value::Null(DataType::Boolean),
            _ => Self::text_against(col_val, Value::Float(threshold), |o| o.is_gt()),
        }
    }

    /// Inline less-than comparison for integer constant
    #[inline(always)]
    pub(super) fn lt_int(col_val: &Value, threshold: i64) -> Value {
        match col_val {
            Value::Integer(v) => Value::Boolean(*v < threshold),
            Value::Float(v) => Value::Boolean(crate::core::value::i64_gt_f64(threshold, *v)),
            Value::Null(_) => Value::Null(DataType::Boolean),
            _ => Self::text_against(col_val, Value::Integer(threshold), |o| o.is_lt()),
        }
    }

    /// Inline less-than comparison for float constant
    #[inline(always)]
    pub(super) fn lt_float(col_val: &Value, threshold: f64) -> Value {
        match col_val {
            Value::Float(v) => Value::Boolean(f64_lt(*v, threshold)),
            Value::Integer(v) => Value::Boolean(crate::core::value::i64_lt_f64(*v, threshold)),
            Value::Null(_) => Value::Null(DataType::Boolean),
            _ => Self::text_against(col_val, Value::Float(threshold), |o| o.is_lt()),
        }
    }

    /// Inline greater-or-equal comparison for integer constant
    #[inline(always)]
    pub(super) fn ge_int(col_val: &Value, threshold: i64) -> Value {
        match col_val {
            Value::Integer(v) => Value::Boolean(*v >= threshold),
            Value::Float(v) => Value::Boolean(crate::core::value::i64_le_f64(threshold, *v)),
            Value::Null(_) => Value::Null(DataType::Boolean),
            _ => Self::text_against(col_val, Value::Integer(threshold), |o| o.is_ge()),
        }
    }

    /// Inline greater-or-equal comparison for float constant
    #[inline(always)]
    pub(super) fn ge_float(col_val: &Value, threshold: f64) -> Value {
        match col_val {
            Value::Float(v) => Value::Boolean(f64_ge(*v, threshold)),
            Value::Integer(v) => Value::Boolean(crate::core::value::i64_ge_f64(*v, threshold)),
            Value::Null(_) => Value::Null(DataType::Boolean),
            _ => Self::text_against(col_val, Value::Float(threshold), |o| o.is_ge()),
        }
    }

    /// Inline less-or-equal comparison for integer constant
    #[inline(always)]
    pub(super) fn le_int(col_val: &Value, threshold: i64) -> Value {
        match col_val {
            Value::Integer(v) => Value::Boolean(*v <= threshold),
            Value::Float(v) => Value::Boolean(crate::core::value::i64_ge_f64(threshold, *v)),
            Value::Null(_) => Value::Null(DataType::Boolean),
            _ => Self::text_against(col_val, Value::Integer(threshold), |o| o.is_le()),
        }
    }

    /// Inline less-or-equal comparison for float constant
    #[inline(always)]
    pub(super) fn le_float(col_val: &Value, threshold: f64) -> Value {
        match col_val {
            Value::Float(v) => Value::Boolean(f64_le(*v, threshold)),
            Value::Integer(v) => Value::Boolean(crate::core::value::i64_le_f64(*v, threshold)),
            Value::Null(_) => Value::Null(DataType::Boolean),
            _ => Self::text_against(col_val, Value::Float(threshold), |o| o.is_le()),
        }
    }

    /// Inline equality comparison for integer constant
    #[inline(always)]
    pub(super) fn eq_int(col_val: &Value, val: i64) -> Value {
        match col_val {
            Value::Integer(v) => Value::Boolean(*v == val),
            Value::Float(v) => Value::Boolean(crate::core::value::i64_eq_f64(val, *v)),
            Value::Null(_) => Value::Null(DataType::Boolean),
            _ => truth(sql_eq(col_val, &Value::Integer(val))),
        }
    }

    /// Inline equality comparison for float constant
    #[inline(always)]
    pub(super) fn eq_float(col_val: &Value, val: f64) -> Value {
        match col_val {
            Value::Float(v) => Value::Boolean(f64_eq(*v, val)),
            Value::Integer(v) => Value::Boolean(crate::core::value::i64_eq_f64(*v, val)),
            Value::Null(_) => Value::Null(DataType::Boolean),
            _ => truth(sql_eq(col_val, &Value::Float(val))),
        }
    }

    /// Inline not-equal comparison for integer constant
    #[inline(always)]
    pub(super) fn ne_int(col_val: &Value, val: i64) -> Value {
        match col_val {
            Value::Integer(v) => Value::Boolean(*v != val),
            Value::Float(v) => Value::Boolean(crate::core::value::i64_ne_f64(val, *v)),
            Value::Null(_) => Value::Null(DataType::Boolean),
            _ => truth(sql_eq(col_val, &Value::Integer(val)).map(|eq| !eq)),
        }
    }

    /// Inline not-equal comparison for float constant
    #[inline(always)]
    pub(super) fn ne_float(col_val: &Value, val: f64) -> Value {
        match col_val {
            Value::Float(v) => Value::Boolean(f64_ne(*v, val)),
            Value::Integer(v) => Value::Boolean(crate::core::value::i64_ne_f64(*v, val)),
            Value::Null(_) => Value::Null(DataType::Boolean),
            _ => truth(sql_eq(col_val, &Value::Float(val)).map(|eq| !eq)),
        }
    }

    /// BETWEEN with an integer lower bound and float upper bound, exact
    /// above 2^53 for both cell types
    #[inline(always)]
    pub(super) fn between_mixed_int_lo(col_val: &Value, lo: i64, hi: f64) -> Value {
        match col_val {
            Value::Integer(v) => Value::Boolean(*v >= lo && crate::core::value::i64_le_f64(*v, hi)),
            Value::Float(v) => {
                Value::Boolean(crate::core::value::i64_le_f64(lo, *v) && f64_le(*v, hi))
            }
            Value::Null(_) => Value::Null(DataType::Boolean),
            _ => truth(between_cell(
                col_val,
                &Value::Integer(lo),
                &Value::Float(hi),
            )),
        }
    }

    /// BETWEEN with a float lower bound and integer upper bound
    #[inline(always)]
    pub(super) fn between_mixed_int_hi(col_val: &Value, lo: f64, hi: i64) -> Value {
        match col_val {
            Value::Integer(v) => Value::Boolean(crate::core::value::i64_ge_f64(*v, lo) && *v <= hi),
            Value::Float(v) => {
                Value::Boolean(f64_ge(*v, lo) && crate::core::value::i64_ge_f64(hi, *v))
            }
            Value::Null(_) => Value::Null(DataType::Boolean),
            _ => truth(between_cell(
                col_val,
                &Value::Float(lo),
                &Value::Integer(hi),
            )),
        }
    }

    /// Inline BETWEEN check for integer bounds
    #[inline(always)]
    pub(super) fn between_int(col_val: &Value, low: i64, high: i64) -> Value {
        match col_val {
            Value::Integer(v) => Value::Boolean(*v >= low && *v <= high),
            Value::Float(v) => Value::Boolean(
                crate::core::value::i64_le_f64(low, *v) && crate::core::value::i64_ge_f64(high, *v),
            ),
            Value::Null(_) => Value::Null(DataType::Boolean),
            _ => truth(between_cell(
                col_val,
                &Value::Integer(low),
                &Value::Integer(high),
            )),
        }
    }

    /// Inline BETWEEN check for float bounds
    #[inline(always)]
    pub(super) fn between_float(col_val: &Value, low: f64, high: f64) -> Value {
        match col_val {
            Value::Float(v) => Value::Boolean(f64_ge(*v, low) && f64_le(*v, high)),
            Value::Integer(v) => Value::Boolean(
                crate::core::value::i64_ge_f64(*v, low) && crate::core::value::i64_le_f64(*v, high),
            ),
            Value::Null(_) => Value::Null(DataType::Boolean),
            _ => truth(between_cell(
                col_val,
                &Value::Float(low),
                &Value::Float(high),
            )),
        }
    }
}
