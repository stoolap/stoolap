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

//! Programs run as conditions: single comparisons and chains of them, answered
//! without the op loop where they can be.

use std::borrow::Cow;

use smallvec::SmallVec;

use super::values::{between_cell, in_list, read_param};
use super::{ExecuteContext, ExprVM};
use crate::core::value::{f64_eq, f64_ge, f64_gt, f64_le, f64_lt, f64_ne};
use crate::core::{condition_truth, DataType, Result, Value, NULL_VALUE};
use crate::expr::ops::{CompareOp, Op};
use crate::expr::program::Program;

impl ExprVM {
    /// Execute and return boolean result (for WHERE clauses)
    ///
    /// This method is optimized for common filter patterns, avoiding
    /// the full VM loop overhead for simple comparisons.
    #[inline]
    pub fn execute_bool(&mut self, program: &Program, ctx: &ExecuteContext) -> bool {
        #[cfg(feature = "test-failpoints")]
        crate::expr::failpoints::program_ran(program);
        if Self::runs_chain(program, ctx) {
            return Self::chain(program.ops(), ctx) == Some(true);
        }

        // General path: full VM execution
        match self.execute(program, ctx).and_then(|v| Self::passes(&v)) {
            Ok(keeps) => keeps,
            Err(e) => self.stash_bool_error(e),
        }
    }

    /// Keeps the first error `execute_bool` read as false, for
    /// `take_bool_error`; out of line so the boolean path stays lean
    #[cold]
    #[inline(never)]
    fn stash_bool_error(&mut self, e: crate::core::Error) -> bool {
        self.bool_error.get_or_insert(e);
        false
    }

    /// The error `execute_bool` read as false since the last call, if any
    #[inline]
    pub fn take_bool_error(&mut self) -> Option<crate::core::Error> {
        self.bool_error.take()
    }

    /// Whether `execute_bool` has read an error as false since the last
    /// `take_bool_error`; cheaper than taking it
    #[inline]
    pub fn has_bool_error(&self) -> bool {
        self.bool_error.is_some()
    }

    /// Like execute_bool but returns errors instead of swallowing them.
    ///
    /// Used by RowFilter::matches_checked to propagate VM errors (e.g. invalid
    /// REGEXP patterns) through the query result iterator.
    #[inline]
    pub fn execute_bool_checked(
        &mut self,
        program: &Program,
        ctx: &ExecuteContext,
    ) -> crate::core::Result<bool> {
        #[cfg(feature = "test-failpoints")]
        crate::expr::failpoints::program_ran(program);
        if Self::runs_chain(program, ctx) {
            return Ok(Self::chain(program.ops(), ctx) == Some(true));
        }

        // General path: full VM execution
        self.execute(program, ctx).and_then(|v| Self::passes(&v))
    }

    /// Whether a filter's value keeps its row, read as a condition
    #[inline]
    pub(crate) fn passes(v: &Value) -> Result<bool> {
        Ok(condition_truth(v)? == Some(true))
    }

    /// The ops `eval_single_op_tribool` answers as the full VM does. A bare
    /// column load, or a constant that is not a truth value, is a value to be
    /// read as a condition, so it goes to the full VM.
    #[inline]
    fn is_single_op_predicate(op: &Op) -> bool {
        matches!(
            op,
            Op::GtColumnConst(..)
                | Op::LtColumnConst(..)
                | Op::GeColumnConst(..)
                | Op::LeColumnConst(..)
                | Op::EqColumnConst(..)
                | Op::NeColumnConst(..)
                | Op::IsNullColumn(..)
                | Op::IsNotNullColumn(..)
                | Op::BetweenColumnConst(..)
                | Op::InSetColumn(..)
                | Op::LikeColumn(..)
                | Op::LoadConst(Value::Boolean(_) | Value::Integer(_) | Value::Null(_))
                | Op::CompareColumnParam(..)
                | Op::BetweenColumnParams(..)
                | Op::InColumnParams(..)
        )
    }

    /// How many parameter slots a predicate chain of `ops` reads: one past
    /// the highest
    pub(in crate::expr) fn chain_params(ops: &[Op]) -> usize {
        let past = |slot: &u32| *slot as usize + 1;
        ops.iter()
            .map(|op| match op {
                Op::CompareColumnParam(_, slot, ..) => past(slot),
                Op::BetweenColumnParams(_, low, high, _) => past(low).max(past(high)),
                Op::InColumnParams(_, slots, _) => slots.iter().map(past).max().unwrap_or(0),
                _ => 0,
            })
            .max()
            .unwrap_or(0)
    }

    /// Whether `program` answers as a predicate chain under `ctx`: one
    /// whose parameters all hold a value, as a chain raises no error
    #[inline]
    fn runs_chain(program: &Program, ctx: &ExecuteContext) -> bool {
        program.is_predicate_chain()
            && (program.chain_params() == 0
                || ctx.failed.is_empty() && ctx.params.len() >= program.chain_params())
    }

    /// Whether `ops` are single-op predicates joined left to right by AND
    /// and OR, each connector jumping just past its finalize
    pub(in crate::expr) fn is_predicate_chain(ops: &[Op]) -> bool {
        let [first, steps @ .., Op::Return] = ops else {
            return false;
        };
        let (steps, rest) = steps.as_chunks::<3>();
        Self::is_single_op_predicate(first)
            && rest.is_empty()
            && steps.iter().enumerate().all(|(k, step)| {
                matches!(step,
                    [Op::And(to), p, Op::AndFinalize] | [Op::Or(to), p, Op::OrFinalize]
                        if *to as usize == 3 * k + 4 && Self::is_single_op_predicate(p))
            })
    }

    /// A predicate chain's value as a truth value, None for UNKNOWN; a term
    /// the value so far settles is not evaluated
    #[inline]
    fn chain(ops: &[Op], ctx: &ExecuteContext) -> Option<bool> {
        let (first, steps) = ops.split_first()?;
        let mut acc = Self::eval_single_op_tribool(first, ctx);
        for [connector, predicate, _] in steps.as_chunks::<3>().0 {
            acc = match (connector, acc) {
                (Op::And(_), Some(false)) | (Op::Or(_), Some(true)) => acc,
                (Op::And(_), _) => match Self::eval_single_op_tribool(predicate, ctx) {
                    Some(true) => acc,
                    other => other,
                },
                _ => match Self::eval_single_op_tribool(predicate, ctx) {
                    Some(false) => acc,
                    other => other,
                },
            };
        }
        acc
    }

    /// Evaluate a single comparison op and return Option<bool> (tribool)
    /// None = NULL, Some(true) = true, Some(false) = false
    #[inline(always)]
    fn eval_single_op_tribool(op: &Op, ctx: &ExecuteContext) -> Option<bool> {
        match op {
            Op::GtColumnConst(idx, Value::Integer(threshold)) => match ctx.row.get(*idx as usize) {
                Some(Value::Integer(v)) => Some(*v > *threshold),
                Some(Value::Float(v)) => Some(crate::core::value::i64_lt_f64(*threshold, *v)),
                cell => Self::fused_cell(op, cell),
            },
            Op::GtColumnConst(idx, Value::Float(threshold)) => match ctx.row.get(*idx as usize) {
                Some(Value::Float(v)) => Some(f64_gt(*v, *threshold)),
                Some(Value::Integer(v)) => Some(crate::core::value::i64_gt_f64(*v, *threshold)),
                cell => Self::fused_cell(op, cell),
            },
            Op::LtColumnConst(idx, Value::Integer(threshold)) => match ctx.row.get(*idx as usize) {
                Some(Value::Integer(v)) => Some(*v < *threshold),
                Some(Value::Float(v)) => Some(crate::core::value::i64_gt_f64(*threshold, *v)),
                cell => Self::fused_cell(op, cell),
            },
            Op::LtColumnConst(idx, Value::Float(threshold)) => match ctx.row.get(*idx as usize) {
                Some(Value::Float(v)) => Some(f64_lt(*v, *threshold)),
                Some(Value::Integer(v)) => Some(crate::core::value::i64_lt_f64(*v, *threshold)),
                cell => Self::fused_cell(op, cell),
            },
            Op::GeColumnConst(idx, Value::Integer(threshold)) => match ctx.row.get(*idx as usize) {
                Some(Value::Integer(v)) => Some(*v >= *threshold),
                Some(Value::Float(v)) => Some(crate::core::value::i64_le_f64(*threshold, *v)),
                cell => Self::fused_cell(op, cell),
            },
            Op::GeColumnConst(idx, Value::Float(threshold)) => match ctx.row.get(*idx as usize) {
                Some(Value::Float(v)) => Some(f64_ge(*v, *threshold)),
                Some(Value::Integer(v)) => Some(crate::core::value::i64_ge_f64(*v, *threshold)),
                cell => Self::fused_cell(op, cell),
            },
            Op::LeColumnConst(idx, Value::Integer(threshold)) => match ctx.row.get(*idx as usize) {
                Some(Value::Integer(v)) => Some(*v <= *threshold),
                Some(Value::Float(v)) => Some(crate::core::value::i64_ge_f64(*threshold, *v)),
                cell => Self::fused_cell(op, cell),
            },
            Op::LeColumnConst(idx, Value::Float(threshold)) => match ctx.row.get(*idx as usize) {
                Some(Value::Float(v)) => Some(f64_le(*v, *threshold)),
                Some(Value::Integer(v)) => Some(crate::core::value::i64_le_f64(*v, *threshold)),
                cell => Self::fused_cell(op, cell),
            },
            Op::EqColumnConst(idx, Value::Integer(val)) => match ctx.row.get(*idx as usize) {
                Some(Value::Integer(v)) => Some(*v == *val),
                Some(Value::Float(v)) => Some(crate::core::value::i64_eq_f64(*val, *v)),
                cell => Self::fused_cell(op, cell),
            },
            Op::EqColumnConst(idx, Value::Float(val)) => match ctx.row.get(*idx as usize) {
                Some(Value::Float(v)) => Some(f64_eq(*v, *val)),
                Some(Value::Integer(v)) => Some(crate::core::value::i64_eq_f64(*v, *val)),
                cell => Self::fused_cell(op, cell),
            },
            Op::NeColumnConst(idx, Value::Integer(val)) => match ctx.row.get(*idx as usize) {
                Some(Value::Integer(v)) => Some(*v != *val),
                Some(Value::Float(v)) => Some(crate::core::value::i64_ne_f64(*val, *v)),
                cell => Self::fused_cell(op, cell),
            },
            Op::NeColumnConst(idx, Value::Float(val)) => match ctx.row.get(*idx as usize) {
                Some(Value::Float(v)) => Some(f64_ne(*v, *val)),
                Some(Value::Integer(v)) => Some(crate::core::value::i64_ne_f64(*v, *val)),
                cell => Self::fused_cell(op, cell),
            },
            Op::IsNullColumn(idx) => Some(ctx.row.get(*idx as usize).is_none_or(|v| v.is_null())),
            Op::IsNotNullColumn(idx) => {
                Some(ctx.row.get(*idx as usize).is_some_and(|v| !v.is_null()))
            }
            Op::BetweenColumnConst(idx, Value::Integer(lo), Value::Integer(hi)) => {
                match ctx.row.get(*idx as usize) {
                    Some(Value::Integer(v)) => Some(*v >= *lo && *v <= *hi),
                    Some(Value::Float(v)) => Some(
                        crate::core::value::i64_le_f64(*lo, *v)
                            && crate::core::value::i64_ge_f64(*hi, *v),
                    ),
                    cell => Self::fused_cell(op, cell),
                }
            }
            Op::BetweenColumnConst(idx, Value::Float(lo), Value::Float(hi)) => {
                match ctx.row.get(*idx as usize) {
                    Some(Value::Float(v)) => Some(f64_ge(*v, *lo) && f64_le(*v, *hi)),
                    Some(Value::Integer(v)) => Some(
                        crate::core::value::i64_ge_f64(*v, *lo)
                            && crate::core::value::i64_le_f64(*v, *hi),
                    ),
                    cell => Self::fused_cell(op, cell),
                }
            }
            Op::BetweenColumnConst(idx, Value::Integer(lo), Value::Float(hi)) => {
                match ctx.row.get(*idx as usize) {
                    Some(Value::Float(v)) => {
                        Some(crate::core::value::i64_le_f64(*lo, *v) && f64_le(*v, *hi))
                    }
                    Some(Value::Integer(v)) => {
                        Some(*v >= *lo && crate::core::value::i64_le_f64(*v, *hi))
                    }
                    cell => Self::fused_cell(op, cell),
                }
            }
            Op::BetweenColumnConst(idx, Value::Float(lo), Value::Integer(hi)) => {
                match ctx.row.get(*idx as usize) {
                    Some(Value::Float(v)) => {
                        Some(f64_ge(*v, *lo) && crate::core::value::i64_ge_f64(*hi, *v))
                    }
                    Some(Value::Integer(v)) => {
                        Some(crate::core::value::i64_ge_f64(*v, *lo) && *v <= *hi)
                    }
                    cell => Self::fused_cell(op, cell),
                }
            }
            Op::BetweenColumnConst(idx, _, _) => Self::fused_cell(op, ctx.row.get(*idx as usize)),
            Op::InSetColumn(idx, set) => {
                set.contains(ctx.row.get(*idx as usize).unwrap_or(&NULL_VALUE))
            }
            // Handle boolean constants (from processed subqueries like NOT EXISTS)
            Op::LoadConst(Value::Boolean(b)) => Some(*b),
            Op::LoadConst(Value::Integer(i)) => Some(*i != 0),
            Op::LoadConst(Value::Null(_)) => None,
            // Handle text comparisons (e.g., country = 'USA')
            Op::EqColumnConst(idx, Value::Text(val)) => match ctx.row.get(*idx as usize) {
                Some(Value::Text(v)) => Some(v == val),
                cell => Self::fused_cell(op, cell),
            },
            Op::NeColumnConst(idx, Value::Text(val)) => match ctx.row.get(*idx as usize) {
                Some(Value::Text(v)) => Some(v != val),
                cell => Self::fused_cell(op, cell),
            },
            // Handle LIKE pattern matching (e.g., fruit LIKE 'a%')
            Op::LikeColumn(idx, pattern) => ctx
                .row
                .get(*idx as usize)
                .and_then(|value| pattern.matches_value(value)),
            // Any other fused comparison, by the predicate comparison
            Op::LtColumnConst(idx, _)
            | Op::LeColumnConst(idx, _)
            | Op::GtColumnConst(idx, _)
            | Op::GeColumnConst(idx, _)
            | Op::EqColumnConst(idx, _)
            | Op::NeColumnConst(idx, _) => Self::fused_cell(op, ctx.row.get(*idx as usize)),
            // A chain runs only once every parameter it reads holds a value
            Op::CompareColumnParam(idx, slot, compare, read_as) => {
                let cell = ctx.row.get(*idx as usize).unwrap_or(&NULL_VALUE);
                let param = ctx.params.get(*slot as usize)?;
                match (cell, param) {
                    // An integer read as an integer, or as it is, needs no reading
                    (Value::Integer(v), Value::Integer(p))
                        if read_as.is_none_or(|t| t == DataType::Integer) =>
                    {
                        Some(compare.integers(*v, *p))
                    }
                    _ => compare.compare(cell, &read_param(param, *read_as)),
                }
            }
            Op::BetweenColumnParams(idx, low, high, read_as) => {
                let cell = ctx.row.get(*idx as usize).unwrap_or(&NULL_VALUE);
                let (low, high) = (
                    ctx.params.get(*low as usize)?,
                    ctx.params.get(*high as usize)?,
                );
                match (cell, low, high) {
                    (Value::Integer(v), Value::Integer(lo), Value::Integer(hi))
                        if read_as.is_none_or(|t| t == DataType::Integer) =>
                    {
                        Some(CompareOp::Ge.integers(*v, *lo) && CompareOp::Le.integers(*v, *hi))
                    }
                    _ => between_cell(
                        cell,
                        &read_param(low, *read_as),
                        &read_param(high, *read_as),
                    ),
                }
            }
            Op::InColumnParams(idx, slots, read_as) => {
                let cell = ctx.row.get(*idx as usize).unwrap_or(&NULL_VALUE);
                let params = ctx.params;
                if let Value::Integer(v) = cell
                    && read_as.is_none_or(|t| t == DataType::Integer)
                {
                    let mut members = slots.iter().map(|slot| params.get(*slot as usize));
                    if let Some(found) = members.try_fold(false, |found, member| match member {
                        Some(Value::Integer(p)) => Some(found || CompareOp::Eq.integers(*v, *p)),
                        _ => None,
                    }) {
                        return Some(found);
                    }
                }
                let items = slots.iter().filter_map(|slot| params.get(*slot as usize));
                let items: SmallVec<[Cow<'_, Value>; 8]> =
                    items.map(|v| read_param(v, *read_as)).collect();
                in_list(cell, items.iter().map(|v| &**v))
            }
            // For other comparisons, return None to fall back to full VM
            _ => None,
        }
    }
}
