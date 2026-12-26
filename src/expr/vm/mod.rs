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

// Expression Virtual Machine
//
// The VM executes compiled Programs against row data.
// Design goals:
// - Zero allocation in hot path
// - Linear instruction dispatch
// - Reusable across rows (clear() between uses)
// - No recursion

use std::borrow::Cow;

use smallvec::SmallVec;

use super::compiler;
use super::ops::Op;
use super::program::Program;
use crate::common::SmartString;
use crate::core::numeric::numeric_neg;
use crate::core::pattern::Pattern;
use crate::core::predicate::sql_eq;
use crate::core::value::{f64_ge, f64_gt, f64_le, f64_lt};
use crate::core::{condition_truth, DataType, Error, Result, Value, NULL_VALUE};
use crate::functions::scalar::extreme_position;
use std::cmp::Ordering;

mod arithmetic;
mod compare;
mod context;
mod predicate;
mod rare;
mod stack;
mod values;

pub(crate) use context::run_params;
pub use context::{ExecuteContext, SubqueryExecutor};
pub(crate) use values::{concat_values, read_param, reads_otherwise};

use context::missing_parameter;
use stack::Stack;
use values::{between_cell, concat_text, in_list, pattern_match, truth};

/// A batch step found fewer operands than its op takes
#[cold]
fn empty_batch_stack() -> Error {
    Error::internal("a batch step lacks an operand")
}

/// Expression Virtual Machine
///
/// Executes compiled Programs against row data.
/// The VM is reusable - call execute() with different contexts.
/// Capacity for reusable args buffer (most functions have <= 4 args)
const ARGS_BUFFER_CAPACITY: usize = 8;

pub struct ExprVM {
    /// Reusable buffer for function arguments (avoids allocation per call)
    /// Uses SmallVec to avoid heap allocation for functions with <= 8 args
    args_buffer: SmallVec<[Value; ARGS_BUFFER_CAPACITY]>,

    /// Cache for dynamic LIKE patterns (avoids recompilation per row)
    /// Stores (pattern_string, case_insensitive, escape_char, compiled_pattern)
    cached_like: Option<(SmartString, bool, Option<char>, Pattern)>,

    /// Cache for dynamic GLOB patterns (separate from LIKE to avoid cross-contamination)
    /// Stores (pattern_string, compiled_pattern)
    cached_glob: Option<(SmartString, Pattern)>,

    /// Cache for dynamic REGEXP patterns (avoids recompilation per row)
    /// Stores (pattern_string, compiled_regex)
    cached_regexp: Option<(SmartString, regex::Regex)>,

    /// The error `execute_bool` read as false, kept for `take_bool_error`
    bool_error: Option<crate::core::Error>,
}

impl ExprVM {
    /// Create a new VM
    /// Uses inline storage for up to 8 args (no heap allocation)
    pub fn new() -> Self {
        Self {
            args_buffer: SmallVec::new(),
            cached_like: None,
            cached_glob: None,
            cached_regexp: None,
            bool_error: None,
        }
    }

    /// The values from `start` to the top taken off `stack` into the
    /// arguments buffer, for an op that reads them as one slice; the caller
    /// gives the buffer back
    #[inline]
    fn take_values(
        &mut self,
        stack: &mut Stack<'_>,
        start: usize,
    ) -> SmallVec<[Value; ARGS_BUFFER_CAPACITY]> {
        let mut values = std::mem::take(&mut self.args_buffer);
        values.clear();
        values.extend(stack.drain(start));
        values
    }

    /// Drop every value a run left behind, its arguments and cached
    /// patterns, keeping the buffers' capacity
    pub(crate) fn release_values(&mut self) {
        self.args_buffer.clear();
        self.cached_like = None;
        self.cached_glob = None;
        self.cached_regexp = None;
        self.bool_error = None;
    }

    /// Whether [`Self::execute_batch`] runs every op of `program`
    pub fn runs_batched(program: &Program) -> bool {
        program.ops().iter().all(|op| {
            matches!(
                op,
                Op::LoadColumn(_)
                    | Op::LoadConst(_)
                    | Op::LoadParam(_)
                    | Op::LoadNull(_)
                    | Op::Add
                    | Op::Sub
                    | Op::Mul
                    | Op::Div
                    | Op::Mod
                    | Op::Neg
                    | Op::Return
            )
        })
    }

    /// `program` over `n` rows whose column `k` holds `leaves[k]`, into
    /// `out`: each op one loop over the rows calling the rule its row form
    /// calls, `pool` lending the vectors the steps fill. For a program
    /// [`Self::runs_batched`] accepts; an error is the first a step raised,
    /// which need not be the first row's
    pub fn execute_batch(
        &mut self,
        program: &Program,
        (leaves, n): (&[Vec<Value>], usize),
        params: &[Value],
        out: &mut Vec<Value>,
        pool: &mut Vec<Vec<Value>>,
    ) -> Result<()> {
        enum Operand<'a> {
            Leaf(&'a [Value]),
            Fixed(std::borrow::Cow<'a, Value>),
            Rows(Vec<Value>),
        }
        fn at<'b>(operand: &'b Operand<'_>, row: usize) -> &'b Value {
            match operand {
                Operand::Leaf(values) => &values[row],
                Operand::Fixed(value) => value,
                Operand::Rows(values) => &values[row],
            }
        }
        /// `left op right` over the rows into a vector `pool` lends, each
        /// row by `rule`, monomorphised so the rule inlines into the loop
        #[inline(always)]
        fn step<'a>(
            (left, right): (Operand<'a>, Operand<'a>),
            n: usize,
            pool: &mut Vec<Vec<Value>>,
            rule: impl Fn(&Value, &Value) -> Result<Value>,
        ) -> Result<Operand<'a>> {
            let mut rows = pool.pop().unwrap_or_else(|| Vec::with_capacity(n));
            rows.clear();
            for row in 0..n {
                rows.push(rule(at(&left, row), at(&right, row))?);
            }
            recycle(left, pool);
            recycle(right, pool);
            Ok(Operand::Rows(rows))
        }
        let mut stack: SmallVec<[Operand<'_>; 8]> = SmallVec::new();
        for op in program.ops() {
            let binary = match op {
                Op::LoadColumn(idx) => {
                    let leaf = leaves
                        .get(*idx as usize)
                        .ok_or_else(|| Error::internal("a batch reads a column it lacks"))?;
                    stack.push(Operand::Leaf(&leaf[..n]));
                    continue;
                }
                Op::LoadConst(value) => {
                    stack.push(Operand::Fixed(std::borrow::Cow::Borrowed(value)));
                    continue;
                }
                Op::LoadParam(idx) => {
                    let value = params
                        .get(*idx as usize)
                        .ok_or_else(|| missing_parameter(*idx as usize, params.len()))?;
                    stack.push(Operand::Fixed(std::borrow::Cow::Borrowed(value)));
                    continue;
                }
                Op::LoadNull(dt) => {
                    stack.push(Operand::Fixed(std::borrow::Cow::Owned(Value::Null(*dt))));
                    continue;
                }
                Op::Neg => {
                    let operand = stack.pop().ok_or_else(empty_batch_stack)?;
                    let mut rows = pool.pop().unwrap_or_else(|| Vec::with_capacity(n));
                    rows.clear();
                    for row in 0..n {
                        rows.push(numeric_neg(at(&operand, row))?);
                    }
                    recycle(operand, pool);
                    stack.push(Operand::Rows(rows));
                    continue;
                }
                Op::Return => break,
                Op::Add | Op::Sub | Op::Mul | Op::Div | Op::Mod => op,
                _ => return Err(Error::internal("a batch holds an op it does not run")),
            };
            let right = stack.pop().ok_or_else(empty_batch_stack)?;
            let left = stack.pop().ok_or_else(empty_batch_stack)?;
            let operands = (left, right);
            let rows = match binary {
                Op::Add => step(operands, n, pool, Self::add_op)?,
                Op::Sub => step(operands, n, pool, |a, b| self.sub_op(a, b))?,
                Op::Mul => step(operands, n, pool, Self::mul_op)?,
                Op::Div => step(operands, n, pool, Self::div_op)?,
                _ => step(operands, n, pool, Self::mod_op)?,
            };
            stack.push(rows);
        }
        fn recycle(operand: Operand<'_>, pool: &mut Vec<Vec<Value>>) {
            if let Operand::Rows(rows) = operand {
                pool.push(rows);
            }
        }
        out.clear();
        out.reserve(n);
        match stack.pop() {
            Some(Operand::Rows(rows)) => pool.push(std::mem::replace(out, rows)),
            Some(operand) => out.extend((0..n).map(|row| at(&operand, row).clone())),
            None => out.extend((0..n).map(|_| Value::null_unknown())),
        }
        Ok(())
    }

    /// The value `program` computes over `ctx`'s row
    pub fn execute<'a>(
        &mut self,
        program: &'a Program,
        ctx: &'a ExecuteContext<'a>,
    ) -> Result<Value> {
        #[cfg(feature = "test-failpoints")]
        crate::expr::failpoints::program_ran(program);
        let mut stack = Stack::new();

        let ops = program.ops();
        if ops.is_empty() {
            return Ok(Value::null_unknown());
        }

        let mut pc: usize = 0;

        // Main execution loop
        loop {
            if pc >= ops.len() {
                break;
            }

            match &ops[pc] {
                // =============================================================
                // LOAD OPERATIONS
                // =============================================================
                Op::LoadColumn(idx) => {
                    stack.push_ref(ctx.row.get(*idx as usize).unwrap_or(&NULL_VALUE));
                    pc += 1;
                }

                Op::LoadColumn2(idx) => {
                    let value = ctx.row2.and_then(|r| r.get(*idx as usize));
                    stack.push_ref(value.unwrap_or(&NULL_VALUE));
                    pc += 1;
                }

                Op::LoadRowId(idx) => {
                    let Some(value) = ctx.row.get(*idx as usize) else {
                        return Err(crate::core::Error::internal(
                            "a row read without its row id",
                        ));
                    };
                    stack.push_ref(value);
                    pc += 1;
                }

                Op::LoadConst(value) => {
                    stack.push_ref(value);
                    pc += 1;
                }

                Op::LoadParam(idx) => {
                    stack.push_ref(ctx.param_ref(*idx as usize)?);
                    pc += 1;
                }

                Op::LoadNull(dt) => {
                    stack.push(Value::Null(*dt));
                    pc += 1;
                }

                Op::LoadAggregateResult(idx) => {
                    // Aggregate results are stored in the row at specific indices
                    stack.push_ref(ctx.row.get(*idx as usize).unwrap_or(&NULL_VALUE));
                    pc += 1;
                }

                // =============================================================
                // COMPARISON OPERATIONS
                // =============================================================
                Op::Eq => {
                    stack.binary(|a, b| Ok(truth(sql_eq(a, b))))?;
                    pc += 1;
                }

                Op::Ne => {
                    stack.binary(|a, b| Ok(truth(sql_eq(a, b).map(|eq| !eq))))?;
                    pc += 1;
                }

                Op::Lt => {
                    // Fast path for integer/float comparisons
                    stack.binary(|a, b| {
                        Ok(match (a, b) {
                            (Value::Integer(x), Value::Integer(y)) => Value::Boolean(*x < *y),
                            (Value::Float(x), Value::Float(y)) => Value::Boolean(f64_lt(*x, *y)),
                            (Value::Integer(x), Value::Float(y)) => {
                                Value::Boolean(crate::core::value::i64_lt_f64(*x, *y))
                            }
                            (Value::Float(x), Value::Integer(y)) => {
                                Value::Boolean(crate::core::value::i64_gt_f64(*y, *x))
                            }
                            _ => self.compare_values(a, b, std::cmp::Ordering::Less),
                        })
                    })?;
                    pc += 1;
                }

                Op::Le => {
                    // Fast path for integer/float comparisons
                    stack.binary(|a, b| {
                        Ok(match (a, b) {
                            (Value::Integer(x), Value::Integer(y)) => Value::Boolean(*x <= *y),
                            (Value::Float(x), Value::Float(y)) => Value::Boolean(f64_le(*x, *y)),
                            (Value::Integer(x), Value::Float(y)) => {
                                Value::Boolean(crate::core::value::i64_le_f64(*x, *y))
                            }
                            (Value::Float(x), Value::Integer(y)) => {
                                Value::Boolean(crate::core::value::i64_ge_f64(*y, *x))
                            }
                            _ => self.compare_values_or_equal(a, b, std::cmp::Ordering::Less),
                        })
                    })?;
                    pc += 1;
                }

                Op::Gt => {
                    // Fast path for integer/float comparisons
                    stack.binary(|a, b| {
                        Ok(match (a, b) {
                            (Value::Integer(x), Value::Integer(y)) => Value::Boolean(*x > *y),
                            (Value::Float(x), Value::Float(y)) => Value::Boolean(f64_gt(*x, *y)),
                            (Value::Integer(x), Value::Float(y)) => {
                                Value::Boolean(crate::core::value::i64_gt_f64(*x, *y))
                            }
                            (Value::Float(x), Value::Integer(y)) => {
                                Value::Boolean(crate::core::value::i64_lt_f64(*y, *x))
                            }
                            _ => self.compare_values(a, b, std::cmp::Ordering::Greater),
                        })
                    })?;
                    pc += 1;
                }

                Op::Ge => {
                    // Fast path for integer/float comparisons
                    stack.binary(|a, b| {
                        Ok(match (a, b) {
                            (Value::Integer(x), Value::Integer(y)) => Value::Boolean(*x >= *y),
                            (Value::Float(x), Value::Float(y)) => Value::Boolean(f64_ge(*x, *y)),
                            (Value::Integer(x), Value::Float(y)) => {
                                Value::Boolean(crate::core::value::i64_ge_f64(*x, *y))
                            }
                            (Value::Float(x), Value::Integer(y)) => {
                                Value::Boolean(crate::core::value::i64_le_f64(*y, *x))
                            }
                            _ => self.compare_values_or_equal(a, b, std::cmp::Ordering::Greater),
                        })
                    })?;
                    pc += 1;
                }

                Op::IsNull => {
                    let v = stack.pop();
                    stack.push(Value::Boolean(v.is_null()));
                    pc += 1;
                }

                Op::IsNotNull => {
                    let v = stack.pop();
                    stack.push(Value::Boolean(!v.is_null()));
                    pc += 1;
                }

                // =============================================================
                // FUSED COMPARISON OPERATIONS
                // Single instruction for column vs constant (avoids push/pop)
                // =============================================================
                Op::EqColumnConst(idx, val) => {
                    let col_val = ctx
                        .row
                        .get(*idx as usize)
                        .unwrap_or(&Value::Null(DataType::Null));
                    // Fast path for integer/float comparisons
                    let result = match val {
                        Value::Integer(v) => Self::eq_int(col_val, *v),
                        Value::Float(v) => Self::eq_float(col_val, *v),
                        _ => truth(sql_eq(col_val, val)),
                    };
                    stack.push(result);
                    pc += 1;
                }

                Op::NeColumnConst(idx, val) => {
                    let col_val = ctx
                        .row
                        .get(*idx as usize)
                        .unwrap_or(&Value::Null(DataType::Null));
                    // Fast path for integer/float comparisons
                    let result = match val {
                        Value::Integer(v) => Self::ne_int(col_val, *v),
                        Value::Float(v) => Self::ne_float(col_val, *v),
                        _ => truth(sql_eq(col_val, val).map(|eq| !eq)),
                    };
                    stack.push(result);
                    pc += 1;
                }

                Op::LtColumnConst(idx, val) => {
                    let col_val = ctx
                        .row
                        .get(*idx as usize)
                        .unwrap_or(&Value::Null(DataType::Null));
                    // Fast path for integer/float comparisons
                    let result = match val {
                        Value::Integer(threshold) => Self::lt_int(col_val, *threshold),
                        Value::Float(threshold) => Self::lt_float(col_val, *threshold),
                        _ => self.compare_values(col_val, val, std::cmp::Ordering::Less),
                    };
                    stack.push(result);
                    pc += 1;
                }

                Op::LeColumnConst(idx, val) => {
                    let col_val = ctx
                        .row
                        .get(*idx as usize)
                        .unwrap_or(&Value::Null(DataType::Null));
                    // Fast path for integer/float comparisons
                    let result = match val {
                        Value::Integer(threshold) => Self::le_int(col_val, *threshold),
                        Value::Float(threshold) => Self::le_float(col_val, *threshold),
                        _ => self.compare_values_or_equal(col_val, val, std::cmp::Ordering::Less),
                    };
                    stack.push(result);
                    pc += 1;
                }

                Op::GtColumnConst(idx, val) => {
                    let col_val = ctx
                        .row
                        .get(*idx as usize)
                        .unwrap_or(&Value::Null(DataType::Null));
                    // Fast path for integer/float comparisons
                    let result = match val {
                        Value::Integer(threshold) => Self::gt_int(col_val, *threshold),
                        Value::Float(threshold) => Self::gt_float(col_val, *threshold),
                        _ => self.compare_values(col_val, val, std::cmp::Ordering::Greater),
                    };
                    stack.push(result);
                    pc += 1;
                }

                Op::GeColumnConst(idx, val) => {
                    let col_val = ctx
                        .row
                        .get(*idx as usize)
                        .unwrap_or(&Value::Null(DataType::Null));
                    // Fast path for integer/float comparisons
                    let result = match val {
                        Value::Integer(threshold) => Self::ge_int(col_val, *threshold),
                        Value::Float(threshold) => Self::ge_float(col_val, *threshold),
                        _ => {
                            self.compare_values_or_equal(col_val, val, std::cmp::Ordering::Greater)
                        }
                    };
                    stack.push(result);
                    pc += 1;
                }

                Op::IsNullColumn(idx) => {
                    let col_val = ctx
                        .row
                        .get(*idx as usize)
                        .unwrap_or(&Value::Null(DataType::Null));
                    stack.push(Value::Boolean(col_val.is_null()));
                    pc += 1;
                }

                Op::IsNotNullColumn(idx) => {
                    let col_val = ctx
                        .row
                        .get(*idx as usize)
                        .unwrap_or(&Value::Null(DataType::Null));
                    stack.push(Value::Boolean(!col_val.is_null()));
                    pc += 1;
                }

                Op::LikeColumn(idx, pattern) => {
                    let col_val = ctx
                        .row
                        .get(*idx as usize)
                        .unwrap_or(&Value::Null(DataType::Null));
                    stack.push(pattern_match(col_val, pattern));
                    pc += 1;
                }

                Op::InSetColumn(idx, set) => {
                    let col_val = ctx
                        .row
                        .get(*idx as usize)
                        .unwrap_or(&Value::Null(DataType::Null));
                    stack.push(truth(set.contains(col_val)));
                    pc += 1;
                }

                Op::BetweenColumnConst(idx, low, high) => {
                    let col_val = ctx
                        .row
                        .get(*idx as usize)
                        .unwrap_or(&Value::Null(DataType::Null));
                    // Fast path for integer/float BETWEEN
                    let result = match (low, high) {
                        (Value::Integer(lo), Value::Integer(hi)) => {
                            Self::between_int(col_val, *lo, *hi)
                        }
                        (Value::Float(lo), Value::Float(hi)) => {
                            Self::between_float(col_val, *lo, *hi)
                        }
                        (Value::Integer(lo), Value::Float(hi)) => {
                            Self::between_mixed_int_lo(col_val, *lo, *hi)
                        }
                        (Value::Float(lo), Value::Integer(hi)) => {
                            Self::between_mixed_int_hi(col_val, *lo, *hi)
                        }
                        _ => truth(between_cell(col_val, low, high)),
                    };
                    stack.push(result);
                    pc += 1;
                }

                Op::CompareColumnParam(idx, slot, compare, read_as) => {
                    let col_val = ctx.row.get(*idx as usize).unwrap_or(&NULL_VALUE);
                    let param = read_param(ctx.param_ref(*slot as usize)?, *read_as);
                    stack.push(truth(compare.compare(col_val, &param)));
                    pc += 1;
                }

                Op::BetweenColumnParams(idx, low, high, read_as) => {
                    let col_val = ctx.row.get(*idx as usize).unwrap_or(&NULL_VALUE);
                    let low = read_param(ctx.param_ref(*low as usize)?, *read_as);
                    let high = read_param(ctx.param_ref(*high as usize)?, *read_as);
                    stack.push(truth(between_cell(col_val, &low, &high)));
                    pc += 1;
                }

                Op::InColumnParams(idx, slots, read_as) => {
                    let col_val = ctx.row.get(*idx as usize).unwrap_or(&NULL_VALUE);
                    let items: SmallVec<[Cow<'_, Value>; 8]> = slots
                        .iter()
                        .map(|slot| Ok(read_param(ctx.param_ref(*slot as usize)?, *read_as)))
                        .collect::<Result<_>>()?;
                    stack.push(truth(in_list(col_val, items.iter().map(|v| &**v))));
                    pc += 1;
                }

                // =============================================================
                // LOGICAL OPERATIONS
                // =============================================================
                Op::And(jump_target) => {
                    // Short-circuit AND: a left operand read as false is the answer
                    let left = stack.last().map(condition_truth);
                    if left.transpose()?.flatten() == Some(false) {
                        stack.replace_last(Value::Boolean(false));
                        pc = *jump_target as usize;
                    } else {
                        pc += 1;
                    }
                }

                Op::Or(jump_target) => {
                    // Short-circuit OR: a left operand read as true is the answer
                    let left = stack.last().map(condition_truth);
                    if left.transpose()?.flatten() == Some(true) {
                        stack.replace_last(Value::Boolean(true));
                        pc = *jump_target as usize;
                    } else {
                        pc += 1;
                    }
                }

                Op::AndFinalize => {
                    stack.binary(Self::and)?;
                    pc += 1;
                }

                Op::OrFinalize => {
                    stack.binary(|a, b| {
                        Ok(match (condition_truth(a)?, condition_truth(b)?) {
                            (Some(true), _) | (_, Some(true)) => Value::Boolean(true),
                            (Some(false), Some(false)) => Value::Boolean(false),
                            _ => Value::Null(DataType::Boolean),
                        })
                    })?;
                    pc += 1;
                }

                Op::Not => {
                    let v = stack.pop();
                    let result = match condition_truth(&v)? {
                        Some(b) => Value::Boolean(!b),
                        None => Value::Null(DataType::Boolean),
                    };
                    stack.push(result);
                    pc += 1;
                }

                // =============================================================
                // ARITHMETIC OPERATIONS
                // =============================================================
                Op::Add => {
                    stack.binary(Self::add_op)?;
                    pc += 1;
                }

                Op::Sub => {
                    stack.binary(|a, b| self.sub_op(a, b))?;
                    pc += 1;
                }

                Op::Mul => {
                    stack.binary(Self::mul_op)?;
                    pc += 1;
                }

                Op::Div => {
                    stack.binary(Self::div_op)?;
                    pc += 1;
                }

                Op::Mod => {
                    stack.binary(Self::mod_op)?;
                    pc += 1;
                }

                // =============================================================
                // STRING OPERATIONS
                // =============================================================
                Op::Concat => {
                    stack.binary(|a, b| Ok(concat_text([a, b].into_iter())))?;
                    pc += 1;
                }

                Op::ConcatN(n) => {
                    let start = stack.len().saturating_sub(*n as usize);
                    let result = concat_text(stack.from(start).iter().map(|v| &**v));
                    stack.truncate(start);
                    stack.push(result);
                    pc += 1;
                }

                Op::Like(pattern) | Op::Glob(pattern) | Op::LikeEscape(pattern, _) => {
                    // An ESCAPE is already part of the compiled pattern
                    let v = stack.pop();
                    stack.push(pattern_match(&v, pattern));
                    pc += 1;
                }

                // =============================================================
                // SET OPERATIONS
                // =============================================================
                Op::InSet(set) => {
                    let v = stack.pop();
                    stack.push(truth(set.contains(&v)));
                    pc += 1;
                }

                Op::NotInSet(set) => {
                    let v = stack.pop();
                    stack.push(truth(set.contains(&v).map(|found| !found)));
                    pc += 1;
                }

                // =============================================================
                // FUNCTION CALLS
                // =============================================================
                Op::CallScalar { func, arg_count } => {
                    let arg_count = *arg_count as usize;
                    let start = stack.len().saturating_sub(arg_count);

                    // Reuse args_buffer to avoid allocation
                    self.args_buffer.clear();
                    self.args_buffer.extend(stack.drain(start));

                    let result = func.evaluate(&self.args_buffer)?;
                    stack.push(result);
                    pc += 1;
                }

                Op::NullIf => {
                    let b = stack.pop();
                    let a = stack.pop();
                    let result = if sql_eq(&a, &b) == Some(true) {
                        Cow::Borrowed(&NULL_VALUE)
                    } else {
                        a
                    };
                    stack.push_cow(result);
                    pc += 1;
                }

                Op::Greatest(n) => {
                    let n = *n as usize;
                    let start = stack.len().saturating_sub(n);
                    let max_idx =
                        extreme_position(stack.from(start), Ordering::Greater).map(|i| start + i);
                    stack.take_one(start, max_idx);
                    pc += 1;
                }

                Op::Least(n) => {
                    let n = *n as usize;
                    let start = stack.len().saturating_sub(n);
                    let min_idx =
                        extreme_position(stack.from(start), Ordering::Less).map(|i| start + i);
                    stack.take_one(start, min_idx);
                    pc += 1;
                }

                // =============================================================
                // NATIVE SCALAR FUNCTIONS (direct function pointer call)
                // In-place mutation - no pop/push overhead
                // =============================================================
                Op::NativeFn1(func) => {
                    if let Some(v) = stack.last_mut() {
                        func(v);
                    }
                    pc += 1;
                }

                // =============================================================
                // TYPE OPERATIONS
                // =============================================================
                Op::Cast(target_type) => {
                    let v = stack.pop();
                    let result = v.cast_to(*target_type)?;
                    stack.push(result);
                    pc += 1;
                }

                // =============================================================
                // CASE EXPRESSION
                // =============================================================
                Op::CaseStart => {
                    // Marker only, no operation
                    pc += 1;
                }

                Op::CaseWhen(next_branch) => {
                    let cond = stack.pop();
                    if condition_truth(&cond)? != Some(true) {
                        pc = *next_branch as usize;
                    } else {
                        pc += 1;
                    }
                }

                Op::CaseThen(end_pos) => {
                    // Result is on stack, jump to end
                    pc = *end_pos as usize;
                }

                Op::CaseElse => {
                    // Marker only
                    pc += 1;
                }

                Op::CaseEnd => {
                    // Marker only
                    pc += 1;
                }

                Op::CaseCompare => {
                    let when_val = stack.pop();
                    // Use reference to avoid clone - case_val stays on stack for next comparison
                    let result = match stack.last() {
                        Some(case_val) => Value::Boolean(sql_eq(case_val, &when_val) == Some(true)),
                        _ => Value::Boolean(false),
                    };
                    stack.push(result);
                    pc += 1;
                }

                // =============================================================
                // CONTROL FLOW
                // =============================================================
                Op::JumpIfNotNull(target) => {
                    let top = stack.last().unwrap_or(&Value::Null(DataType::Boolean));
                    if !top.is_null() {
                        pc = *target as usize;
                    } else {
                        pc += 1;
                    }
                }

                Op::Pop => {
                    // Use truncate instead of pop to drop in-place without copying value out
                    let new_len = stack.len().saturating_sub(1);
                    stack.truncate(new_len);
                    pc += 1;
                }

                // =============================================================
                // SPECIAL
                // =============================================================
                Op::Nop => {
                    pc += 1;
                }

                Op::Return => {
                    break;
                }

                op @ (Op::LoadTransactionId
                | Op::IsDistinctFrom
                | Op::IsNotDistinctFrom
                | Op::CompareRows(..)
                | Op::RowsDistinct(..)
                | Op::Xor
                | Op::Neg
                | Op::BitAnd
                | Op::BitOr
                | Op::BitXor
                | Op::BitNot
                | Op::Shl
                | Op::Shr
                | Op::Regexp(_)
                | Op::LikeDynamic(_)
                | Op::LikeDynamicEscape(..)
                | Op::LikeDynamicEscapeExpr(_)
                | Op::GlobDynamic
                | Op::RegexpDynamic
                | Op::JsonAccess
                | Op::JsonAccessText
                | Op::ScaleInterval(..)
                | Op::TimestampAddScaledInterval(..)
                | Op::TruncateToDate
                | Op::InList(_)
                | Op::QuantifiedSet(_)
                | Op::Between
                | Op::NotBetween
                | Op::InTupleSet { .. }
                | Op::InRows(..)
                | Op::IsTrue
                | Op::IsNotTrue
                | Op::IsFalse
                | Op::IsNotFalse
                | Op::ReadAsColumn(_)
                | Op::ReadAsVector
                | Op::ExecScalarSubquery(_)
                | Op::ExecExists(_)
                | Op::ExecInSubquery(_)
                | Op::ExecQuantified(..)
                | Op::ExecRowMembers(..)
                | Op::VectorDistanceL2) => {
                    self.execute_rare(op, &mut stack, ctx)?;
                    pc += 1;
                }
            }
        }

        // Return top of stack or NULL
        Ok(stack.pop().into_owned())
    }
}

impl Default for ExprVM {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests;
