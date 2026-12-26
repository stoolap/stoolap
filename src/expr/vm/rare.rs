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

//! The ops a run seldom meets, with the patterns, JSON reads and row members
//! they answer from.

use super::context::no_subquery_executor;
use super::stack::Stack;
use super::values::{between_cell, in_list, regexp_match, truth};
use super::{ExecuteContext, ExprVM};
use crate::common::SmartString;
use crate::core::integer::{integer_op, IntegerOp};
use crate::core::interval;
use crate::core::numeric::numeric_neg;
use crate::core::pattern::Pattern;
use crate::core::predicate::{sql_distinct, sql_rows_distinct};
use crate::core::value::{f64_ge, f64_gt, f64_le, f64_lt};
use crate::core::{condition_truth, DataType, Result, Value, NULL_VALUE};
use crate::expr::ops::{row_in, Op};

impl ExprVM {
    /// Execute a program and return the result
    #[inline]
    /// Match a runtime pattern, caching the compiled form per (pattern, case, escape).
    fn like_dynamic_escape(
        &mut self,
        text_val: &Value,
        pattern_val: &Value,
        ci: bool,
        esc: Option<char>,
    ) -> Value {
        // Both sides are read as their text form; a NULL on either is UNKNOWN
        let (Some(text), Some(pat)) = (text_val.text_form(), pattern_val.text_form()) else {
            return Value::Null(DataType::Boolean);
        };
        if let Some((cached_pat, cached_ci, cached_esc, compiled)) = &self.cached_like
            && cached_pat.as_str() == pat
            && *cached_ci == ci
            && *cached_esc == esc
        {
            return Value::Boolean(compiled.matches(&text));
        }
        // !% becomes \% so the pattern reads the wildcard as literal
        let processed = match esc {
            Some(esc) => super::compiler::like_escape_pattern(&pat, esc),
            None => pat.to_string(),
        };
        let compiled = Pattern::like(&processed, ci);
        let matched = compiled.matches(&text);
        self.cached_like = Some((SmartString::new(&pat), ci, esc, compiled));
        Value::Boolean(matched)
    }

    /// Match a runtime GLOB pattern, caching the compiled form per pattern
    fn glob_dynamic(&mut self, text_val: &Value, pattern_val: &Value) -> Value {
        let (Some(text), Some(pat)) = (text_val.text_form(), pattern_val.text_form()) else {
            return Value::Null(DataType::Boolean);
        };
        if let Some((cached_pat, compiled)) = &self.cached_glob
            && cached_pat.as_str() == pat
        {
            return Value::Boolean(compiled.matches(&text));
        }
        let compiled = Pattern::glob(&pat);
        let matched = compiled.matches(&text);
        self.cached_glob = Some((SmartString::new(&pat), compiled));
        Value::Boolean(matched)
    }

    /// Match a runtime REGEXP pattern, caching the compiled regex per pattern;
    /// an invalid one is an error, as a literal one is when compiled
    fn regexp_dynamic(&mut self, text_val: &Value, pattern_val: &Value) -> Result<Value> {
        let (Some(text), Some(pat)) = (text_val.text_form(), pattern_val.text_form()) else {
            return Ok(Value::Null(DataType::Boolean));
        };
        if let Some((cached_pat, re)) = &self.cached_regexp
            && cached_pat.as_str() == pat
        {
            return Ok(Value::Boolean(re.is_match(&text)));
        }
        let re = regex::Regex::new(&pat).map_err(|e| {
            crate::core::Error::invalid_argument(format!(
                "Invalid regular expression '{}': {}",
                pat, e
            ))
        })?;
        let matched = re.is_match(&text);
        self.cached_regexp = Some((SmartString::new(&pat), re));
        Ok(Value::Boolean(matched))
    }

    /// The ops a run seldom meets, kept out of [`Self::execute`]'s op loop
    /// so that loop stays small; none of them jumps
    #[inline(never)]
    pub(super) fn execute_rare<'a>(
        &mut self,
        op: &'a Op,
        stack: &mut Stack<'a>,
        ctx: &'a ExecuteContext<'a>,
    ) -> Result<()> {
        match op {
            Op::LoadTransactionId => {
                // Load current transaction ID, or NULL if not in a transaction
                let value = match ctx.transaction_id {
                    Some(txn_id) => Value::Integer(txn_id as i64),
                    None => Value::null_unknown(),
                };
                stack.push(value);
            }

            Op::IsDistinctFrom => {
                let b = stack.pop();
                let a = stack.pop();
                stack.push(Value::Boolean(sql_distinct(&a, &b)));
            }

            Op::IsNotDistinctFrom => {
                let b = stack.pop();
                let a = stack.pop();
                stack.push(Value::Boolean(!sql_distinct(&a, &b)));
            }

            Op::CompareRows(op, width) => {
                let start = stack.len().saturating_sub(2 * *width as usize);
                let values = self.take_values(stack, start);
                let (a, b) = values.split_at(*width as usize);
                let result = truth(op.compare_rows(a, b));
                self.args_buffer = values;
                stack.push(result);
            }

            Op::RowsDistinct(negated, width) => {
                let start = stack.len().saturating_sub(2 * *width as usize);
                let values = self.take_values(stack, start);
                let (a, b) = values.split_at(*width as usize);
                let result = Value::Boolean(sql_rows_distinct(a, b) != *negated);
                self.args_buffer = values;
                stack.push(result);
            }

            Op::Xor => {
                let b = stack.pop();
                let a = stack.pop();
                let result = match (condition_truth(&a)?, condition_truth(&b)?) {
                    (Some(a), Some(b)) => Value::Boolean(a ^ b),
                    _ => Value::Null(DataType::Boolean),
                };
                stack.push(result);
            }

            Op::Neg => {
                let result = numeric_neg(&stack.pop())?;
                stack.push(result);
            }

            // =================================================================
            // BITWISE OPERATIONS
            // =================================================================
            Op::BitAnd => {
                let b = stack.pop();
                let a = stack.pop();
                let result = match (&*a, &*b) {
                    (Value::Integer(x), Value::Integer(y)) => Value::Integer(x & y),
                    _ if a.is_null() || b.is_null() => Value::Null(DataType::Integer),
                    _ => Value::Null(DataType::Null),
                };
                stack.push(result);
            }

            Op::BitOr => {
                let b = stack.pop();
                let a = stack.pop();
                let result = match (&*a, &*b) {
                    (Value::Integer(x), Value::Integer(y)) => Value::Integer(x | y),
                    _ if a.is_null() || b.is_null() => Value::Null(DataType::Integer),
                    _ => Value::Null(DataType::Null),
                };
                stack.push(result);
            }

            Op::BitXor => {
                let b = stack.pop();
                let a = stack.pop();
                let result = match (&*a, &*b) {
                    (Value::Integer(x), Value::Integer(y)) => Value::Integer(x ^ y),
                    _ if a.is_null() || b.is_null() => Value::Null(DataType::Integer),
                    _ => Value::Null(DataType::Null),
                };
                stack.push(result);
            }

            Op::BitNot => {
                let result = match &*stack.pop() {
                    Value::Integer(i) => Value::Integer(!i),
                    Value::Null(dt) => Value::Null(*dt),
                    _ => Value::Null(DataType::Null),
                };
                stack.push(result);
            }

            Op::Shl => {
                let b = stack.pop();
                let a = stack.pop();
                let result = match (&*a, &*b) {
                    (Value::Integer(x), Value::Integer(y)) => {
                        integer_op(IntegerOp::Shl, *x, *y)?.map_or(NULL_VALUE, Value::Integer)
                    }
                    _ if a.is_null() || b.is_null() => Value::Null(DataType::Integer),
                    _ => Value::Null(DataType::Null),
                };
                stack.push(result);
            }

            Op::Shr => {
                let b = stack.pop();
                let a = stack.pop();
                let result = match (&*a, &*b) {
                    (Value::Integer(x), Value::Integer(y)) => {
                        integer_op(IntegerOp::Shr, *x, *y)?.map_or(NULL_VALUE, Value::Integer)
                    }
                    _ if a.is_null() || b.is_null() => Value::Null(DataType::Integer),
                    _ => Value::Null(DataType::Null),
                };
                stack.push(result);
            }

            // =================================================================
            // PATTERNS READ AT RUN TIME
            // =================================================================
            Op::Regexp(regex) => {
                let v = stack.pop();
                stack.push(regexp_match(&v, regex));
            }

            Op::LikeDynamic(case_insensitive) => {
                // Parameters are constant per query, so the compiled
                // pattern is cached rather than rebuilt per row
                let pattern_val = stack.pop();
                let text_val = stack.pop();
                let result =
                    self.like_dynamic_escape(&text_val, &pattern_val, *case_insensitive, None);
                stack.push(result);
            }

            Op::LikeDynamicEscape(case_insensitive, escape_char) => {
                let pattern_val = stack.pop();
                let text_val = stack.pop();
                let escape = Some(*escape_char);
                let result =
                    self.like_dynamic_escape(&text_val, &pattern_val, *case_insensitive, escape);
                stack.push(result);
            }

            Op::LikeDynamicEscapeExpr(case_insensitive) => {
                let escape_val = stack.pop();
                let pattern_val = stack.pop();
                let text_val = stack.pop();
                let result = match &*escape_val {
                    Value::Text(escape) => self.like_dynamic_escape(
                        &text_val,
                        &pattern_val,
                        *case_insensitive,
                        escape.chars().next(),
                    ),
                    Value::Null(_) => Value::Null(DataType::Boolean),
                    _ => {
                        return Err(crate::core::Error::invalid_argument(
                            "ESCAPE must be a single-character string",
                        ))
                    }
                };
                stack.push(result);
            }

            Op::GlobDynamic => {
                let pattern_val = stack.pop();
                let text_val = stack.pop();
                let result = self.glob_dynamic(&text_val, &pattern_val);
                stack.push(result);
            }

            Op::RegexpDynamic => {
                let pattern_val = stack.pop();
                let text_val = stack.pop();
                let result = self.regexp_dynamic(&text_val, &pattern_val)?;
                stack.push(result);
            }

            // =================================================================
            // JSON OPERATIONS
            // =================================================================
            Op::JsonAccess => {
                let key = stack.pop();
                let json_val = stack.pop();
                let result = self.json_access(&json_val, &key, false);
                stack.push(result);
            }

            Op::JsonAccessText => {
                let key = stack.pop();
                let json_val = stack.pop();
                let result = self.json_access(&json_val, &key, true);
                stack.push(result);
            }

            // =================================================================
            // TIMESTAMP OPERATIONS
            // =================================================================
            Op::ScaleInterval(step, count) => {
                let result = match Self::pop_interval_multiplier(stack, *count)? {
                    Some(k) => Value::Text(SmartString::from_string(Self::interval_text(
                        *step,
                        Self::scale_interval(*step, k)?,
                    ))),
                    None => Value::Null(DataType::Text),
                };
                stack.push(result);
            }

            Op::TimestampAddScaledInterval(step, subtract, count) => {
                let k = Self::pop_interval_multiplier(stack, *count)?;
                let ts = stack.pop();
                let result = match &*ts {
                    Value::Timestamp(t) => match k {
                        Some(k) => {
                            let interval = Self::scale_interval(*step, k)?;
                            Value::Timestamp(interval::shift(*t, interval, *subtract)?)
                        }
                        None => Value::Null(DataType::Timestamp),
                    },
                    _ if ts.is_null() => Value::Null(DataType::Timestamp),
                    _ => {
                        return Err(crate::core::Error::Type(format!(
                            "cannot add an INTERVAL to {:?}",
                            ts.data_type()
                        )))
                    }
                };
                stack.push(result);
            }

            Op::TruncateToDate => {
                // A DATE is the TIMESTAMP the CAST reads, at midnight
                let result = match stack.pop().cast_to(DataType::Timestamp)? {
                    Value::Timestamp(t) => {
                        use chrono::{Datelike, TimeZone, Utc};
                        let truncated = Utc
                            .with_ymd_and_hms(t.year(), t.month(), t.day(), 0, 0, 0)
                            .single()
                            .unwrap_or(t);
                        Value::Timestamp(truncated)
                    }
                    other => other,
                };
                stack.push(result);
            }

            // =================================================================
            // SET AND RANGE OPERATIONS OVER STACK VALUES
            // =================================================================
            Op::InList(count) => {
                let start = stack.len().saturating_sub(*count as usize);
                let items = self.take_values(stack, start);
                let v = stack.pop();
                let result = in_list(&v, items.iter());
                self.args_buffer = items;
                stack.push(truth(result));
            }

            Op::QuantifiedSet(set) => {
                let v = stack.pop();
                stack.push(truth(set.answer(&v)));
            }

            Op::Between => {
                let high = stack.pop();
                let low = stack.pop();
                let val = stack.pop();

                // Fast path for integer/float comparisons
                let result = match (&*val, &*low, &*high) {
                    (Value::Integer(v), Value::Integer(lo), Value::Integer(hi)) => {
                        Value::Boolean(*v >= *lo && *v <= *hi)
                    }
                    (Value::Float(v), Value::Float(lo), Value::Float(hi)) => {
                        Value::Boolean(f64_ge(*v, *lo) && f64_le(*v, *hi))
                    }
                    (Value::Integer(v), Value::Integer(lo), Value::Float(hi)) => {
                        Value::Boolean(*v >= *lo && crate::core::value::i64_le_f64(*v, *hi))
                    }
                    (Value::Integer(v), Value::Float(lo), Value::Integer(hi)) => {
                        Value::Boolean(crate::core::value::i64_ge_f64(*v, *lo) && *v <= *hi)
                    }
                    (Value::Float(v), Value::Integer(lo), Value::Integer(hi)) => Value::Boolean(
                        crate::core::value::i64_le_f64(*lo, *v)
                            && crate::core::value::i64_ge_f64(*hi, *v),
                    ),
                    (Value::Float(v), Value::Integer(lo), Value::Float(hi)) => {
                        Value::Boolean(crate::core::value::i64_le_f64(*lo, *v) && f64_le(*v, *hi))
                    }
                    (Value::Float(v), Value::Float(lo), Value::Integer(hi)) => {
                        Value::Boolean(f64_ge(*v, *lo) && crate::core::value::i64_ge_f64(*hi, *v))
                    }
                    (Value::Integer(v), Value::Float(lo), Value::Float(hi)) => Value::Boolean(
                        crate::core::value::i64_ge_f64(*v, *lo)
                            && crate::core::value::i64_le_f64(*v, *hi),
                    ),
                    _ => truth(between_cell(&val, &low, &high)),
                };
                stack.push(result);
            }

            Op::NotBetween => {
                let high = stack.pop();
                let low = stack.pop();
                let val = stack.pop();

                // Fast path for integer/float comparisons
                let result = match (&*val, &*low, &*high) {
                    (Value::Integer(v), Value::Integer(lo), Value::Integer(hi)) => {
                        Value::Boolean(*v < *lo || *v > *hi)
                    }
                    (Value::Float(v), Value::Float(lo), Value::Float(hi)) => {
                        Value::Boolean(f64_lt(*v, *lo) || f64_gt(*v, *hi))
                    }
                    (Value::Integer(v), Value::Integer(lo), Value::Float(hi)) => {
                        Value::Boolean(*v < *lo || crate::core::value::i64_gt_f64(*v, *hi))
                    }
                    (Value::Integer(v), Value::Float(lo), Value::Integer(hi)) => {
                        Value::Boolean(crate::core::value::i64_lt_f64(*v, *lo) || *v > *hi)
                    }
                    (Value::Float(v), Value::Integer(lo), Value::Integer(hi)) => Value::Boolean(
                        crate::core::value::i64_gt_f64(*lo, *v)
                            || crate::core::value::i64_lt_f64(*hi, *v),
                    ),
                    (Value::Float(v), Value::Integer(lo), Value::Float(hi)) => {
                        Value::Boolean(crate::core::value::i64_gt_f64(*lo, *v) || f64_gt(*v, *hi))
                    }
                    (Value::Float(v), Value::Float(lo), Value::Integer(hi)) => {
                        Value::Boolean(f64_lt(*v, *lo) || crate::core::value::i64_lt_f64(*hi, *v))
                    }
                    (Value::Integer(v), Value::Float(lo), Value::Float(hi)) => Value::Boolean(
                        crate::core::value::i64_lt_f64(*v, *lo)
                            || crate::core::value::i64_gt_f64(*v, *hi),
                    ),
                    _ => truth(between_cell(&val, &low, &high).map(|inside| !inside)),
                };
                stack.push(result);
            }

            Op::InTupleSet {
                tuple_size,
                values,
                negated,
            } => {
                let start = stack.len().saturating_sub(*tuple_size as usize);
                let row = self.take_values(stack, start);
                let found = row_in(&row, values.iter().map(Vec::as_slice));
                self.args_buffer = row;
                let result = if *negated { found.map(|f| !f) } else { found };
                stack.push(truth(result));
            }

            Op::InRows(width, count) => {
                let width = *width as usize;
                let start = stack
                    .len()
                    .saturating_sub(width.saturating_mul(*count as usize + 1));
                let values = self.take_values(stack, start);
                let (row, list) = values.split_at(width);
                let result = truth(row_in(row, list.chunks_exact(width)));
                self.args_buffer = values;
                stack.push(result);
            }

            // =================================================================
            // BOOLEAN CHECKS
            // =================================================================
            Op::IsTrue => {
                let result = matches!(&*stack.pop(), Value::Boolean(true));
                stack.push(Value::Boolean(result));
            }

            Op::IsNotTrue => {
                let result = !matches!(&*stack.pop(), Value::Boolean(true));
                stack.push(Value::Boolean(result));
            }

            Op::IsFalse => {
                let result = matches!(&*stack.pop(), Value::Boolean(false));
                stack.push(Value::Boolean(result));
            }

            Op::IsNotFalse => {
                let result = !matches!(&*stack.pop(), Value::Boolean(false));
                stack.push(Value::Boolean(result));
            }

            Op::ReadAsColumn(column_type) => {
                let v = stack.pop().into_owned();
                stack.push(crate::expr::constant::read_as_column(*column_type, v));
            }

            // Read when the program is bound; unbound, the function reads it
            Op::ReadAsVector => {}

            // =================================================================
            // SUBQUERY OPERATIONS
            // =================================================================
            Op::ExecScalarSubquery(idx) => {
                let executor = ctx.subquery_executor.ok_or_else(no_subquery_executor)?;
                stack.push(executor.execute_scalar(*idx, ctx)?);
            }

            Op::ExecExists(idx) => {
                let executor = ctx.subquery_executor.ok_or_else(no_subquery_executor)?;
                let exists = executor.execute_exists(*idx, ctx)?;
                stack.push(Value::Boolean(exists));
            }

            // The block decides: a NULL value over no rows is FALSE, not UNKNOWN
            Op::ExecInSubquery(idx) => {
                let executor = ctx.subquery_executor.ok_or_else(no_subquery_executor)?;
                let v = stack.pop();
                let answer = match executor.kept_members(*idx) {
                    Some(kept) => kept.answer(&v)?,
                    None => executor.execute_in(*idx, &v, ctx)?,
                };
                stack.push(truth(answer));
            }

            // As IN: a NULL value over no rows is FALSE for ANY and TRUE for ALL
            Op::ExecQuantified(idx, compare_op, all) => {
                let executor = ctx.subquery_executor.ok_or_else(no_subquery_executor)?;
                let v = stack.pop();
                let answer = match executor.kept_members(*idx) {
                    Some(kept) => kept.answer(&v)?,
                    None => executor.execute_quantified(*idx, &v, *compare_op, *all, ctx)?,
                };
                stack.push(truth(answer));
            }

            Op::ExecRowMembers(idx, width) => self.row_members(stack, *idx, *width, ctx)?,

            Op::VectorDistanceL2 => {
                let b = stack.pop();
                let a = stack.pop();
                stack.push(crate::functions::scalar::vector::vec_distance_l2(&a, &b)?);
            }

            // The op loop answers every other op itself
            _ => {}
        }
        Ok(())
    }

    /// The top `width` values tested against block `index`'s members,
    /// replaced by the answer
    #[inline(never)]
    fn row_members(
        &mut self,
        stack: &mut Stack<'_>,
        index: u16,
        width: u16,
        ctx: &ExecuteContext,
    ) -> Result<()> {
        let executor = ctx.subquery_executor.ok_or_else(no_subquery_executor)?;
        let start = stack.len().saturating_sub(width as usize);
        let mut row = std::mem::take(&mut self.args_buffer);
        row.clear();
        row.extend(stack.drain(start));
        let answer = match executor.kept_members(index) {
            Some(kept) => kept.answer_row(&row),
            None => executor.execute_row_members(index, &row, ctx),
        };
        self.args_buffer = row;
        stack.push(truth(answer?));
        Ok(())
    }

    /// JSON access helper
    /// If as_text is true, returns TEXT; otherwise returns JSON
    fn json_access(&self, json_val: &Value, key: &Value, as_text: bool) -> Value {
        use serde_json;

        // Get the JSON string
        let json_str = match json_val {
            Value::Extension(data) if data.first() == Some(&(DataType::Json as u8)) => {
                std::str::from_utf8(&data[1..]).unwrap_or("")
            }
            Value::Text(s) => s.as_ref(),
            Value::Null(_) => {
                return Value::Null(if as_text {
                    DataType::Text
                } else {
                    DataType::Json
                })
            }
            _ => {
                return Value::Null(if as_text {
                    DataType::Text
                } else {
                    DataType::Json
                })
            }
        };

        // Parse the JSON
        let parsed: serde_json::Value = match serde_json::from_str(json_str) {
            Ok(v) => v,
            Err(_) => {
                return Value::Null(if as_text {
                    DataType::Text
                } else {
                    DataType::Json
                })
            }
        };

        // Access by key or index
        let result = match key {
            Value::Text(k) => parsed.get(k.as_str()),
            Value::Integer(i) => {
                if *i >= 0 {
                    parsed.get(*i as usize)
                } else {
                    None
                }
            }
            _ => None,
        };

        match result {
            Some(v) => {
                if as_text {
                    // ->> returns text
                    match v {
                        serde_json::Value::String(s) => Value::Text(SmartString::new(s)),
                        serde_json::Value::Null => Value::Null(DataType::Text),
                        other => Value::Text(SmartString::from_string(other.to_string())),
                    }
                } else {
                    // -> returns JSON
                    Value::json(v.to_string())
                }
            }
            None => Value::Null(if as_text {
                DataType::Text
            } else {
                DataType::Json
            }),
        }
    }
}
