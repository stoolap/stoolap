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

//! `+`, `-`, `*`, `/` and `%`, with timestamps, days and intervals.

use super::stack::Stack;
use super::ExprVM;
use crate::common::SmartString;
use crate::core::float::FloatOp;
use crate::core::integer::IntegerOp;
use crate::core::interval::{self, Interval, IntervalUnit};
use crate::core::numeric::numeric_op;
use crate::core::{DataType, Error, Result, Value};
use crate::expr::ops::IntervalStep;

impl ExprVM {
    /// `a + b`, with a timestamp plus days or an interval
    #[inline]
    pub(super) fn add_op(a: &Value, b: &Value) -> Result<Value> {
        match (a, b) {
            (Value::Timestamp(t), Value::Integer(days))
            | (Value::Integer(days), Value::Timestamp(t)) => {
                Self::timestamp_add_days(*t, *days, false)
            }
            (Value::Timestamp(_), Value::Text(_)) => Self::timestamp_add_interval(a, b, false),
            _ => numeric_op(a, b, IntegerOp::Add, FloatOp::Add),
        }
    }

    /// `a - b`, with a timestamp minus days or an interval, and the interval
    /// text between two timestamps
    #[inline]
    pub(super) fn sub_op(&self, a: &Value, b: &Value) -> Result<Value> {
        match (a, b) {
            (Value::Timestamp(t1), Value::Timestamp(t2)) => {
                let duration = t1.signed_duration_since(*t2);
                Ok(Value::Text(SmartString::from_string(
                    self.format_duration_as_interval(duration),
                )))
            }
            (Value::Timestamp(t), Value::Integer(days)) => {
                Self::timestamp_add_days(*t, *days, true)
            }
            (Value::Timestamp(_), Value::Text(_)) => Self::timestamp_add_interval(a, b, true),
            _ => numeric_op(a, b, IntegerOp::Sub, FloatOp::Sub),
        }
    }

    #[inline]
    pub(super) fn mul_op(a: &Value, b: &Value) -> Result<Value> {
        numeric_op(a, b, IntegerOp::Mul, FloatOp::Mul)
    }

    #[inline]
    pub(super) fn div_op(a: &Value, b: &Value) -> Result<Value> {
        numeric_op(a, b, IntegerOp::Div, FloatOp::Div)
    }

    #[inline]
    pub(super) fn mod_op(a: &Value, b: &Value) -> Result<Value> {
        numeric_op(a, b, IntegerOp::Mod, FloatOp::Mod)
    }

    /// A timestamp moved by interval text, backwards when `subtract`; NULL
    /// for anything else, an error for text that is not an interval
    fn timestamp_add_interval(ts: &Value, interval: &Value, subtract: bool) -> Result<Value> {
        let (Value::Timestamp(t), Value::Text(text)) = (ts, interval) else {
            return Ok(Value::Null(DataType::Timestamp));
        };
        match interval::parse_interval(text)? {
            Some(interval) => Ok(Value::Timestamp(interval::shift(*t, interval, subtract)?)),
            None => Err(Error::Type(format!(
                "a timestamp moves by an interval, got '{text}'"
            ))),
        }
    }

    /// A timestamp moved by a number of days, backwards when `subtract`
    fn timestamp_add_days(
        t: chrono::DateTime<chrono::Utc>,
        days: i64,
        subtract: bool,
    ) -> Result<Value> {
        let days = Interval::of(days, IntervalUnit::Day)?;
        Ok(Value::Timestamp(interval::shift(t, days, subtract)?))
    }

    /// An INTERVAL multiplier: Ok for a whole number, Err for a fractional
    /// one, None for NULL; any other type is an error
    fn interval_multiplier(n: &Value) -> Result<Option<std::result::Result<i64, f64>>> {
        match n {
            v if v.is_null() => Ok(None),
            Value::Integer(k) => Ok(Some(Ok(*k))),
            Value::Float(f) => Ok(Some(Err(*f))),
            v => Err(crate::core::Error::Type(format!(
                "cannot multiply an INTERVAL by {:?}",
                v.data_type()
            ))),
        }
    }

    /// Pops `count` INTERVAL multipliers and returns their product, taken in
    /// the order they were pushed; None when one is NULL. Every one is
    /// checked, NULL or not
    pub(super) fn pop_interval_multiplier(
        stack: &mut Stack<'_>,
        count: u8,
    ) -> Result<Option<std::result::Result<i64, f64>>> {
        let as_f64 = |k: std::result::Result<i64, f64>| k.map_or_else(|f| f, |i| i as f64);
        let start = stack.len().saturating_sub(usize::from(count));
        let mut product = Some(Ok(1i64));
        for n in stack.from(start) {
            product = match (product, Self::interval_multiplier(n)?) {
                (None, _) | (_, None) => None,
                (Some(Ok(a)), Some(Ok(b))) => Some(Ok(a.checked_mul(b).ok_or_else(|| {
                    crate::core::Error::Type(format!(
                        "INTERVAL multiplier {a} times {b} is out of range"
                    ))
                })?)),
                (Some(a), Some(b)) => Some(Err(as_f64(a) * as_f64(b))),
            };
        }
        stack.truncate(start);
        Ok(product)
    }

    /// `step` times `k`. A fixed unit is counted in microseconds, rounded;
    /// a calendar unit takes whole multiples only
    pub(super) fn scale_interval(
        step: IntervalStep,
        k: std::result::Result<i64, f64>,
    ) -> Result<Interval> {
        let n = || k.map_or_else(|f| f.to_string(), |i| i.to_string());
        let out_of_range = || {
            crate::core::Error::Type(format!(
                "INTERVAL '{} {}' times {} is out of range",
                step.quantity,
                step.unit.name(),
                n()
            ))
        };
        if let Some(per) = step.unit.months() {
            let k = match k {
                Ok(k) => k,
                Err(f) if f.fract() == 0.0 && f.abs() < 9.2e18 => f as i64,
                Err(_) => {
                    return Err(crate::core::Error::Type(format!(
                        "a {} INTERVAL takes only a whole multiple, not {}",
                        step.unit.name(),
                        n()
                    )))
                }
            };
            let months = step
                .quantity
                .checked_mul(per)
                .and_then(|m| m.checked_mul(k));
            return months.map(Interval::Months).ok_or_else(out_of_range);
        }
        let unit = step
            .quantity
            .checked_mul(step.unit.micros())
            .ok_or_else(out_of_range)?;
        let micros = match k {
            Ok(k) => unit.checked_mul(k).ok_or_else(out_of_range)?,
            Err(f) => {
                let x = (unit as f64 * f).round();
                if !x.is_finite() || x.abs() >= 9.2e18 {
                    return Err(out_of_range());
                }
                x as i64
            }
        };
        Ok(Interval::Duration(chrono::Duration::microseconds(micros)))
    }

    /// `interval` as text `parse_interval` reads back: in `step`'s unit when
    /// it is a whole count of it, else in the largest exact sub-day unit
    pub(super) fn interval_text(step: IntervalStep, interval: Interval) -> String {
        match interval {
            Interval::Months(m) if step.unit == IntervalUnit::Year && m % 12 == 0 => {
                format!("{} year", m / 12)
            }
            Interval::Months(m) => format!("{m} month"),
            Interval::Duration(d) => {
                let micros = d.num_microseconds().unwrap_or(0);
                let unit = [step.unit, IntervalUnit::Second, IntervalUnit::Millisecond]
                    .into_iter()
                    .find(|u| micros % u.micros() == 0)
                    .unwrap_or(IntervalUnit::Microsecond);
                format!("{} {}", micros / unit.micros(), unit.name())
            }
        }
    }

    /// Format chrono Duration as interval string
    fn format_duration_as_interval(&self, duration: chrono::TimeDelta) -> String {
        let total_seconds = duration.num_seconds();
        let abs_seconds = total_seconds.abs();

        let days = abs_seconds / 86400;
        let hours = (abs_seconds % 86400) / 3600;
        let minutes = (abs_seconds % 3600) / 60;
        let seconds = abs_seconds % 60;

        let sign = if total_seconds < 0 { "-" } else { "" };

        if days > 0 {
            format!(
                "{}{} days {:02}:{:02}:{:02}",
                sign, days, hours, minutes, seconds
            )
        } else {
            format!("{}{:02}:{:02}:{:02}", sign, hours, minutes, seconds)
        }
    }
}
