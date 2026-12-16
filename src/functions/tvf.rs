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

//! Table-Valued Functions (TVFs)
//!
//! Functions that return a set of rows, used in FROM clauses.

use super::scalar::{json_type_name, parse_json_path, JsonPathStep};
use super::{FunctionDataType, FunctionInfo, FunctionSignature, FunctionType, ScalarFunction};
use crate::core::interval::{self, Interval, IntervalUnit};
use crate::core::{parse_timestamp, DataType, Error, Result, Row, Value};
use chrono::{DateTime, Utc};

/// Maximum number of rows a TVF can generate to prevent OOM
const MAX_TVF_ROWS: usize = 10_000_000;

/// The rows a table-valued function gives, each made when it is read
pub trait TvfRows: Send {
    /// Writes the next row into `row`, which holds the row before it or is
    /// empty; false past the last row
    fn next_into(&mut self, row: &mut Row) -> Result<bool>;

    /// The number of rows left, when known without generating them
    fn remaining(&self) -> Option<usize> {
        None
    }
}

/// Rows a function made before they are read, given in order
pub struct HeldRows(std::vec::IntoIter<Row>);

impl HeldRows {
    pub fn new(rows: Vec<Row>) -> Self {
        Self(rows.into_iter())
    }
}

impl TvfRows for HeldRows {
    fn next_into(&mut self, row: &mut Row) -> Result<bool> {
        let Some(next) = self.0.next() else {
            return Ok(false);
        };
        *row = next;
        Ok(true)
    }
}

/// Trait for table-valued functions (functions that return a set of rows)
pub trait TableValuedFunction: Send + Sync {
    /// Get the function name (uppercase)
    fn name(&self) -> &str;

    /// Get the default column names for this TVF's output
    fn column_names(&self) -> Vec<String>;

    /// The rows of the given arguments, made as they are read. `limit` is a
    /// hint: with it, the function may stop after that many rows
    fn generate(&self, args: &[Value], limit: Option<usize>) -> Result<Box<dyn TvfRows>>;

    /// Narrow `args` to the rows whose first column lies in `[low, high]`, an
    /// empty range when `low > high`. A hint: the WHERE still runs on every
    /// row, so a function that cannot narrow leaves its arguments
    fn narrow(&self, _args: &mut Vec<Value>, _low: i64, _high: i64) {}
}

/// GENERATE_SERIES(start, stop[, step])
///
/// Generates a series of values from start to stop (inclusive) with optional step.
/// Supports INTEGER, FLOAT, and TIMESTAMP/DATE types.
///
/// Examples:
///   generate_series(1, 5)       => 1, 2, 3, 4, 5
///   generate_series(0, 10, 2)   => 0, 2, 4, 6, 8, 10
///   generate_series(5, 1, -1)   => 5, 4, 3, 2, 1
///   generate_series(5, 1)       => 5, 4, 3, 2, 1 (auto-detect descending)
///   generate_series('2024-01-01', '2024-01-05', '1 day')
///   generate_series('2024-01-01 00:00:00', '2024-01-01 12:00:00', '1 hour')
pub struct GenerateSeriesFunction;

impl GenerateSeriesFunction {
    /// Whether a series with another value in range stops before it at
    /// `len` rows: at the caller's limit it does; at MAX_TVF_ROWS it is an
    /// error, as a shorter series would be a wrong answer
    fn stops_at(len: usize, limit: Option<usize>) -> Result<bool> {
        if limit.is_some_and(|limit| len >= limit) {
            return Ok(true);
        }
        if len >= MAX_TVF_ROWS {
            return Err(Error::invalid_argument(format!(
                "GENERATE_SERIES would generate more than {MAX_TVF_ROWS} rows"
            )));
        }
        Ok(false)
    }

    fn to_i64(val: &Value) -> Result<i64> {
        match val {
            Value::Integer(i) => Ok(*i),
            Value::Float(f) => crate::core::integer::integer_from_float(*f),
            Value::Null(_) => Err(Error::invalid_argument(
                "GENERATE_SERIES arguments must not be NULL",
            )),
            _ => Err(Error::invalid_argument(format!(
                "GENERATE_SERIES expects numeric arguments, got {}",
                val
            ))),
        }
    }

    fn to_f64(val: &Value) -> Result<f64> {
        match val {
            Value::Integer(i) => Ok(*i as f64),
            Value::Float(f) => Ok(*f),
            Value::Null(_) => Err(Error::invalid_argument(
                "GENERATE_SERIES arguments must not be NULL",
            )),
            _ => Err(Error::invalid_argument(format!(
                "GENERATE_SERIES expects numeric arguments, got {}",
                val
            ))),
        }
    }

    fn generate_integer(args: &[Value], limit: Option<usize>) -> Result<Box<dyn TvfRows>> {
        let start = Self::to_i64(&args[0])?;
        let stop = Self::to_i64(&args[1])?;
        let step = if args.len() == 3 {
            Self::to_i64(&args[2])?
        } else if start <= stop {
            1
        } else {
            -1
        };

        if step == 0 {
            return Err(Error::invalid_argument(
                "GENERATE_SERIES step must not be zero",
            ));
        }

        // Empty result on direction mismatch (PostgreSQL behavior)
        if (step > 0 && start > stop) || (step < 0 && start < stop) {
            return Ok(Box::new(HeldRows::new(Vec::new())));
        }

        // The length is known, so a series past the cap fails before it is read
        let count = integer_series_rows(start, stop, step);
        if count > MAX_TVF_ROWS as u128 {
            Self::stops_at(MAX_TVF_ROWS, limit)?;
        }
        let next = Some(start);
        Ok(Series::boxed(Steps::Integer { next, stop, step }, limit))
    }

    /// Try to extract a DateTime<Utc> from a Value (Timestamp or parseable Text)
    fn to_timestamp(val: &Value) -> Result<DateTime<Utc>> {
        match val {
            Value::Timestamp(t) => Ok(*t),
            Value::Text(s) => parse_timestamp(s),
            Value::Null(_) => Err(Error::invalid_argument(
                "GENERATE_SERIES arguments must not be NULL",
            )),
            _ => Err(Error::invalid_argument(format!(
                "GENERATE_SERIES expects timestamp/date string, got {}",
                val
            ))),
        }
    }

    /// Check if a value looks like a timestamp (is Timestamp type, or Text parseable as timestamp)
    fn is_timestamp_like(val: &Value) -> bool {
        matches!(val, Value::Timestamp(_))
            || matches!(val, Value::Text(s) if parse_timestamp(s).is_ok())
    }

    fn generate_timestamp(args: &[Value], limit: Option<usize>) -> Result<Box<dyn TvfRows>> {
        let start = Self::to_timestamp(&args[0])?;
        let stop = Self::to_timestamp(&args[1])?;

        // Step is required for timestamp series
        let step = if args.len() == 3 {
            match &args[2] {
                Value::Text(s) => interval::parse_interval(s)?.ok_or_else(|| {
                    Error::invalid_argument(format!(
                        "Invalid interval format: '{s}'. Expected format like '1 day', '2 hours'"
                    ))
                })?,
                Value::Integer(n) => Interval::of(*n, IntervalUnit::Day)?,
                _ => {
                    return Err(Error::invalid_argument(
                        "GENERATE_SERIES timestamp step must be an interval string (e.g., '1 day', '2 hours')",
                    ));
                }
            }
        } else {
            Interval::of(if start <= stop { 1 } else { -1 }, IntervalUnit::Day)?
        };

        let direction = step.signum();
        if direction == 0 {
            return Err(Error::invalid_argument(
                "GENERATE_SERIES step must not be zero",
            ));
        }

        // Empty result on direction mismatch
        if (direction > 0 && start > stop) || (direction < 0 && start < stop) {
            return Ok(Box::new(HeldRows::new(Vec::new())));
        }

        // The values run one way, so a series past the cap has its first value
        // and the value past the cap in range, and fails before it is read; a
        // start outside the TIMESTAMP range gives no value
        let holds = |k| Steps::timestamp_at(start, stop, step, direction, k).is_some();
        if holds(0) && holds(MAX_TVF_ROWS as i64) {
            Self::stops_at(MAX_TVF_ROWS, limit)?;
        }
        let steps = Steps::Timestamp {
            start,
            stop,
            step,
            direction,
            k: 0,
        };
        Ok(Series::boxed(steps, limit))
    }

    fn generate_float(args: &[Value], limit: Option<usize>) -> Result<Box<dyn TvfRows>> {
        let start = Self::to_f64(&args[0])?;
        let stop = Self::to_f64(&args[1])?;
        let step = if args.len() == 3 {
            Self::to_f64(&args[2])?
        } else if start <= stop {
            1.0
        } else {
            -1.0
        };

        if step == 0.0 {
            return Err(Error::invalid_argument(
                "GENERATE_SERIES step must not be zero",
            ));
        }

        if !step.is_finite() || !start.is_finite() || !stop.is_finite() {
            return Err(Error::invalid_argument(
                "GENERATE_SERIES arguments must be finite numbers",
            ));
        }

        // Empty result on direction mismatch
        if (step > 0.0 && start > stop) || (step < 0.0 && start < stop) {
            return Ok(Box::new(HeldRows::new(Vec::new())));
        }

        // The values run one way, so a series past the cap has the value past
        // it in range, and fails before it is read
        if Steps::float_at(start, stop, step, MAX_TVF_ROWS).is_some() {
            Self::stops_at(MAX_TVF_ROWS, limit)?;
        }
        let steps = Steps::Float {
            start,
            stop,
            step,
            i: 0,
        };
        Ok(Series::boxed(steps, limit))
    }
}

/// The values of a series, stepped through one at a time
enum Steps {
    /// The next value, None once a step overflowed
    Integer {
        next: Option<i64>,
        stop: i64,
        step: i64,
    },
    /// Value `i` is the start moved by `i` steps, so no error accumulates
    Float {
        start: f64,
        stop: f64,
        step: f64,
        i: usize,
    },
    /// Value `k` is the start moved by `k` steps, so a month step does not
    /// carry a clamped day; one outside the TIMESTAMP range lies past stop
    Timestamp {
        start: DateTime<Utc>,
        stop: DateTime<Utc>,
        step: Interval,
        direction: i64,
        k: i64,
    },
}

impl Steps {
    /// The next value in the series, None past its last
    fn next_value(&mut self) -> Option<Value> {
        match self {
            Steps::Integer { next, stop, step } => {
                let current = (*next)?;
                if (*step > 0 && current > *stop) || (*step < 0 && current < *stop) {
                    return None;
                }
                *next = current.checked_add(*step);
                Some(Value::Integer(current))
            }
            Steps::Float {
                start,
                stop,
                step,
                i,
            } => {
                let current = Self::float_at(*start, *stop, *step, *i)?;
                *i += 1;
                Some(Value::Float(current))
            }
            Steps::Timestamp {
                start,
                stop,
                step,
                direction,
                k,
            } => {
                let current = Self::timestamp_at(*start, *stop, *step, *direction, *k)?;
                *k += 1;
                Some(Value::Timestamp(current))
            }
        }
    }

    /// Value `i` of a float series, None past its stop
    fn float_at(start: f64, stop: f64, step: f64, i: usize) -> Option<f64> {
        let current = start + (i as f64) * step;
        // Allow small epsilon for floating-point comparison
        let past = if step > 0.0 {
            current > stop + step.abs() * 1e-10
        } else {
            current < stop - step.abs() * 1e-10
        };
        (!past).then_some(current)
    }

    /// Value `k` of a timestamp series, None past its stop or the TIMESTAMP range
    fn timestamp_at(
        start: DateTime<Utc>,
        stop: DateTime<Utc>,
        step: Interval,
        direction: i64,
        k: i64,
    ) -> Option<DateTime<Utc>> {
        let current = interval::shift(start, step.times(k)?, false).ok()?;
        let past = (direction > 0 && current > stop) || (direction < 0 && current < stop);
        (!past).then_some(current)
    }
}

/// A series made a row at a time as it is read, up to the caller's limit
struct Series {
    steps: Steps,
    made: usize,
    limit: Option<usize>,
}

/// The length of an integer series whose first row is in range
fn integer_series_rows(start: i64, stop: i64, step: i64) -> u128 {
    ((stop as i128 - start as i128) / step as i128).unsigned_abs() + 1
}

impl Series {
    fn boxed(steps: Steps, limit: Option<usize>) -> Box<dyn TvfRows> {
        Box::new(Self {
            steps,
            made: 0,
            limit,
        })
    }
}

impl TvfRows for Series {
    fn remaining(&self) -> Option<usize> {
        let Steps::Integer { next, stop, step } = self.steps else {
            return None;
        };
        let Some(next) = next.filter(|&next| if step > 0 { next <= stop } else { next >= stop })
        else {
            return Some(0);
        };
        let limit = self.limit.unwrap_or(MAX_TVF_ROWS).saturating_sub(self.made);
        Some(integer_series_rows(next, stop, step).min(limit as u128) as usize)
    }

    fn next_into(&mut self, row: &mut Row) -> Result<bool> {
        let Some(value) = self.steps.next_value() else {
            return Ok(false);
        };
        if GenerateSeriesFunction::stops_at(self.made, self.limit)? {
            return Ok(false);
        }
        self.made += 1;
        match row.get_mut(0) {
            Some(slot) => *slot = value,
            None => *row = Row::from_values(vec![value]),
        }
        Ok(true)
    }
}

impl TableValuedFunction for GenerateSeriesFunction {
    fn name(&self) -> &str {
        "GENERATE_SERIES"
    }

    fn column_names(&self) -> Vec<String> {
        vec!["value".to_string()]
    }

    /// An integer series with a unit step: its ends move inside the range,
    /// and a defaulted step is made explicit so a moved end keeps the
    /// direction. Other series generate whole
    fn narrow(&self, args: &mut Vec<Value>, low: i64, high: i64) {
        let ends = match args.as_slice() {
            [Value::Integer(start), Value::Integer(stop)] => {
                (*start, *stop, if start <= stop { 1 } else { -1 })
            }
            [Value::Integer(start), Value::Integer(stop), Value::Integer(step)] => {
                (*start, *stop, *step)
            }
            _ => return,
        };
        let (start, stop, step) = ends;
        let (start, stop) = match step {
            1 => (start.max(low), stop.min(high)),
            -1 => (start.min(high), stop.max(low)),
            _ => return,
        };
        *args = vec![
            Value::Integer(start),
            Value::Integer(stop),
            Value::Integer(step),
        ];
    }

    fn generate(&self, args: &[Value], limit: Option<usize>) -> Result<Box<dyn TvfRows>> {
        if args.len() < 2 || args.len() > 3 {
            return Err(Error::invalid_argument(
                "GENERATE_SERIES requires 2 or 3 arguments: (start, stop[, step])",
            ));
        }

        // Detect type: check first two args (start, stop) for timestamp-like values
        let has_timestamp = args.iter().take(2).any(Self::is_timestamp_like);

        if has_timestamp {
            Self::generate_timestamp(args, limit)
        } else {
            // If any argument is Float, use float path
            let has_float = args.iter().any(|a| matches!(a, Value::Float(_)));
            if has_float {
                Self::generate_float(args, limit)
            } else {
                Self::generate_integer(args, limit)
            }
        }
    }
}

/// Scalar version of GENERATE_SERIES that returns a JSON array.
/// Used when called as SELECT generate_series(1, 5) (without FROM clause).
/// Returns [1, 2, 3, 4, 5] as a text value, matching DuckDB behavior.
#[derive(Default)]
pub struct GenerateSeriesScalarFunction;

impl ScalarFunction for GenerateSeriesScalarFunction {
    fn name(&self) -> &str {
        "GENERATE_SERIES"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "GENERATE_SERIES",
            FunctionType::Scalar,
            "Generate a series of values as a JSON array",
            FunctionSignature::new(FunctionDataType::String, vec![FunctionDataType::Any], 2, 3),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        let tvf = GenerateSeriesFunction;
        let mut rows = tvf.generate(args, None)?;

        // Build JSON array string
        let mut result = String::from("[");
        let mut row = Row::new();
        let mut first = true;
        while rows.next_into(&mut row)? {
            if !std::mem::take(&mut first) {
                result.push_str(", ");
            }
            if let Some(val) = row.get(0) {
                match val {
                    Value::Integer(n) => result.push_str(&n.to_string()),
                    Value::Float(f) => result.push_str(&f.to_string()),
                    Value::Timestamp(t) => {
                        result.push('"');
                        result.push_str(&t.to_rfc3339());
                        result.push('"');
                    }
                    _ => result.push_str(&val.to_string()),
                }
            }
        }
        result.push(']');

        Ok(Value::from(result))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(GenerateSeriesScalarFunction)
    }
}

/// JSON_EACH(json[, path])
///
/// One row per element of an array or member of an object, at the path when
/// one is given: `key` (the element's index or the member's name), `value`
/// (as JSON) and `type` (as JSON_TYPE names it). Any other value gives one
/// row with a NULL key; a NULL document or path, or a path that names
/// nothing, gives no rows.
pub struct JsonEachFunction;

impl TableValuedFunction for JsonEachFunction {
    fn name(&self) -> &str {
        "JSON_EACH"
    }

    fn column_names(&self) -> Vec<String> {
        vec!["key".to_string(), "value".to_string(), "type".to_string()]
    }

    fn generate(&self, args: &[Value], _limit: Option<usize>) -> Result<Box<dyn TvfRows>> {
        let none = || Ok(Box::new(HeldRows::new(Vec::new())) as Box<dyn TvfRows>);
        if args.is_empty() || args.len() > 2 {
            return Err(Error::invalid_argument(
                "JSON_EACH requires 1 or 2 arguments: (json[, path])",
            ));
        }
        if args.iter().any(Value::is_null) {
            return none();
        }

        let text = match &args[0] {
            Value::Extension(data) if data.first() == Some(&(DataType::Json as u8)) => {
                std::str::from_utf8(&data[1..]).unwrap_or("")
            }
            Value::Text(s) => s.as_str(),
            _ => {
                return Err(Error::invalid_argument(
                    "JSON_EACH first argument must be JSON or TEXT",
                ))
            }
        };
        let mut doc: serde_json::Value = serde_json::from_str(text)
            .map_err(|_| Error::invalid_argument("JSON_EACH first argument is not valid JSON"))?;
        let steps = match args.get(1) {
            None => Vec::new(),
            Some(Value::Text(path)) => parse_json_path(path).ok_or_else(|| {
                Error::invalid_argument(format!("JSON_EACH invalid path '{}'", path))
            })?,
            Some(_) => return Err(Error::invalid_argument("JSON_EACH path must be a string")),
        };
        let mut target = Some(&mut doc);
        for step in steps {
            target = target.and_then(|v| match step {
                JsonPathStep::Key(key) => v.get_mut(key),
                JsonPathStep::Index(index) => v.get_mut(index),
            });
        }
        let Some(target) = target else {
            return none();
        };

        Ok(Box::new(match std::mem::take(target) {
            serde_json::Value::Array(items) => EachRows::Items(items.into_iter().enumerate()),
            serde_json::Value::Object(members) => EachRows::Members(members.into_iter()),
            other => EachRows::One(Some(other)),
        }))
    }
}

/// The rows of JSON_EACH, each made as it is read
enum EachRows {
    Items(std::iter::Enumerate<std::vec::IntoIter<serde_json::Value>>),
    Members(serde_json::map::IntoIter),
    One(Option<serde_json::Value>),
}

impl TvfRows for EachRows {
    fn next_into(&mut self, row: &mut Row) -> Result<bool> {
        let (key, value) = match self {
            EachRows::Items(items) => match items.next() {
                Some((at, value)) => (Value::Integer(at as i64), value),
                None => return Ok(false),
            },
            EachRows::Members(members) => match members.next() {
                Some((name, value)) => (Value::text(name), value),
                None => return Ok(false),
            },
            EachRows::One(value) => match value.take() {
                Some(value) => (Value::null_unknown(), value),
                None => return Ok(false),
            },
        };
        row.clear();
        row.push(key);
        row.push(Value::json(value.to_string()));
        row.push(Value::text(json_type_name(&value)));
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The values of the series of `args`, read to the end
    fn series(args: &[Value], limit: Option<usize>) -> Result<Vec<Value>> {
        let mut rows = GenerateSeriesFunction.generate(args, limit)?;
        let (mut row, mut values) = (Row::new(), Vec::new());
        while rows.next_into(&mut row)? {
            values.extend(row.get(0).cloned());
        }
        Ok(values)
    }

    #[test]
    fn test_a_series_stops_at_its_limit_and_fails_at_the_cap() {
        assert!(!GenerateSeriesFunction::stops_at(0, None).unwrap());
        assert!(GenerateSeriesFunction::stops_at(5, Some(5)).unwrap());
        assert!(GenerateSeriesFunction::stops_at(MAX_TVF_ROWS, Some(MAX_TVF_ROWS)).unwrap());
        assert!(GenerateSeriesFunction::stops_at(MAX_TVF_ROWS, None).is_err());
        assert!(GenerateSeriesFunction::stops_at(MAX_TVF_ROWS, Some(MAX_TVF_ROWS + 1)).is_err());
        let over = [Value::Integer(1), Value::Integer(MAX_TVF_ROWS as i64 + 1)];
        assert!(GenerateSeriesFunction.generate(&over, None).is_err());
        assert_eq!(series(&over, Some(4)).unwrap().len(), 4);
    }

    #[test]
    fn test_generate_series_basic() {
        let values = series(&[Value::Integer(1), Value::Integer(5)], None).unwrap();
        assert_eq!(values.len(), 5);
        assert_eq!(values[0], Value::Integer(1));
        assert_eq!(values[4], Value::Integer(5));
    }

    #[test]
    fn test_generate_series_with_step() {
        let args = [Value::Integer(0), Value::Integer(10), Value::Integer(2)];
        let values = series(&args, None).unwrap();
        assert_eq!(values.len(), 6); // 0, 2, 4, 6, 8, 10
        assert_eq!(values[0], Value::Integer(0));
        assert_eq!(values[5], Value::Integer(10));
    }

    #[test]
    fn test_generate_series_descending() {
        let args = [Value::Integer(5), Value::Integer(1), Value::Integer(-1)];
        let values = series(&args, None).unwrap();
        assert_eq!(values.len(), 5);
        assert_eq!(values[0], Value::Integer(5));
        assert_eq!(values[4], Value::Integer(1));
    }

    #[test]
    fn test_generate_series_auto_descending() {
        let values = series(&[Value::Integer(5), Value::Integer(1)], None).unwrap();
        assert_eq!(values.len(), 5);
        assert_eq!(values[0], Value::Integer(5));
    }

    #[test]
    fn test_generate_series_empty_mismatch() {
        let args = [Value::Integer(1), Value::Integer(5), Value::Integer(-1)];
        assert_eq!(series(&args, None).unwrap().len(), 0);
    }

    #[test]
    fn test_generate_series_single() {
        let values = series(&[Value::Integer(3), Value::Integer(3)], None).unwrap();
        assert_eq!(values, [Value::Integer(3)]);
    }

    #[test]
    fn test_generate_series_zero_step_error() {
        let gs = GenerateSeriesFunction;
        let result = gs.generate(
            &[Value::Integer(1), Value::Integer(5), Value::Integer(0)],
            None,
        );
        assert!(result.is_err());
    }

    #[test]
    fn test_generate_series_wrong_args_error() {
        let gs = GenerateSeriesFunction;
        assert!(gs.generate(&[Value::Integer(1)], None).is_err());
        assert!(gs
            .generate(
                &[
                    Value::Integer(1),
                    Value::Integer(2),
                    Value::Integer(3),
                    Value::Integer(4),
                ],
                None,
            )
            .is_err());
    }

    #[test]
    fn test_generate_series_float() {
        let args = [Value::Float(0.0), Value::Float(1.0), Value::Float(0.5)];
        assert_eq!(series(&args, None).unwrap().len(), 3); // 0.0, 0.5, 1.0
    }

    #[test]
    fn test_generate_series_timestamp_days() {
        let args = [
            Value::from("2024-01-01"),
            Value::from("2024-01-05"),
            Value::from("1 day"),
        ];
        let values = series(&args, None).unwrap();
        assert_eq!(values.len(), 5);
        // First and last should be timestamps
        assert!(matches!(values[0], Value::Timestamp(_)));
        assert!(matches!(values[4], Value::Timestamp(_)));
    }

    #[test]
    fn test_generate_series_timestamp_hours() {
        let args = [
            Value::from("2024-01-01 00:00:00"),
            Value::from("2024-01-01 06:00:00"),
            Value::from("2 hours"),
        ];
        assert_eq!(series(&args, None).unwrap().len(), 4); // 00:00, 02:00, 04:00, 06:00
    }

    #[test]
    fn test_generate_series_timestamp_auto_step() {
        // Without step, auto-detect 1 day
        let args = [Value::from("2024-01-01"), Value::from("2024-01-03")];
        assert_eq!(series(&args, None).unwrap().len(), 3); // Jan 1, 2, 3
    }

    #[test]
    fn test_generate_series_timestamp_descending() {
        let args = [
            Value::from("2024-01-05"),
            Value::from("2024-01-01"),
            Value::from("-1 day"),
        ];
        assert_eq!(series(&args, None).unwrap().len(), 5);
    }
}
