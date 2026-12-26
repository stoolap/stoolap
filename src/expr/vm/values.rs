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

//! What an op answers for the values it reads, whichever path runs it.

use std::borrow::Cow;

use smallvec::SmallVec;

use crate::common::SmartString;
use crate::core::pattern::Pattern;
use crate::core::predicate::{sql_compare, sql_eq};
use crate::core::{DataType, Value};

/// A predicate's result as a value: None is UNKNOWN, a boolean NULL
#[inline]
pub(super) fn truth(result: Option<bool>) -> Value {
    result.map_or(Value::Null(DataType::Boolean), Value::Boolean)
}

/// `value LIKE pattern` or `GLOB`, the value read as its text form; NULL
/// for a NULL
#[inline]
pub(super) fn pattern_match(value: &Value, pattern: &Pattern) -> Value {
    truth(pattern.matches_value(value))
}

/// `value REGEXP regex`, the value read as its text form; NULL for a NULL
#[inline]
pub(super) fn regexp_match(value: &Value, regex: &regex::Regex) -> Value {
    truth(value.text_form().map(|text| regex.is_match(&text)))
}

/// [`concat_values`] out of line: inlined, it costs the VM's op loop registers
#[inline(never)]
pub(super) fn concat_text<'v>(parts: impl Iterator<Item = &'v Value> + Clone) -> Value {
    concat_values(parts)
}

/// `parts` joined by `||` in order: NULL of type TEXT when one is NULL,
/// else each part's text, a part of another type written as it displays
#[inline]
pub(crate) fn concat_values<'v>(parts: impl Iterator<Item = &'v Value> + Clone) -> Value {
    let mut total_len = 0usize;
    let mut count = 0usize;
    let mut all_text = true;
    for part in parts.clone() {
        count += 1;
        match part {
            Value::Null(_) => return Value::Null(DataType::Text),
            Value::Text(text) => total_len += text.len(),
            _ => {
                all_text = false;
                total_len += 32;
            }
        }
    }
    if all_text {
        // Up to eight texts are joined straight into the result, any more
        // through a buffer at their exact length
        if count <= 8 {
            let texts: SmallVec<[&str; 8]> = parts
                .filter_map(|part| match part {
                    Value::Text(text) => Some(text.as_str()),
                    _ => None,
                })
                .collect();
            return Value::Text(SmartString::concat_many(&texts));
        }
        if total_len <= 15 {
            let mut buf = [0u8; 15];
            let mut pos = 0;
            for part in parts.clone() {
                if let Value::Text(text) = part {
                    buf[pos..pos + text.len()].copy_from_slice(text.as_bytes());
                    pos += text.len();
                }
            }
            if let Ok(text) = std::str::from_utf8(&buf[..pos]) {
                return Value::Text(SmartString::new(text));
            }
        }
        let mut s = String::with_capacity(total_len);
        for part in parts {
            if let Value::Text(text) = part {
                s.push_str(text);
            }
        }
        return Value::Text(SmartString::from_string(s));
    }
    let mut s = String::with_capacity(total_len);
    for part in parts {
        match part {
            Value::Text(text) => s.push_str(text),
            _ => {
                use std::fmt::Write;
                let _ = write!(s, "{}", part);
            }
        }
    }
    Value::Text(SmartString::from_string_shared(s))
}

/// A parameter tested against a column, read as the column's type
/// `read_as` as the compiler reads a literal there
#[inline]
pub(crate) fn read_param(value: &Value, read_as: Option<DataType>) -> Cow<'_, Value> {
    match read_as {
        Some(column_type) if reads_otherwise(value, column_type) => Cow::Owned(
            crate::expr::constant::read_as_column(column_type, value.clone()),
        ),
        _ => Cow::Borrowed(value),
    }
}

/// Whether a parameter read as `column_type` reads as another value than it
/// is: a NULL, or a value of another type
#[inline]
pub(crate) fn reads_otherwise(value: &Value, column_type: DataType) -> bool {
    value.is_null() || value.data_type() != column_type
}

/// `value IN (items)`: `value = item OR value = item ...`, with OR's
/// UNKNOWN
pub(super) fn in_list<'v>(value: &Value, items: impl Iterator<Item = &'v Value>) -> Option<bool> {
    let mut result = Some(false);
    for item in items {
        match sql_eq(value, item) {
            Some(true) => return Some(true),
            Some(false) => {}
            None => result = None,
        }
    }
    result
}

/// `value BETWEEN low AND high`: `value >= low AND value <= high`, where a
/// false half decides even when the other is UNKNOWN
#[cold]
pub(super) fn between_cell(value: &Value, low: &Value, high: &Value) -> Option<bool> {
    let above = sql_compare(value, low).map(|o| o.is_ge());
    let below = sql_compare(value, high).map(|o| o.is_le());
    match (above, below) {
        (Some(false), _) | (_, Some(false)) => Some(false),
        (Some(true), Some(true)) => Some(true),
        _ => None,
    }
}
