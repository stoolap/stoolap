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

#[cfg(test)]
use std::cmp::Ordering;
use std::hash::{Hash, Hasher};

use crate::common::KeyHasher;
use crate::core::{DataType, Row, Value};
use crate::expr::stored_default::unconvertible_default;

// ============================================================================
// Value Comparison Utilities
// ============================================================================

/// Compare two Values for equality.
#[inline]
pub fn values_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Integer(x), Value::Integer(y)) => x == y,
        // Exact IEEE equality plus the NaN-equals-NaN convention, matching
        // Value's PartialEq and the streaming join verifier (an epsilon
        // here dropped Infinity self-joins and diverged from the
        // streaming path on 0.0 vs -0.0)
        (Value::Float(x), Value::Float(y)) => x == y || (x.is_nan() && y.is_nan()),
        (Value::Text(x), Value::Text(y)) => x == y,
        (Value::Boolean(x), Value::Boolean(y)) => x == y,
        (Value::Null(_), Value::Null(_)) => false, // NULL != NULL in SQL
        (Value::Timestamp(x), Value::Timestamp(y)) => x == y,
        (Value::Extension(x), Value::Extension(y)) => x == y,
        // Cross-type comparisons - exact numeric equality (epsilon-based
        // equality matched near-values, and `i as f64` rounds above 2^53)
        (Value::Integer(x), Value::Float(y)) | (Value::Float(y), Value::Integer(x)) => {
            crate::core::value::i64_eq_f64(*x, *y)
        }
        _ => false,
    }
}

/// Compare two Values for ordering, ascending with NULL last
#[cfg(test)]
pub fn compare_values(a: &Value, b: &Value) -> Ordering {
    crate::core::value::compare_order_key(Some(a), Some(b), true, None)
}

// ============================================================================
// Row Utilities
// ============================================================================

/// Hash all values in a row into a single hash value.
/// Used for DISTINCT operations and set operations (UNION, INTERSECT, EXCEPT).
/// Uses KeyHasher which is optimized for trusted keys in embedded database context.
#[inline]
pub fn hash_row(row: &Row) -> u64 {
    let mut hasher = KeyHasher::default();
    for value in row.iter() {
        value.hash(&mut hasher);
    }
    hasher.finish()
}

/// Compare two rows for equality.
/// Returns true if both rows have the same length and all values are equal.
#[inline]
pub fn rows_equal(a: &Row, b: &Row) -> bool {
    if a.len() != b.len() {
        return false;
    }
    for i in 0..a.len() {
        match (a.get(i), b.get(i)) {
            (Some(va), Some(vb)) if va == vb => continue,
            (None, None) => continue,
            _ => return false,
        }
    }
    true
}

// ============================================================================
// Type Conversion Utilities
// ============================================================================

/// Parse vector dimension from a type string like "VECTOR(768)".
/// Returns 0 if no dimension is specified.
pub fn parse_vector_dimension(type_str: &str) -> u16 {
    let upper = type_str.to_uppercase();
    if let Some(inner) = upper
        .strip_prefix("VECTOR(")
        .and_then(|s| s.strip_suffix(')'))
    {
        inner.trim().parse::<u16>().unwrap_or(0)
    } else {
        0
    }
}

/// The value a DEFAULT's program gave, read as its column's type: an error
/// when the type cannot read it, never a NULL
#[inline(never)]
pub(crate) fn default_read(
    value: Value,
    target_type: DataType,
    column_name: &str,
) -> crate::core::Result<Value> {
    // A NULL or a value of the column's type is taken as it is
    if value.is_null() || value.data_type() == target_type {
        return value.try_into_coerce_to_type(target_type);
    }
    match value.try_coerce_to_type(target_type)? {
        read if read.is_null() => Err(unconvertible_default(&value, target_type, column_name)),
        read => Ok(read),
    }
}
