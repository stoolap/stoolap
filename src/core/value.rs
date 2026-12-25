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

//! Value type for Stoolap - runtime values with type information
//!
//! This module provides a unified Value enum that represents SQL values
//! with full type information and conversion capabilities.

use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use chrono::{DateTime, NaiveDate, NaiveDateTime, NaiveTime, TimeZone, Utc};

use super::error::{Error, Result};
use super::integer::{integer_from, integer_reading, IntegerReading};
use super::types::DataType;
use crate::common::{CompactArc, SmartString};

/// Timestamp formats supported for parsing
/// Order matters - more specific formats first
const TIMESTAMP_FORMATS: &[&str] = &[
    // A zone of Z, +HH, +HHMM or +HH:MM after the time, fractional seconds or not
    "%Y-%m-%dT%H:%M:%S%.f%#z", // ISO with a zone
    "%Y-%m-%d %H:%M:%S%.f%#z", // SQL-style with a zone
    "%Y-%m-%dT%H:%M:%S%.f",    // ISO with fractional seconds, no timezone
    "%Y-%m-%dT%H:%M:%S",       // ISO without timezone
    "%Y-%m-%d %H:%M:%S%.f",    // SQL-style with fractional seconds
    "%Y-%m-%d %H:%M:%S",       // SQL-style
    "%Y/%m/%d %H:%M:%S",       // Alternative with slashes
];

/// Date only formats, read at midnight; an input both of the last two read
/// is read as the first, month before day
const DATE_FORMATS: &[&str] = &[
    "%Y-%m-%d", // Date only
    "%Y/%m/%d", // Alternative date only
    "%m/%d/%Y", // US format
    "%d/%m/%Y", // European format
];

const TIME_FORMATS: &[&str] = &[
    "%H:%M:%S%.f", // High precision
    "%H:%M:%S",    // Standard
    "%H:%M",       // Hours and minutes only
];

/// A runtime value with type information
///
/// Each variant carries its data directly, avoiding the need for interface
/// indirection or separate value references.
///
/// ## Memory Layout (16 bytes)
///
/// Value is exactly 16 bytes due to niche optimization:
/// - Text(SmartString): 16 bytes with niches in tag byte (values 17-255 unused)
/// - Extension(CompactArc<[u8]>): 8 bytes (thin pointer), leaving niche bytes free
/// - Rust stores Value's discriminant in SmartString's niche values
///
/// ## Extension Variant
///
/// The Extension variant is a catch-all for all complex types (JSON, Vector, Blob, etc.)
/// It stores a single `CompactArc<[u8]>` (8 bytes) where `byte[0]` is the DataType tag
/// and byte[1..] is the payload. This keeps Value at exactly 7 variants forever —
/// new types are added by extending DataType (a 1-byte `#[repr(u8)]` enum).
///
/// Note: Text uses SmartString for inline storage of strings up to 15 bytes.
/// Longer strings use `Arc<String>` for O(1) clone and sharing.
#[derive(Debug, Clone)]
pub enum Value {
    /// NULL value with optional type hint
    Null(DataType),

    /// 64-bit signed integer
    Integer(i64),

    /// 64-bit floating point
    Float(f64),

    /// UTF-8 text string (SmartString: inline ≤15 bytes, Arc for larger)
    Text(SmartString),

    /// Boolean value
    Boolean(bool),

    /// Timestamp (UTC)
    Timestamp(DateTime<Utc>),

    /// Extension type: `byte[0]` = DataType tag, `byte[1..]` = payload
    /// - Json: `byte[0]=6`, `byte[1..]`=UTF-8 bytes (access via `as_json()`)
    /// - Vector: `byte[0]=7`, `byte[1..]`=packed LE f32 bytes (access via `as_vector_f32()`)
    /// - Future types (Blob, Array, etc.) add DataType variants, not Value variants
    Extension(CompactArc<[u8]>),
}

/// Static NULL value for zero-cost reuse
pub const NULL_VALUE: Value = Value::Null(DataType::Null);

impl Value {
    // =========================================================================
    // Constructors
    // =========================================================================

    /// Create a NULL value with a type hint
    #[inline]
    pub fn null(data_type: DataType) -> Self {
        Value::Null(data_type)
    }

    /// Create a NULL value with unknown type
    #[inline(always)]
    pub fn null_unknown() -> Self {
        Value::Null(DataType::Null)
    }

    /// Create an integer value
    pub fn integer(value: i64) -> Self {
        Value::Integer(value)
    }

    /// Create a float value
    pub fn float(value: f64) -> Self {
        Value::Float(value)
    }

    /// Create a text value
    ///
    /// A `&str` up to 15 bytes lands inline with no allocation; anything
    /// longer, or an owned `String`, goes to the shared heap representation
    /// that gives O(1) clone across Arena, Index and VersionStore. Taking
    /// `Into<String>` here used to force every `&str` through a temporary
    /// `String` first, one allocation and one free per value for nothing.
    pub fn text(value: impl Into<SmartString>) -> Self {
        Value::Text(value.into())
    }

    /// Create a text value from an `Arc<str>`.
    ///
    /// The bytes are copied into a `SmartString`; the `Arc` is not kept.
    pub fn text_arc(value: Arc<str>) -> Self {
        Value::Text(SmartString::from(value))
    }

    /// Create a boolean value
    pub fn boolean(value: bool) -> Self {
        Value::Boolean(value)
    }

    /// Create a timestamp value
    pub fn timestamp(value: DateTime<Utc>) -> Self {
        Value::Timestamp(value)
    }

    /// Create a JSON value (stored as UTF-8 bytes in Extension, tag byte prepended)
    pub fn json(value: impl Into<String>) -> Self {
        let s_bytes = value.into().into_bytes();
        let mut bytes = Vec::with_capacity(1 + s_bytes.len());
        bytes.push(DataType::Json as u8);
        bytes.extend_from_slice(&s_bytes);
        Value::Extension(CompactArc::from(bytes))
    }

    /// Create a vector value from f32 data (stored as packed LE f32 bytes in Extension)
    pub fn vector(data: Vec<f32>) -> Self {
        let mut bytes = Vec::with_capacity(1 + data.len() * 4);
        bytes.push(DataType::Vector as u8);
        for f in &data {
            bytes.extend_from_slice(&f.to_le_bytes());
        }
        Value::Extension(CompactArc::from(bytes))
    }

    /// Create a vector value from pre-packed f32 bytes (prepends tag)
    pub fn vector_from_bytes(raw_f32_bytes: CompactArc<[u8]>) -> Self {
        let mut bytes = Vec::with_capacity(1 + raw_f32_bytes.len());
        bytes.push(DataType::Vector as u8);
        bytes.extend_from_slice(&raw_f32_bytes);
        Value::Extension(CompactArc::from(bytes))
    }

    // =========================================================================
    // Type accessors
    // =========================================================================

    /// Returns the data type of this value
    pub fn data_type(&self) -> DataType {
        match self {
            Value::Null(dt) => *dt,
            Value::Integer(_) => DataType::Integer,
            Value::Float(_) => DataType::Float,
            Value::Text(_) => DataType::Text,
            Value::Boolean(_) => DataType::Boolean,
            Value::Timestamp(_) => DataType::Timestamp,
            Value::Extension(data) => data
                .first()
                .and_then(|&b| DataType::from_u8(b))
                .unwrap_or(DataType::Null),
        }
    }

    /// Returns true if this value is NULL
    #[inline(always)]
    pub fn is_null(&self) -> bool {
        matches!(self, Value::Null(_))
    }

    // =========================================================================
    // Value extractors
    // =========================================================================

    /// Extract as i64, with type coercion
    ///
    /// Returns None if:
    /// - Value is NULL
    /// - Conversion is not possible
    pub fn as_int64(&self) -> Option<i64> {
        match self {
            Value::Null(_) => None,
            Value::Integer(v) => Some(*v),
            Value::Float(v) => Some(*v as i64),
            Value::Text(s) => s
                .parse::<i64>()
                .ok()
                .or_else(|| s.parse::<f64>().ok().map(|f| f as i64)),
            Value::Boolean(b) => Some(if *b { 1 } else { 0 }),
            Value::Timestamp(t) => t.timestamp_nanos_opt(),
            Value::Extension(_) => None,
        }
    }

    /// Extract as f64, with type coercion
    pub fn as_float64(&self) -> Option<f64> {
        match self {
            Value::Null(_) => None,
            Value::Integer(v) => Some(*v as f64),
            Value::Float(v) => Some(*v),
            Value::Text(s) => s.parse::<f64>().ok(),
            Value::Boolean(b) => Some(if *b { 1.0 } else { 0.0 }),
            Value::Timestamp(_) | Value::Extension(_) => None,
        }
    }

    /// Extract as boolean, with type coercion
    pub fn as_boolean(&self) -> Option<bool> {
        match self {
            Value::Null(_) => None,
            Value::Integer(v) => Some(*v != 0),
            Value::Float(v) => Some(*v != 0.0),
            Value::Text(s) => {
                // OPTIMIZATION: Use eq_ignore_ascii_case to avoid allocation
                let s_ref: &str = s.as_ref();
                if s_ref.eq_ignore_ascii_case("true")
                    || s_ref.eq_ignore_ascii_case("t")
                    || s_ref.eq_ignore_ascii_case("yes")
                    || s_ref.eq_ignore_ascii_case("y")
                    || s_ref == "1"
                {
                    Some(true)
                } else if s_ref.eq_ignore_ascii_case("false")
                    || s_ref.eq_ignore_ascii_case("f")
                    || s_ref.eq_ignore_ascii_case("no")
                    || s_ref.eq_ignore_ascii_case("n")
                    || s_ref == "0"
                    || s_ref.is_empty()
                {
                    Some(false)
                } else {
                    s_ref.parse::<f64>().ok().map(|f| f != 0.0)
                }
            }
            Value::Boolean(b) => Some(*b),
            Value::Timestamp(_) | Value::Extension(_) => None,
        }
    }

    /// The value read as TEXT: the one form CAST AS TEXT, the text
    /// functions, STRING_AGG and LIKE give it. None for NULL and for an
    /// extension that has no text form
    #[inline(always)]
    pub fn text_form(&self) -> Option<std::borrow::Cow<'_, str>> {
        use std::borrow::Cow;
        if let Some(text) = self.stored_text() {
            return Some(Cow::Borrowed(text));
        }
        match self {
            Value::Integer(v) => Some(Cow::Owned(v.to_string())),
            other => other.formatted_text().map(Cow::Owned),
        }
    }

    /// Writes the value's [`Value::text_form`] to `out`, without a buffer of
    /// its own for an INTEGER; false, writing nothing, when it has none
    pub fn write_text<W: fmt::Write>(&self, out: &mut W) -> std::result::Result<bool, fmt::Error> {
        if let Some(text) = self.stored_text() {
            out.write_str(text)?;
        } else if let Value::Integer(v) = self {
            write!(out, "{}", v)?;
        } else if let Some(text) = self.formatted_text() {
            out.write_str(&text)?;
        } else {
            return Ok(false);
        }
        Ok(true)
    }

    /// The text form of a FLOAT, TIMESTAMP or VECTOR, which is formatted
    #[cold]
    #[inline(never)]
    fn formatted_text(&self) -> Option<String> {
        match self {
            Value::Float(v) => Some(format_float(*v)),
            Value::Timestamp(t) => Some(t.to_rfc3339()),
            Value::Extension(data) if data.first() == Some(&(DataType::Vector as u8)) => {
                Some(format_vector_bytes(&data[1..]))
            }
            _ => None,
        }
    }

    /// The text form of a value that holds it as it is: TEXT, BOOLEAN, JSON
    #[inline(always)]
    fn stored_text(&self) -> Option<&str> {
        match self {
            Value::Text(s) => Some(s.as_str()),
            Value::Boolean(b) => Some(if *b { "true" } else { "false" }),
            Value::Extension(data) if data.first() == Some(&(DataType::Json as u8)) => {
                Some(std::str::from_utf8(&data[1..]).unwrap_or(""))
            }
            _ => None,
        }
    }

    /// Extract as String, with type coercion, see [`Value::text_form`]
    pub fn as_string(&self) -> Option<String> {
        self.text_form().map(std::borrow::Cow::into_owned)
    }

    /// Extract as string reference (avoids clone for Text/Json)
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Text(s) => Some(s.as_str()),
            // SAFETY: Json data is always stored as valid UTF-8 (tag at [0], payload at [1..])
            Value::Extension(data) if data.first() == Some(&(DataType::Json as u8)) => {
                Some(std::str::from_utf8(&data[1..]).unwrap_or(""))
            }
            _ => None,
        }
    }

    /// Extract as `DateTime<Utc>`
    pub fn as_timestamp(&self) -> Option<DateTime<Utc>> {
        match self {
            Value::Null(_) => None,
            Value::Timestamp(t) => Some(*t),
            Value::Text(s) => parse_timestamp(s).ok(),
            // Nanoseconds since the Unix epoch, before it too
            Value::Integer(nanos) => Some(DateTime::from_timestamp_nanos(*nanos)),
            _ => None,
        }
    }

    /// Extract as JSON string
    pub fn as_json(&self) -> Option<&str> {
        match self {
            Value::Null(_) => Some("{}"),
            // SAFETY: Json data is always stored as valid UTF-8 (tag at [0], payload at [1..])
            Value::Extension(data) if data.first() == Some(&(DataType::Json as u8)) => {
                Some(std::str::from_utf8(&data[1..]).unwrap_or(""))
            }
            _ => None,
        }
    }

    /// Iterate over a vector's f32 values, decoding the packed LE bytes as the
    /// iterator advances, so a caller that streams them needs no buffer
    pub fn vector_f32_iter(&self) -> Option<impl ExactSizeIterator<Item = f32> + '_> {
        match self {
            Value::Extension(data) if data.first() == Some(&(DataType::Vector as u8)) => Some(
                data[1..]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|bytes| f32::from_le_bytes(*bytes)),
            ),
            _ => None,
        }
    }

    /// Extract vector as `Vec<f32>` (reads packed LE f32 bytes from Extension payload)
    pub fn as_vector_f32(&self) -> Option<Vec<f32>> {
        self.vector_f32_iter().map(Iterator::collect)
    }

    /// Whether VECTOR column `column` of `dimensions` components, 0 for
    /// any, may hold this value: a vector of that many components, each
    /// finite when `finite`, which a write asks and the log's replay of a
    /// value committed before does not. A value that is no vector is not
    /// this rule's
    pub fn check_vector_column(&self, column: &str, dimensions: u16, finite: bool) -> Result<()> {
        let Some(mut components) = self.vector_f32_iter() else {
            return Ok(());
        };
        let got = components.len();
        if dimensions > 0 && got != dimensions as usize {
            return Err(Error::VectorDimensionMismatch {
                expected: dimensions,
                got: u16::try_from(got).unwrap_or(u16::MAX),
            });
        }
        if !finite {
            return Ok(());
        }
        match components.position(|component| !component.is_finite()) {
            Some(at) => Err(Error::Type(format!(
                "VECTOR column '{column}' cannot hold NaN or Infinity (component {})",
                at + 1
            ))),
            None => Ok(()),
        }
    }

    // =========================================================================
    // Comparison
    // =========================================================================

    /// Compare two values for ordering
    ///
    /// Returns:
    /// - Ok(Ordering::Less) if self < other
    /// - Ok(Ordering::Equal) if self == other
    /// - Ok(Ordering::Greater) if self > other
    /// - Err if comparison is not possible
    pub fn compare(&self, other: &Value) -> Result<Ordering> {
        // Handle NULL comparisons
        if self.is_null() || other.is_null() {
            if self.is_null() && other.is_null() {
                return Ok(Ordering::Equal);
            }
            return Err(Error::NullComparison);
        }

        // Same type comparison (most efficient path)
        if self.data_type() == other.data_type() {
            return self.compare_same_type(other);
        }

        // Cross-type numeric comparison (integer vs float), exact at the
        // extremes where `i as f64` rounds
        match (self, other) {
            (Value::Integer(i), Value::Float(f)) => {
                if let Some(ord) = cmp_i64_f64(*i, *f) {
                    return Ok(ord);
                }
            }
            (Value::Float(f), Value::Integer(i)) => {
                if let Some(ord) = cmp_i64_f64(*i, *f) {
                    return Ok(ord.reverse());
                }
            }
            _ => {}
        }
        if self.data_type().is_numeric() && other.data_type().is_numeric() {
            let v1 = self.as_float64().unwrap();
            let v2 = other.as_float64().unwrap();
            return Ok(compare_floats(v1, v2));
        }

        // Timestamp ↔ Text: try parsing the text side as a timestamp
        match (self, other) {
            (Value::Timestamp(ts), Value::Text(s)) => {
                if let Some(parsed) = parse_timestamp_for_compare(s) {
                    return Ok(ts.cmp(&parsed));
                }
            }
            (Value::Timestamp(ts), Value::Extension(data))
                if data.first() == Some(&(DataType::Json as u8)) =>
            {
                // SAFETY: Json data is always valid UTF-8
                let s = std::str::from_utf8(&data[1..]).unwrap_or("");
                if let Some(parsed) = parse_timestamp_for_compare(s) {
                    return Ok(ts.cmp(&parsed));
                }
            }
            (Value::Text(s), Value::Timestamp(ts)) => {
                if let Some(parsed) = parse_timestamp_for_compare(s) {
                    return Ok(parsed.cmp(ts));
                }
            }
            (Value::Extension(data), Value::Timestamp(ts))
                if data.first() == Some(&(DataType::Json as u8)) =>
            {
                // SAFETY: Json data is always valid UTF-8
                let s = std::str::from_utf8(&data[1..]).unwrap_or("");
                if let Some(parsed) = parse_timestamp_for_compare(s) {
                    return Ok(parsed.cmp(ts));
                }
            }
            _ => {}
        }

        // Fall back to string comparison for mixed types
        let s1 = self.as_string().unwrap_or_default();
        let s2 = other.as_string().unwrap_or_default();
        Ok(s1.cmp(&s2))
    }

    /// Compare values of the same type
    fn compare_same_type(&self, other: &Value) -> Result<Ordering> {
        if let Some(ordering) = self.plain_cmp(other) {
            return Ok(ordering);
        }
        match (self, other) {
            (Value::Extension(a), Value::Extension(b)) => {
                // Extension: tag byte is [0], so same-tag comparison is data equality
                if a.first() != b.first() {
                    return Err(Error::IncomparableTypes);
                }
                // All extension types: equality only (not orderable)
                if a == b {
                    Ok(Ordering::Equal)
                } else {
                    Err(Error::IncomparableTypes)
                }
            }
            _ => Err(Error::IncomparableTypes),
        }
    }

    /// How two values of one type that is neither NULL nor an extension
    /// order; None for any other pair
    #[inline]
    pub(crate) fn plain_cmp(&self, other: &Value) -> Option<Ordering> {
        match (self, other) {
            (Value::Integer(a), Value::Integer(b)) => Some(a.cmp(b)),
            (Value::Float(a), Value::Float(b)) => Some(compare_floats(*a, *b)),
            (Value::Text(a), Value::Text(b)) => Some(a.cmp(b)),
            (Value::Boolean(a), Value::Boolean(b)) => Some(a.cmp(b)),
            (Value::Timestamp(a), Value::Timestamp(b)) => Some(a.cmp(b)),
            _ => None,
        }
    }

    /// Whether two values of one type that is neither NULL nor an extension
    /// are equal, as `plain_cmp` orders them; None for any other pair
    #[inline]
    pub(crate) fn plain_eq(&self, other: &Value) -> Option<bool> {
        match (self, other) {
            (Value::Integer(a), Value::Integer(b)) => Some(a == b),
            (Value::Float(a), Value::Float(b)) => Some(compare_floats(*a, *b).is_eq()),
            (Value::Text(a), Value::Text(b)) => Some(a == b),
            (Value::Boolean(a), Value::Boolean(b)) => Some(a == b),
            (Value::Timestamp(a), Value::Timestamp(b)) => Some(a == b),
            _ => None,
        }
    }

    // =========================================================================
    // Construction from typed values
    // =========================================================================

    /// Create a Value from a typed value with explicit data type
    pub fn from_typed(value: Option<&dyn std::any::Any>, data_type: DataType) -> Self {
        match value {
            None => Value::Null(data_type),
            Some(v) => {
                // Try to downcast based on expected type
                match data_type {
                    DataType::Integer => {
                        if let Some(&i) = v.downcast_ref::<i64>() {
                            Value::Integer(i)
                        } else if let Some(&i) = v.downcast_ref::<i32>() {
                            Value::Integer(i as i64)
                        } else if let Some(s) = v.downcast_ref::<String>() {
                            s.parse::<i64>()
                                .map(Value::Integer)
                                .unwrap_or(Value::Null(data_type))
                        } else {
                            Value::Null(data_type)
                        }
                    }
                    DataType::Float => {
                        if let Some(&f) = v.downcast_ref::<f64>() {
                            Value::Float(f)
                        } else if let Some(&i) = v.downcast_ref::<i64>() {
                            Value::Float(i as f64)
                        } else if let Some(s) = v.downcast_ref::<String>() {
                            s.parse::<f64>()
                                .map(Value::Float)
                                .unwrap_or(Value::Null(data_type))
                        } else {
                            Value::Null(data_type)
                        }
                    }
                    DataType::Text => {
                        if let Some(s) = v.downcast_ref::<String>() {
                            Value::Text(SmartString::new(s))
                        } else if let Some(&s) = v.downcast_ref::<&str>() {
                            Value::Text(SmartString::from(s))
                        } else {
                            Value::Null(data_type)
                        }
                    }
                    DataType::Boolean => {
                        if let Some(&b) = v.downcast_ref::<bool>() {
                            Value::Boolean(b)
                        } else if let Some(&i) = v.downcast_ref::<i64>() {
                            Value::Boolean(i != 0)
                        } else {
                            Value::Null(data_type)
                        }
                    }
                    DataType::Timestamp => {
                        if let Some(&t) = v.downcast_ref::<DateTime<Utc>>() {
                            Value::Timestamp(t)
                        } else if let Some(s) = v.downcast_ref::<String>() {
                            parse_timestamp(s)
                                .map(Value::Timestamp)
                                .unwrap_or(Value::Null(data_type))
                        } else {
                            Value::Null(data_type)
                        }
                    }
                    DataType::Json => {
                        if let Some(s) = v.downcast_ref::<String>() {
                            // Validate JSON
                            if serde_json::from_str::<serde_json::Value>(s).is_ok() {
                                Value::json(s)
                            } else {
                                Value::Null(data_type)
                            }
                        } else {
                            Value::Null(data_type)
                        }
                    }
                    DataType::Vector => {
                        if let Some(vec) = v.downcast_ref::<Vec<f32>>() {
                            Value::vector(vec.clone())
                        } else {
                            Value::Null(data_type)
                        }
                    }
                    DataType::Null => Value::Null(DataType::Null),
                }
            }
        }
    }

    // =========================================================================
    // Type coercion
    // =========================================================================

    /// Coerce this value to the target data type
    ///
    /// Type coercion rules:
    /// - Integer column receiving Float → converts to Integer
    /// - Float column receiving Integer → converts to Float
    /// - Text column receiving any type → converts to Text
    /// - Timestamp column receiving String → parses timestamp
    /// - JSON column receiving valid JSON string → stores as JSON
    /// - Boolean column receiving Integer/String → converts to Boolean
    ///
    /// Returns the coerced value, or NULL if coercion fails.
    pub fn coerce_to_type(&self, target_type: DataType) -> Value {
        // NULL stays NULL (with target type hint)
        if self.is_null() {
            return Value::Null(target_type);
        }

        // Same type: the value as it is, a TIMESTAMP without its leap second
        if self.data_type() == target_type {
            return match self {
                Value::Timestamp(t) => Value::Timestamp(without_leap_second(*t)),
                same => same.clone(),
            };
        }

        match target_type {
            DataType::Integer => match integer_reading(self) {
                IntegerReading::Fits(v) => Value::Integer(v),
                _ => Value::Null(target_type),
            },
            DataType::Float => {
                // Convert to FLOAT
                match self {
                    Value::Float(v) => Value::Float(*v),
                    Value::Integer(v) => Value::Float(*v as f64),
                    Value::Text(s) => s
                        .trim()
                        .parse::<f64>()
                        .map(Value::Float)
                        .unwrap_or(Value::Null(target_type)),
                    Value::Boolean(b) => Value::Float(if *b { 1.0 } else { 0.0 }),
                    _ => Value::Null(target_type),
                }
            }
            DataType::Text => {
                // Convert to TEXT - everything can become text
                match self {
                    Value::Text(s) => Value::Text(s.clone()),
                    Value::Integer(v) => Value::Text(SmartString::from_string(v.to_string())),
                    Value::Float(v) => Value::Text(SmartString::from_string(format_float(*v))),
                    Value::Boolean(b) => {
                        Value::Text(SmartString::new(if *b { "true" } else { "false" }))
                    }
                    Value::Timestamp(t) => Value::Text(SmartString::from_string(t.to_rfc3339())),
                    Value::Extension(data) if data.first() == Some(&(DataType::Json as u8)) => {
                        Value::Text(SmartString::new(
                            std::str::from_utf8(&data[1..]).unwrap_or(""),
                        ))
                    }
                    Value::Extension(data) if data.first() == Some(&(DataType::Vector as u8)) => {
                        Value::Text(SmartString::from_string(format_vector_bytes(&data[1..])))
                    }
                    Value::Extension(_) => Value::Null(target_type),
                    Value::Null(_) => Value::Null(target_type),
                }
            }
            DataType::Boolean => {
                // Convert to BOOLEAN
                match self {
                    Value::Boolean(b) => Value::Boolean(*b),
                    Value::Integer(v) => Value::Boolean(*v != 0),
                    Value::Float(v) => Value::Boolean(*v != 0.0),
                    Value::Text(s) => {
                        text_as_boolean(s).map_or(Value::Null(target_type), Value::Boolean)
                    }
                    _ => Value::Null(target_type),
                }
            }
            DataType::Timestamp => {
                // Convert to TIMESTAMP
                match self {
                    Value::Timestamp(t) => Value::Timestamp(*t),
                    Value::Text(s) => parse_timestamp(s)
                        .map(Value::Timestamp)
                        .unwrap_or(Value::Null(target_type)),
                    // Nanoseconds since the Unix epoch, before it too
                    Value::Integer(nanos) => {
                        Value::Timestamp(DateTime::from_timestamp_nanos(*nanos))
                    }
                    _ => Value::Null(target_type),
                }
            }
            DataType::Json => {
                // Convert to JSON
                match self {
                    Value::Extension(data) if data.first() == Some(&(DataType::Json as u8)) => {
                        self.clone()
                    }
                    Value::Text(s) => {
                        // Validate JSON
                        if serde_json::from_str::<serde_json::Value>(s.as_str()).is_ok() {
                            Value::json(s.as_str())
                        } else {
                            Value::Null(target_type)
                        }
                    }
                    // Convert other types to JSON representation
                    Value::Integer(v) => Value::json(v.to_string()),
                    Value::Float(v) => Value::json(format_float(*v)),
                    Value::Boolean(b) => Value::json(if *b { "true" } else { "false" }),
                    _ => Value::Null(target_type),
                }
            }
            DataType::Vector => match self {
                Value::Extension(data) if data.first() == Some(&(DataType::Vector as u8)) => {
                    self.clone()
                }
                Value::Text(s) => {
                    if let Some(floats) = parse_vector_str(s.as_str()) {
                        Value::vector(floats)
                    } else {
                        Value::Null(target_type)
                    }
                }
                _ => Value::Null(target_type),
            },
            DataType::Null => Value::Null(DataType::Null),
        }
    }

    /// `CAST(self AS target_type)`: `try_coerce_to_type`, and an error for a
    /// value that is not NULL and that `target_type` cannot read
    pub fn cast_to(&self, target_type: DataType) -> Result<Value> {
        let cast = self.try_coerce_to_type(target_type)?;
        if cast.is_null() && !self.is_null() {
            return Err(cannot_cast(self, target_type));
        }
        Ok(cast)
    }

    /// `coerce_to_type`, but an error for a number outside the INTEGER range,
    /// as a CAST and a write into a column read it
    pub fn try_coerce_to_type(&self, target_type: DataType) -> Result<Value> {
        match target_type {
            DataType::Integer if !self.is_null() => {
                Ok(integer_from(self)?.map_or(Value::Null(target_type), Value::Integer))
            }
            _ => Ok(self.coerce_to_type(target_type)),
        }
    }

    /// `coerce_to_type` for a change the log replays. `leap_seconds` says
    /// the build that logged it kept a leap second in a TIMESTAMP, so a text
    /// with second 60 becomes one and a TIMESTAMP that holds one keeps it,
    /// as they did when the change was made
    pub(crate) fn coerce_to_type_logged(&self, target_type: DataType, leap_seconds: bool) -> Value {
        match (leap_seconds, target_type, self) {
            (true, DataType::Timestamp, Value::Text(s)) => parse_timestamp_keeping_leap(s)
                .map(Value::Timestamp)
                .unwrap_or(Value::Null(target_type)),
            (true, DataType::Timestamp, Value::Timestamp(_)) => self.clone(),
            _ => self.coerce_to_type(target_type),
        }
    }

    /// `try_coerce_to_type`, consuming self
    #[inline]
    pub fn try_into_coerce_to_type(self, target_type: DataType) -> Result<Value> {
        match target_type {
            DataType::Integer if !self.is_null() => {
                Ok(integer_from(&self)?.map_or(Value::Null(target_type), Value::Integer))
            }
            _ => Ok(self.into_coerce_to_type(target_type)),
        }
    }

    /// Coerce value to target type, consuming self
    /// OPTIMIZATION: Avoids clone when types already match
    #[inline]
    pub fn into_coerce_to_type(self, target_type: DataType) -> Value {
        // NULL stays NULL (with target type hint)
        if self.is_null() {
            return Value::Null(target_type);
        }

        // Same type: self as it is, a TIMESTAMP without its leap second
        if self.data_type() == target_type {
            return match self {
                Value::Timestamp(t) => Value::Timestamp(without_leap_second(t)),
                same => same,
            };
        }

        match target_type {
            DataType::Integer => match integer_reading(&self) {
                IntegerReading::Fits(v) => Value::Integer(v),
                _ => Value::Null(target_type),
            },
            DataType::Float => match &self {
                Value::Float(v) => Value::Float(*v),
                Value::Integer(v) => Value::Float(*v as f64),
                Value::Text(s) => s
                    .parse::<f64>()
                    .map(Value::Float)
                    .unwrap_or(Value::Null(target_type)),
                Value::Boolean(b) => Value::Float(if *b { 1.0 } else { 0.0 }),
                _ => Value::Null(target_type),
            },
            DataType::Text => match self.text_form() {
                Some(std::borrow::Cow::Owned(text)) => Value::Text(SmartString::from_string(text)),
                Some(std::borrow::Cow::Borrowed(text)) => Value::Text(SmartString::new(text)),
                None => Value::Null(target_type),
            },
            DataType::Boolean => match &self {
                Value::Boolean(b) => Value::Boolean(*b),
                Value::Integer(v) => Value::Boolean(*v != 0),
                Value::Float(v) => Value::Boolean(*v != 0.0),
                Value::Text(s) => {
                    text_as_boolean(s).map_or(Value::Null(target_type), Value::Boolean)
                }
                _ => Value::Null(target_type),
            },
            DataType::Timestamp => match self {
                Value::Timestamp(t) => Value::Timestamp(t),
                Value::Text(s) => parse_timestamp(&s)
                    .map(Value::Timestamp)
                    .unwrap_or(Value::Null(target_type)),
                Value::Integer(nanos) => Value::Timestamp(DateTime::from_timestamp_nanos(nanos)),
                _ => Value::Null(target_type),
            },
            DataType::Json => match self {
                Value::Extension(ref data) if data.first() == Some(&(DataType::Json as u8)) => self,
                Value::Text(s) => {
                    if serde_json::from_str::<serde_json::Value>(s.as_str()).is_ok() {
                        Value::json(s.as_str())
                    } else {
                        Value::Null(target_type)
                    }
                }
                Value::Integer(v) => Value::json(v.to_string()),
                Value::Float(v) => Value::json(format_float(v)),
                Value::Boolean(b) => Value::json(if b { "true" } else { "false" }),
                _ => Value::Null(target_type),
            },
            DataType::Vector => match self {
                Value::Extension(ref data) if data.first() == Some(&(DataType::Vector as u8)) => {
                    self
                }
                Value::Text(s) => {
                    if let Some(floats) = parse_vector_str(s.as_str()) {
                        Value::vector(floats)
                    } else {
                        Value::Null(target_type)
                    }
                }
                _ => Value::Null(target_type),
            },
            DataType::Null => Value::Null(DataType::Null),
        }
    }
}

// =========================================================================
// Trait implementations
// =========================================================================

impl Default for Value {
    fn default() -> Self {
        Value::Null(DataType::Null)
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.write_text(f)? {
            return Ok(());
        }
        match self {
            Value::Extension(data) => {
                write!(f, "<extension:{}>", data.first().copied().unwrap_or(0))
            }
            _ => f.write_str("NULL"),
        }
    }
}

impl PartialEq for Value {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        // Single match handles NULL and all type comparisons without redundant is_null() calls
        match (self, other) {
            // NULL handling: NULL == NULL (SQL equality semantics for grouping)
            (Value::Null(_), Value::Null(_)) => true,
            // NULL != any non-NULL value
            (Value::Null(_), _) | (_, Value::Null(_)) => false,
            // Same type comparisons
            (Value::Integer(a), Value::Integer(b)) => a == b,
            (Value::Float(a), Value::Float(b)) => {
                // Handle NaN: NaN != NaN in IEEE 754, but we consider them equal
                if a.is_nan() && b.is_nan() {
                    true
                } else {
                    a == b
                }
            }
            // Cross-type numeric comparison: Integer vs Float
            // This is critical for queries like WHERE id = 5.0 or WHERE price = 100
            (Value::Integer(i), Value::Float(f)) | (Value::Float(f), Value::Integer(i)) => {
                cmp_i64_f64(*i, *f) == Some(std::cmp::Ordering::Equal)
            }
            (Value::Text(a), Value::Text(b)) => a == b,
            (Value::Boolean(a), Value::Boolean(b)) => a == b,
            (Value::Timestamp(a), Value::Timestamp(b)) => a == b,
            (Value::Extension(a), Value::Extension(b)) => a == b,
            _ => false,
        }
    }
}

impl Eq for Value {}

impl Value {
    /// Whether `other` is stored as this value is: the same type and the
    /// same bits, so `0.0` and `-0.0`, or `1` and `1.0`, are not
    pub fn stored_identical(&self, other: &Value) -> bool {
        match (self, other) {
            (Value::Null(a), Value::Null(b)) => a == b,
            (Value::Integer(a), Value::Integer(b)) => a == b,
            (Value::Float(a), Value::Float(b)) => a.to_bits() == b.to_bits(),
            (Value::Text(a), Value::Text(b)) => a == b,
            (Value::Boolean(a), Value::Boolean(b)) => a == b,
            (Value::Timestamp(a), Value::Timestamp(b)) => a == b,
            (Value::Extension(a), Value::Extension(b)) => a == b,
            _ => false,
        }
    }
}

/// The error for a CAST of `value` that `target_type` cannot read
#[cold]
#[inline(never)]
fn cannot_cast(value: &Value, target_type: DataType) -> Error {
    let shown = match value {
        Value::Text(text) => format!("'{text}'"),
        _ => value.to_string(),
    };
    Error::Type(format!(
        "cannot cast {} {shown} to {target_type}",
        value.data_type()
    ))
}

/// Compare an i64 with an f64 exactly. `i as f64` rounds above 2^53, so
/// e.g. i64::MAX as f64 == 2^63 and a naive float comparison calls
/// i64::MAX equal to 9223372036854775808.0, which no i64 equals.
pub fn cmp_i64_f64(i: i64, f: f64) -> Option<std::cmp::Ordering> {
    use std::cmp::Ordering;
    if f.is_nan() {
        return None;
    }
    const I64_MIN_F: f64 = -9_223_372_036_854_775_808.0; // -2^63, exact
    const I64_MAX_PLUS_1_F: f64 = 9_223_372_036_854_775_808.0; // 2^63
    if f < I64_MIN_F {
        return Some(Ordering::Greater);
    }
    if f >= I64_MAX_PLUS_1_F {
        return Some(Ordering::Less);
    }
    // f is in i64 range: trunc converts exactly
    let ft = f.trunc();
    let fi = ft as i64;
    Some(match i.cmp(&fi) {
        Ordering::Equal => {
            let frac = f - ft;
            if frac > 0.0 {
                Ordering::Less
            } else if frac < 0.0 {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        }
        ord => ord,
    })
}

/// The exact f64 for an i64, when one exists. Overflow-safe at
/// i64::MIN (which IS exactly representable; an `i.abs()` range check
/// both panics there and wrongly rejects it).
#[inline]
pub fn lossless_f64_from_i64(i: i64) -> Option<f64> {
    let f = i as f64;
    (cmp_i64_f64(i, f) == Some(std::cmp::Ordering::Equal)).then_some(f)
}

/// A float key qualifies only when it converts to i64 without loss:
/// truncating 5.5 to 5 would serve row 5 where correct execution
/// matches nothing. None falls back to the standard path.
///
/// The range check must happen BEFORE the cast: 2^63 saturates to
/// i64::MAX, and i64::MAX rounds back to 2^63 as f64, so a naive
/// round-trip equality check passes at the boundary.
#[inline]
pub(crate) fn lossless_float_key(f: f64) -> Option<i64> {
    const I64_MIN_F: f64 = -9_223_372_036_854_775_808.0; // -2^63, exact
    const I64_MAX_PLUS_1_F: f64 = 9_223_372_036_854_775_808.0; // 2^63, not representable as i64
    if !(I64_MIN_F..I64_MAX_PLUS_1_F).contains(&f) {
        return None; // Also rejects NaN and infinities
    }
    let v = f as i64;
    (v as f64 == f).then_some(v)
}

/// `cmp_i64_f64` in the total order, where NaN is greater than every number
#[inline]
pub fn total_cmp_i64_f64(i: i64, f: f64) -> std::cmp::Ordering {
    cmp_i64_f64(i, f).unwrap_or(std::cmp::Ordering::Less)
}

/// Operator wrappers over `total_cmp_i64_f64`
#[inline]
pub fn i64_eq_f64(i: i64, f: f64) -> bool {
    total_cmp_i64_f64(i, f).is_eq()
}
#[inline]
pub fn i64_ne_f64(i: i64, f: f64) -> bool {
    total_cmp_i64_f64(i, f).is_ne()
}
#[inline]
pub fn i64_lt_f64(i: i64, f: f64) -> bool {
    total_cmp_i64_f64(i, f).is_lt()
}
#[inline]
pub fn i64_le_f64(i: i64, f: f64) -> bool {
    total_cmp_i64_f64(i, f).is_le()
}
#[inline]
pub fn i64_gt_f64(i: i64, f: f64) -> bool {
    total_cmp_i64_f64(i, f).is_gt()
}
#[inline]
pub fn i64_ge_f64(i: i64, f: f64) -> bool {
    total_cmp_i64_f64(i, f).is_ge()
}

/// FLOAT comparison operators in the total order: NaN equals NaN and is
/// greater than every number. The IEEE test runs first, so a NaN costs a
/// second test only where IEEE answers false
#[inline]
pub fn f64_eq(a: f64, b: f64) -> bool {
    a == b || (a.is_nan() && b.is_nan())
}
#[inline]
pub fn f64_ne(a: f64, b: f64) -> bool {
    !f64_eq(a, b)
}
#[inline]
pub fn f64_lt(a: f64, b: f64) -> bool {
    a < b || (b.is_nan() && !a.is_nan())
}
#[inline]
pub fn f64_le(a: f64, b: f64) -> bool {
    a <= b || b.is_nan()
}
#[inline]
pub fn f64_gt(a: f64, b: f64) -> bool {
    f64_lt(b, a)
}
#[inline]
pub fn f64_ge(a: f64, b: f64) -> bool {
    f64_le(b, a)
}

/// Maximum i64 value that can be safely hashed as i64 without f64 conversion.
/// Integers in the range [I64_SAFE_MIN, I64_SAFE_MAX] have unique f64 representations,
/// while integers outside this range may round to the same f64 value.
/// This is 2^53 - 1 = 9007199254740991.
const I64_SAFE_MAX: i64 = (1_i64 << 53) - 1;
const I64_SAFE_MIN: i64 = -I64_SAFE_MAX;

/// The words NULL and the booleans write, apart from small integers
const NULL_WORD: u64 = 0x243f_6a88_85a3_08d3;
const FALSE_WORD: u64 = 0x1319_8a2e_0370_7344;
const TRUE_WORD: u64 = 0xa409_3822_299f_31d0;

impl Hash for Value {
    /// Writes each value's raw word or bytes and leaves the mixing to the
    /// hasher. Equal values write equal words: a whole Float writes the
    /// Integer it equals, and integers past 2^53 write their f64 bits
    #[inline(always)]
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self {
            Value::Null(_) => state.write_u64(NULL_WORD),
            Value::Integer(v) => match *v {
                I64_SAFE_MIN..=I64_SAFE_MAX => state.write_i64(*v),
                _ => state.write_u64((*v as f64).to_bits()),
            },
            Value::Float(v) => {
                if v.is_nan() {
                    state.write_u64(f64::NAN.to_bits());
                } else if v.fract() == 0.0 {
                    match *v as i64 {
                        i @ I64_SAFE_MIN..=I64_SAFE_MAX => state.write_i64(i),
                        _ => state.write_u64(v.to_bits()),
                    }
                } else {
                    state.write_u64(v.to_bits());
                }
            }
            Value::Text(s) => state.write(s.as_bytes()),
            Value::Boolean(b) => state.write_u64(if *b { TRUE_WORD } else { FALSE_WORD }),
            Value::Timestamp(t) => {
                // Nanoseconds since the epoch, wrapping where an i64 does not hold them
                let nanos = t
                    .timestamp()
                    .wrapping_mul(1_000_000_000)
                    .wrapping_add(i64::from(t.timestamp_subsec_nanos()));
                state.write_i64(nanos);
            }
            Value::Extension(data) => state.write(data),
        }
    }
}

// Note: PartialOrd intentionally differs from Ord for SQL semantics
// - PartialOrd: SQL comparison (NULL returns None, cross-type numeric comparison)
// - Ord: BTreeMap ordering (NULLs first, type discriminant ordering)
#[allow(clippy::non_canonical_partial_ord_impl)]
impl PartialOrd for Value {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        // Use the original compare method for semantic correctness in SQL operations
        // This preserves NULL comparison semantics (returning None for NULL comparisons)
        // and proper cross-type numeric comparison (Integer vs Float)
        self.compare(other).ok()
    }
}

/// Total ordering implementation for Value
///
/// This is required for using Value as a key in BTreeMap/BTreeSet.
/// The ordering is defined as follows:
/// 1. NULLs are always ordered first (smallest)
/// 2. Numeric types (Integer, Float) are compared by numeric value (consistent with PartialEq)
/// 3. Other different data types are ordered by their type discriminant
/// 4. Same data types use their natural ordering
///
/// IMPORTANT: This ordering MUST be consistent with PartialEq. Since Integer(5) == Float(5.0)
/// per PartialEq, we must ensure Integer(5).cmp(&Float(5.0)) == Ordering::Equal.
/// Violating this contract causes BTreeMap corruption.
///
/// Note: This differs from SQL NULL semantics where NULL comparisons
/// return UNKNOWN. Besides the indexes, every ORDER BY, MIN, MAX, GREATEST
/// and LEAST orders values by it, through `compare_order_key`.
impl Ord for Value {
    /// Two values of a key column's usual type compare inline, in the
    /// caller's loop; every other pair takes `cmp_other`
    #[inline(always)]
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Value::Integer(a), Value::Integer(b)) => a.cmp(b),
            (Value::Float(a), Value::Float(b)) => compare_floats(*a, *b),
            (Value::Text(a), Value::Text(b)) => a.cmp(b),
            (Value::Timestamp(a), Value::Timestamp(b)) => a.cmp(b),
            _ => self.cmp_other(other),
        }
    }
}

impl Value {
    /// Number of ranks `type_rank` gives
    pub(crate) const TYPE_RANKS: usize = 6;

    /// Rank of a type among the others; INTEGER and FLOAT share one so they
    /// sort together by value, and NULL is first
    #[inline]
    pub(crate) fn type_rank(&self) -> u8 {
        match self {
            Value::Null(_) => 0,
            Value::Boolean(_) => 1,
            Value::Integer(_) | Value::Float(_) => 2,
            Value::Text(_) => 3,
            Value::Timestamp(_) => 4,
            Value::Extension(_) => 5,
        }
    }

    /// A word whose unsigned order never contradicts `cmp` between two values
    /// of one rank, two TEXT values sharing their first `skip` bytes: `a <= b`
    /// gives `a.order_word_at(skip) <= b.order_word_at(skip)`. Equal words
    /// decide nothing; `cmp` orders them. INTEGER, TIMESTAMP and TEXT take
    /// it inline, every other case `order_word_other`
    #[inline(always)]
    pub(crate) fn order_word_at(&self, skip: usize) -> u64 {
        match self {
            Value::Integer(i) => signed_word(*i),
            Value::Timestamp(t) => signed_word(timestamp_word(t)),
            Value::Text(s) => text_word(s.as_str().as_bytes().get(skip..).unwrap_or_default()),
            _ => self.order_word_other(skip),
        }
    }

    #[inline(never)]
    fn order_word_other(&self, skip: usize) -> u64 {
        match self {
            Value::Integer(_) | Value::Timestamp(_) | Value::Text(_) => self.order_word_at(skip),
            Value::Float(f) if f.is_nan() => u64::MAX,
            // Saturating: below i64 it is word 0, from 2^63 the top word
            Value::Float(f) => signed_word(f.floor() as i64),
            Value::Boolean(b) => u64::from(*b),
            Value::Null(_) | Value::Extension(_) => 0,
        }
    }

    #[inline(never)]
    fn cmp_other(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Value::Boolean(a), Value::Boolean(b)) => a.cmp(b),
            (Value::Extension(a), Value::Extension(b)) => a.cmp(b),
            // Exact, consistent with PartialEq where Integer(5) == Float(5.0)
            // as the BTree indexes need; NaN orders after every number
            (Value::Integer(i), Value::Float(f)) => cmp_i64_f64(*i, *f).unwrap_or(Ordering::Less),
            (Value::Float(f), Value::Integer(i)) => cmp_i64_f64(*i, *f)
                .map(Ordering::reverse)
                .unwrap_or(Ordering::Greater),
            _ => self.type_rank().cmp(&other.type_rank()),
        }
    }
}

// =========================================================================
// From implementations for convenient construction
// =========================================================================

impl From<i64> for Value {
    fn from(v: i64) -> Self {
        Value::Integer(v)
    }
}

impl From<i32> for Value {
    fn from(v: i32) -> Self {
        Value::Integer(v as i64)
    }
}

impl From<i16> for Value {
    fn from(v: i16) -> Self {
        Value::Integer(v as i64)
    }
}

impl From<i8> for Value {
    fn from(v: i8) -> Self {
        Value::Integer(v as i64)
    }
}

impl From<u32> for Value {
    fn from(v: u32) -> Self {
        Value::Integer(v as i64)
    }
}

impl From<u16> for Value {
    fn from(v: u16) -> Self {
        Value::Integer(v as i64)
    }
}

impl From<u8> for Value {
    fn from(v: u8) -> Self {
        Value::Integer(v as i64)
    }
}

impl From<f64> for Value {
    fn from(v: f64) -> Self {
        Value::Float(v)
    }
}

impl From<f32> for Value {
    fn from(v: f32) -> Self {
        Value::Float(v as f64)
    }
}

impl From<String> for Value {
    fn from(v: String) -> Self {
        Value::Text(SmartString::from_string(v))
    }
}

impl From<&str> for Value {
    fn from(v: &str) -> Self {
        Value::Text(SmartString::from(v))
    }
}

impl From<Arc<str>> for Value {
    fn from(v: Arc<str>) -> Self {
        Value::Text(SmartString::from(v.as_ref()))
    }
}

impl From<bool> for Value {
    fn from(v: bool) -> Self {
        Value::Boolean(v)
    }
}

impl From<DateTime<Utc>> for Value {
    fn from(v: DateTime<Utc>) -> Self {
        Value::Timestamp(v)
    }
}

impl<T: Into<Value>> From<Option<T>> for Value {
    fn from(v: Option<T>) -> Self {
        match v {
            Some(val) => val.into(),
            None => Value::Null(DataType::Null),
        }
    }
}

// =========================================================================
// Helper functions
// =========================================================================

/// One memoized text-to-timestamp parse: (source string, parse result)
type TsParseEntry = (Box<str>, Option<DateTime<Utc>>);

thread_local! {
    /// Small memo for text-to-timestamp parses in comparisons: a query
    /// comparing a timestamp column to a string constant otherwise runs a
    /// full chrono parse of the same constant for every row. Failed parses
    /// are cached too (the fallback string compare also repeats per row).
    /// Two slots cover the constant shapes (equality, range bounds) while
    /// keeping the miss cost for per-row text data at two comparisons.
    static TS_COMPARE_PARSE_CACHE: std::cell::RefCell<([Option<TsParseEntry>; 2], usize)> =
        const { std::cell::RefCell::new(([None, None], 0)) };
}

#[cfg(test)]
thread_local! {
    /// Parses that went through chrono's formats on this thread
    static TS_FORMAT_PARSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The keywords a typed literal is written with: `TIMESTAMP '...'`,
/// `DATE '...'`, `TIME '...'`
pub const TYPED_LITERAL_KEYWORDS: [&str; 3] = ["TIMESTAMP", "DATE", "TIME"];

/// The TIMESTAMP a typed literal stands for: a TIMESTAMP, DATETIME or DATE
/// hint whose text parses. None otherwise, and the literal stays a TEXT
pub fn typed_literal_timestamp(hint: &str, text: &str) -> Option<Value> {
    if !typed_literal_is_timestamp(hint) {
        return None;
    }
    parse_timestamp(text).ok().map(Value::Timestamp)
}

/// Whether a literal typed `hint` is a TIMESTAMP, whose text must read as one
pub fn typed_literal_is_timestamp(hint: &str) -> bool {
    ["TIMESTAMP", "DATETIME", "DATE"]
        .iter()
        .any(|name| hint.eq_ignore_ascii_case(name))
}

/// A TEXT as `CAST(... AS BOOLEAN)` reads it: `true`, `t`, `yes`, `y` and
/// `1` are TRUE, `false`, `f`, `no`, `n` and `0` FALSE, in any case
pub fn text_as_boolean(s: &str) -> Option<bool> {
    const TRUE: [&str; 4] = ["true", "t", "yes", "y"];
    const FALSE: [&str; 4] = ["false", "f", "no", "n"];
    if s == "1" || TRUE.iter().any(|t| s.eq_ignore_ascii_case(t)) {
        Some(true)
    } else if s == "0" || FALSE.iter().any(|f| s.eq_ignore_ascii_case(f)) {
        Some(false)
    } else {
        None
    }
}

/// `parse_timestamp` with a per-thread memo, for per-row comparison paths
pub(crate) fn parse_timestamp_for_compare(s: &str) -> Option<DateTime<Utc>> {
    TS_COMPARE_PARSE_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        let (slots, next) = &mut *cache;
        for entry in slots.iter().flatten() {
            if &*entry.0 == s {
                return entry.1;
            }
        }
        let parsed = parse_timestamp(s).ok();
        slots[*next] = Some((s.into(), parsed));
        *next = (*next + 1) % 2;
        parsed
    })
}

/// Parse a timestamp string with multiple format support
pub fn parse_timestamp(s: &str) -> Result<DateTime<Utc>> {
    let s = s.trim();
    match parse_iso_fast(s.as_bytes()) {
        Some(ndt) => Ok(Utc.from_utc_datetime(&ndt)),
        None => parse_timestamp_formats(s),
    }
}

thread_local! {
    /// Set while `parse_timestamp_keeping_leap` reads a text on this thread
    static KEEP_LEAP_SECOND: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `parse_timestamp` as a build from before a TIMESTAMP held no leap second
/// read `s`: second 60 stays one. Only for a change such a build logged.
/// The fold alone asks, when it meets a leap second, so no other read pays
#[cold]
pub(crate) fn parse_timestamp_keeping_leap(s: &str) -> Result<DateTime<Utc>> {
    struct Kept;
    impl Drop for Kept {
        fn drop(&mut self) {
            KEEP_LEAP_SECOND.set(false);
        }
    }
    KEEP_LEAP_SECOND.set(true);
    let _kept = Kept;
    parse_timestamp(s)
}

/// `t` with a leap second read as the next minute plus its fraction: the
/// instant its seconds and nanoseconds since the epoch name together
#[inline(always)]
pub(crate) fn without_leap_second(t: DateTime<Utc>) -> DateTime<Utc> {
    match t.timestamp_subsec_nanos() < 1_000_000_000 {
        true => t,
        false => leap_second_folded(t),
    }
}

/// `without_leap_second` of a time read with no zone, which only the fold
/// can carry out of years 0000 to 9999: None when it does
#[inline(always)]
fn leap_second_read(t: DateTime<Utc>) -> Option<DateTime<Utc>> {
    match t.timestamp_subsec_nanos() < 1_000_000_000 {
        true => Some(t),
        false => Some(leap_second_folded(t)).filter(timestamp_computable),
    }
}

#[cold]
#[inline(never)]
fn leap_second_folded(t: DateTime<Utc>) -> DateTime<Utc> {
    if KEEP_LEAP_SECOND.get() {
        return t;
    }
    let nanos = t.timestamp_subsec_nanos() - 1_000_000_000;
    DateTime::from_timestamp(t.timestamp() + 1, nanos).unwrap_or(t)
}

/// Whether `t` lies in years 0000 to 9999 UTC, the range a TIMESTAMP is
/// computed in and its text form writes
pub(crate) fn timestamp_computable(t: &DateTime<Utc>) -> bool {
    (0..=9999).contains(&chrono::Datelike::year(&t.naive_utc()))
}

/// Whether a table stores `t`: a time in years 0000 to 9999 UTC that,
/// outside 1680-01-01 to 2254-01-01, is a whole number of microseconds
#[inline]
pub fn timestamp_fits(t: &DateTime<Utc>) -> bool {
    // A year inside the window fits whole; a far year or a leap second takes the code
    ((1680..=2253).contains(&chrono::Datelike::year(&t.naive_utc()))
        && t.timestamp_subsec_nanos() < 1_000_000_000)
        || far_timestamp_code(t).is_some()
}

/// `t` when a table stores it, else the error every place that would store
/// it raises
pub fn timestamp_in_range(t: DateTime<Utc>) -> Result<DateTime<Utc>> {
    match timestamp_fits(&t) {
        true => Ok(t),
        false => Err(timestamp_store_error(&t)),
    }
}

/// The time a TIMESTAMP column would hold for `value` when no table stores
/// it: the value's own, or the one its cast to TIMESTAMP gives, as a volume
/// casts a value written before its column's type changed
#[inline]
pub(crate) fn unstored_timestamp(value: &Value) -> Option<DateTime<Utc>> {
    match value {
        Value::Timestamp(t) if timestamp_fits(t) => None,
        Value::Timestamp(t) => Some(*t),
        Value::Null(_) => None,
        other => unstored_cast(other),
    }
}

/// `unstored_timestamp` of a value of another type, kept out of its callers'
/// loops: such a value is one a type change left behind
#[cold]
fn unstored_cast(value: &Value) -> Option<DateTime<Utc>> {
    match value.coerce_to_type(DataType::Timestamp) {
        Value::Timestamp(t) if !timestamp_fits(&t) => Some(t),
        _ => None,
    }
}

/// `t` as nanoseconds since the epoch; an error outside the range an i64 of
/// them holds
pub fn timestamp_nanos(t: &DateTime<Utc>) -> Result<i64> {
    t.timestamp_nanos_opt().ok_or_else(|| {
        Error::Type(format!(
            "TIMESTAMP {t} is outside the range 1677-09-21 00:12:43.145224192 to \
             2262-04-11 23:47:16.854775807"
        ))
    })
}

/// Seconds since the epoch of 1680-01-01 and of 2254-01-01 UTC. A stored
/// word counts nanoseconds since the epoch between them and continues in
/// microseconds outside, so words order as their times do
const NANOS_FROM_SECS: i64 = -9_151_488_000;
const NANOS_UNTIL_SECS: i64 = 8_962_185_600;
const NANOS_FROM: i64 = NANOS_FROM_SECS * 1_000_000_000;
const NANOS_UNTIL: i64 = NANOS_UNTIL_SECS * 1_000_000_000;

/// The word a volume stores for `t`, which its zone maps, bloom filters and
/// side index keys hold too; None when a table does not store `t`
#[inline]
pub(crate) fn timestamp_code(t: &DateTime<Utc>) -> Option<i64> {
    let secs = t.timestamp();
    // The window's last second goes the far way, which folds a leap second
    match (NANOS_FROM_SECS..NANOS_UNTIL_SECS - 1).contains(&secs) {
        true => Some(secs * 1_000_000_000 + i64::from(t.timestamp_subsec_nanos())),
        false => far_timestamp_code(t),
    }
}

#[cold]
#[inline(never)]
fn far_timestamp_code(t: &DateTime<Utc>) -> Option<i64> {
    let t = without_leap_second(*t);
    let (secs, nanos) = (t.timestamp(), i64::from(t.timestamp_subsec_nanos()));
    if (NANOS_FROM_SECS..NANOS_UNTIL_SECS).contains(&secs) {
        return Some(secs * 1_000_000_000 + nanos);
    }
    let (edge_secs, edge) = match secs < NANOS_FROM_SECS {
        true => (NANOS_FROM_SECS, NANOS_FROM),
        false => (NANOS_UNTIL_SECS, NANOS_UNTIL),
    };
    (timestamp_computable(&t) && nanos % 1_000 == 0)
        .then(|| edge + (secs - edge_secs) * 1_000_000 + nanos / 1_000)
}

/// `timestamp_code`, or the error [`timestamp_in_range`] raises
pub(crate) fn timestamp_code_checked(t: &DateTime<Utc>) -> Result<i64> {
    timestamp_code(t).ok_or_else(|| timestamp_store_error(t))
}

/// Whether the stored word `code` lies in the window, where it is the
/// nanoseconds since the epoch and arithmetic on it is exact
#[inline]
pub(crate) fn timestamp_code_is_nanos(code: i64) -> bool {
    (NANOS_FROM..NANOS_UNTIL).contains(&code)
}

/// The stored word of a time a file written before the wider range holds as
/// `nanos` since the epoch; outside the window it keeps microseconds
#[inline]
pub(crate) fn timestamp_code_of_nanos(nanos: i64) -> i64 {
    match timestamp_code_is_nanos(nanos) {
        true => nanos,
        false => far_timestamp_code_of_nanos(nanos),
    }
}

#[cold]
#[inline(never)]
fn far_timestamp_code_of_nanos(nanos: i64) -> i64 {
    let (edge_secs, edge) = match nanos < NANOS_FROM {
        true => (NANOS_FROM_SECS, NANOS_FROM),
        false => (NANOS_UNTIL_SECS, NANOS_UNTIL),
    };
    let micros = nanos.div_euclid(1_000);
    edge + (micros.div_euclid(1_000_000) - edge_secs) * 1_000_000 + micros.rem_euclid(1_000_000)
}

/// Whether a table stores the time such a file holds as `nanos`, which
/// `timestamp_code_of_nanos` then turns into its word with no digit lost
#[inline]
pub(crate) fn timestamp_nanos_fit(nanos: i64) -> bool {
    timestamp_code_is_nanos(nanos) || timestamp_fits(&DateTime::from_timestamp_nanos(nanos))
}

/// The time the stored word `code` stands for
#[inline]
pub(crate) fn timestamp_of_code(code: i64) -> DateTime<Utc> {
    // The far arm hands back registers: a time would join through the stack
    let (secs, nanos) = match (NANOS_FROM..NANOS_UNTIL).contains(&code) {
        true => (
            code.div_euclid(1_000_000_000),
            code.rem_euclid(1_000_000_000) as u32,
        ),
        false => far_timestamp_parts(code),
    };
    DateTime::from_timestamp(secs, nanos).unwrap_or_default()
}

/// The seconds since the epoch and the nanoseconds of a word outside the window
#[cold]
#[inline(never)]
fn far_timestamp_parts(code: i64) -> (i64, u32) {
    let (edge_secs, edge) = match code < NANOS_FROM {
        true => (NANOS_FROM_SECS, NANOS_FROM),
        false => (NANOS_UNTIL_SECS, NANOS_UNTIL),
    };
    let micros = code - edge;
    let nanos = micros.rem_euclid(1_000_000) as u32 * 1_000;
    (edge_secs + micros.div_euclid(1_000_000), nanos)
}

fn timestamp_store_error(t: &DateTime<Utc>) -> Error {
    Error::Type(match timestamp_computable(&without_leap_second(*t)) {
        false => format!(
            "TIMESTAMP {t} is outside the range 0000-01-01 00:00:00 to 9999-12-31 23:59:59.999999"
        ),
        true => format!(
            "TIMESTAMP {t} has digits below a microsecond, which a table stores only from \
             1680-01-01 to 2254-01-01"
        ),
    })
}

/// `YYYY-MM-DD`, alone or with ` ` or `T`, `HH:MM:SS` and up to nine
/// fraction digits, read without chrono's format parser. None for anything
/// else, out-of-range fields and a leap second included: the formats decide
fn parse_iso_fast(b: &[u8]) -> Option<NaiveDateTime> {
    let num = |range: std::ops::Range<usize>| -> Option<u32> {
        b.get(range)?.iter().try_fold(0u32, |acc, &c| {
            c.is_ascii_digit().then(|| acc * 10 + (c - b'0') as u32)
        })
    };
    if b.len() < 10 || b[4] != b'-' || b[7] != b'-' {
        return None;
    }
    let date = NaiveDate::from_ymd_opt(num(0..4)? as i32, num(5..7)?, num(8..10)?)?;
    if b.len() == 10 {
        return date.and_hms_opt(0, 0, 0);
    }
    if b.len() < 19 || !matches!(b[10], b' ' | b'T') || b[13] != b':' || b[16] != b':' {
        return None;
    }
    let (hour, minute, second) = (num(11..13)?, num(14..16)?, num(17..19)?);
    let nanos = match &b[19..] {
        [] => 0,
        [b'.', digits @ ..] if (1..=9).contains(&digits.len()) => {
            num(20..b.len())? * 10u32.pow(9 - digits.len() as u32)
        }
        _ => return None,
    };
    date.and_hms_nano_opt(hour, minute, second, nanos)
}

/// Whether `s` ends with a zone written as `Z`, or a sign and `HH`, `HHMM` or
/// `HH:MM`; chrono's `%#z` reads a lone `+HH:` too
fn zone_written(s: &str) -> bool {
    let b = s.as_bytes();
    if b.last() == Some(&b'Z') {
        return true;
    }
    // The date and the time before it are chrono's to read
    let Some(sign) = b.iter().rposition(|&c| c == b'+' || c == b'-') else {
        return false;
    };
    let digits = |part: &[u8]| part.iter().all(u8::is_ascii_digit);
    match &b[sign + 1..] {
        zone @ ([_, _] | [_, _, _, _]) => digits(zone),
        [h1, h2, b':', m1, m2] => digits(&[*h1, *h2, *m1, *m2]),
        _ => false,
    }
}

/// `parse_timestamp` through chrono's parser, one format after another.
/// Second 60 reads as the next minute plus its fraction
fn parse_timestamp_formats(s: &str) -> Result<DateTime<Utc>> {
    #[cfg(test)]
    TS_FORMAT_PARSES.with(|count| count.set(count.get() + 1));
    if four_digit_year(s) {
        for format in TIMESTAMP_FORMATS {
            // A zone the format reads is never dropped: a time without one is UTC
            if format.ends_with('z') {
                if !zone_written(s) {
                    continue;
                }
                // In UTC the zone can move the year out of the range
                if let Some(t) = DateTime::parse_from_str(s, format)
                    .ok()
                    .map(|t| without_leap_second(t.with_timezone(&Utc)))
                    .filter(timestamp_computable)
                {
                    return Ok(t);
                }
            } else if let Some(t) = NaiveDateTime::parse_from_str(s, format)
                .ok()
                .and_then(|ndt| leap_second_read(Utc.from_utc_datetime(&ndt)))
            {
                return Ok(t);
            }
        }
        for format in DATE_FORMATS {
            if let Ok(date) = NaiveDate::parse_from_str(s, format) {
                return Ok(Utc.from_utc_datetime(&date.and_time(NaiveTime::MIN)));
            }
        }
    }
    // A time of day alone is read on 1970-01-01, the same whenever it is read
    for format in TIME_FORMATS {
        if let Ok(time) = NaiveTime::parse_from_str(s, format) {
            let t = Utc.from_utc_datetime(&NaiveDate::default().and_time(time));
            return Ok(without_leap_second(t));
        }
    }
    Err(Error::parse(format!("invalid timestamp format: {}", s)))
}

/// Whether the date `s` starts with writes its year with four digits, first
/// as in `2024-03-04` or last as in `03/04/2024`
fn four_digit_year(s: &str) -> bool {
    let digits = |b: &[u8]| b.iter().all(u8::is_ascii_digit);
    let b = s.as_bytes();
    let date = s.split([' ', 'T']).next().unwrap_or(s).as_bytes();
    let year_first = b.len() > 4 && digits(&b[..4]) && matches!(b[4], b'-' | b'/');
    let year_last =
        date.len() > 5 && date[date.len() - 5] == b'/' && digits(&date[date.len() - 4..]);
    year_first || year_last
}

/// Format a float value consistently
fn format_float(v: f64) -> String {
    // Handle special cases
    if v.is_nan() {
        return "NaN".to_string();
    }
    if v.is_infinite() {
        return if v.is_sign_positive() {
            "Infinity"
        } else {
            "-Infinity"
        }
        .to_string();
    }

    let abs_v = v.abs();

    // Use scientific notation for very large or very small numbers
    if abs_v != 0.0 && !(1e-4..1e15).contains(&abs_v) {
        // Use scientific notation with up to 15 significant digits
        let s = format!("{:e}", v);
        // Clean up trailing zeros in mantissa
        if let Some(e_pos) = s.find('e') {
            let (mantissa, exp) = s.split_at(e_pos);
            let clean_mantissa = if mantissa.contains('.') {
                mantissa
                    .trim_end_matches('0')
                    .trim_end_matches('.')
                    .to_string()
            } else {
                mantissa.to_string()
            };
            return format!("{}{}", clean_mantissa, exp);
        }
        return s;
    }

    if v.fract() == 0.0 {
        // Integer-like float, format without decimal
        format!("{:.0}", v)
    } else {
        // Use standard representation for normal range
        let s = format!("{:?}", v);
        // Remove trailing zeros after decimal point
        if s.contains('.') && !s.contains('e') && !s.contains('E') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s
        }
    }
}

/// Format packed LE f32 bytes as "[1.0, 2.0, 3.0]" string
pub fn format_vector_bytes(data: &[u8]) -> String {
    let len = data.len() / 4;
    let mut s = String::with_capacity(len * 8 + 2);
    s.push('[');
    for i in 0..len {
        if i > 0 {
            s.push_str(", ");
        }
        let f = f32::from_le_bytes([
            data[i * 4],
            data[i * 4 + 1],
            data[i * 4 + 2],
            data[i * 4 + 3],
        ]);
        use std::fmt::Write;
        if f.fract() == 0.0 && f.is_finite() {
            let _ = write!(s, "{:.1}", f);
        } else {
            let _ = write!(s, "{}", f);
        }
    }
    s.push(']');
    s
}

/// Convert Extension byte data to str (for JSON and other UTF-8 extension types)
///
/// Parse a vector string in [f32, f32, ...] format
pub fn parse_vector_str(s: &str) -> Option<Vec<f32>> {
    let s = s.trim();
    let inner = s.strip_prefix('[')?.strip_suffix(']')?;
    if inner.trim().is_empty() {
        return Some(Vec::new());
    }
    let mut result = Vec::new();
    for part in inner.split(',') {
        let val: f32 = part.trim().parse().ok()?;
        result.push(val);
    }
    Some(result)
}

/// Whether NULLs sort first for a key in this direction with this written
/// NULLS FIRST or LAST: when none is written, last ascending, first descending
#[inline]
pub fn nulls_first(ascending: bool, written: Option<bool>) -> bool {
    written.unwrap_or(!ascending)
}

/// One sort key: values in the total order of `Value::cmp`, a missing or
/// NULL value placed by `nulls_first`. Every ORDER BY, MIN and MAX orders
/// values by this rule
#[inline(always)]
pub fn compare_order_key(
    a: Option<&Value>,
    b: Option<&Value>,
    ascending: bool,
    nulls_first: Option<bool>,
) -> Ordering {
    let a = a.filter(|v| !v.is_null());
    let b = b.filter(|v| !v.is_null());
    match (a, b) {
        (Some(a), Some(b)) => {
            let cmp = a.cmp(b);
            if ascending {
                cmp
            } else {
                cmp.reverse()
            }
        }
        (None, None) => Ordering::Equal,
        (None, Some(_)) | (Some(_), None) => {
            if a.is_none() == self::nulls_first(ascending, nulls_first) {
                Ordering::Less
            } else {
                Ordering::Greater
            }
        }
    }
}

/// An order word of a signed number: the sign bit flipped, so unsigned
/// order is signed order
#[inline(always)]
fn signed_word(i: i64) -> u64 {
    i as u64 ^ (1 << 63)
}

/// An order word of a FLOAT among FLOATs alone, equal only where `cmp` is:
/// IEEE bits with the sign handled, -0.0 taken as 0.0, every NaN on top
pub(crate) fn float_word(f: f64) -> u64 {
    if f.is_nan() {
        return u64::MAX;
    }
    let bits = (f + 0.0).to_bits();
    if bits >> 63 == 1 {
        !bits
    } else {
        bits | 1 << 63
    }
}

/// Microseconds of `t`, a leap second's held at the last of its minute's
/// second: chrono keeps one as more than a second of nanoseconds, which
/// sorts before the next minute
#[inline(always)]
fn timestamp_word(t: &DateTime<Utc>) -> i64 {
    let nanos = t.timestamp_subsec_nanos().min(999_999_999);
    t.timestamp()
        .saturating_mul(1_000_000)
        .saturating_add(i64::from(nanos / 1_000))
}

/// The first eight bytes of `bytes` as a big-endian word, zero-padded. A
/// shorter tail is read in overlapping pieces, which agree where they meet
#[inline(always)]
fn text_word(bytes: &[u8]) -> u64 {
    let len = bytes.len();
    if let Some(word) = bytes.first_chunk::<8>() {
        return u64::from_be_bytes(*word);
    }
    if let (Some(head), Some(tail)) = (bytes.first_chunk::<4>(), bytes.last_chunk::<4>()) {
        let head = u64::from(u32::from_be_bytes(*head)) << 32;
        return head | u64::from(u32::from_be_bytes(*tail)) << (64 - 8 * len);
    }
    match bytes {
        [] => 0,
        [first, ..] => {
            let (mid, last) = (bytes[len / 2], bytes[len - 1]);
            u64::from(*first) << 56
                | u64::from(mid) << (56 - 8 * (len / 2))
                | u64::from(last) << (56 - 8 * (len - 1))
        }
    }
}

/// Compare two floats with proper NaN handling
pub(crate) fn compare_floats(a: f64, b: f64) -> Ordering {
    // Handle NaN: treat as greater than all other values for consistency
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => a.partial_cmp(&b).unwrap_or(Ordering::Equal),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::{Datelike, Timelike};

    // =========================================================================
    // Size verification tests
    // =========================================================================

    #[test]
    fn test_value_size() {
        use std::mem::size_of;

        // Value must be exactly 16 bytes for memory efficiency
        assert_eq!(
            size_of::<Value>(),
            16,
            "Value should be 16 bytes, got {}",
            size_of::<Value>()
        );

        // Option<Value> should also be 16 bytes due to niche optimization
        assert_eq!(
            size_of::<Option<Value>>(),
            16,
            "Option<Value> should be 16 bytes (niche optimization), got {}",
            size_of::<Option<Value>>()
        );
    }

    #[test]
    fn equal_values_stored_otherwise_are_not_stored_identical() {
        let pairs = [
            (Value::Integer(1), Value::Float(1.0)),
            (Value::Float(0.0), Value::Float(-0.0)),
            (Value::text("{}"), Value::json("{}")),
            (Value::null(DataType::Integer), Value::null(DataType::Text)),
        ];
        for (a, b) in pairs {
            assert!(!a.stored_identical(&b), "{a:?} {b:?}");
            assert!(!b.stored_identical(&a), "{b:?} {a:?}");
        }
        for value in [Value::Integer(1), Value::Float(-0.0), Value::json("{}")] {
            assert!(value.stored_identical(&value.clone()), "{value:?}");
        }
    }

    // =========================================================================
    // Constructor tests
    // =========================================================================

    #[test]
    fn a_fast_timestamp_parse_answers_as_the_formats() {
        let mut fast = 0;
        for s in [
            "2024-01-02 03:04:05",
            "2024-01-02T03:04:05",
            "2024-01-02",
            "2024-02-29",
            "2024-02-29 23:59:59",
            "0000-01-01 00:00:00",
            "9999-12-31 23:59:59.999999999",
            "2024-01-02 03:04:05.5",
            "2024-01-02 03:04:05.123456",
            "2024-01-02T03:04:05.000000001",
            "2024-01-02 03:04:05.1234567890",
            "2024-01-02 03:04:05.",
            "2024-01-02 03:04:60",
            "2024-01-02 24:00:00",
            "2024-01-02 23:60:00",
            "2023-02-29",
            "2024-13-01",
            "2024-00-10",
            "2024-04-31 00:00:00",
            "2024-1-02",
            "2024-01-02 3:04:05",
            "2024-01-02 03:04",
            "2024-01-02T03:04:05Z",
            "2024-01-02T03:04:05+02:00",
            "2024-01-02 03:04:05 ",
            "2024/01/02 03:04:05",
            "+202-01-02",
            "20a4-01-02",
        ] {
            let Some(got) = parse_iso_fast(s.trim().as_bytes()) else {
                continue;
            };
            fast += 1;
            assert_eq!(
                Ok(Utc.from_utc_datetime(&got)),
                parse_timestamp_formats(s.trim()),
                "{s}"
            );
        }
        assert_eq!(fast, 11, "the common forms take the fast parse");
    }

    #[test]
    fn a_common_timestamp_text_skips_the_format_parser() {
        let before = TS_FORMAT_PARSES.with(|count| count.get());
        for s in [
            "2024-01-02 03:04:05",
            "2024-01-02T03:04:05.25",
            "2024-01-02",
        ] {
            parse_timestamp(s).unwrap();
        }
        assert_eq!(TS_FORMAT_PARSES.with(|count| count.get()), before);
        parse_timestamp("2024-01-02T03:04:05Z").unwrap();
        assert_eq!(TS_FORMAT_PARSES.with(|count| count.get()), before + 1);
    }

    #[test]
    fn a_stored_word_is_nanoseconds_in_the_window_and_microseconds_outside() {
        let at = |y, mo, d, h, mi, s, nanos| {
            NaiveDate::from_ymd_opt(y, mo, d)
                .unwrap()
                .and_hms_nano_opt(h, mi, s, nanos)
                .unwrap()
                .and_utc()
        };
        assert_eq!(at(1680, 1, 1, 0, 0, 0, 0).timestamp(), NANOS_FROM_SECS);
        assert_eq!(at(2254, 1, 1, 0, 0, 0, 0).timestamp(), NANOS_UNTIL_SECS);
        for t in [
            at(1680, 1, 1, 0, 0, 0, 0),
            at(1970, 1, 1, 0, 0, 0, 1),
            at(2024, 5, 6, 7, 8, 9, 123_456_789),
            at(2253, 12, 31, 23, 59, 59, 999_999_999),
        ] {
            assert_eq!(timestamp_code(&t), t.timestamp_nanos_opt(), "{t}");
        }
        let stored = [
            at(0, 1, 1, 0, 0, 0, 0),
            at(1453, 5, 29, 10, 0, 0, 123_456_000),
            at(1677, 9, 21, 0, 12, 43, 145_224_000),
            at(1679, 12, 31, 23, 59, 59, 999_999_000),
            at(1680, 1, 1, 0, 0, 0, 0),
            at(1680, 1, 1, 0, 0, 0, 1),
            at(2253, 12, 31, 23, 59, 59, 999_999_999),
            at(2254, 1, 1, 0, 0, 0, 0),
            at(2254, 1, 1, 0, 0, 0, 1_000),
            at(2262, 4, 11, 23, 47, 16, 854_775_000),
            at(9999, 12, 31, 23, 59, 59, 999_999_000),
        ];
        let codes: Vec<i64> = stored
            .iter()
            .map(|t| timestamp_code(t).unwrap_or_else(|| panic!("{t} has no word")))
            .collect();
        assert!(codes.windows(2).all(|pair| pair[0] < pair[1]), "{codes:?}");
        for (t, code) in stored.iter().zip(&codes) {
            assert_eq!(timestamp_of_code(*code), *t);
            assert!(timestamp_fits(t), "{t}");
        }
        for t in [
            at(1453, 5, 29, 10, 0, 0, 1),
            at(1679, 12, 31, 23, 59, 59, 999_999_999),
            at(2254, 1, 1, 0, 0, 0, 1),
            at(9999, 12, 31, 23, 59, 59, 999_999_999),
            at(10000, 1, 1, 0, 0, 0, 0),
            at(-1, 12, 31, 23, 59, 59, 0),
        ] {
            assert_eq!(timestamp_code(&t), None, "{t}");
            assert!(!timestamp_fits(&t), "{t}");
        }
        for (leap, next) in [
            (
                at(2016, 12, 31, 23, 59, 59, 1_500_000_000),
                at(2017, 1, 1, 0, 0, 0, 500_000_000),
            ),
            (
                at(2253, 12, 31, 23, 59, 59, 1_500_000_000),
                at(2254, 1, 1, 0, 0, 0, 500_000_000),
            ),
        ] {
            assert_eq!(timestamp_code(&leap), timestamp_code(&next), "{leap}");
        }
    }

    /// Second 59 with `nanos` of 1,000,000,000 or more is a leap second
    fn utc_at(date: (i32, u32, u32), time: (u32, u32, u32), nanos: u32) -> DateTime<Utc> {
        NaiveDate::from_ymd_opt(date.0, date.1, date.2)
            .unwrap()
            .and_hms_nano_opt(time.0, time.1, time.2, nanos)
            .unwrap()
            .and_utc()
    }

    #[test]
    fn a_time_fits_exactly_when_it_has_a_stored_word() {
        let last = (23, 59, 59);
        for (date, time, nanos, fits) in [
            ((1679, 12, 31), last, 999_999_999, false),
            ((1679, 12, 31), last, 1_000_000_001, true),
            ((1680, 1, 1), (0, 0, 0), 1, true),
            ((2016, 12, 31), last, 1_500_000_000, true),
            ((2253, 12, 31), last, 999_999_999, true),
            ((2253, 12, 31), last, 1_000_000_000, true),
            ((2253, 12, 31), last, 1_000_001_000, true),
            ((2253, 12, 31), last, 1_000_000_001, false),
            ((2254, 1, 1), (0, 0, 0), 1, false),
            ((9999, 12, 31), last, 999_999_000, true),
            ((9999, 12, 31), last, 1_000_000_000, false),
        ] {
            let t = utc_at(date, time, nanos);
            assert_eq!(timestamp_fits(&t), fits, "{t}");
            assert_eq!(timestamp_code(&t).is_some(), fits, "{t}");
        }
    }

    #[test]
    fn an_older_files_nanoseconds_fit_when_their_word_loses_no_digit() {
        for (t, fits) in [
            (utc_at((2262, 4, 11), (23, 47, 16), 854_775_807), false),
            (utc_at((2262, 4, 11), (23, 47, 16), 854_775_000), true),
            (utc_at((1677, 9, 21), (0, 12, 43), 145_224_192), false),
            (utc_at((1677, 9, 21), (0, 12, 43), 145_225_000), true),
            (utc_at((2254, 1, 1), (0, 0, 0), 1), false),
            (utc_at((2253, 12, 31), (23, 59, 59), 999_999_999), true),
            (utc_at((2024, 5, 6), (7, 8, 9), 123_456_789), true),
        ] {
            let nanos = t.timestamp_nanos_opt().unwrap();
            assert_eq!(timestamp_nanos_fit(nanos), fits, "{t}");
            if fits {
                assert_eq!(timestamp_of_code(timestamp_code_of_nanos(nanos)), t);
            }
        }
    }

    #[test]
    fn test_constructors() {
        assert!(Value::null(DataType::Integer).is_null());
        assert_eq!(Value::integer(42).as_int64(), Some(42));
        assert_eq!(Value::float(3.5).as_float64(), Some(3.5));
        assert_eq!(Value::text("hello").as_str(), Some("hello"));
        assert_eq!(Value::boolean(true).as_boolean(), Some(true));
        assert!(Value::json(r#"{"key": "value"}"#).as_json().is_some());
    }

    #[test]
    fn test_from_implementations() {
        let v: Value = 42i64.into();
        assert_eq!(v.as_int64(), Some(42));

        let v: Value = 3.5f64.into();
        assert_eq!(v.as_float64(), Some(3.5));

        let v: Value = "hello".into();
        assert_eq!(v.as_str(), Some("hello"));

        let v: Value = true.into();
        assert_eq!(v.as_boolean(), Some(true));

        let v: Value = Option::<i64>::None.into();
        assert!(v.is_null());

        let v: Value = Some(42i64).into();
        assert_eq!(v.as_int64(), Some(42));
    }

    // =========================================================================
    // Type accessor tests
    // =========================================================================

    #[test]
    fn test_data_type() {
        assert_eq!(
            Value::null(DataType::Integer).data_type(),
            DataType::Integer
        );
        assert_eq!(Value::integer(42).data_type(), DataType::Integer);
        assert_eq!(Value::float(3.5).data_type(), DataType::Float);
        assert_eq!(Value::text("hello").data_type(), DataType::Text);
        assert_eq!(Value::boolean(true).data_type(), DataType::Boolean);
        assert_eq!(
            Value::Timestamp(Utc::now()).data_type(),
            DataType::Timestamp
        );
        assert_eq!(Value::json("{}").data_type(), DataType::Json);
    }

    // =========================================================================
    // AsXxx conversion tests
    // =========================================================================

    #[test]
    fn test_as_int64() {
        // Direct integer
        assert_eq!(Value::integer(42).as_int64(), Some(42));

        // Float to integer (truncates)
        assert_eq!(Value::float(3.7).as_int64(), Some(3));
        assert_eq!(Value::float(-3.7).as_int64(), Some(-3));

        // String to integer
        assert_eq!(Value::text("42").as_int64(), Some(42));
        assert_eq!(Value::text("-42").as_int64(), Some(-42));
        assert_eq!(Value::text("3.7").as_int64(), Some(3)); // Parse as float, convert

        // Boolean to integer
        assert_eq!(Value::boolean(true).as_int64(), Some(1));
        assert_eq!(Value::boolean(false).as_int64(), Some(0));

        // NULL returns None
        assert_eq!(Value::null(DataType::Integer).as_int64(), None);

        // Invalid string
        assert_eq!(Value::text("not a number").as_int64(), None);
    }

    #[test]
    fn test_as_float64() {
        // Direct float
        assert_eq!(Value::float(3.5).as_float64(), Some(3.5));

        // Integer to float
        assert_eq!(Value::integer(42).as_float64(), Some(42.0));

        // String to float
        assert_eq!(Value::text("3.5").as_float64(), Some(3.5));

        // Boolean to float
        assert_eq!(Value::boolean(true).as_float64(), Some(1.0));
        assert_eq!(Value::boolean(false).as_float64(), Some(0.0));

        // NULL returns None
        assert_eq!(Value::null(DataType::Float).as_float64(), None);
    }

    #[test]
    fn test_as_boolean() {
        // Direct boolean
        assert_eq!(Value::boolean(true).as_boolean(), Some(true));
        assert_eq!(Value::boolean(false).as_boolean(), Some(false));

        // Integer to boolean
        assert_eq!(Value::integer(1).as_boolean(), Some(true));
        assert_eq!(Value::integer(0).as_boolean(), Some(false));
        assert_eq!(Value::integer(-1).as_boolean(), Some(true));

        // Float to boolean
        assert_eq!(Value::float(1.0).as_boolean(), Some(true));
        assert_eq!(Value::float(0.0).as_boolean(), Some(false));

        // String to boolean (various string values)
        assert_eq!(Value::text("true").as_boolean(), Some(true));
        assert_eq!(Value::text("TRUE").as_boolean(), Some(true));
        assert_eq!(Value::text("t").as_boolean(), Some(true));
        assert_eq!(Value::text("yes").as_boolean(), Some(true));
        assert_eq!(Value::text("y").as_boolean(), Some(true));
        assert_eq!(Value::text("1").as_boolean(), Some(true));
        assert_eq!(Value::text("false").as_boolean(), Some(false));
        assert_eq!(Value::text("FALSE").as_boolean(), Some(false));
        assert_eq!(Value::text("f").as_boolean(), Some(false));
        assert_eq!(Value::text("no").as_boolean(), Some(false));
        assert_eq!(Value::text("n").as_boolean(), Some(false));
        assert_eq!(Value::text("0").as_boolean(), Some(false));
        assert_eq!(Value::text("").as_boolean(), Some(false));

        // Numeric strings
        assert_eq!(Value::text("42").as_boolean(), Some(true));
        assert_eq!(Value::text("0.0").as_boolean(), Some(false));
    }

    #[test]
    fn test_as_string() {
        // Direct string
        assert_eq!(Value::text("hello").as_string(), Some("hello".to_string()));

        // Integer to string
        assert_eq!(Value::integer(42).as_string(), Some("42".to_string()));

        // Float to string
        assert_eq!(Value::float(3.5).as_string(), Some("3.5".to_string()));

        // Boolean to string
        assert_eq!(Value::boolean(true).as_string(), Some("true".to_string()));
        assert_eq!(Value::boolean(false).as_string(), Some("false".to_string()));

        // NULL returns None
        assert_eq!(Value::null(DataType::Text).as_string(), None);
    }

    // =========================================================================
    // Equality tests
    // =========================================================================

    #[test]
    fn test_equality() {
        // Same type equality
        assert_eq!(Value::integer(42), Value::integer(42));
        assert_ne!(Value::integer(42), Value::integer(43));

        assert_eq!(Value::float(3.5), Value::float(3.5));
        assert_ne!(Value::float(3.5), Value::float(3.15));

        assert_eq!(Value::text("hello"), Value::text("hello"));
        assert_ne!(Value::text("hello"), Value::text("world"));

        assert_eq!(Value::boolean(true), Value::boolean(true));
        assert_ne!(Value::boolean(true), Value::boolean(false));

        // NULL equality
        assert_eq!(Value::null(DataType::Integer), Value::null(DataType::Float));
        assert_ne!(Value::null(DataType::Integer), Value::integer(0));

        // Cross-type numeric comparison: Integer and Float with same value ARE equal
        // This is important for queries like WHERE id = 5.0 or WHERE price = 100
        assert_eq!(Value::integer(1), Value::float(1.0));
        assert_eq!(Value::integer(5), Value::float(5.0));
        assert_ne!(Value::integer(1), Value::float(1.5)); // Different values are not equal

        // Different non-numeric types are not equal
        assert_ne!(Value::text("1"), Value::integer(1));
    }

    #[test]
    fn test_float_nan_equality() {
        // NaN handling: NaN == NaN in our implementation (for consistency)
        let nan = Value::float(f64::NAN);
        assert_eq!(nan, nan.clone());
    }

    // =========================================================================
    // Comparison tests
    // =========================================================================

    #[test]
    fn test_compare_integers() {
        assert_eq!(
            Value::integer(1).compare(&Value::integer(2)).unwrap(),
            Ordering::Less
        );
        assert_eq!(
            Value::integer(2).compare(&Value::integer(2)).unwrap(),
            Ordering::Equal
        );
        assert_eq!(
            Value::integer(3).compare(&Value::integer(2)).unwrap(),
            Ordering::Greater
        );
    }

    #[test]
    fn test_compare_floats() {
        assert_eq!(
            Value::float(1.0).compare(&Value::float(2.0)).unwrap(),
            Ordering::Less
        );
        assert_eq!(
            Value::float(2.0).compare(&Value::float(2.0)).unwrap(),
            Ordering::Equal
        );
        assert_eq!(
            Value::float(3.0).compare(&Value::float(2.0)).unwrap(),
            Ordering::Greater
        );
    }

    #[test]
    fn test_compare_cross_type_numeric() {
        // Integer vs Float comparison
        assert_eq!(
            Value::integer(1).compare(&Value::float(2.0)).unwrap(),
            Ordering::Less
        );
        assert_eq!(
            Value::integer(2).compare(&Value::float(2.0)).unwrap(),
            Ordering::Equal
        );
        assert_eq!(
            Value::float(3.0).compare(&Value::integer(2)).unwrap(),
            Ordering::Greater
        );
    }

    #[test]
    fn test_compare_strings() {
        assert_eq!(
            Value::text("a").compare(&Value::text("b")).unwrap(),
            Ordering::Less
        );
        assert_eq!(
            Value::text("b").compare(&Value::text("b")).unwrap(),
            Ordering::Equal
        );
        assert_eq!(
            Value::text("c").compare(&Value::text("b")).unwrap(),
            Ordering::Greater
        );
    }

    #[test]
    fn test_compare_null() {
        // NULL comparisons
        assert_eq!(
            Value::null(DataType::Integer)
                .compare(&Value::null(DataType::Float))
                .unwrap(),
            Ordering::Equal
        );

        // NULL vs non-NULL should error
        assert!(Value::null(DataType::Integer)
            .compare(&Value::integer(0))
            .is_err());
        assert!(Value::integer(0)
            .compare(&Value::null(DataType::Integer))
            .is_err());
    }

    #[test]
    fn test_compare_json_error() {
        // JSON comparison only allows equality
        let j1 = Value::json(r#"{"a": 1}"#);
        let j2 = Value::json(r#"{"b": 2}"#);
        assert!(j1.compare(&j2).is_err());

        // Same JSON values are equal
        let j3 = Value::json(r#"{"a": 1}"#);
        assert_eq!(j1.compare(&j3).unwrap(), Ordering::Equal);
    }

    // =========================================================================
    // Timestamp parsing tests
    // =========================================================================

    #[test]
    fn test_parse_timestamp() {
        // RFC3339
        let ts = parse_timestamp("2024-01-15T10:30:00Z").unwrap();
        assert_eq!(ts.year(), 2024);
        assert_eq!(ts.month(), 1);
        assert_eq!(ts.day(), 15);
        assert_eq!(ts.hour(), 10);
        assert_eq!(ts.minute(), 30);

        // SQL format
        let ts = parse_timestamp("2024-01-15 10:30:00").unwrap();
        assert_eq!(ts.year(), 2024);

        // Date only
        let ts = parse_timestamp("2024-01-15").unwrap();
        assert_eq!(ts.year(), 2024);
        assert_eq!(ts.hour(), 0);

        // Invalid format
        assert!(parse_timestamp("not a date").is_err());
    }

    #[test]
    fn a_text_reads_as_one_timestamp_whenever_it_is_read() {
        let at = |text: &str| parse_timestamp(text).ok().map(|ts| ts.to_rfc3339());
        for (text, want) in [
            ("12:00:00", "1970-01-01T12:00:00+00:00"),
            (" 12:00 ", "1970-01-01T12:00:00+00:00"),
            ("12:00:00.5", "1970-01-01T12:00:00.500+00:00"),
            ("2024-03-04", "2024-03-04T00:00:00+00:00"),
            ("2024/03/04", "2024-03-04T00:00:00+00:00"),
            ("03/04/2024", "2024-03-04T00:00:00+00:00"),
            ("15/05/2023", "2023-05-15T00:00:00+00:00"),
            ("2024/03/04 05:06:07", "2024-03-04T05:06:07+00:00"),
            ("0024-03-04", "0024-03-04T00:00:00+00:00"),
        ] {
            assert_eq!(at(text).as_deref(), Some(want), "{text:?}");
        }
        for text in [
            "24-03-04",
            "24/03/04",
            "3/4/24",
            "not a date",
            "24-03-04 05:06:07",
        ] {
            assert_eq!(at(text), None, "{text:?} writes no four digit year");
        }
    }

    #[test]
    fn a_zone_after_the_time_reads_in_either_form() {
        let at = |text: &str| parse_timestamp(text).ok().map(|ts| ts.to_rfc3339());
        for (text, want) in [
            ("2024-01-10 00:00:00+00:00", "2024-01-10T00:00:00+00:00"),
            ("2024-01-10 03:00:00+03:00", "2024-01-10T00:00:00+00:00"),
            ("2024-01-10 03:00:00+0300", "2024-01-10T00:00:00+00:00"),
            ("2024-01-09 19:00:00-05", "2024-01-10T00:00:00+00:00"),
            ("2024-01-10 00:00:00Z", "2024-01-10T00:00:00+00:00"),
            ("2024-01-10 00:00:00 +00:00", "2024-01-10T00:00:00+00:00"),
            (
                "2024-01-10 00:00:00.25-05:30",
                "2024-01-10T05:30:00.250+00:00",
            ),
            ("2024-01-10T00:00:00-05", "2024-01-10T05:00:00+00:00"),
            ("2024-01-10T00:00:00.5Z", "2024-01-10T00:00:00.500+00:00"),
            ("2024-01-10T00:00:00+00:00", "2024-01-10T00:00:00+00:00"),
            ("2024-01-10T3:00:00+03:00", "2024-01-10T00:00:00+00:00"),
            ("2024-01-10 3:00:00+03", "2024-01-10T00:00:00+00:00"),
            ("2024-01-10T3:00:00Z", "2024-01-10T03:00:00+00:00"),
        ] {
            assert_eq!(at(text).as_deref(), Some(want), "{text:?}");
        }
        for text in [
            "2024-01-10 00:00:00 UTC",
            "2024-01-10 00:00:00+5",
            "2024-01-10 00:00:00+25:00",
            "2024-01-10T03:00:00+03:",
            "2024-01-10 03:00:00+03:",
            "2024-01-10 03:00:00+3:00",
            "2024-01-10 03:00:00+03:0",
            "2024-01-10 03:00:00+030",
            "2024-01-10 03:00:00+03:00:00",
            "2024-01-10 03:00:00 + 03:00",
            "2024-01-10 03:00:00z",
        ] {
            assert_eq!(at(text), None, "{text:?}");
        }
    }

    // =========================================================================
    // Display tests
    // =========================================================================

    #[test]
    fn test_display() {
        assert_eq!(Value::null(DataType::Integer).to_string(), "NULL");
        assert_eq!(Value::integer(42).to_string(), "42");
        assert_eq!(Value::float(3.5).to_string(), "3.5");
        assert_eq!(Value::text("hello").to_string(), "hello");
        assert_eq!(Value::boolean(true).to_string(), "true");
        assert_eq!(Value::boolean(false).to_string(), "false");
    }

    // =========================================================================
    // Hash tests
    // =========================================================================

    #[test]
    fn test_hash() {
        use crate::common::KeySet;

        let mut set = KeySet::default();
        set.insert(Value::integer(42));
        set.insert(Value::integer(42)); // Duplicate
        set.insert(Value::integer(43));

        assert_eq!(set.len(), 2);
        assert!(set.contains(&Value::integer(42)));
        assert!(set.contains(&Value::integer(43)));
    }

    #[test]
    fn test_hash_integer_float_consistency() {
        use std::hash::{DefaultHasher, Hash, Hasher};

        fn hash_value(v: &Value) -> u64 {
            let mut hasher = DefaultHasher::new();
            v.hash(&mut hasher);
            hasher.finish()
        }

        // Basic case: Integer(5) and Float(5.0) must hash the same
        assert_eq!(
            hash_value(&Value::integer(5)),
            hash_value(&Value::float(5.0))
        );
        assert_eq!(
            hash_value(&Value::integer(-100)),
            hash_value(&Value::float(-100.0))
        );
        assert_eq!(
            hash_value(&Value::integer(0)),
            hash_value(&Value::float(0.0))
        );
        assert_eq!(
            hash_value(&Value::integer(0)),
            hash_value(&Value::float(-0.0))
        );

        // Fractional floats should NOT hash the same as any integer
        assert_ne!(
            hash_value(&Value::float(5.5)),
            hash_value(&Value::integer(5))
        );
        assert_ne!(
            hash_value(&Value::float(5.5)),
            hash_value(&Value::integer(6))
        );

        // Large integers within safe range
        let safe_max = (1_i64 << 53) - 1; // 9007199254740991
        assert_eq!(
            hash_value(&Value::integer(safe_max)),
            hash_value(&Value::float(safe_max as f64))
        );
        assert_eq!(
            hash_value(&Value::integer(-safe_max)),
            hash_value(&Value::float(-safe_max as f64))
        );

        // Boundary case: 2^53 (outside safe range, uses f64.to_bits())
        let boundary = 1_i64 << 53; // 9007199254740992
        assert_eq!(
            hash_value(&Value::integer(boundary)),
            hash_value(&Value::float(boundary as f64))
        );

        // Large integers that round to same f64 should hash same as that f64
        // 2^53 + 1 rounds to 2^53 in f64
        let large = boundary + 1; // 9007199254740993
        let large_as_f64 = large as f64; // rounds to 9007199254740992.0
        assert_eq!(
            hash_value(&Value::integer(large)),
            hash_value(&Value::float(large_as_f64))
        );
    }

    #[test]
    fn an_integer_value_hashes_as_its_integer() {
        use std::hash::BuildHasher;
        let state = crate::common::KeyState::default();
        for v in [0, 1, -1, 1 << 40, (1 << 53) - 1, -((1 << 53) - 1)] {
            assert_eq!(
                state.hash_one(Value::integer(v)),
                state.hash_one(v),
                "{v}: the hasher mixes, the value only writes its word"
            );
            assert_eq!(state.hash_one(Value::float(v as f64)), state.hash_one(v));
        }
    }

    #[test]
    fn test_hash_in_hashmap() {
        use crate::common::KeyMap;

        // Test that Integer and Float can be used as equivalent keys
        let mut map = KeyMap::default();
        map.insert(Value::integer(42), "int");

        // Looking up with Float(42.0) should find the Integer(42) entry
        assert_eq!(map.get(&Value::float(42.0)), Some(&"int"));

        // Inserting Float(42.0) should overwrite Integer(42)
        map.insert(Value::float(42.0), "float");
        assert_eq!(map.len(), 1);
        assert_eq!(map.get(&Value::integer(42)), Some(&"float"));
    }

    #[test]
    fn test_hash_nan_consistency() {
        use std::hash::{DefaultHasher, Hash, Hasher};

        fn hash_value(v: &Value) -> u64 {
            let mut hasher = DefaultHasher::new();
            v.hash(&mut hasher);
            hasher.finish()
        }

        // All NaN values must hash the same (they're equal in PartialEq)
        let nan1 = Value::float(f64::NAN);
        // Use a different NaN representation (quiet vs signaling doesn't matter for hash equality)
        let nan2 = Value::float(f64::from_bits(0x7ff8000000000001)); // Another NaN bit pattern
        let nan3 = Value::float(f64::INFINITY - f64::INFINITY);

        assert_eq!(hash_value(&nan1), hash_value(&nan2));
        assert_eq!(hash_value(&nan2), hash_value(&nan3));

        // Verify they're equal in PartialEq
        assert_eq!(nan1, nan2);
        assert_eq!(nan2, nan3);
    }

    #[test]
    fn lossless_float_key_boundaries() {
        // Exact conversions pass
        assert_eq!(lossless_float_key(5.0), Some(5));
        assert_eq!(lossless_float_key(-5.0), Some(-5));
        assert_eq!(lossless_float_key(0.0), Some(0));
        // i64::MIN is exactly representable as f64
        assert_eq!(
            lossless_float_key(-9_223_372_036_854_775_808.0),
            Some(i64::MIN)
        );
        // Fractional values reject
        assert_eq!(lossless_float_key(5.5), None);
        assert_eq!(lossless_float_key(-0.5), None);
        // 2^63 saturates to i64::MAX under `as i64` and i64::MAX rounds
        // back to 2^63, so a naive round-trip check passes; the range
        // check must reject it
        assert_eq!(lossless_float_key(9_223_372_036_854_775_808.0), None);
        assert_eq!(lossless_float_key(1e19), None);
        assert_eq!(lossless_float_key(-1e19), None);
        // Non-finite rejects
        assert_eq!(lossless_float_key(f64::NAN), None);
        assert_eq!(lossless_float_key(f64::INFINITY), None);
        assert_eq!(lossless_float_key(f64::NEG_INFINITY), None);
    }

    #[test]
    fn cmp_i64_f64_is_exact_at_extremes() {
        use std::cmp::Ordering::*;
        // In-range basics
        assert_eq!(cmp_i64_f64(5, 5.0), Some(Equal));
        assert_eq!(cmp_i64_f64(5, 5.5), Some(Less));
        assert_eq!(cmp_i64_f64(-5, -5.5), Some(Greater));
        // i64::MAX as f64 rounds to 2^63; the naive cast comparison calls
        // them equal, the exact comparison must not
        assert_eq!(
            cmp_i64_f64(i64::MAX, 9_223_372_036_854_775_808.0),
            Some(Less)
        );
        assert_eq!(
            cmp_i64_f64(i64::MAX, 9_223_372_036_854_774_784.0),
            Some(Greater)
        );
        assert_eq!(
            cmp_i64_f64(i64::MIN, -9_223_372_036_854_775_808.0),
            Some(Equal)
        );
        // Out-of-range floats
        assert_eq!(cmp_i64_f64(i64::MAX, 1e19), Some(Less));
        assert_eq!(cmp_i64_f64(i64::MIN, -1e19), Some(Greater));
        assert_eq!(cmp_i64_f64(0, f64::INFINITY), Some(Less));
        assert_eq!(cmp_i64_f64(0, f64::NEG_INFINITY), Some(Greater));
        assert_eq!(cmp_i64_f64(0, f64::NAN), None);
        // PartialEq consequences
        assert_ne!(
            Value::Integer(i64::MAX),
            Value::Float(9_223_372_036_854_775_808.0)
        );
        assert_eq!(Value::Integer(5), Value::Float(5.0));

        // Eq/Ord/PartialOrd must agree at the extremes: a BTree index
        // merges keys that Ord calls Equal
        let i = Value::Integer(i64::MAX);
        let f = Value::Float(9_223_372_036_854_775_808.0);
        assert_eq!(i.cmp(&f), Less);
        assert_eq!(f.cmp(&i), Greater);
        assert_eq!(i.partial_cmp(&f), Some(Less));
        assert_eq!(Value::Integer(5).cmp(&Value::Float(5.0)), Equal);
        assert_eq!(
            Value::Integer(i64::MIN).cmp(&Value::Float(-9_223_372_036_854_775_808.0)),
            Equal
        );
        // NaN ordering: NaN last, both directions consistent
        assert_eq!(Value::Integer(0).cmp(&Value::Float(f64::NAN)), Less);
        assert_eq!(Value::Float(f64::NAN).cmp(&Value::Integer(0)), Greater);
    }

    #[test]
    fn a_text_word_is_its_first_eight_bytes_zero_padded() {
        let bytes: Vec<u8> = (1..=12u8).map(|b| b.wrapping_mul(37) | 1).collect();
        for len in 0..=bytes.len() {
            let mut padded = [0u8; 8];
            let n = len.min(8);
            padded[..n].copy_from_slice(&bytes[..n]);
            assert_eq!(
                text_word(&bytes[..len]),
                u64::from_be_bytes(padded),
                "{len} bytes"
            );
        }
    }

    #[test]
    fn an_order_word_never_contradicts_cmp_within_a_rank() {
        let ts = |secs: i64, nanos: u32| {
            Value::Timestamp(DateTime::from_timestamp(secs, nanos).unwrap_or_default())
        };
        let mut pool = vec![
            Value::Null(DataType::Null),
            Value::Null(DataType::Integer),
            Value::Boolean(false),
            Value::Boolean(true),
            ts(i64::MIN / 1_000_000_000, 0),
            ts(-1, 999_999_999),
            ts(0, 0),
            ts(0, 1),
            ts(0, 999),
            ts(0, 1_000),
            ts(1_700_000_000, 5),
            ts(8_000_000_000_000, 0),
            // 2016-12-31 23:59:59.999999999, the leap second 23:59:60.5, then
            // 2017-01-01 00:00:00 and 00:00:01
            ts(1_483_228_799, 999_999_999),
            ts(1_483_228_799, 1_500_000_000),
            ts(1_483_228_800, 0),
            ts(1_483_228_801, 0),
            Value::Extension(CompactArc::from(&[7u8, 1, 2][..])),
            Value::Extension(CompactArc::from(&[7u8, 1, 3][..])),
        ];
        for i in [
            i64::MIN,
            i64::MIN + 1,
            -1_000,
            -2,
            -1,
            0,
            1,
            2,
            1_000,
            i64::MAX - 1,
            i64::MAX,
        ] {
            pool.push(Value::Integer(i));
        }
        for f in [
            f64::NEG_INFINITY,
            -1e300,
            -9_223_372_036_854_777_856.0,
            -2.5,
            -1.0,
            -0.75,
            -0.5,
            -0.0,
            0.0,
            0.25,
            0.5,
            0.62,
            1.0,
            1.5,
            999.999,
            4_503_599_627_370_495.5,
            9_223_372_036_854_775_808.0,
            1e300,
            f64::INFINITY,
            f64::NAN,
        ] {
            pool.push(Value::Float(f));
        }
        for s in [
            "",
            "\0",
            "a",
            "a\0",
            "a\0\0\0\0\0\0\0x",
            "ab",
            "abcdefgh",
            "abcdefgh\0",
            "abcdefghi",
            "abcdefgi",
            "b",
            "row-0000000000000000000000000000000001",
            "row-0000000000000000000000000000000002",
            "row-0000000000000000000000000000000010",
            "row-00000000000000000000000000000000",
            "row-1",
            "\u{7f}",
            "\u{80}",
            "\u{ffff}",
        ] {
            pool.push(Value::text(s));
        }
        let shares = |a: &Value, b: &Value, skip: usize| match (a, b) {
            (Value::Text(x), Value::Text(y)) => {
                let (x, y) = (x.as_str().as_bytes(), y.as_str().as_bytes());
                x.len() >= skip && y.len() >= skip && x[..skip] == y[..skip]
            }
            _ => skip == 0,
        };
        for skip in [0, 1, 4, 8, 20, 36] {
            for a in &pool {
                for b in &pool {
                    if a.type_rank() == b.type_rank()
                        && shares(a, b, skip)
                        && a.cmp(b) != Ordering::Greater
                    {
                        assert!(
                            a.order_word_at(skip) <= b.order_word_at(skip),
                            "{a:?} <= {b:?} but its word past {skip} bytes is greater"
                        );
                        if let (Value::Float(x), Value::Float(y)) = (a, b) {
                            assert_eq!(
                                float_word(*x).cmp(&float_word(*y)),
                                a.cmp(b),
                                "{a:?} and {b:?} disagree with their float words"
                            );
                        }
                    }
                }
            }
        }
    }
}
