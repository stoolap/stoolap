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

//! Typed column storage for frozen volumes.
//!
//! Each column is stored as a contiguous typed array with a null bitmap.
//! This avoids the 16-byte Value enum overhead during scans — integer columns
//! are raw `[i64]`, float columns are raw `[f64]`, etc.
//!
//! Text columns use dictionary encoding: values are stored as `[u32]` IDs
//! referencing a deduplicated string table, reducing storage for repeated
//! values (e.g., exchange names, symbols) from N bytes to 4 bytes.

use std::sync::Arc;

use crate::common::SmartString;
use crate::core::value::cmp_i64_f64;
use crate::core::{DataType, Operator, Value};

/// A dictionary column, the local index a caller's window starts at in it,
/// and the id looked for
pub type DictFilter<'a> = (&'a ColumnData, usize, u32);

/// A dictionary column's raw ids and nulls, the local index its window
/// starts at, and the id looked for
type DictSlice<'a> = (&'a [u32], &'a [bool], usize, u32);

/// Where a value sorts among the kinds a clustering key column can hold:
/// NULL, then booleans, numbers, text, timestamps, then what has no order.
/// A column whose type changed after rows were written holds more than
/// one kind, and comparing across kinds by value is not transitive, so
/// the kind decides first
pub fn value_kind(value: &Value) -> u8 {
    match value {
        Value::Null(_) => 0,
        Value::Boolean(_) => 1,
        Value::Integer(_) | Value::Float(_) => 2,
        Value::Text(_) => 3,
        Value::Timestamp(_) => 4,
        _ => 5,
    }
}

/// Orders two floats totally: NaN sorts after every number
fn cmp_f64(a: f64, b: f64) -> std::cmp::Ordering {
    a.partial_cmp(&b)
        .unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
}

/// Typed column data stored contiguously for cache-friendly access.
///
/// Each variant stores a flat array of the native type plus a null bitmap.
/// The null bitmap uses one byte per row (not bit-packed) for simplicity
/// and fast random access. For 1M rows this is 1MB overhead.
#[derive(Clone)]
pub enum ColumnData {
    /// 64-bit signed integers with null bitmap.
    /// Used for INTEGER columns and auto-increment IDs.
    Int64 { values: Vec<i64>, nulls: Vec<bool> },

    /// 64-bit floating point with null bitmap.
    /// Used for FLOAT/DOUBLE columns.
    Float64 { values: Vec<f64>, nulls: Vec<bool> },

    /// Timestamps as stored words (`core::value::timestamp_code`): nanoseconds
    /// since the epoch from 1680-01-01 up to 2254-01-01, microseconds outside.
    /// A word orders as its time does, for comparison and binary search.
    TimestampWords { values: Vec<i64>, nulls: Vec<bool> },

    /// Booleans stored as bytes with null bitmap.
    Boolean { values: Vec<bool>, nulls: Vec<bool> },

    /// Dictionary-encoded text.
    /// Each value is a u32 index into the dictionary Vec.
    /// Repeated strings (common in categorical data) share a single
    /// dictionary entry, reducing storage from O(n * avg_len) to O(n * 4 + unique * avg_len).
    Dictionary {
        /// Per-row dictionary IDs
        ids: Vec<u32>,
        /// Deduplicated string table (Arc for cheap cloning across row groups)
        dictionary: Arc<[SmartString]>,
        /// Null bitmap
        nulls: Vec<bool>,
    },

    /// Raw bytes for Extension types (JSON, Vector, etc.)
    /// Falls back to per-value serialization.
    Bytes {
        /// Concatenated byte data for all rows
        data: Vec<u8>,
        /// (offset, length) pairs for each row
        offsets: Vec<(u64, u64)>,
        /// The extension DataType tag (e.g., DataType::Json)
        ext_type: DataType,
        /// Null bitmap
        nulls: Vec<bool>,
    },
}

/// Per-column zone map for segment-level pruning.
///
/// Stores the min and max values seen in the column. A query predicate
/// like `WHERE time >= X` can skip the entire volume if `zone_max < X`.
///
/// For dictionary-encoded columns, min/max reference the dictionary values,
/// not the IDs.
#[derive(Debug, Clone)]
pub struct ZoneMap {
    /// Minimum non-null value in the column
    pub min: Value,
    /// Maximum non-null value in the column
    pub max: Value,
    /// Number of null values
    pub null_count: u32,
    /// Total number of rows
    pub row_count: u32,
}

/// Rows per row group the writer cuts at, and the most a group holds; a
/// volume read from its file keeps the size it was written with
pub const ROW_GROUP_SIZE: usize = 65536; // 64K rows

/// Zone map metadata for a single row group within a volume.
/// Each row group covers a contiguous index range [start_idx, end_idx).
/// Column data stays contiguous in memory; row groups are a logical overlay.
#[derive(Debug, Clone)]
pub struct RowGroupMeta {
    /// Start index (inclusive) within the volume's column arrays.
    pub start_idx: u32,
    /// End index (exclusive).
    pub end_idx: u32,
    /// Per-column zone maps for this row group. Length = number of columns.
    pub zone_maps: Vec<ZoneMap>,
}

impl ColumnData {
    /// Estimate in-memory size of this column in bytes.
    pub fn memory_size(&self) -> usize {
        match self {
            ColumnData::Int64 { values, nulls } => values.len() * 8 + nulls.len(),
            ColumnData::Float64 { values, nulls } => values.len() * 8 + nulls.len(),
            ColumnData::TimestampWords { values, nulls } => values.len() * 8 + nulls.len(),
            ColumnData::Boolean { values, nulls } => values.len() + nulls.len(),
            ColumnData::Dictionary {
                ids,
                dictionary,
                nulls,
            } => {
                ids.len() * 4 + dictionary.iter().map(|s| s.len() + 24).sum::<usize>() + nulls.len()
            }
            ColumnData::Bytes {
                data,
                offsets,
                nulls,
                ..
            } => data.len() + offsets.len() * 16 + nulls.len(),
        }
    }

    /// Compute a zone map (min/max) for a range [start, end) of this column.
    /// Uses typed comparisons directly on the underlying arrays to avoid
    /// constructing Value objects for every row.
    pub fn zone_map_for_range(&self, start: usize, end: usize) -> ZoneMap {
        let mut null_count = 0u32;
        let row_count = (end - start) as u32;
        match self {
            ColumnData::Int64 { values, nulls } => {
                let mut min_val = i64::MAX;
                let mut max_val = i64::MIN;
                let mut has_value = false;
                for i in start..end {
                    if nulls[i] {
                        null_count += 1;
                    } else {
                        let v = values[i];
                        if !has_value || v < min_val {
                            min_val = v;
                        }
                        if !has_value || v > max_val {
                            max_val = v;
                        }
                        has_value = true;
                    }
                }
                if has_value {
                    ZoneMap {
                        min: Value::Integer(min_val),
                        max: Value::Integer(max_val),
                        null_count,
                        row_count,
                    }
                } else {
                    ZoneMap {
                        min: Value::Null(DataType::Integer),
                        max: Value::Null(DataType::Integer),
                        null_count,
                        row_count,
                    }
                }
            }
            ColumnData::Float64 { values, nulls } => {
                let mut min_val = f64::INFINITY;
                let mut max_val = f64::NEG_INFINITY;
                let mut has_value = false;
                for i in start..end {
                    if nulls[i] {
                        null_count += 1;
                    } else {
                        let v = values[i];
                        // Skip NaN: NaN comparisons are always false, so a NaN
                        // in min/max would make the zone map reject valid rows.
                        if v.is_nan() {
                            continue;
                        }
                        if !has_value || v < min_val {
                            min_val = v;
                        }
                        if !has_value || v > max_val {
                            max_val = v;
                        }
                        has_value = true;
                    }
                }
                if has_value {
                    ZoneMap {
                        min: Value::Float(min_val),
                        max: Value::Float(max_val),
                        null_count,
                        row_count,
                    }
                } else {
                    ZoneMap {
                        min: Value::Null(DataType::Float),
                        max: Value::Null(DataType::Float),
                        null_count,
                        row_count,
                    }
                }
            }
            ColumnData::TimestampWords { values, nulls } => {
                let mut min_val = i64::MAX;
                let mut max_val = i64::MIN;
                let mut has_value = false;
                for i in start..end {
                    if nulls[i] {
                        null_count += 1;
                    } else {
                        let v = values[i];
                        if !has_value || v < min_val {
                            min_val = v;
                        }
                        if !has_value || v > max_val {
                            max_val = v;
                        }
                        has_value = true;
                    }
                }
                if has_value {
                    let to_ts = |code: i64| -> Value {
                        Value::Timestamp(crate::core::value::timestamp_of_code(code))
                    };
                    ZoneMap {
                        min: to_ts(min_val),
                        max: to_ts(max_val),
                        null_count,
                        row_count,
                    }
                } else {
                    ZoneMap {
                        min: Value::Null(DataType::Timestamp),
                        max: Value::Null(DataType::Timestamp),
                        null_count,
                        row_count,
                    }
                }
            }
            ColumnData::Boolean { values, nulls } => {
                let mut has_true = false;
                let mut has_false = false;
                for i in start..end {
                    if nulls[i] {
                        null_count += 1;
                    } else if values[i] {
                        has_true = true;
                    } else {
                        has_false = true;
                    }
                }
                let (min, max) = if has_false && has_true {
                    (Value::Boolean(false), Value::Boolean(true))
                } else if has_false {
                    (Value::Boolean(false), Value::Boolean(false))
                } else if has_true {
                    (Value::Boolean(true), Value::Boolean(true))
                } else {
                    (
                        Value::Null(DataType::Boolean),
                        Value::Null(DataType::Boolean),
                    )
                };
                ZoneMap {
                    min,
                    max,
                    null_count,
                    row_count,
                }
            }
            ColumnData::Dictionary {
                ids,
                dictionary,
                nulls,
            } => {
                let mut min_str: Option<&str> = None;
                let mut max_str: Option<&str> = None;
                for i in start..end {
                    if nulls[i] {
                        null_count += 1;
                    } else {
                        let s = dictionary[ids[i] as usize].as_str();
                        min_str = Some(match min_str {
                            Some(cur) if cur <= s => cur,
                            _ => s,
                        });
                        max_str = Some(match max_str {
                            Some(cur) if cur >= s => cur,
                            _ => s,
                        });
                    }
                }
                if let (Some(mn), Some(mx)) = (min_str, max_str) {
                    ZoneMap {
                        min: Value::text(mn),
                        max: Value::text(mx),
                        null_count,
                        row_count,
                    }
                } else {
                    ZoneMap {
                        min: Value::Null(DataType::Text),
                        max: Value::Null(DataType::Text),
                        null_count,
                        row_count,
                    }
                }
            }
            ColumnData::Bytes {
                nulls, ext_type, ..
            } => {
                // Extension types: no meaningful min/max ordering
                for is_null in &nulls[start..end] {
                    if *is_null {
                        null_count += 1;
                    }
                }
                ZoneMap {
                    min: Value::Null(*ext_type),
                    max: Value::Null(*ext_type),
                    null_count,
                    row_count,
                }
            }
        }
    }

    /// Get the number of rows in this column.
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            ColumnData::Int64 { values, .. } => values.len(),
            ColumnData::Float64 { values, .. } => values.len(),
            ColumnData::TimestampWords { values, .. } => values.len(),
            ColumnData::Boolean { values, .. } => values.len(),
            ColumnData::Dictionary { ids, .. } => ids.len(),
            ColumnData::Bytes { offsets, .. } => offsets.len(),
        }
    }

    /// Get the DataType for this column.
    #[inline]
    pub fn data_type(&self) -> DataType {
        match self {
            ColumnData::Int64 { .. } => DataType::Integer,
            ColumnData::Float64 { .. } => DataType::Float,
            ColumnData::TimestampWords { .. } => DataType::Timestamp,
            ColumnData::Boolean { .. } => DataType::Boolean,
            ColumnData::Dictionary { .. } => DataType::Text,
            ColumnData::Bytes { ext_type, .. } => *ext_type,
        }
    }

    /// Check if the column is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The first of `positions` holding each distinct stored value, and the
    /// first holding NULL. Equal stored values read as equal values, so
    /// `get_value` at these positions gives every value the positions hold
    pub fn first_of_each(
        &self,
        positions: impl Iterator<Item = usize>,
    ) -> (Vec<usize>, Option<usize>) {
        use crate::common::HashedSet;
        use ahash::AHashSet;
        /// Stored words seen, the recent ones in a direct-mapped table that
        /// answers a repeat before the set is probed
        #[derive(Default)]
        struct Seen {
            recent: Vec<u64>,
            set: HashedSet,
        }
        impl Seen {
            const RECENT: usize = 4096;
            #[inline(always)]
            fn insert(&mut self, word: u64) -> bool {
                // fmix64, one-to-one: floats and timestamps repeat their low bits
                let mut mixed = word ^ (word >> 33);
                mixed = mixed.wrapping_mul(0xff51_afd7_ed55_8ccd);
                mixed ^= mixed >> 33;
                mixed = mixed.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
                mixed ^= mixed >> 33;
                let slot = mixed as usize & (Self::RECENT - 1);
                match self.recent.get_mut(slot) {
                    Some(recent) if *recent == word => false,
                    Some(recent) => {
                        *recent = word;
                        self.set.insert(mixed)
                    }
                    None => {
                        self.recent = vec![word; Self::RECENT];
                        self.set.insert(mixed)
                    }
                }
            }
        }
        fn firsts(
            positions: impl Iterator<Item = usize>,
            nulls: &[bool],
            mut new: impl FnMut(usize) -> bool,
        ) -> (Vec<usize>, Option<usize>) {
            let (mut firsts, mut null) = (Vec::new(), None);
            for i in positions {
                if nulls[i] {
                    null.get_or_insert(i);
                } else if new(i) {
                    firsts.push(i);
                }
            }
            (firsts, null)
        }
        match self {
            ColumnData::Int64 { values, nulls } | ColumnData::TimestampWords { values, nulls } => {
                let mut seen = Seen::default();
                firsts(positions, nulls, |i| seen.insert(values[i] as u64))
            }
            ColumnData::Float64 { values, nulls } => {
                let mut seen = Seen::default();
                firsts(positions, nulls, |i| seen.insert(values[i].to_bits()))
            }
            ColumnData::Boolean { values, nulls } => {
                let mut seen = [false; 2];
                firsts(positions, nulls, |i| {
                    !std::mem::replace(&mut seen[values[i] as usize], true)
                })
            }
            ColumnData::Dictionary {
                ids,
                dictionary,
                nulls,
            } => {
                let mut seen = vec![false; dictionary.len()];
                firsts(positions, nulls, |i| {
                    seen.get_mut(ids[i] as usize)
                        .is_none_or(|seen| !std::mem::replace(seen, true))
                })
            }
            ColumnData::Bytes {
                data,
                offsets,
                nulls,
                ..
            } => {
                let mut seen: AHashSet<&[u8]> = AHashSet::default();
                firsts(positions, nulls, |i| {
                    let (start, len) = offsets[i];
                    let bytes = data.get(start as usize..start.saturating_add(len) as usize);
                    bytes.is_none_or(|bytes| seen.insert(bytes))
                })
            }
        }
    }

    /// Check if a specific row is null.
    #[inline]
    pub fn is_null(&self, idx: usize) -> bool {
        match self {
            ColumnData::Int64 { nulls, .. }
            | ColumnData::Float64 { nulls, .. }
            | ColumnData::TimestampWords { nulls, .. }
            | ColumnData::Boolean { nulls, .. }
            | ColumnData::Dictionary { nulls, .. }
            | ColumnData::Bytes { nulls, .. } => nulls[idx],
        }
    }

    /// Where a cell sorts among the kinds a key column can hold: NULL, then
    /// booleans, numbers, text, timestamps, then what has no order
    fn cell_kind(&self, idx: usize) -> u8 {
        if self.is_null(idx) {
            return 0;
        }
        match self {
            ColumnData::Boolean { .. } => 1,
            ColumnData::Int64 { .. } | ColumnData::Float64 { .. } => 2,
            ColumnData::Dictionary { .. } => 3,
            ColumnData::TimestampWords { .. } => 4,
            ColumnData::Bytes { .. } => 5,
        }
    }

    /// Orders this column's cell `i` against `other`'s cell `j` the way a
    /// clustering key orders values, reading the typed arrays in place:
    /// by kind, then by value within the kind
    pub fn compare_cells(&self, i: usize, other: &ColumnData, j: usize) -> std::cmp::Ordering {
        use std::cmp::Ordering;
        let kind = self.cell_kind(i);
        let kinds = kind.cmp(&other.cell_kind(j));
        if kinds != Ordering::Equal || kind == 0 {
            return kinds;
        }
        match (self, other) {
            (ColumnData::Int64 { .. }, ColumnData::Int64 { .. }) => {
                self.get_i64(i).cmp(&other.get_i64(j))
            }
            (ColumnData::Int64 { .. }, ColumnData::Float64 { .. }) => {
                cmp_i64_f64(self.get_i64(i), other.get_f64(j)).unwrap_or(Ordering::Less)
            }
            (ColumnData::Float64 { .. }, ColumnData::Int64 { .. }) => {
                cmp_i64_f64(other.get_i64(j), self.get_f64(i))
                    .map(Ordering::reverse)
                    .unwrap_or(Ordering::Greater)
            }
            (ColumnData::Float64 { .. }, ColumnData::Float64 { .. }) => {
                cmp_f64(self.get_f64(i), other.get_f64(j))
            }
            (ColumnData::Dictionary { .. }, _) => self.get_str(i).cmp(other.get_str(j)),
            (ColumnData::TimestampWords { .. }, _) => self.get_i64(i).cmp(&other.get_i64(j)),
            (ColumnData::Boolean { .. }, _) => self.get_bool(i).cmp(&other.get_bool(j)),
            _ => Ordering::Equal,
        }
    }

    /// Orders this column's cell `i` against a value, the way `compare_cells`
    /// orders two cells, without building a value for the cell
    pub fn compare_cell_with_value(&self, i: usize, value: &Value) -> std::cmp::Ordering {
        use std::cmp::Ordering;
        let kind = self.cell_kind(i);
        let kinds = kind.cmp(&value_kind(value));
        if kinds != Ordering::Equal || kind == 0 {
            return kinds;
        }
        match (self, value) {
            (ColumnData::Int64 { .. }, Value::Integer(v)) => self.get_i64(i).cmp(v),
            (ColumnData::Int64 { .. }, Value::Float(v)) => {
                cmp_i64_f64(self.get_i64(i), *v).unwrap_or(Ordering::Less)
            }
            (ColumnData::Float64 { .. }, Value::Integer(v)) => cmp_i64_f64(*v, self.get_f64(i))
                .map(Ordering::reverse)
                .unwrap_or(Ordering::Greater),
            (ColumnData::Float64 { .. }, Value::Float(v)) => cmp_f64(self.get_f64(i), *v),
            (ColumnData::Dictionary { .. }, Value::Text(s)) => self.get_str(i).cmp(s.as_str()),
            (ColumnData::TimestampWords { .. }, Value::Timestamp(ts)) => self
                .get_i64(i)
                .cmp(&crate::core::value::timestamp_code(ts).unwrap_or(i64::MAX)),
            (ColumnData::Boolean { .. }, Value::Boolean(b)) => self.get_bool(i).cmp(b),
            _ => Ordering::Equal,
        }
    }

    /// Reconstruct a Value for row `idx`.
    ///
    /// This is the "slow path" used when the executor needs a full Value
    /// (e.g., for projection into result rows). Aggregation and filtering
    /// should use the typed accessors (`get_i64`, `get_f64`) instead.
    pub fn get_value(&self, idx: usize) -> Value {
        match self {
            ColumnData::Int64 { values, nulls } => {
                if nulls[idx] {
                    Value::Null(DataType::Integer)
                } else {
                    Value::Integer(values[idx])
                }
            }
            ColumnData::Float64 { values, nulls } => {
                if nulls[idx] {
                    Value::Null(DataType::Float)
                } else {
                    Value::Float(values[idx])
                }
            }
            ColumnData::TimestampWords { values, nulls } => {
                if nulls[idx] {
                    Value::Null(DataType::Timestamp)
                } else {
                    Value::Timestamp(crate::core::value::timestamp_of_code(values[idx]))
                }
            }
            ColumnData::Boolean { values, nulls } => {
                if nulls[idx] {
                    Value::Null(DataType::Boolean)
                } else {
                    Value::Boolean(values[idx])
                }
            }
            ColumnData::Dictionary {
                ids,
                dictionary,
                nulls,
            } => {
                if nulls[idx] {
                    Value::Null(DataType::Text)
                } else {
                    Value::Text(dictionary[ids[idx] as usize].clone())
                }
            }
            ColumnData::Bytes {
                data,
                offsets,
                ext_type,
                nulls,
            } => {
                if nulls[idx] {
                    Value::Null(*ext_type)
                } else {
                    let (off, len) = offsets[idx];
                    let bytes = &data[off as usize..(off + len) as usize];
                    // Reconstruct Extension value: prepend type tag
                    let mut tagged = Vec::with_capacity(1 + bytes.len());
                    tagged.push(*ext_type as u8);
                    tagged.extend_from_slice(bytes);
                    Value::Extension(crate::common::CompactArc::from(tagged))
                }
            }
        }
    }

    // =========================================================================
    // Fast typed accessors (no Value construction)
    // =========================================================================

    /// Get raw i64 value. Works for Int64 and TimestampWords columns.
    /// Returns 0 on type mismatch (callers must guard with type checks).
    #[inline]
    pub fn get_i64(&self, idx: usize) -> i64 {
        match self {
            ColumnData::Int64 { values, .. } | ColumnData::TimestampWords { values, .. } => {
                values[idx]
            }
            _ => 0,
        }
    }

    /// Get raw f64 value. Returns 0.0 on type mismatch.
    #[inline]
    pub fn get_f64(&self, idx: usize) -> f64 {
        match self {
            ColumnData::Float64 { values, .. } => values[idx],
            _ => 0.0,
        }
    }

    /// Get raw bool value. Returns false on type mismatch.
    #[inline]
    pub fn get_bool(&self, idx: usize) -> bool {
        match self {
            ColumnData::Boolean { values, .. } => values[idx],
            _ => false,
        }
    }

    /// Get dictionary string reference. Returns empty string on type mismatch.
    #[inline]
    pub fn get_str(&self, idx: usize) -> &str {
        match self {
            ColumnData::Dictionary {
                ids, dictionary, ..
            } => &dictionary[ids[idx] as usize],
            _ => "",
        }
    }

    /// Get the dictionary ID for a row. Returns u32::MAX on type mismatch.
    #[inline]
    /// The bytes this column owns on its own: like `memory_size` but without
    /// the dictionary strings, which every group of a column shares through
    /// one Arc and which a cache must therefore count once, not per group
    pub fn cache_size(&self) -> usize {
        match self {
            ColumnData::Dictionary { ids, nulls, .. } => ids.len() * 4 + nulls.len(),
            other => other.memory_size(),
        }
    }

    /// The per-row dictionary ids and null flags of a dictionary column, for
    /// callers that test many rows in one pass
    pub fn dict_ids(&self) -> Option<(&[u32], &[bool])> {
        match self {
            ColumnData::Dictionary { ids, nulls, .. } => Some((ids, nulls)),
            _ => None,
        }
    }

    pub fn get_dict_id(&self, idx: usize) -> u32 {
        match self {
            ColumnData::Dictionary { ids, .. } => ids[idx],
            _ => u32::MAX,
        }
    }

    /// Appends to `out`, in increasing order, the offsets in `0..count` whose
    /// rows, read at `local + offset` in every column of `filters`, carry the
    /// expected dictionary id and are not null. One branch-free pass over the
    /// lead column's raw ids, 16 at a time; the other columns are only read
    /// for its matches. None, with `out` untouched, when a filter column is
    /// not a dictionary column or its window runs past its rows.
    pub fn dict_matching_offsets(
        filters: &[DictFilter<'_>],
        count: usize,
        out: &mut Vec<usize>,
    ) -> Option<()> {
        const SAMPLE: usize = 64;
        let mut slices: smallvec::SmallVec<[DictSlice<'_>; 4]> =
            smallvec::SmallVec::with_capacity(filters.len());
        for &(col, local, expected) in filters {
            let (ids, nulls) = col.dict_ids()?;
            if local + count > ids.len().min(nulls.len()) {
                return None;
            }
            slices.push((ids, nulls, local, expected));
        }
        if slices.is_empty() {
            out.extend(0..count);
            return Some(());
        }
        // The filter with the fewest hits on sampled rows leads. The rows
        // follow the golden ratio, so no power-of-two period lines up with them
        if slices.len() > 1 && count >= 2 * SAMPLE {
            let hits = |&(ids, _, local, expected): &DictSlice<'_>| {
                (0..SAMPLE as u32)
                    .filter(|&s| {
                        let fraction = u128::from(s.wrapping_mul(0x9E37_79B9));
                        let at = ((fraction * count as u128) >> 32) as usize;
                        ids[local + at] == expected
                    })
                    .count()
            };
            let lead = (0..slices.len())
                .min_by_key(|&i| hits(&slices[i]))
                .unwrap_or(0);
            slices.swap(0, lead);
        }
        let (lead_ids, lead_nulls, lead_local, lead_expected) = slices[0];
        let others = &slices[1..];
        let passes = |offset: usize| {
            others.iter().all(|&(ids, nulls, local, expected)| {
                let at = local + offset;
                ids[at] == expected && !nulls[at]
            })
        };
        let (id_chunks, id_tail) = lead_ids[lead_local..lead_local + count].as_chunks::<16>();
        let (null_chunks, null_tail) = lead_nulls[lead_local..lead_local + count].as_chunks::<16>();
        let mut base = 0;
        for (ids, nulls) in id_chunks.iter().zip(null_chunks) {
            let mut mask = 0u32;
            for (lane, &id) in ids.iter().enumerate() {
                mask |= u32::from(id == lead_expected) << lane;
            }
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize & 15;
                mask &= mask - 1;
                if !nulls[lane] && passes(base + lane) {
                    out.push(base + lane);
                }
            }
            base += 16;
        }
        for (lane, (&id, &null)) in id_tail.iter().zip(null_tail).enumerate() {
            if id == lead_expected && !null && passes(base + lane) {
                out.push(base + lane);
            }
        }
        Some(())
    }

    // =========================================================================
    // Search operations
    // =========================================================================

    /// Binary search on sorted i64 data (timestamps, integer PKs).
    /// Returns the index of the first element >= target.
    pub fn binary_search_ge(&self, target: i64) -> usize {
        match self {
            ColumnData::Int64 { values, .. } | ColumnData::TimestampWords { values, .. } => {
                values.partition_point(|v| *v < target)
            }
            _ => 0,
        }
    }

    /// Binary search on sorted i64 data.
    /// Returns the index of the first element > target.
    pub fn binary_search_gt(&self, target: i64) -> usize {
        match self {
            ColumnData::Int64 { values, .. } | ColumnData::TimestampWords { values, .. } => {
                values.partition_point(|v| *v <= target)
            }
            _ => 0,
        }
    }

    /// Look up a string in the dictionary and return its ID.
    /// Returns None if the string is not in the dictionary.
    ///
    /// For hot paths with repeated lookups on large dicts, callers should
    /// build a reverse HashMap externally (done by VolumeScanner's dict
    /// filter cache) instead of calling this per-row.
    pub fn dict_lookup(&self, value: &str) -> Option<u32> {
        dictionary_position(self.dictionary_entries()?, value).map(|pos| pos as u32)
    }

    pub(crate) fn dictionary_entries(&self) -> Option<&[SmartString]> {
        match self {
            ColumnData::Dictionary { dictionary, .. } => Some(dictionary),
            _ => None,
        }
    }
}

pub(crate) fn dictionary_position(entries: &[SmartString], value: &str) -> Option<usize> {
    entries.iter().position(|entry| entry.as_str() == value)
}

/// Simple bloom filter for fast membership testing on column values.
///
/// Used to quickly determine if a value MIGHT exist in a volume column.
/// False positives are possible, false negatives are not.
#[derive(Debug, Clone)]
pub struct ColumnBloomFilter {
    /// Bitset
    bits: Vec<u64>,
    /// Number of bits
    num_bits: usize,
    #[cfg(target_pointer_width = "32")]
    legacy_32: bool,
}

impl ColumnBloomFilter {
    /// Estimate in-memory size of this bloom filter in bytes.
    pub fn memory_size(&self) -> usize {
        self.bits.len() * 8 + 8
    }

    /// Create a bloom filter sized for the expected number of elements.
    /// Uses ~10 bits per element with 3 hash functions (~1.7% false positive rate).
    pub fn new(expected_elements: usize) -> Self {
        let num_bits = (expected_elements * 10).max(64);
        let num_words = num_bits.div_ceil(64);
        Self {
            bits: vec![0u64; num_words],
            num_bits,
            #[cfg(target_pointer_width = "32")]
            legacy_32: false,
        }
    }

    /// Add raw bytes with a type tag to the bloom filter (avoids Value allocation).
    fn add_raw(&mut self, tag: u8, bytes: &[u8]) {
        const FNV_OFFSET: u64 = 0xcbf29ce484222325;
        const FNV_PRIME: u64 = 0x100000001b3;
        let mut h = FNV_OFFSET;
        h ^= tag as u64;
        h = h.wrapping_mul(FNV_PRIME);
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(FNV_PRIME);
        }
        self.insert_hash(h);
    }

    /// Add an i64 value (for Integer and TimestampWords columns).
    pub fn add_i64(&mut self, val: i64) {
        self.add_raw(1, &val.to_le_bytes());
    }

    /// Add an f64 value (for Float columns).
    pub fn add_f64(&mut self, val: f64) {
        self.add_raw(2, &val.to_bits().to_le_bytes());
    }

    /// Add a string value (for Dictionary/Text columns).
    pub fn add_str(&mut self, val: &str) {
        self.add_raw(3, val.as_bytes());
    }

    /// Add a bool value (tag 4, matching hash_value for Value::Boolean).
    pub fn add_bool(&mut self, val: bool) {
        self.add_raw(4, &[val as u8]);
    }

    /// Add a timestamp's stored word (tag 5, matching hash_value for Value::Timestamp).
    pub fn add_timestamp_word(&mut self, word: i64) {
        self.add_raw(5, &word.to_le_bytes());
    }

    /// Add the no-op Extension hash (tag 0, no payload). All Extension
    /// values hash identically in bloom filters. This avoids constructing
    /// a Value::Extension(CompactArc) per cell during volume freeze.
    #[inline]
    pub fn add_extension_noop(&mut self) {
        self.add_raw(0, &[]);
    }

    #[inline]
    fn bit_positions(h: u64, num_bits: usize) -> impl Iterator<Item = usize> {
        let step = h >> 32;
        (0..3u64).map(move |i| (h.wrapping_add(i.wrapping_mul(step)) % num_bits as u64) as usize)
    }

    // Older 32-bit writers truncated the hash and wrapped before taking the remainder.
    #[inline]
    fn legacy_32_bit_positions(h: u64, num_bits: usize) -> impl Iterator<Item = usize> {
        let start = h as u32;
        let step = (h >> 32) as u32;
        (0..3u32).map(move |i| start.wrapping_add(i.wrapping_mul(step)) as usize % num_bits)
    }

    fn insert_hash(&mut self, h: u64) {
        for bit in Self::bit_positions(h, self.num_bits) {
            self.bits[bit / 64] |= 1u64 << (bit % 64);
        }
    }

    /// Check if a value MIGHT exist in the filter.
    /// Returns false only if the value is definitely not present.
    #[cfg(test)]
    pub fn might_contain(&self, value: &Value) -> bool {
        self.might_contain_hash(Self::hash_value(value))
    }

    /// Check bloom filter using a pre-computed hash.
    /// Use `hash_value_static` to compute the hash once, then pass it to
    /// multiple volumes to avoid redundant hashing of the same value.
    #[inline]
    pub fn might_contain_hash(&self, h: u64) -> bool {
        #[cfg(target_pointer_width = "32")]
        let legacy_32 = self.legacy_32;
        #[cfg(not(target_pointer_width = "32"))]
        let legacy_32 = false;
        self.probe_hash_bits(h, legacy_32)
    }

    #[inline]
    fn probe_hash_bits(&self, h: u64, legacy_32: bool) -> bool {
        self.contains_bits(Self::bit_positions(h, self.num_bits))
            || (legacy_32 && self.contains_bits(Self::legacy_32_bit_positions(h, self.num_bits)))
    }

    #[inline]
    fn contains_bits(&self, mut positions: impl Iterator<Item = usize>) -> bool {
        positions.all(|bit| self.bits[bit / 64] & (1u64 << (bit % 64)) != 0)
    }

    /// Probe both rules for a legacy V4 filter, regardless of the reader's word size.
    pub(super) fn might_contain_hash_of_any_build(&self, h: u64) -> bool {
        self.probe_hash_bits(h, true)
    }

    /// Compute bloom filter hash for a Value. Can be called once and reused
    /// across multiple volumes via `might_contain_hash`.
    pub fn hash_value_static(value: &Value) -> u64 {
        Self::hash_value(value)
    }

    /// The hash an `=` probe for `value` asks, or None when a value equal to
    /// it may be stored with other bits: a FLOAT zero (0.0 and -0.0) or NaN
    pub fn probe_hash(value: &Value) -> Option<u64> {
        match value {
            Value::Float(f) if *f == 0.0 || f.is_nan() => None,
            _ => Some(Self::hash_value(value)),
        }
    }

    /// Return the logical number of bits in the filter (needed for serialization).
    #[inline]
    pub fn num_bits(&self) -> usize {
        self.num_bits
    }

    /// The bitset's words
    pub fn bits(&self) -> &[u64] {
        &self.bits
    }

    /// A filter that rejects nothing, for a column the file has none for
    pub fn accept_all() -> Self {
        Self::from_parts(64, &[0xFF; 8])
    }

    /// Reconstruct a bloom filter from serialized parts.
    ///
    /// `num_bits` is the logical bit count; `bytes` is the raw bitset written
    /// by `bits_as_bytes()` (little-endian u64 words).
    pub fn from_parts(num_bits: usize, bytes: &[u8]) -> Self {
        let num_words = bytes.len() / 8;
        let mut bits = Vec::with_capacity(num_words);
        for i in 0..num_words {
            let offset = i * 8;
            bits.push(u64::from_le_bytes([
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
                bytes[offset + 4],
                bytes[offset + 5],
                bytes[offset + 6],
                bytes[offset + 7],
            ]));
        }
        // Clamp num_bits to the actual backing storage to prevent OOB in might_contain.
        let max_bits = num_words * 64;
        let safe_num_bits = if num_bits > max_bits || num_bits == 0 {
            max_bits.max(1)
        } else {
            num_bits
        };
        Self {
            bits,
            num_bits: safe_num_bits,
            #[cfg(target_pointer_width = "32")]
            legacy_32: true,
        }
    }

    #[cfg(target_pointer_width = "32")]
    pub(super) fn with_legacy_32(mut self, legacy_32: bool) -> Self {
        self.legacy_32 = legacy_32;
        self
    }

    /// Stable FNV-1a hash that is deterministic across Rust versions.
    ///
    /// Bloom filter bits are persisted to disk, so the hash function MUST
    /// produce identical output regardless of Rust toolchain version.
    /// `std::collections::hash_map::DefaultHasher` does NOT guarantee this.
    fn hash_value(value: &Value) -> u64 {
        const FNV_OFFSET: u64 = 0xcbf29ce484222325;
        const FNV_PRIME: u64 = 0x100000001b3;

        let mut h = FNV_OFFSET;

        #[inline(always)]
        fn mix(h: &mut u64, bytes: &[u8]) {
            for &b in bytes {
                *h ^= b as u64;
                *h = h.wrapping_mul(FNV_PRIME);
            }
        }

        match value {
            Value::Integer(i) => {
                mix(&mut h, &[1]);
                mix(&mut h, &i.to_le_bytes());
            }
            Value::Float(f) => {
                mix(&mut h, &[2]);
                mix(&mut h, &f.to_bits().to_le_bytes());
            }
            Value::Text(s) => {
                mix(&mut h, &[3]);
                mix(&mut h, s.as_bytes());
            }
            Value::Boolean(b) => {
                mix(&mut h, &[4]);
                mix(&mut h, &[*b as u8]);
            }
            Value::Timestamp(ts) => {
                mix(&mut h, &[5]);
                let nanos = crate::core::value::timestamp_code(ts).unwrap_or_else(|| {
                    ts.timestamp()
                        .wrapping_mul(1_000_000_000)
                        .wrapping_add(ts.timestamp_subsec_nanos() as i64)
                });
                mix(&mut h, &nanos.to_le_bytes());
            }
            _ => {
                // Extension (JSON, Vector) and Null all hash to tag 0.
                // Extension values cannot be meaningfully distinguished by
                // bloom filters yet — all hash identically. This is
                // intentional: changing the tag would break pruning on
                // volumes persisted with the old hash. A future format
                // version can introduce per-value Extension hashing with
                // a bloom filter rebuild on load.
                mix(&mut h, &[0]);
            }
        }
        h
    }
}

/// `nans` says the zone may hold NaN cells, which its bounds leave out. A NaN
/// is greater than every number and equal to NaN, so it meets `>=` always and
/// `<=` or `=` only against a NaN
impl ZoneMap {
    /// Whether rows that are not NULL have no bound here: NaN cells, an
    /// extension type's, or a V4 volume's whose bounds are not its cells'
    #[cold]
    pub(crate) fn unbounded(&self) -> bool {
        self.min.is_null() && self.null_count < self.row_count
    }

    /// Whether a TIMESTAMP bound of the zone has a stored word outside the
    /// nanosecond window, so not every word of its cells is nanoseconds
    pub(crate) fn has_far_timestamp(&self) -> bool {
        use crate::core::value::{timestamp_code, timestamp_code_is_nanos};
        [&self.min, &self.max].into_iter().any(|bound| match bound {
            Value::Timestamp(t) => !timestamp_code(t).is_some_and(timestamp_code_is_nanos),
            _ => false,
        })
    }

    /// Check if a predicate `column >= value` can possibly match any row.
    /// Returns false if we can definitively skip this volume.
    #[inline]
    pub fn may_contain_gte(&self, value: &Value, nans: bool) -> bool {
        if nans {
            return true;
        }
        if self.max.is_null() {
            return self.unbounded();
        }
        // max >= value means some rows might match
        self.max
            .compare(value)
            .map(|o| o != std::cmp::Ordering::Less)
            .unwrap_or(true) // on comparison error, don't skip
    }

    /// Check if a predicate `column <= value` can possibly match any row.
    #[inline]
    pub fn may_contain_lte(&self, value: &Value, nans: bool) -> bool {
        if nans && is_nan(value) {
            return true;
        }
        if self.min.is_null() {
            return self.unbounded();
        }
        self.min
            .compare(value)
            .map(|o| o != std::cmp::Ordering::Greater)
            .unwrap_or(true)
    }

    /// Check if a predicate `column = value` can possibly match any row.
    #[inline]
    pub fn may_contain_eq(&self, value: &Value, nans: bool) -> bool {
        if nans && is_nan(value) {
            return true;
        }
        if self.min.is_null() {
            return self.unbounded();
        }
        let above_min = self
            .min
            .compare(value)
            .map(|o| o != std::cmp::Ordering::Greater)
            .unwrap_or(true);
        let below_max = self
            .max
            .compare(value)
            .map(|o| o != std::cmp::Ordering::Less)
            .unwrap_or(true);
        above_min && below_max
    }

    /// Whether the bounds show that every row passes `column op value`: a
    /// bound that passes stands for the cells on its side. False when they
    /// do not show it: a NULL or a NaN among the rows, bounds of another
    /// type than `value`, or an operator not named here
    #[inline]
    pub fn all_pass(&self, op: Operator, value: &Value, nans: bool) -> bool {
        use std::cmp::Ordering::{Equal, Greater, Less};
        if nans || self.null_count > 0 {
            return false;
        }
        let min = || self.min.plain_cmp(value);
        let max = || self.max.plain_cmp(value);
        match op {
            Operator::Eq => min() == Some(Equal) && max() == Some(Equal),
            Operator::Gt => min() == Some(Greater),
            Operator::Gte => matches!(min(), Some(Greater | Equal)),
            Operator::Lt => max() == Some(Less),
            Operator::Lte => matches!(max(), Some(Less | Equal)),
            _ => false,
        }
    }
}

fn is_nan(value: &Value) -> bool {
    matches!(value, Value::Float(f) if f.is_nan())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bloom_positions_are_stable_across_pointer_widths() {
        let hash = ColumnBloomFilter::hash_value_static(&Value::Integer(0));
        assert_eq!(
            ColumnBloomFilter::bit_positions(hash, 100).collect::<Vec<_>>(),
            [76, 16, 56]
        );
        assert_eq!(
            ColumnBloomFilter::legacy_32_bit_positions(hash, 100).collect::<Vec<_>>(),
            [36, 76, 20]
        );

        let mut bloom = ColumnBloomFilter::new(10);
        bloom.add_i64(0);
        assert_eq!(bloom.bits(), [(1u64 << 16) | (1u64 << 56), 1u64 << 12]);
    }

    #[test]
    fn bloom_legacy_section_uses_the_reader_architecture() {
        let hash = ColumnBloomFilter::hash_value_static(&Value::Integer(0));
        let restored = |words: [u64; 2]| {
            let bytes: Vec<u8> = words.into_iter().flat_map(u64::to_le_bytes).collect();
            ColumnBloomFilter::from_parts(100, &bytes)
        };
        let canonical = restored([(1 << 16) | (1 << 56), 1 << 12]);
        let legacy = restored([(1 << 36) | (1 << 20), 1 << 12]);
        assert!(canonical.might_contain_hash(hash));
        assert!(legacy.might_contain_hash_of_any_build(hash));
        assert_eq!(
            legacy.might_contain_hash(hash),
            cfg!(target_pointer_width = "32")
        );
        #[cfg(target_pointer_width = "32")]
        assert!(!legacy.with_legacy_32(false).might_contain_hash(hash));
    }

    #[test]
    fn dict_matching_offsets_reads_every_filter_and_skips_nulls() {
        let dictionary: Arc<[SmartString]> =
            vec![SmartString::from("a"), SmartString::from("b")].into();
        let first = ColumnData::Dictionary {
            ids: vec![0, 1, 1, 0, 1, 1],
            dictionary: Arc::clone(&dictionary),
            nulls: vec![false, false, true, false, false, false],
        };
        let second = ColumnData::Dictionary {
            ids: vec![9, 1, 1, 1, 0, 1],
            dictionary,
            nulls: vec![false; 6],
        };
        let mut out = Vec::new();
        // rows 1..6 of `first` against rows 0..5 of `second`: first matches
        // at offsets 0, 3, 4 (offset 1 is null), second only at offset 3
        ColumnData::dict_matching_offsets(&[(&first, 1, 1), (&second, 0, 1)], 5, &mut out)
            .expect("dictionary columns");
        assert_eq!(out, vec![3]);
        out.clear();
        ColumnData::dict_matching_offsets(&[(&first, 1, 1)], 5, &mut out).expect("one column");
        assert_eq!(out, vec![0, 3, 4]);
        out.clear();
        assert!(ColumnData::dict_matching_offsets(&[(&first, 4, 1)], 3, &mut out).is_none());
        let ints = ColumnData::Int64 {
            values: vec![1],
            nulls: vec![false],
        };
        assert!(ColumnData::dict_matching_offsets(&[(&ints, 0, 1)], 1, &mut out).is_none());
        ColumnData::dict_matching_offsets(&[], 3, &mut out).expect("no filters");
        assert_eq!(out, vec![0, 1, 2]);
    }

    fn dictionary_column(width: u32, len: usize, seed: u64, dense: u32) -> ColumnData {
        let dictionary: Arc<[SmartString]> = (0..width)
            .map(|i| SmartString::from(format!("v{i}").as_str()))
            .collect::<Vec<_>>()
            .into();
        let mut state = seed;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as u32
        };
        let mut ids = Vec::with_capacity(len);
        let mut nulls = Vec::with_capacity(len);
        for _ in 0..len {
            // `dense` in ten rows of eleven, the rest spread over the dictionary
            let roll = next();
            ids.push(if roll % 11 < 10 { dense } else { roll % width });
            nulls.push(next() % 23 == 0);
        }
        ColumnData::Dictionary {
            ids,
            dictionary,
            nulls,
        }
    }

    fn scalar_matches(filters: &[DictFilter<'_>], count: usize) -> Vec<usize> {
        (0..count)
            .filter(|&offset| {
                filters.iter().all(|&(col, local, expected)| {
                    let (ids, nulls) = col.dict_ids().expect("dictionary columns");
                    ids[local + offset] == expected && !nulls[local + offset]
                })
            })
            .collect()
    }

    #[test]
    fn dict_matching_offsets_agrees_with_one_row_at_a_time() {
        let len = 70_100;
        // A small dictionary whose key is dense and a large one whose key is
        // rare, then the reverse
        let shapes = [
            (
                dictionary_column(2, len, 1, 0),
                dictionary_column(232, len, 2, 7),
            ),
            (
                dictionary_column(2, len, 3, 7 % 2),
                dictionary_column(232, len, 4, 7),
            ),
            (
                dictionary_column(232, len, 5, 7),
                dictionary_column(2, len, 6, 1),
            ),
        ];
        for (small, large) in &shapes {
            for count in [
                0, 1, 15, 16, 17, 31, 33, 63, 64, 65, 127, 128, 129, 65_536, 70_000,
            ] {
                for (lead_local, other_local) in [(0, 0), (3, 17), (100, 1)] {
                    for expected in [0, 1, 7] {
                        let pairs = [
                            vec![
                                (small, lead_local, expected % 2),
                                (large, other_local, expected),
                            ],
                            vec![
                                (large, other_local, expected),
                                (small, lead_local, expected % 2),
                            ],
                            vec![(large, lead_local, expected)],
                            vec![(small, other_local, expected % 2)],
                        ];
                        for filters in &pairs {
                            let filters: Vec<DictFilter<'_>> =
                                filters.iter().map(|&(c, l, e)| (c, l, e)).collect();
                            let mut out = vec![usize::MAX, 42];
                            ColumnData::dict_matching_offsets(&filters, count, &mut out)
                                .expect("dictionary columns");
                            assert_eq!(&out[..2], &[usize::MAX, 42], "kept what out held");
                            assert_eq!(
                                out[2..],
                                scalar_matches(&filters, count)[..],
                                "count {count}, locals {lead_local}/{other_local}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn dict_matching_offsets_agrees_on_a_periodic_layout() {
        let periodic = |hit: fn(u32) -> bool| ColumnData::Dictionary {
            ids: (0..70_000u32).map(|i| u32::from(!hit(i))).collect(),
            dictionary: vec![SmartString::from("a"), SmartString::from("b")].into(),
            nulls: (0..70_000u32).map(|i| i % 4096 == 2048).collect(),
        };
        let rare = periodic(|i| i % 1024 == 0);
        let dense = periodic(|i| i % 1024 != 1);
        for count in [65, 1_024, 65_536, 70_000] {
            for filters in [
                [(&rare, 0, 0), (&dense, 0, 0)],
                [(&dense, 0, 0), (&rare, 0, 0)],
            ] {
                let mut out = Vec::new();
                ColumnData::dict_matching_offsets(&filters, count, &mut out)
                    .expect("dictionary columns");
                assert_eq!(out, scalar_matches(&filters, count), "count {count}");
            }
        }
    }

    #[test]
    fn dict_matching_offsets_leaves_out_untouched_when_it_declines() {
        let col = dictionary_column(232, 40, 9, 3);
        let ints = ColumnData::Int64 {
            values: vec![1; 40],
            nulls: vec![false; 40],
        };
        let mut out = vec![5, 6];
        assert!(
            ColumnData::dict_matching_offsets(&[(&col, 0, 3), (&ints, 0, 1)], 40, &mut out)
                .is_none()
        );
        assert!(ColumnData::dict_matching_offsets(&[(&col, 1, 3)], 40, &mut out).is_none());
        assert!(
            ColumnData::dict_matching_offsets(&[(&col, 0, 3), (&col, 25, 3)], 16, &mut out)
                .is_none()
        );
        assert_eq!(out, vec![5, 6], "nothing appended on a decline");
        ColumnData::dict_matching_offsets(&[], 17, &mut out).expect("no filters");
        assert_eq!(out, [5, 6].into_iter().chain(0..17).collect::<Vec<_>>());
    }

    #[test]
    fn test_int64_column() {
        let col = ColumnData::Int64 {
            values: vec![10, 20, 30, 0, 50],
            nulls: vec![false, false, false, true, false],
        };
        assert_eq!(col.len(), 5);
        assert_eq!(col.get_i64(0), 10);
        assert_eq!(col.get_i64(2), 30);
        assert!(col.is_null(3));
        assert!(!col.is_null(0));

        // get_value
        assert_eq!(col.get_value(0), Value::Integer(10));
        assert!(col.get_value(3).is_null());
    }

    #[test]
    fn test_float64_column() {
        let col = ColumnData::Float64 {
            values: vec![1.5, 2.5, 0.0],
            nulls: vec![false, false, true],
        };
        assert_eq!(col.get_f64(0), 1.5);
        assert_eq!(col.get_value(2), Value::Null(DataType::Float));
    }

    #[test]
    fn test_dictionary_column() {
        let col = ColumnData::Dictionary {
            ids: vec![0, 1, 0, 1, 0],
            dictionary: Arc::from(vec![
                SmartString::from("binance"),
                SmartString::from("coinbase"),
            ]),
            nulls: vec![false, false, false, false, false],
        };
        assert_eq!(col.get_str(0), "binance");
        assert_eq!(col.get_str(1), "coinbase");
        assert_eq!(col.get_str(2), "binance");
        assert_eq!(col.get_dict_id(0), 0);
        assert_eq!(col.get_dict_id(1), 1);
        assert_eq!(col.dict_lookup("binance"), Some(0));
        assert_eq!(col.dict_lookup("unknown"), None);
    }

    #[test]
    fn test_binary_search() {
        let col = ColumnData::TimestampWords {
            values: vec![100, 200, 300, 400, 500],
            nulls: vec![false; 5],
        };
        assert_eq!(col.binary_search_ge(250), 2); // first >= 250 is index 2 (300)
        assert_eq!(col.binary_search_ge(300), 2); // first >= 300 is index 2 (300)
        assert_eq!(col.binary_search_ge(100), 0); // first >= 100 is index 0
        assert_eq!(col.binary_search_ge(600), 5); // nothing >= 600
        assert_eq!(col.binary_search_gt(300), 3); // first > 300 is index 3 (400)
    }

    #[test]
    fn test_zone_map_pruning() {
        let zm = ZoneMap {
            min: Value::Integer(10),
            max: Value::Integer(100),
            null_count: 0,
            row_count: 50,
        };
        assert!(zm.may_contain_gte(&Value::Integer(50), false)); // 100 >= 50
        assert!(zm.may_contain_gte(&Value::Integer(100), false)); // 100 >= 100
        assert!(!zm.may_contain_gte(&Value::Integer(101), false)); // 100 < 101
        assert!(zm.may_contain_lte(&Value::Integer(50), false)); // 10 <= 50
        assert!(zm.may_contain_lte(&Value::Integer(10), false)); // 10 <= 10
        assert!(!zm.may_contain_lte(&Value::Integer(9), false)); // 10 > 9
        assert!(zm.may_contain_eq(&Value::Integer(50), false));
        assert!(!zm.may_contain_eq(&Value::Integer(5), false));
        assert!(!zm.may_contain_eq(&Value::Integer(101), false));
    }

    #[test]
    fn zone_map_keeps_nan_cells_its_bounds_leave_out() {
        let zm = ZoneMap {
            min: Value::Float(1.0),
            max: Value::Float(2.0),
            null_count: 0,
            row_count: 3,
        };
        let nan = Value::Float(f64::NAN);
        assert!(zm.may_contain_gte(&Value::Float(5.0), true));
        assert!(!zm.may_contain_gte(&Value::Float(5.0), false));
        assert!(zm.may_contain_eq(&nan, true));
        assert!(!zm.may_contain_eq(&nan, false));
        assert!(zm.may_contain_lte(&nan, true));
        assert!(!zm.may_contain_lte(&Value::Float(0.5), true));
        assert!(!zm.may_contain_eq(&Value::Float(5.0), true));
    }

    #[test]
    fn a_zone_without_bounds_rules_out_only_a_volume_of_nulls() {
        let value = Value::Integer(5);
        for (null_count, may) in [(3, false), (2, true)] {
            let zone = ZoneMap {
                min: Value::Null(DataType::Integer),
                max: Value::Null(DataType::Integer),
                null_count,
                row_count: 3,
            };
            assert_eq!(zone.may_contain_gte(&value, false), may);
            assert_eq!(zone.may_contain_lte(&value, false), may);
            assert_eq!(zone.may_contain_eq(&value, false), may);
            assert!(!zone.all_pass(Operator::Gte, &value, false));
        }
    }
}
