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

use std::sync::Arc;

use ahash::AHashMap;

use crate::common::SmartString;
use crate::core::{DataType, Error, Result, Row, Schema, Value};

use super::super::column::{ColumnData, ZoneMap};
use super::super::format::{COL_BYTES, COL_DICTIONARY};
use super::super::row_ids::RowIds;
use super::super::stats::VolumeAggregateStats;
use super::{
    row_groups_of, row_order_of, timestamp_value, FrozenVolume, LazyColumns, UniqueIndexes,
    VolumeBlooms, VolumeMeta, GLOBAL_EVICTION_EPOCH,
};

/// Builder that accumulates rows and produces a FrozenVolume.
pub struct VolumeBuilder {
    schema: Schema,
    num_cols: usize,
    // Per-column accumulators
    acc: Accumulators,
    // Column type mapping
    col_storage: Vec<StorageKind>,
    // Dictionary maps for text columns
    dict_maps: Vec<AHashMap<SmartString, u32>>,
    dict_tables: Vec<Vec<SmartString>>,
    // Zone maps
    zone_maps: Vec<ZoneMap>,
    // Stats
    stats: VolumeAggregateStats,
    // Row IDs
    row_ids: Vec<i64>,
    /// The producer orders the rows itself, so ids need not ascend
    any_row_order: bool,
    // Sort tracking
    last_values: Vec<Option<i64>>,
    sorted: Vec<bool>,
    /// The primary key column while every flushed cell of it equals its row id
    row_id_column: Option<usize>,
    // Row count
    row_count: usize,
    /// Bloom filters fed as the cells arrive, when the producer asked for
    /// them; otherwise built over the columns at `finish`
    bloom: Option<Vec<super::column::ColumnBloomFilter>>,
    /// The row groups flushed out of the accumulators by a streaming
    /// producer, with their zone maps
    row_groups: Vec<super::column::RowGroupMeta>,
    /// Rows flushed out of the accumulators so far
    flushed_rows: usize,
    /// The first row refused for a value the volume cannot store; the
    /// build fails with it when its groups are flushed or it is finished
    refused: Option<Error>,
}

/// The accumulated cells of a builder's columns, by storage kind; a
/// streaming producer swaps a full set for an empty one and encodes it
/// while the next row group accumulates
pub(crate) struct Accumulators {
    kinds: Arc<[StorageKind]>,
    int_cols: Vec<Vec<i64>>,
    float_cols: Vec<Vec<f64>>,
    ts_cols: Vec<Vec<i64>>, // nanos since epoch
    bool_cols: Vec<Vec<bool>>,
    dict_cols: Vec<Vec<u32>>,
    #[allow(clippy::type_complexity)]
    bytes_cols: Vec<(Vec<u8>, Vec<(u64, u64)>)>, // (data, offsets)
    null_cols: Vec<Vec<bool>>,
}

impl Accumulators {
    /// An empty set of the same columns
    fn empty_like(&self) -> Self {
        Self {
            kinds: Arc::clone(&self.kinds),
            int_cols: vec![Vec::new(); self.int_cols.len()],
            float_cols: vec![Vec::new(); self.float_cols.len()],
            ts_cols: vec![Vec::new(); self.ts_cols.len()],
            bool_cols: vec![Vec::new(); self.bool_cols.len()],
            dict_cols: vec![Vec::new(); self.dict_cols.len()],
            bytes_cols: vec![(Vec::new(), Vec::new()); self.bytes_cols.len()],
            null_cols: vec![Vec::new(); self.null_cols.len()],
        }
    }

    /// Empties every column, capacity kept
    fn clear(&mut self) {
        for nulls in &mut self.null_cols {
            nulls.clear();
        }
        for v in &mut self.int_cols {
            v.clear();
        }
        for v in &mut self.float_cols {
            v.clear();
        }
        for v in &mut self.ts_cols {
            v.clear();
        }
        for v in &mut self.bool_cols {
            v.clear();
        }
        for v in &mut self.dict_cols {
            v.clear();
        }
        for (data, offsets) in &mut self.bytes_cols {
            data.clear();
            offsets.clear();
        }
    }

    /// The number of columns
    pub(crate) fn columns(&self) -> usize {
        self.kinds.len()
    }

    /// One column's cells in storage form
    pub(crate) fn cells(&self, col_idx: usize) -> TypedCells<'_> {
        let nulls = &self.null_cols[col_idx];
        match self.kinds[col_idx] {
            StorageKind::Int64(idx) => TypedCells::Int64 {
                values: &self.int_cols[idx],
                nulls,
            },
            StorageKind::Float64(idx) => TypedCells::Float64 {
                values: &self.float_cols[idx],
                nulls,
            },
            StorageKind::Timestamp(idx) => TypedCells::TimestampWords {
                values: &self.ts_cols[idx],
                nulls,
            },
            StorageKind::Boolean(idx) => TypedCells::Boolean {
                values: &self.bool_cols[idx],
                nulls,
            },
            StorageKind::Dictionary(idx) => TypedCells::Dictionary {
                ids: &self.dict_cols[idx],
                nulls,
            },
            StorageKind::Bytes(idx, _) => TypedCells::Bytes {
                data: &self.bytes_cols[idx].0,
                offsets: &self.bytes_cols[idx].1,
                nulls,
            },
        }
    }
}

/// One output column's cells for a batch of rows in the column's storage
/// form: what `VolumeBuilder::append_typed` takes instead of rows
pub enum TypedCells<'a> {
    Int64 {
        values: &'a [i64],
        nulls: &'a [bool],
    },
    Float64 {
        values: &'a [f64],
        nulls: &'a [bool],
    },
    /// Stored words, as `core::value::timestamp_code` gives them: not
    /// nanoseconds outside 1680-01-01 to 2254-01-01
    TimestampWords {
        values: &'a [i64],
        nulls: &'a [bool],
    },
    Boolean {
        values: &'a [bool],
        nulls: &'a [bool],
    },
    /// Ids in the builder's dictionary for the column, from `intern_text`
    Dictionary { ids: &'a [u32], nulls: &'a [bool] },
    /// Extension payloads without their type tag, as `ColumnData::Bytes`
    /// holds them
    Bytes {
        data: &'a [u8],
        offsets: &'a [(u64, u64)],
        nulls: &'a [bool],
    },
}

impl<'a> TypedCells<'a> {
    pub fn len(&self) -> usize {
        match self {
            TypedCells::Int64 { nulls, .. }
            | TypedCells::Float64 { nulls, .. }
            | TypedCells::TimestampWords { nulls, .. }
            | TypedCells::Boolean { nulls, .. }
            | TypedCells::Dictionary { nulls, .. }
            | TypedCells::Bytes { nulls, .. } => nulls.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn nulls(&self) -> &'a [bool] {
        match self {
            TypedCells::Int64 { nulls, .. }
            | TypedCells::Float64 { nulls, .. }
            | TypedCells::TimestampWords { nulls, .. }
            | TypedCells::Boolean { nulls, .. }
            | TypedCells::Dictionary { nulls, .. }
            | TypedCells::Bytes { nulls, .. } => nulls,
        }
    }

    /// The cells at `range`; a bytes column keeps its whole payload with
    /// the offsets of the range, which every consumer reads by offset
    pub fn slice(&self, range: std::ops::Range<usize>) -> TypedCells<'a> {
        match self {
            TypedCells::Int64 { values, nulls } => TypedCells::Int64 {
                values: &values[range.clone()],
                nulls: &nulls[range],
            },
            TypedCells::Float64 { values, nulls } => TypedCells::Float64 {
                values: &values[range.clone()],
                nulls: &nulls[range],
            },
            TypedCells::TimestampWords { values, nulls } => TypedCells::TimestampWords {
                values: &values[range.clone()],
                nulls: &nulls[range],
            },
            TypedCells::Boolean { values, nulls } => TypedCells::Boolean {
                values: &values[range.clone()],
                nulls: &nulls[range],
            },
            TypedCells::Dictionary { ids, nulls } => TypedCells::Dictionary {
                ids: &ids[range.clone()],
                nulls: &nulls[range],
            },
            TypedCells::Bytes {
                data,
                offsets,
                nulls,
            } => TypedCells::Bytes {
                data,
                offsets: &offsets[range.clone()],
                nulls: &nulls[range],
            },
        }
    }
}

/// Moves `min` and `max` to include `value`, the way `add_row` does cell
/// by cell: a null extent takes the value, otherwise the value replaces
/// the extent it lies beyond
fn extend_extents(min: &mut Value, max: &mut Value, value: &Value) {
    if min.is_null() {
        *min = value.clone();
        *max = value.clone();
        return;
    }
    if let Ok(std::cmp::Ordering::Less) = value.compare(min) {
        *min = value.clone();
    }
    if let Ok(std::cmp::Ordering::Greater) = value.compare(max) {
        *max = value.clone();
    }
}

/// Original and lowercase names to positions, one entry when they agree
fn column_name_map(column_names: &[String]) -> AHashMap<SmartString, usize> {
    column_names
        .iter()
        .enumerate()
        .flat_map(|(i, name)| {
            let lower = SmartString::from(name.to_lowercase());
            let original = SmartString::from(name.as_str());
            if lower == original {
                vec![(lower, i)]
            } else {
                vec![(original, i), (lower, i)]
            }
        })
        .collect()
}

/// The zone map of one row group over its typed cells, as
/// `ColumnData::zone_map_for_range` computes it over a column: text by the
/// dictionary's strings, an extension column without extents
fn group_zone_map(
    cells: &TypedCells<'_>,
    dict: Option<&[SmartString]>,
    ext_type: DataType,
) -> ZoneMap {
    let row_count = cells.len() as u32;
    let mut null_count = 0u32;
    let (min, max) = match cells {
        TypedCells::Int64 { values, nulls } => {
            let (mut lo, mut hi, mut seen) = (i64::MAX, i64::MIN, false);
            for (&v, &is_null) in values.iter().zip(*nulls) {
                if is_null {
                    null_count += 1;
                } else {
                    lo = lo.min(v);
                    hi = hi.max(v);
                    seen = true;
                }
            }
            if seen {
                (Value::Integer(lo), Value::Integer(hi))
            } else {
                (
                    Value::Null(DataType::Integer),
                    Value::Null(DataType::Integer),
                )
            }
        }
        TypedCells::Float64 { values, nulls } => {
            let (mut lo, mut hi, mut seen) = (f64::INFINITY, f64::NEG_INFINITY, false);
            for (&v, &is_null) in values.iter().zip(*nulls) {
                if is_null {
                    null_count += 1;
                } else if !v.is_nan() {
                    if !seen || v < lo {
                        lo = v;
                    }
                    if !seen || v > hi {
                        hi = v;
                    }
                    seen = true;
                }
            }
            if seen {
                (Value::Float(lo), Value::Float(hi))
            } else {
                (Value::Null(DataType::Float), Value::Null(DataType::Float))
            }
        }
        TypedCells::TimestampWords { values, nulls } => {
            let (mut lo, mut hi, mut seen) = (i64::MAX, i64::MIN, false);
            for (&v, &is_null) in values.iter().zip(*nulls) {
                if is_null {
                    null_count += 1;
                } else {
                    lo = lo.min(v);
                    hi = hi.max(v);
                    seen = true;
                }
            }
            if seen {
                (timestamp_value(lo), timestamp_value(hi))
            } else {
                (
                    Value::Null(DataType::Timestamp),
                    Value::Null(DataType::Timestamp),
                )
            }
        }
        TypedCells::Boolean { values, nulls } => {
            let (mut has_true, mut has_false) = (false, false);
            for (&v, &is_null) in values.iter().zip(*nulls) {
                if is_null {
                    null_count += 1;
                } else if v {
                    has_true = true;
                } else {
                    has_false = true;
                }
            }
            match (has_false, has_true) {
                (true, true) => (Value::Boolean(false), Value::Boolean(true)),
                (true, false) => (Value::Boolean(false), Value::Boolean(false)),
                (false, true) => (Value::Boolean(true), Value::Boolean(true)),
                (false, false) => (
                    Value::Null(DataType::Boolean),
                    Value::Null(DataType::Boolean),
                ),
            }
        }
        TypedCells::Dictionary { ids, nulls } => {
            let dict = dict.unwrap_or(&[]);
            let (mut lo, mut hi): (Option<&str>, Option<&str>) = (None, None);
            for (&id, &is_null) in ids.iter().zip(*nulls) {
                if is_null {
                    null_count += 1;
                    continue;
                }
                let s = dict.get(id as usize).map(|s| s.as_str()).unwrap_or("");
                lo = Some(match lo {
                    Some(cur) if cur <= s => cur,
                    _ => s,
                });
                hi = Some(match hi {
                    Some(cur) if cur >= s => cur,
                    _ => s,
                });
            }
            match (lo, hi) {
                (Some(lo), Some(hi)) => (Value::text(lo), Value::text(hi)),
                _ => (Value::Null(DataType::Text), Value::Null(DataType::Text)),
            }
        }
        TypedCells::Bytes { nulls, .. } => {
            null_count = nulls.iter().filter(|n| **n).count() as u32;
            (Value::Null(ext_type), Value::Null(ext_type))
        }
    };
    ZoneMap {
        min,
        max,
        null_count,
        row_count,
    }
}

#[derive(Clone, Copy)]
enum StorageKind {
    Int64(usize),           // index into int_cols
    Float64(usize),         // index into float_cols
    Timestamp(usize),       // index into ts_cols
    Boolean(usize),         // index into bool_cols
    Dictionary(usize),      // index into dict_cols
    Bytes(usize, DataType), // index into bytes_cols + ext type
}

/// Whether `value` is stored in `kind` as it is: NULL, or a value of the
/// column's type
#[inline]
fn stored_as(kind: StorageKind, value: &Value) -> bool {
    match (kind, value) {
        (_, Value::Null(_))
        | (StorageKind::Int64(_), Value::Integer(_))
        | (StorageKind::Float64(_), Value::Float(_))
        | (StorageKind::Timestamp(_), Value::Timestamp(_))
        | (StorageKind::Boolean(_), Value::Boolean(_))
        | (StorageKind::Dictionary(_), Value::Text(_)) => true,
        (StorageKind::Bytes(_, ext), value) => value.data_type() == ext,
        _ => false,
    }
}

impl VolumeBuilder {
    /// Create a new builder from a table schema.
    pub fn new(schema: &Schema) -> Self {
        let num_cols = schema.columns.len();
        let mut int_cols = Vec::new();
        let mut float_cols = Vec::new();
        let mut ts_cols = Vec::new();
        let mut bool_cols = Vec::new();
        let mut dict_cols = Vec::new();
        let mut bytes_cols = Vec::new();
        let mut col_storage = Vec::with_capacity(num_cols);
        let mut last_values = Vec::with_capacity(num_cols);
        let mut sorted = Vec::with_capacity(num_cols);

        for col in &schema.columns {
            match col.data_type {
                DataType::Integer => {
                    let idx = int_cols.len();
                    int_cols.push(Vec::new());
                    col_storage.push(StorageKind::Int64(idx));
                    last_values.push(None);
                    sorted.push(true);
                }
                DataType::Float => {
                    let idx = float_cols.len();
                    float_cols.push(Vec::new());
                    col_storage.push(StorageKind::Float64(idx));
                    last_values.push(None);
                    sorted.push(false); // floats: don't track sort
                }
                DataType::Timestamp => {
                    let idx = ts_cols.len();
                    ts_cols.push(Vec::new());
                    col_storage.push(StorageKind::Timestamp(idx));
                    last_values.push(None);
                    sorted.push(true);
                }
                DataType::Boolean => {
                    let idx = bool_cols.len();
                    bool_cols.push(Vec::new());
                    col_storage.push(StorageKind::Boolean(idx));
                    last_values.push(None);
                    sorted.push(false);
                }
                DataType::Text => {
                    let idx = dict_cols.len();
                    dict_cols.push(Vec::new());
                    col_storage.push(StorageKind::Dictionary(idx));
                    last_values.push(None);
                    sorted.push(false);
                }
                dt => {
                    // JSON, Vector, etc. → raw bytes
                    let idx = bytes_cols.len();
                    bytes_cols.push((Vec::new(), Vec::new()));
                    col_storage.push(StorageKind::Bytes(idx, dt));
                    last_values.push(None);
                    sorted.push(false);
                }
            }
        }

        let num_dict_cols = dict_cols.len();
        Self {
            schema: schema.clone(),
            num_cols,
            acc: Accumulators {
                kinds: Arc::from(col_storage.as_slice()),
                int_cols,
                float_cols,
                ts_cols,
                bool_cols,
                dict_cols,
                bytes_cols,
                null_cols: vec![Vec::new(); num_cols],
            },
            col_storage,
            dict_maps: vec![AHashMap::new(); num_dict_cols],
            dict_tables: vec![Vec::new(); num_dict_cols],
            zone_maps: (0..num_cols)
                .map(|_| ZoneMap {
                    min: Value::Null(DataType::Null),
                    max: Value::Null(DataType::Null),
                    null_count: 0,
                    row_count: 0,
                })
                .collect(),
            stats: VolumeAggregateStats::new(num_cols),
            row_ids: Vec::new(),
            any_row_order: false,
            last_values,
            sorted,
            row_id_column: schema.pk_column_index(),
            row_count: 0,
            bloom: None,
            row_groups: Vec::new(),
            flushed_rows: 0,
            refused: None,
        }
    }

    /// Size the row ids for `rows`, the count a producer knows up front,
    /// so the volume keeps them without the growth of their batches
    pub fn reserve_rows(&mut self, rows: usize) {
        self.row_ids.reserve_exact(rows);
    }

    /// Feed the bloom filters a row group at a time as each is flushed,
    /// from `add_row` and `append_typed` alike, instead of building them
    /// over the columns at the end; a streaming producer, whose columns
    /// leave the accumulators group by group, needs this
    pub fn feed_bloom_filters(&mut self, expected_rows: usize) {
        self.bloom = Some(
            (0..self.num_cols)
                .map(|_| super::column::ColumnBloomFilter::new(expected_rows.max(1)))
                .collect(),
        );
    }

    /// Rows added so far
    pub fn row_count(&self) -> usize {
        self.row_count
    }

    /// A text column's dictionary so far; None for another column
    pub fn dictionary(&self, col_idx: usize) -> Option<&[SmartString]> {
        match self.col_storage.get(col_idx) {
            Some(StorageKind::Dictionary(idx)) => Some(&self.dict_tables[*idx]),
            _ => None,
        }
    }

    /// Rows in the accumulators, not yet flushed
    pub fn group_len(&self) -> usize {
        self.row_count - self.flushed_rows
    }

    /// An empty set of accumulators of this builder's columns, for
    /// `flush_group_into`
    pub(crate) fn spare_accumulators(&self) -> Accumulators {
        self.acc.empty_like()
    }

    /// Records the accumulated rows as one row group with its zone maps
    /// and swaps the accumulators with `spare`, emptied first, capacity
    /// kept: `spare` then holds the group's cells. The row ids,
    /// dictionaries, extents, stats and sortedness stay: they are the
    /// volume's. Returns the group's rows, none when nothing accumulated
    pub(crate) fn flush_group_into(&mut self, spare: &mut Accumulators) -> Result<usize> {
        if let Some(e) = &self.refused {
            return Err(e.clone());
        }
        let rows = self.group_len();
        if rows == 0 {
            return Ok(0);
        }
        let mut zone_maps = Vec::with_capacity(self.num_cols);
        for col_idx in 0..self.num_cols {
            let cells = self.group_cells(col_idx);
            let dict = match self.col_storage[col_idx] {
                StorageKind::Dictionary(idx) => Some(self.dict_tables[idx].as_slice()),
                _ => None,
            };
            let ext_type = match self.col_storage[col_idx] {
                StorageKind::Bytes(_, ext_type) => ext_type,
                _ => DataType::Null,
            };
            zone_maps.push(group_zone_map(&cells, dict, ext_type));
        }
        self.row_groups.push(super::column::RowGroupMeta {
            start_idx: self.flushed_rows as u32,
            end_idx: self.row_count as u32,
            zone_maps,
        });
        self.check_row_id_column();
        self.flushed_rows = self.row_count;
        self.feed_group_blooms();
        spare.clear();
        std::mem::swap(&mut self.acc, spare);
        Ok(rows)
    }

    /// Drops `row_id_column` when a cell of the accumulated group is NULL
    /// or differs from the row id at its position
    fn check_row_id_column(&mut self) {
        let Some(col_idx) = self.row_id_column else {
            return;
        };
        let ids = &self.row_ids[self.flushed_rows..self.row_count];
        let equal = match self.acc.cells(col_idx) {
            TypedCells::Int64 { values, nulls } => values == ids && !nulls.contains(&true),
            _ => false,
        };
        if !equal {
            self.row_id_column = None;
        }
    }

    /// Adds every stored cell of the accumulated group to the fed bloom
    /// filters, a column at a time
    fn feed_group_blooms(&mut self) {
        let Some(blooms) = &mut self.bloom else {
            return;
        };
        for (col_idx, bloom) in blooms.iter_mut().enumerate() {
            match self.acc.cells(col_idx) {
                TypedCells::Int64 { values, nulls } => {
                    for (&v, &null) in values.iter().zip(nulls) {
                        if !null {
                            bloom.add_i64(v);
                        }
                    }
                }
                TypedCells::Float64 { values, nulls } => {
                    for (&v, &null) in values.iter().zip(nulls) {
                        if !null {
                            bloom.add_f64(v);
                        }
                    }
                }
                TypedCells::TimestampWords { values, nulls } => {
                    for (&v, &null) in values.iter().zip(nulls) {
                        if !null {
                            bloom.add_timestamp_word(v);
                        }
                    }
                }
                TypedCells::Boolean { values, nulls } => {
                    for (&v, &null) in values.iter().zip(nulls) {
                        if !null {
                            bloom.add_bool(v);
                        }
                    }
                }
                TypedCells::Dictionary { ids, nulls } => {
                    let dict = match self.col_storage[col_idx] {
                        StorageKind::Dictionary(idx) => self.dict_tables[idx].as_slice(),
                        _ => &[],
                    };
                    for (&id, &null) in ids.iter().zip(nulls) {
                        if let Some(text) = dict.get(id as usize).filter(|_| !null) {
                            bloom.add_str(text.as_str());
                        }
                    }
                }
                TypedCells::Bytes { nulls, .. } => {
                    for &null in nulls {
                        if !null {
                            bloom.add_extension_noop();
                        }
                    }
                }
            }
        }
    }

    /// The accumulated cells of one column in storage form
    pub(crate) fn group_cells(&self, col_idx: usize) -> TypedCells<'_> {
        self.acc.cells(col_idx)
    }

    /// The decoded length of the widest column block the accumulated rows
    /// would make, exact
    pub(crate) fn widest_group_block(&self) -> usize {
        (0..self.num_cols)
            .map(|col_idx| super::format::typed_block_len(&self.acc.cells(col_idx)))
            .max()
            .unwrap_or(0)
    }

    /// The column's storage type tag and extension type tag, as the
    /// metadata records them
    pub fn column_kind(&self, col_idx: usize) -> (u8, u8) {
        match self.col_storage[col_idx] {
            StorageKind::Int64(_) => (super::format::COL_INT64, 0),
            StorageKind::Float64(_) => (super::format::COL_FLOAT64, 0),
            StorageKind::Timestamp(_) => (super::format::COL_TIMESTAMP, 0),
            StorageKind::Boolean(_) => (super::format::COL_BOOLEAN, 0),
            StorageKind::Dictionary(_) => (COL_DICTIONARY, 0),
            StorageKind::Bytes(_, ext_type) => (COL_BYTES, ext_type as u8),
        }
    }

    /// The volume's metadata, bloom filters and dictionaries once every row
    /// has been flushed by a streaming producer in groups of `group_rows`:
    /// what `finish` computes, without the columns. Row groups are kept
    /// only for a volume of more than one group, as `finish` keeps them
    pub fn finish_streamed(
        mut self,
        group_rows: usize,
    ) -> Result<(VolumeMeta, VolumeBlooms, Vec<Vec<SmartString>>)> {
        if let Some(e) = self.refused.take() {
            return Err(e);
        }
        if self.flushed_rows != self.row_count {
            return Err(Error::internal("rows left in the accumulators at finish"));
        }
        let bloom_filters = self
            .bloom
            .take()
            .ok_or_else(|| Error::internal("streamed volume without fed bloom filters"))
            .map(VolumeBlooms::resident)?;
        let row_order = self.row_order()?;
        let column_names: Vec<String> =
            self.schema.columns.iter().map(|c| c.name.clone()).collect();
        let column_types: Vec<DataType> = self.schema.columns.iter().map(|c| c.data_type).collect();
        let column_name_map = column_name_map(&column_names);
        let row_groups = if self.row_count > group_rows {
            std::mem::take(&mut self.row_groups)
        } else {
            Vec::new()
        };
        let meta = VolumeMeta {
            zone_maps: std::mem::take(&mut self.zone_maps),
            stats: std::mem::replace(&mut self.stats, VolumeAggregateStats::new(0)),
            row_count: self.row_count,
            column_names,
            column_types,
            row_ids: Arc::new(RowIds::from(std::mem::take(&mut self.row_ids))),
            row_order: std::sync::OnceLock::from(row_order),
            locator: None,
            sorted_columns: std::mem::take(&mut self.sorted),
            row_id_column: self.row_id_column,
            column_name_map,
            row_groups,
            group_rows,
            file_identity: std::sync::OnceLock::new(),
            legacy_timestamps: Vec::new(),
            bounds_of_cells: true,
        };
        Ok((meta, bloom_filters, std::mem::take(&mut self.dict_tables)))
    }

    /// The permutation lookups need when the row ids do not ascend; an
    /// error when they do not and the producer did not say so
    fn row_order(&self) -> Result<Option<Box<[u32]>>> {
        if self.row_ids.windows(2).all(|w| w[0] < w[1]) {
            return Ok(None);
        }
        if !self.any_row_order {
            return Err(Error::internal(
                "volume rows were not added in ascending row id order",
            ));
        }
        let order = row_order_of(&self.row_ids);
        if order
            .windows(2)
            .any(|w| self.row_ids[w[0] as usize] == self.row_ids[w[1] as usize])
        {
            return Err(Error::internal("volume rows repeat a row id"));
        }
        Ok(Some(order))
    }

    /// Accept rows in the order the producer chose; lookups by row id then
    /// go through a sorted permutation instead of the ids themselves
    pub fn allow_any_row_order(&mut self) {
        self.any_row_order = true;
    }

    /// The id of `text` in the column's dictionary, added when new. A new
    /// entry also moves the column's text extents, since the minimum and
    /// maximum of a text column change only with a new distinct value
    pub fn intern_text(&mut self, col_idx: usize, text: &str) -> Result<u32> {
        let idx = match self.col_storage.get(col_idx) {
            Some(StorageKind::Dictionary(idx)) => *idx,
            _ => return Err(Error::internal("intern_text on a column that is not text")),
        };
        if let Some(&id) = self.dict_maps[idx].get(text) {
            return Ok(id);
        }
        let id = self.dict_tables[idx].len() as u32;
        let entry = SmartString::from(text);
        self.dict_tables[idx].push(entry.clone());
        self.dict_maps[idx].insert(entry.clone(), id);
        let value = Value::Text(entry);
        let zone = &mut self.zone_maps[col_idx];
        extend_extents(&mut zone.min, &mut zone.max, &value);
        let stats = &mut self.stats.columns[col_idx];
        extend_extents(&mut stats.min, &mut stats.max, &value);
        Ok(id)
    }

    /// Appends a batch of rows given column by column in storage form, the
    /// volume `add_row` would build from the same rows: one entry per
    /// schema column, each with as many cells as `row_ids`, text as ids
    /// from `intern_text`
    pub fn append_typed(&mut self, row_ids: &[i64], columns: &[TypedCells<'_>]) -> Result<()> {
        let rows = row_ids.len();
        if columns.len() != self.num_cols {
            return Err(Error::internal(
                "typed batch does not cover the volume's columns",
            ));
        }
        for (col_idx, cells) in columns.iter().enumerate() {
            let matches = matches!(
                (self.col_storage[col_idx], cells),
                (StorageKind::Int64(_), TypedCells::Int64 { .. })
                    | (StorageKind::Float64(_), TypedCells::Float64 { .. })
                    | (StorageKind::Timestamp(_), TypedCells::TimestampWords { .. })
                    | (StorageKind::Boolean(_), TypedCells::Boolean { .. })
                    | (StorageKind::Dictionary(_), TypedCells::Dictionary { .. })
                    | (StorageKind::Bytes(..), TypedCells::Bytes { .. })
            );
            if !matches || cells.len() != rows {
                return Err(Error::internal(
                    "typed batch column does not match the column's storage",
                ));
            }
        }
        for (col_idx, cells) in columns.iter().enumerate() {
            match (self.col_storage[col_idx], cells) {
                (StorageKind::Int64(idx), TypedCells::Int64 { values, nulls }) => {
                    self.append_i64_cells(col_idx, idx, false, values, nulls)
                }
                (StorageKind::Timestamp(idx), TypedCells::TimestampWords { values, nulls }) => {
                    self.append_i64_cells(col_idx, idx, true, values, nulls)
                }
                (StorageKind::Float64(idx), TypedCells::Float64 { values, nulls }) => {
                    self.append_f64_cells(col_idx, idx, values, nulls)
                }
                (StorageKind::Boolean(idx), TypedCells::Boolean { values, nulls }) => {
                    self.append_bool_cells(col_idx, idx, values, nulls)
                }
                (StorageKind::Dictionary(idx), TypedCells::Dictionary { ids, nulls }) => {
                    self.append_dict_cells(col_idx, idx, ids, nulls)
                }
                (
                    StorageKind::Bytes(idx, ext_type),
                    TypedCells::Bytes {
                        data,
                        offsets,
                        nulls,
                    },
                ) => self.append_bytes_cells(col_idx, idx, ext_type, data, offsets, nulls),
                _ => unreachable!("typed batch columns were checked against the storage"),
            }
        }
        self.row_ids.extend_from_slice(row_ids);
        self.stats.total_rows += rows as u64;
        self.stats.live_rows += rows as u64;
        self.row_count += rows;
        Ok(())
    }

    fn append_i64_cells(
        &mut self,
        col_idx: usize,
        idx: usize,
        timestamps: bool,
        values: &[i64],
        nulls: &[bool],
    ) {
        let target = if timestamps {
            &mut self.acc.ts_cols[idx]
        } else {
            &mut self.acc.int_cols[idx]
        };
        let zone = &mut self.zone_maps[col_idx];
        let null_col = &mut self.acc.null_cols[col_idx];
        zone.row_count += values.len() as u32;
        let (mut lo, mut hi, mut sum, mut count) = (i64::MAX, i64::MIN, 0i128, 0u64);
        for (&v, &is_null) in values.iter().zip(nulls) {
            null_col.push(is_null);
            if is_null {
                zone.null_count += 1;
                self.sorted[col_idx] = false;
                target.push(0);
                continue;
            }
            lo = lo.min(v);
            hi = hi.max(v);
            sum += v as i128;
            count += 1;
            if self.sorted[col_idx] {
                if let Some(last) = self.last_values[col_idx]
                    && v < last
                {
                    self.sorted[col_idx] = false;
                }
                self.last_values[col_idx] = Some(v);
            }
            target.push(v);
        }
        if count == 0 {
            return;
        }
        let stats = &mut self.stats.columns[col_idx];
        stats.non_null_count += count;
        let (lo_value, hi_value) = if timestamps {
            (timestamp_value(lo), timestamp_value(hi))
        } else {
            stats.sum_int += sum;
            stats.numeric_count += count;
            (Value::Integer(lo), Value::Integer(hi))
        };
        extend_extents(&mut zone.min, &mut zone.max, &lo_value);
        extend_extents(&mut zone.min, &mut zone.max, &hi_value);
        extend_extents(&mut stats.min, &mut stats.max, &lo_value);
        extend_extents(&mut stats.min, &mut stats.max, &hi_value);
    }

    fn append_f64_cells(&mut self, col_idx: usize, idx: usize, values: &[f64], nulls: &[bool]) {
        let target = &mut self.acc.float_cols[idx];
        let zone = &mut self.zone_maps[col_idx];
        let stats = &mut self.stats.columns[col_idx];
        let null_col = &mut self.acc.null_cols[col_idx];
        zone.row_count += values.len() as u32;
        let (mut lo, mut hi, mut count) = (f64::INFINITY, f64::NEG_INFINITY, 0u64);
        for (&v, &is_null) in values.iter().zip(nulls) {
            null_col.push(is_null);
            if is_null {
                zone.null_count += 1;
                self.sorted[col_idx] = false;
                target.push(0.0);
                continue;
            }
            target.push(v);
            // NaN counts for nothing, as in add_row: it neither sums nor
            // bounds the column
            if v.is_nan() {
                continue;
            }
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
            // The running sum takes each value in row order, as add_row
            // does: a batch summed on its own can overflow where the
            // running sum does not
            stats.sum_float += v;
            count += 1;
        }
        if count == 0 {
            return;
        }
        stats.non_null_count += count;
        stats.numeric_count += count;
        let (lo_value, hi_value) = (Value::Float(lo), Value::Float(hi));
        extend_extents(&mut zone.min, &mut zone.max, &lo_value);
        extend_extents(&mut zone.min, &mut zone.max, &hi_value);
        extend_extents(&mut stats.min, &mut stats.max, &lo_value);
        extend_extents(&mut stats.min, &mut stats.max, &hi_value);
    }

    fn append_bool_cells(&mut self, col_idx: usize, idx: usize, values: &[bool], nulls: &[bool]) {
        let target = &mut self.acc.bool_cols[idx];
        let zone = &mut self.zone_maps[col_idx];
        let null_col = &mut self.acc.null_cols[col_idx];
        zone.row_count += values.len() as u32;
        let (mut any_true, mut any_false, mut count) = (false, false, 0u64);
        for (&v, &is_null) in values.iter().zip(nulls) {
            null_col.push(is_null);
            if is_null {
                zone.null_count += 1;
                self.sorted[col_idx] = false;
                target.push(false);
                continue;
            }
            any_true |= v;
            any_false |= !v;
            count += 1;
            target.push(v);
        }
        if count == 0 {
            return;
        }
        let stats = &mut self.stats.columns[col_idx];
        stats.non_null_count += count;
        stats.numeric_count += count;
        stats.sum_int += values
            .iter()
            .zip(nulls)
            .filter(|(v, is_null)| **v && !**is_null)
            .count() as i128;
        let (lo_value, hi_value) = (Value::Boolean(!any_false), Value::Boolean(any_true));
        extend_extents(&mut zone.min, &mut zone.max, &lo_value);
        extend_extents(&mut zone.min, &mut zone.max, &hi_value);
        extend_extents(&mut stats.min, &mut stats.max, &lo_value);
        extend_extents(&mut stats.min, &mut stats.max, &hi_value);
    }

    fn append_dict_cells(&mut self, col_idx: usize, idx: usize, ids: &[u32], nulls: &[bool]) {
        let target = &mut self.acc.dict_cols[idx];
        let zone = &mut self.zone_maps[col_idx];
        let null_col = &mut self.acc.null_cols[col_idx];
        zone.row_count += ids.len() as u32;
        let mut count = 0u64;
        for (&id, &is_null) in ids.iter().zip(nulls) {
            null_col.push(is_null);
            if is_null {
                zone.null_count += 1;
                self.sorted[col_idx] = false;
                target.push(0);
                continue;
            }
            count += 1;
            target.push(id);
        }
        // The extents moved when the ids were interned
        self.stats.columns[col_idx].non_null_count += count;
    }

    fn append_bytes_cells(
        &mut self,
        col_idx: usize,
        idx: usize,
        ext_type: DataType,
        data: &[u8],
        offsets: &[(u64, u64)],
        nulls: &[bool],
    ) {
        let (target_data, target_offsets) = &mut self.acc.bytes_cols[idx];
        let zone = &mut self.zone_maps[col_idx];
        let stats = &mut self.stats.columns[col_idx];
        let null_col = &mut self.acc.null_cols[col_idx];
        zone.row_count += offsets.len() as u32;
        for (&(offset, length), &is_null) in offsets.iter().zip(nulls) {
            null_col.push(is_null);
            if is_null {
                zone.null_count += 1;
                self.sorted[col_idx] = false;
                target_offsets.push((0, 0));
                continue;
            }
            let payload = &data[offset as usize..(offset + length) as usize];
            target_offsets.push((target_data.len() as u64, length));
            target_data.extend_from_slice(payload);
            stats.non_null_count += 1;
            // Extension values compare equal or not at all, so the first
            // non-null value is the column's minimum and maximum for good
            if zone.min.is_null() || stats.min.is_null() {
                let mut tagged = Vec::with_capacity(1 + payload.len());
                tagged.push(ext_type as u8);
                tagged.extend_from_slice(payload);
                let value = Value::Extension(crate::common::CompactArc::from(tagged));
                if zone.min.is_null() {
                    zone.min = value.clone();
                    zone.max = value.clone();
                }
                if stats.min.is_null() {
                    stats.min = value.clone();
                    stats.max = value;
                }
            }
        }
    }

    /// Create a builder with pre-allocated capacity.
    pub fn with_capacity(schema: &Schema, capacity: usize) -> Self {
        let mut builder = Self::new(schema);
        builder.row_ids.reserve(capacity);
        for nulls in &mut builder.acc.null_cols {
            nulls.reserve(capacity);
        }
        for v in &mut builder.acc.int_cols {
            v.reserve(capacity);
        }
        for v in &mut builder.acc.float_cols {
            v.reserve(capacity);
        }
        for v in &mut builder.acc.ts_cols {
            v.reserve(capacity);
        }
        for v in &mut builder.acc.bool_cols {
            v.reserve(capacity);
        }
        for v in &mut builder.acc.dict_cols {
            v.reserve(capacity);
        }
        builder
    }

    /// Add a row to the volume.
    pub fn add_row(&mut self, row_id: i64, row: &Row) {
        // A value written before its column changed type is stored as its
        // cast to the column's type; a TIMESTAMP no table stores refuses the
        // row before any column takes it
        if !row
            .as_slice()
            .iter()
            .zip(&self.col_storage)
            .all(|(value, &kind)| match (kind, value) {
                (StorageKind::Timestamp(_), Value::Timestamp(t)) => {
                    crate::core::value::timestamp_fits(t)
                }
                _ => stored_as(kind, value),
            })
        {
            // One rule with the checks that run before a load or a restore writes
            let cast = self.cast_row(row);
            let unstorable = cast
                .iter()
                .zip(&self.col_storage)
                .find_map(|(value, kind)| {
                    let stamp = matches!(kind, StorageKind::Timestamp(_));
                    stamp.then(|| crate::core::value::unstored_timestamp(value))?
                });
            if let Some(Err(e)) = unstorable.map(crate::core::value::timestamp_in_range) {
                self.refused
                    .get_or_insert_with(|| Error::internal(format!("row {row_id}: {e}")));
                return;
            }
            return self.add_row(row_id, &cast);
        }
        self.row_ids.push(row_id);
        self.stats.total_rows += 1;
        self.stats.live_rows += 1;

        for col_idx in 0..self.num_cols {
            let value = row.get(col_idx).unwrap_or(&Value::Null(DataType::Null));

            self.zone_maps[col_idx].row_count += 1;
            let is_null = value.is_null();
            self.acc.null_cols[col_idx].push(is_null);

            if is_null {
                self.zone_maps[col_idx].null_count += 1;
                // NULL placeholder (0) breaks sorted-order invariant that
                // binary search requires. Mark column unsorted.
                self.sorted[col_idx] = false;
                // Push placeholder for null
                match self.col_storage[col_idx] {
                    StorageKind::Int64(idx) => self.acc.int_cols[idx].push(0),
                    StorageKind::Float64(idx) => self.acc.float_cols[idx].push(0.0),
                    StorageKind::Timestamp(idx) => self.acc.ts_cols[idx].push(0),
                    StorageKind::Boolean(idx) => self.acc.bool_cols[idx].push(false),
                    StorageKind::Dictionary(idx) => self.acc.dict_cols[idx].push(0),
                    StorageKind::Bytes(idx, _) => {
                        self.acc.bytes_cols[idx].1.push((0, 0));
                    }
                }
                continue;
            }

            // Skip NaN for both stats and zone maps — NaN poisons sum_float
            // (NaN + x = NaN) and corrupts zm.max (compare_floats treats NaN
            // as greater-than-all). Row-group zone maps handle NaN separately.
            let is_nan = matches!(value, Value::Float(f) if f.is_nan());
            if !is_nan {
                self.stats.columns[col_idx].accumulate(value);
            }

            if !is_nan {
                let zm = &mut self.zone_maps[col_idx];
                if zm.min.is_null() {
                    zm.min = value.clone();
                    zm.max = value.clone();
                } else {
                    if let Ok(std::cmp::Ordering::Less) = value.compare(&zm.min) {
                        zm.min = value.clone();
                    }
                    if let Ok(std::cmp::Ordering::Greater) = value.compare(&zm.max) {
                        zm.max = value.clone();
                    }
                }
            }

            // Store in typed column
            match self.col_storage[col_idx] {
                StorageKind::Int64(idx) => {
                    let v = match value {
                        Value::Integer(i) => *i,
                        _ => 0,
                    };
                    // Track sortedness
                    if self.sorted[col_idx] {
                        if let Some(last) = self.last_values[col_idx]
                            && v < last
                        {
                            self.sorted[col_idx] = false;
                        }
                        self.last_values[col_idx] = Some(v);
                    }
                    self.acc.int_cols[idx].push(v);
                }
                StorageKind::Float64(idx) => {
                    let v = match value {
                        Value::Float(f) => *f,
                        _ => 0.0,
                    };
                    self.acc.float_cols[idx].push(v);
                }
                StorageKind::Timestamp(idx) => {
                    // The row was checked on entry, so every TIMESTAMP fits
                    let nanos = match value {
                        Value::Timestamp(ts) => {
                            crate::core::value::timestamp_code(ts).unwrap_or_default()
                        }
                        _ => 0,
                    };
                    if self.sorted[col_idx] {
                        if let Some(last) = self.last_values[col_idx]
                            && nanos < last
                        {
                            self.sorted[col_idx] = false;
                        }
                        self.last_values[col_idx] = Some(nanos);
                    }
                    self.acc.ts_cols[idx].push(nanos);
                }
                StorageKind::Boolean(idx) => {
                    let v = match value {
                        Value::Boolean(b) => *b,
                        _ => false,
                    };
                    self.acc.bool_cols[idx].push(v);
                }
                StorageKind::Dictionary(idx) => {
                    let s = match value {
                        Value::Text(s) => s.clone(),
                        _ => SmartString::from(""),
                    };
                    let dict_id = if let Some(&id) = self.dict_maps[idx].get(&s) {
                        id
                    } else {
                        let id = self.dict_tables[idx].len() as u32;
                        self.dict_tables[idx].push(s.clone());
                        self.dict_maps[idx].insert(s, id);
                        id
                    };
                    self.acc.dict_cols[idx].push(dict_id);
                }
                StorageKind::Bytes(idx, _) => {
                    let bytes = match value {
                        Value::Extension(data) if data.len() > 1 => {
                            &data[1..] // skip type tag
                        }
                        _ => &[],
                    };
                    let offset = self.acc.bytes_cols[idx].0.len() as u64;
                    let length = bytes.len() as u64;
                    self.acc.bytes_cols[idx].0.extend_from_slice(bytes);
                    self.acc.bytes_cols[idx].1.push((offset, length));
                }
            }
        }
        self.row_count += 1;
    }

    /// `row` with each value of another type than its column's cast to the
    /// column's type, NULL where the cast gives none
    #[cold]
    fn cast_row(&self, row: &Row) -> Row {
        Row::from_values(
            row.iter()
                .zip(&self.col_storage)
                .zip(&self.schema.columns)
                .map(|((value, &kind), column)| {
                    if stored_as(kind, value) {
                        return value.clone();
                    }
                    let cast = value.coerce_to_type(column.data_type);
                    if stored_as(kind, &cast) {
                        cast
                    } else {
                        Value::Null(column.data_type)
                    }
                })
                .collect(),
        )
    }

    /// Freeze the builder into a FrozenVolume. Rows must have been added
    /// in ascending row id order; any other order is an error
    pub fn finish(mut self) -> Result<FrozenVolume> {
        if let Some(e) = self.refused.take() {
            return Err(e);
        }
        debug_assert_eq!(self.row_ids.len(), self.row_count);
        if self.flushed_rows != 0 {
            return Err(Error::internal(
                "a builder whose groups were flushed does not finish in memory",
            ));
        }
        self.feed_group_blooms();
        self.check_row_id_column();
        let mut columns = Vec::with_capacity(self.num_cols);
        let mut sorted_columns = Vec::with_capacity(self.num_cols);

        for col_idx in 0..self.num_cols {
            let nulls = std::mem::take(&mut self.acc.null_cols[col_idx]);
            sorted_columns.push(self.sorted[col_idx]);

            let col_data = match self.col_storage[col_idx] {
                StorageKind::Int64(idx) => ColumnData::Int64 {
                    values: std::mem::take(&mut self.acc.int_cols[idx]),
                    nulls,
                },
                StorageKind::Float64(idx) => ColumnData::Float64 {
                    values: std::mem::take(&mut self.acc.float_cols[idx]),
                    nulls,
                },
                StorageKind::Timestamp(idx) => ColumnData::TimestampWords {
                    values: std::mem::take(&mut self.acc.ts_cols[idx]),
                    nulls,
                },
                StorageKind::Boolean(idx) => ColumnData::Boolean {
                    values: std::mem::take(&mut self.acc.bool_cols[idx]),
                    nulls,
                },
                StorageKind::Dictionary(idx) => ColumnData::Dictionary {
                    ids: std::mem::take(&mut self.acc.dict_cols[idx]),
                    dictionary: Arc::from(std::mem::take(&mut self.dict_tables[idx])),
                    nulls,
                },
                StorageKind::Bytes(idx, ext_type) => {
                    let (data, offsets) = std::mem::take(&mut self.acc.bytes_cols[idx]);
                    ColumnData::Bytes {
                        data,
                        offsets,
                        ext_type,
                        nulls,
                    }
                }
            };
            columns.push(col_data);
        }

        let column_names: Vec<String> =
            self.schema.columns.iter().map(|c| c.name.clone()).collect();
        let column_types: Vec<DataType> = self.schema.columns.iter().map(|c| c.data_type).collect();

        // Build bloom filters from column data using typed methods
        // to avoid allocating a Value per cell (saves ~500K allocs for 100K rows).
        let fed = self.bloom.take();
        let bloom_filters: Vec<super::column::ColumnBloomFilter> = columns
            .iter()
            .enumerate()
            .map(|(col_idx, col)| {
                if let Some(fed) = &fed {
                    return fed[col_idx].clone();
                }
                let mut bf = super::column::ColumnBloomFilter::new(self.row_count.max(1));
                for i in 0..self.row_count {
                    if col.is_null(i) {
                        continue;
                    }
                    match col {
                        super::column::ColumnData::Int64 { values, .. } => {
                            bf.add_i64(values[i]);
                        }
                        super::column::ColumnData::Float64 { values, .. } => {
                            bf.add_f64(values[i]);
                        }
                        super::column::ColumnData::TimestampWords { values, .. } => {
                            bf.add_timestamp_word(values[i]);
                        }
                        super::column::ColumnData::Boolean { values, .. } => {
                            bf.add_bool(values[i]);
                        }
                        super::column::ColumnData::Dictionary {
                            ids, dictionary, ..
                        } => {
                            let dict_id = ids[i] as usize;
                            if dict_id < dictionary.len() {
                                bf.add_str(dictionary[dict_id].as_str());
                            }
                        }
                        super::column::ColumnData::Bytes { .. } => {
                            // Extension types (JSON, Vector) all hash to tag 0
                            // in hash_value (no payload). Insert the same no-op
                            // hash directly — avoids constructing
                            // Value::Extension(CompactArc) per cell.
                            bf.add_extension_noop();
                        }
                    }
                }
                bf
            })
            .collect();

        // Row ids name the payload at each position: lookups binary search
        // ascending ids, and otherwise a permutation only a producer that
        // ordered the rows itself gets to need
        let row_order = self.row_order()?;
        let column_name_map = column_name_map(&column_names);

        let row_groups = row_groups_of(&columns, self.row_count, super::column::ROW_GROUP_SIZE);

        Ok(FrozenVolume {
            columns: LazyColumns::eager(columns, column_types.clone()),
            meta: Arc::new(VolumeMeta {
                zone_maps: self.zone_maps,
                stats: self.stats,
                row_count: self.row_count,
                column_names,
                column_types,
                row_ids: Arc::new(RowIds::from(self.row_ids)),
                row_order: std::sync::OnceLock::from(row_order),
                locator: None,
                sorted_columns,
                row_id_column: self.row_id_column,
                column_name_map,
                row_groups,
                group_rows: super::column::ROW_GROUP_SIZE,
                file_identity: std::sync::OnceLock::new(),
                legacy_timestamps: Vec::new(),
                bounds_of_cells: true,
            }),
            blooms: Arc::new(VolumeBlooms::resident(bloom_filters)),
            unique_indices: Arc::new(UniqueIndexes::new(crate::common::KeyMap::default())),
            last_access_epoch: std::sync::atomic::AtomicU64::new(
                GLOBAL_EVICTION_EPOCH.load(std::sync::atomic::Ordering::Relaxed),
            ),
        })
    }
}
