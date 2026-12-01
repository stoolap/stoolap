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

//! Moves rows from sealed volumes into a `VolumeBuilder` column by column.
//!
//! Compaction names its output rows as references (row id, input, row
//! index) in output order. A transfer takes them in bounded batches:
//! for each batch it holds one handle per (input, row group) the batch
//! touches, gathers every output column from the handles' typed columns
//! into a scratch buffer of the column's storage form, and appends the
//! batch to the builder in one call. No `Row` or `Value` is built for a
//! cell whose source has the output's type; a text cell moves as a
//! dictionary id through a per-input remap that copies a string into the
//! output's dictionary once per distinct entry.
//!
//! A handle borrows a column the input already holds decoded and reads
//! any other column one row group at a time through the decoded group
//! cache, so an input is never decoded whole for the transfer and never
//! promoted to resident by it. The handles held at once are those of the
//! current batch; their decoded bytes are counted apart from the cache's
//! budget, since a group the cache lets go lives on while a handle holds
//! it.

use std::sync::Arc;

use chrono::{DateTime, Utc};

use crate::common::KeyMap;

use crate::core::{DataType, Error, Result, Schema, Value};

use super::column::ColumnData;
use super::writer::{ColSource, ColumnMapping, FrozenVolume, TypedCells, VolumeBuilder};

/// Where a transfer's batches go: a builder in memory or a file writer.
/// Text reaches the sink as ids of its own dictionary, from `intern_text`
pub trait TypedSink {
    fn intern_text(&mut self, col_idx: usize, text: &str) -> Result<u32>;
    fn append_typed(&mut self, row_ids: &[i64], columns: &[TypedCells<'_>]) -> Result<()>;
}

impl TypedSink for VolumeBuilder {
    fn intern_text(&mut self, col_idx: usize, text: &str) -> Result<u32> {
        VolumeBuilder::intern_text(self, col_idx, text)
    }

    fn append_typed(&mut self, row_ids: &[i64], columns: &[TypedCells<'_>]) -> Result<()> {
        VolumeBuilder::append_typed(self, row_ids, columns)
    }
}

/// Rows a transfer moves per batch: the bound on the handles held at once
/// and on the scratch buffers
pub const TRANSFER_BATCH_ROWS: usize = 4096;

/// The groups of one input a transfer keeps decoded beyond the ones the
/// batch reads: a merge in key order walks each input's groups in turn,
/// so two cover a group boundary; an order that jumps around an input
/// gives up the group it used longest ago instead
const HELD_GROUPS_PER_INPUT: usize = 2;

/// A column of an input as one batch reads it
enum Cell<'a> {
    /// Decoded in the input already; indexed by the input's row index
    Resident(&'a ColumnData),
    /// One row group, shared with the decoded group cache; indexed by the
    /// row index less the group's first row
    Group(Arc<ColumnData>, usize),
}

impl Cell<'_> {
    fn column_and_local(&self, row: usize) -> (&ColumnData, usize) {
        match self {
            Cell::Resident(column) => (column, row),
            Cell::Group(column, start) => (column, row - start),
        }
    }
}

/// The columns one batch reads from one (input, row group)
struct Handle<'a> {
    input: usize,
    group: usize,
    /// By the input's physical column; None for a column the plan does
    /// not read
    columns: Vec<Option<Cell<'a>>>,
    /// By the input's physical column: the group's cells as an older build's
    /// file holds them, nanoseconds, with the group's first row
    nanos: Vec<Option<(Vec<i64>, usize)>>,
    /// The decoded bytes the handle holds on its own, apart from the cache
    held_bytes: usize,
    used: bool,
    /// The position of the last batch that read through it
    last_used: usize,
}

/// Where an output column comes from in one input
enum Source {
    Column(usize),
    Default(Value),
}

/// A scratch buffer for one output column, in its storage form
enum Scratch {
    Int64(Vec<i64>, Vec<bool>),
    Float64(Vec<f64>, Vec<bool>),
    TimestampNanos(Vec<i64>, Vec<bool>),
    Boolean(Vec<bool>, Vec<bool>),
    Dictionary(Vec<u32>, Vec<bool>),
    Bytes(Vec<u8>, Vec<(u64, u64)>, Vec<bool>),
}

impl Scratch {
    fn for_type(data_type: DataType) -> Self {
        match data_type {
            DataType::Integer => Scratch::Int64(Vec::new(), Vec::new()),
            DataType::Float => Scratch::Float64(Vec::new(), Vec::new()),
            DataType::Timestamp => Scratch::TimestampNanos(Vec::new(), Vec::new()),
            DataType::Boolean => Scratch::Boolean(Vec::new(), Vec::new()),
            DataType::Text => Scratch::Dictionary(Vec::new(), Vec::new()),
            _ => Scratch::Bytes(Vec::new(), Vec::new(), Vec::new()),
        }
    }

    fn clear(&mut self) {
        match self {
            Scratch::Int64(values, nulls) | Scratch::TimestampNanos(values, nulls) => {
                values.clear();
                nulls.clear();
            }
            Scratch::Float64(values, nulls) => {
                values.clear();
                nulls.clear();
            }
            Scratch::Boolean(values, nulls) => {
                values.clear();
                nulls.clear();
            }
            Scratch::Dictionary(ids, nulls) => {
                ids.clear();
                nulls.clear();
            }
            Scratch::Bytes(data, offsets, nulls) => {
                data.clear();
                offsets.clear();
                nulls.clear();
            }
        }
    }

    fn cells(&self) -> TypedCells<'_> {
        match self {
            Scratch::Int64(values, nulls) => TypedCells::Int64 { values, nulls },
            Scratch::Float64(values, nulls) => TypedCells::Float64 { values, nulls },
            Scratch::TimestampNanos(values, nulls) => TypedCells::TimestampNanos { values, nulls },
            Scratch::Boolean(values, nulls) => TypedCells::Boolean { values, nulls },
            Scratch::Dictionary(ids, nulls) => TypedCells::Dictionary { ids, nulls },
            Scratch::Bytes(data, offsets, nulls) => TypedCells::Bytes {
                data,
                offsets,
                nulls,
            },
        }
    }

    fn push_null(&mut self) {
        match self {
            Scratch::Int64(values, nulls) | Scratch::TimestampNanos(values, nulls) => {
                values.push(0);
                nulls.push(true);
            }
            Scratch::Float64(values, nulls) => {
                values.push(0.0);
                nulls.push(true);
            }
            Scratch::Boolean(values, nulls) => {
                values.push(false);
                nulls.push(true);
            }
            Scratch::Dictionary(ids, nulls) => {
                ids.push(0);
                nulls.push(true);
            }
            Scratch::Bytes(_, offsets, nulls) => {
                offsets.push((0, 0));
                nulls.push(true);
            }
        }
    }

    /// Pushes a value of the column's type the way `add_row` stores it: an
    /// extension payload loses its tag. Text goes through `text` for its
    /// id in the output's dictionary
    fn push_value(
        &mut self,
        value: &Value,
        text: &mut dyn FnMut(&str) -> Result<u32>,
    ) -> Result<()> {
        if value.is_null() {
            self.push_null();
            return Ok(());
        }
        match self {
            Scratch::Int64(values, nulls) => {
                values.push(match value {
                    Value::Integer(i) => *i,
                    _ => 0,
                });
                nulls.push(false);
            }
            Scratch::Float64(values, nulls) => {
                values.push(match value {
                    Value::Float(f) => *f,
                    _ => 0.0,
                });
                nulls.push(false);
            }
            Scratch::TimestampNanos(values, nulls) => {
                values.push(match value {
                    Value::Timestamp(ts) => crate::core::value::timestamp_code_checked(ts)?,
                    _ => 0,
                });
                nulls.push(false);
            }
            Scratch::Boolean(values, nulls) => {
                values.push(matches!(value, Value::Boolean(true)));
                nulls.push(false);
            }
            Scratch::Dictionary(ids, nulls) => {
                let s = match value {
                    Value::Text(s) => s.as_str(),
                    _ => "",
                };
                ids.push(text(s)?);
                nulls.push(false);
            }
            Scratch::Bytes(data, offsets, nulls) => {
                let payload: &[u8] = match value {
                    Value::Extension(bytes) if bytes.len() > 1 => &bytes[1..],
                    _ => &[],
                };
                offsets.push((data.len() as u64, payload.len() as u64));
                data.extend_from_slice(payload);
                nulls.push(false);
            }
        }
        Ok(())
    }
}

/// Moves compaction's output rows from its inputs into builders, one
/// bounded batch at a time. One transfer serves every output of a
/// compaction; `begin_output` resets what belongs to one builder
pub struct Transfer<'a> {
    inputs: &'a [(u64, Arc<FrozenVolume>)],
    /// By input, by output column
    plans: Vec<Vec<Source>>,
    /// By input: the physical columns some plan entry reads
    needed: Vec<Vec<bool>>,
    handles: Vec<Handle<'a>>,
    /// By input: its file reads, for the OS to read ahead of its groups
    reads: Vec<super::writer::ScanReads>,
    handle_of: KeyMap<(u32, u32), usize>,
    /// By (input, group): the position of its last reference, after
    /// which its handle is let go
    last_use: KeyMap<(u32, u32), usize>,
    /// References appended so far: the position the next batch starts at
    position: usize,
    /// By reference in the batch: its handle
    ref_handle: Vec<u32>,
    /// By input, by output column: the input's dictionary id to the
    /// output's; u32::MAX until the entry is seen. Reset per output
    remaps: Vec<Vec<Vec<u32>>>,
    /// By input, by output column: the id of a text default in the
    /// output's dictionary once interned. Reset per output
    default_ids: Vec<Vec<Option<u32>>>,
    scratch: Vec<Scratch>,
    /// By output column: its type, which a cell of another type is cast to
    types: Vec<DataType>,
    row_ids: Vec<i64>,
    held_bytes: usize,
    peak_held_bytes: usize,
    /// When on, each cast TIMESTAMP no volume can store is written NULL,
    /// its row id and time noted here; when off, it fails the transfer
    nulled: Option<Vec<(i64, DateTime<Utc>)>>,
    /// Set when the casts finish a change an older build made
    /// (`finish_older_casts`): whether one changed a time by it
    older: Option<bool>,
}

/// The row group of `inputs[input]` that holds `row`
#[inline]
fn group_of(inputs: &[(u64, Arc<FrozenVolume>)], input: usize, row: usize) -> usize {
    row >> inputs[input].1.meta.group_shift()
}

impl<'a> Transfer<'a> {
    /// A transfer from `inputs` into volumes of `schema`, each input read
    /// through its mapping
    pub fn new(
        schema: &Schema,
        inputs: &'a [(u64, Arc<FrozenVolume>)],
        mappings: &[ColumnMapping],
        refs: &[(i64, usize, usize)],
    ) -> Result<Self> {
        if mappings.len() != inputs.len() {
            return Err(Error::internal("one column mapping per compaction input"));
        }
        let columns = schema.columns.len();
        let mut plans = Vec::with_capacity(inputs.len());
        let mut needed = Vec::with_capacity(inputs.len());
        for ((_, volume), mapping) in inputs.iter().zip(mappings) {
            let physical = volume.columns.len();
            let plan: Vec<Source> = if mapping.is_identity {
                (0..columns).map(Source::Column).collect()
            } else {
                if mapping.sources.len() != columns {
                    return Err(Error::internal("column mapping does not cover the schema"));
                }
                mapping
                    .sources
                    .iter()
                    .zip(&schema.columns)
                    .map(|(source, column)| match source {
                        ColSource::Volume(index) => Source::Column(*index),
                        ColSource::Default(value) => {
                            Source::Default(value.coerce_to_type(column.data_type))
                        }
                    })
                    .collect()
            };
            let mut reads = vec![false; physical];
            for source in &plan {
                if let Source::Column(index) = source {
                    match reads.get_mut(*index) {
                        Some(read) => *read = true,
                        None => {
                            return Err(Error::internal(
                                "column mapping names a column the volume lacks",
                            ))
                        }
                    }
                }
            }
            plans.push(plan);
            needed.push(reads);
        }
        let mut last_use: KeyMap<(u32, u32), usize> = KeyMap::default();
        for (position, &(_, input, row)) in refs.iter().enumerate() {
            last_use.insert(
                (input as u32, group_of(inputs, input, row) as u32),
                position,
            );
        }
        Ok(Self {
            inputs,
            plans,
            needed,
            handles: Vec::new(),
            reads: inputs.iter().map(|_| Default::default()).collect(),
            handle_of: KeyMap::default(),
            last_use,
            position: 0,
            ref_handle: Vec::new(),
            remaps: vec![vec![Vec::new(); columns]; inputs.len()],
            default_ids: vec![vec![None; columns]; inputs.len()],
            scratch: schema
                .columns
                .iter()
                .map(|column| Scratch::for_type(column.data_type))
                .collect(),
            types: schema
                .columns
                .iter()
                .map(|column| column.data_type)
                .collect(),
            row_ids: Vec::new(),
            held_bytes: 0,
            peak_held_bytes: 0,
            nulled: None,
            older: None,
        })
    }

    /// Casts as the build that changed the column's type would have: a
    /// TIMESTAMP its file holds in nanoseconds is read with them, and a time
    /// it stored that a table now holds in microseconds is cast to those
    pub fn finish_older_casts(&mut self) {
        self.older.get_or_insert(false);
    }

    /// Whether a cast gave a time the form `finish_older_casts` describes
    pub fn changed_older_time(&self) -> bool {
        self.older == Some(true)
    }

    /// Whether `physical` of `input` is a TIMESTAMP read into another type
    fn leaves_timestamp(&self, input: usize, physical: usize) -> bool {
        let held = self.inputs[input].1.meta.column_types.get(physical);
        held == Some(&DataType::Timestamp)
            && self.plans[input]
                .iter()
                .zip(&self.types)
                .any(|(source, &target)| {
                    matches!(source, Source::Column(at) if *at == physical)
                        && target != DataType::Timestamp
                })
    }

    /// Writes each cast TIMESTAMP no volume can store as NULL from now on,
    /// for the caller to decide which of those rows may lose it
    pub fn null_unstorable_casts(&mut self) {
        self.nulled.get_or_insert_with(Vec::new);
    }

    /// The rows written NULL so far, with the time each held, by row id
    pub fn take_nulled(&mut self) -> Vec<(i64, DateTime<Utc>)> {
        let mut nulled = self.nulled.as_mut().map(std::mem::take).unwrap_or_default();
        nulled.sort_unstable_by_key(|&(row_id, _)| row_id);
        nulled
    }

    /// The next output starts: the dictionary remaps belong to the
    /// builder that is done, so they are cleared, capacity kept
    pub fn begin_output(&mut self) {
        for remap in self.remaps.iter_mut().flatten() {
            remap.clear();
        }
        for ids in self.default_ids.iter_mut().flatten() {
            *ids = None;
        }
    }

    /// The most decoded bytes the transfer's handles held at once
    #[cfg(test)]
    pub fn peak_held_bytes(&self) -> usize {
        self.peak_held_bytes
    }

    /// The (input, group) pairs whose handles are held, sorted
    #[cfg(test)]
    fn held_groups(&self) -> Vec<(usize, usize)> {
        let mut held: Vec<(usize, usize)> =
            self.handles.iter().map(|h| (h.input, h.group)).collect();
        held.sort_unstable();
        held
    }

    /// Appends `refs` (row id, input, row index), in that order, to
    /// `sink`; at most `TRANSFER_BATCH_ROWS` of them per call, and in
    /// all the order `new` was given
    pub fn append(
        &mut self,
        refs: &[(i64, usize, usize)],
        sink: &mut impl TypedSink,
    ) -> Result<()> {
        if refs.len() > TRANSFER_BATCH_ROWS {
            return Err(Error::internal("transfer batch exceeds its bound"));
        }
        self.take_handles(refs)?;
        for scratch in &mut self.scratch {
            scratch.clear();
        }
        self.row_ids.clear();
        self.row_ids.extend(refs.iter().map(|r| r.0));
        for column in 0..self.scratch.len() {
            gather(
                column,
                self.types[column],
                refs,
                &self.ref_handle,
                &self.handles,
                &self.plans,
                &mut self.remaps,
                &mut self.default_ids,
                &mut self.scratch[column],
                &mut self.nulled,
                &mut self.older,
                sink,
            )?;
        }
        let cells: Vec<TypedCells<'_>> = self.scratch.iter().map(Scratch::cells).collect();
        self.position += refs.len();
        sink.append_typed(&self.row_ids, &cells)
    }

    /// Holds a handle for every (input, group) the batch reads. Of the
    /// others, one whose last reference has passed goes, and past
    /// `HELD_GROUPS_PER_INPUT` for an input, the one used longest ago;
    /// the rest stay for the batches still to read them.
    fn take_handles(&mut self, refs: &[(i64, usize, usize)]) -> Result<()> {
        let position = self.position;
        for handle in &mut self.handles {
            handle.used = false;
        }
        self.ref_handle.clear();
        self.ref_handle.reserve(refs.len());
        let mut missing = false;
        for &(_, input, row) in refs {
            let key = (input as u32, group_of(self.inputs, input, row) as u32);
            match self.handle_of.get(&key) {
                Some(&slot) => {
                    self.handles[slot].used = true;
                    self.handles[slot].last_used = position;
                    self.ref_handle.push(slot as u32);
                }
                None => {
                    missing = true;
                    self.ref_handle.push(u32::MAX);
                }
            }
        }
        let mut keep: Vec<bool> = self
            .handles
            .iter()
            .map(|handle| {
                handle.used
                    || self
                        .last_use
                        .get(&(handle.input as u32, handle.group as u32))
                        .is_some_and(|&last| last >= position)
            })
            .collect();
        for input in 0..self.inputs.len() {
            let mut idle: Vec<usize> = (0..self.handles.len())
                .filter(|&slot| {
                    keep[slot] && !self.handles[slot].used && self.handles[slot].input == input
                })
                .collect();
            idle.sort_by_key(|&slot| self.handles[slot].last_used);
            for &slot in idle
                .iter()
                .take(idle.len().saturating_sub(HELD_GROUPS_PER_INPUT))
            {
                keep[slot] = false;
            }
        }
        if keep.iter().any(|&kept| !kept) {
            let mut kept = Vec::with_capacity(self.handles.len());
            let mut renumber: KeyMap<usize, usize> = KeyMap::default();
            for (slot, handle) in self.handles.drain(..).enumerate() {
                if keep[slot] {
                    renumber.insert(slot, kept.len());
                    kept.push(handle);
                } else {
                    self.held_bytes -= handle.held_bytes;
                }
            }
            self.handles = kept;
            self.handle_of.clear();
            for (position, handle) in self.handles.iter().enumerate() {
                self.handle_of
                    .insert((handle.input as u32, handle.group as u32), position);
            }
            for slot in &mut self.ref_handle {
                if *slot != u32::MAX {
                    *slot = renumber[&(*slot as usize)] as u32;
                }
            }
        }
        if !missing {
            return Ok(());
        }
        for (index, &(_, input, row)) in refs.iter().enumerate() {
            if self.ref_handle[index] != u32::MAX {
                continue;
            }
            let group = group_of(self.inputs, input, row);
            let key = (input as u32, group as u32);
            let position = match self.handle_of.get(&key) {
                Some(&position) => position,
                None => {
                    let handle = self.open_handle(input, group)?;
                    self.held_bytes += handle.held_bytes;
                    self.peak_held_bytes = self.peak_held_bytes.max(self.held_bytes);
                    self.handles.push(handle);
                    let position = self.handles.len() - 1;
                    self.handle_of.insert(key, position);
                    position
                }
            };
            self.ref_handle[index] = position as u32;
        }
        Ok(())
    }

    fn open_handle(&mut self, input: usize, group: usize) -> Result<Handle<'a>> {
        let volume = &self.inputs[input].1;
        let mut columns = Vec::with_capacity(self.needed[input].len());
        let mut nanos = Vec::with_capacity(self.needed[input].len());
        let mut held_bytes = 0;
        for (physical, &needed) in self.needed[input].iter().enumerate() {
            let exact = match volume.columns.compressed_store() {
                Some(store)
                    if needed && self.older.is_some() && self.leaves_timestamp(input, physical) =>
                {
                    store.group_nanos(physical, group)?
                }
                _ => None,
            };
            nanos.push(exact.map(|cells| (cells, group * volume.meta.group_rows)));
            if !needed {
                columns.push(None);
                continue;
            }
            if let Some(column) = volume.columns.resident(physical) {
                columns.push(Some(Cell::Resident(column)));
                continue;
            }
            let store = volume
                .columns
                .compressed_store()
                .ok_or_else(|| Error::internal("compaction input has no column data to read"))?;
            let column = store.group_column_in(physical, group, &mut self.reads[input])?;
            held_bytes += column.cache_size();
            columns.push(Some(Cell::Group(column, group * volume.meta.group_rows)));
        }
        Ok(Handle {
            input,
            group,
            columns,
            nanos,
            held_bytes,
            used: true,
            last_used: self.position,
        })
    }
}

/// Fills `scratch` with output column `column` of every reference
#[allow(clippy::too_many_arguments)]
fn gather(
    column: usize,
    data_type: DataType,
    refs: &[(i64, usize, usize)],
    ref_handle: &[u32],
    handles: &[Handle<'_>],
    plans: &[Vec<Source>],
    remaps: &mut [Vec<Vec<u32>>],
    default_ids: &mut [Vec<Option<u32>>],
    scratch: &mut Scratch,
    nulled: &mut Option<Vec<(i64, DateTime<Utc>)>>,
    older: &mut Option<bool>,
    builder: &mut impl TypedSink,
) -> Result<()> {
    for (&(row_id, input, row), &handle) in refs.iter().zip(ref_handle) {
        let handle = &handles[handle as usize];
        let physical = match &plans[input][column] {
            Source::Column(physical) => *physical,
            Source::Default(value) => {
                if let Scratch::Dictionary(ids, nulls) = scratch {
                    match value {
                        Value::Text(text) => {
                            let id = match default_ids[input][column] {
                                Some(id) => id,
                                None => {
                                    let id = builder.intern_text(column, text)?;
                                    default_ids[input][column] = Some(id);
                                    id
                                }
                            };
                            ids.push(id);
                            nulls.push(false);
                        }
                        _ => scratch
                            .push_value(value, &mut |text| builder.intern_text(column, text))?,
                    }
                } else {
                    scratch.push_value(value, &mut |text| builder.intern_text(column, text))?;
                }
                continue;
            }
        };
        let cell = handle.columns[physical]
            .as_ref()
            .ok_or_else(|| Error::internal("transfer handle lacks a planned column"))?;
        let (source, local) = cell.column_and_local(row);
        if local >= source.len() {
            return Err(Error::internal(
                "compaction reference beyond its input's rows",
            ));
        }
        match (&mut *scratch, source) {
            (
                Scratch::Int64(values, nulls),
                ColumnData::Int64 {
                    values: v,
                    nulls: n,
                },
            )
            | (
                Scratch::TimestampNanos(values, nulls),
                ColumnData::TimestampNanos {
                    values: v,
                    nulls: n,
                },
            ) => {
                values.push(v[local]);
                nulls.push(n[local]);
            }
            (
                Scratch::Float64(values, nulls),
                ColumnData::Float64 {
                    values: v,
                    nulls: n,
                },
            ) => {
                values.push(v[local]);
                nulls.push(n[local]);
            }
            (
                Scratch::Boolean(values, nulls),
                ColumnData::Boolean {
                    values: v,
                    nulls: n,
                },
            ) => {
                values.push(v[local]);
                nulls.push(n[local]);
            }
            (
                Scratch::Dictionary(ids, nulls),
                ColumnData::Dictionary {
                    ids: source_ids,
                    dictionary,
                    nulls: n,
                },
            ) => {
                if n[local] {
                    ids.push(0);
                    nulls.push(true);
                    continue;
                }
                let source_id = source_ids[local] as usize;
                let remap = &mut remaps[input][column];
                if remap.len() < dictionary.len() {
                    remap.resize(dictionary.len(), u32::MAX);
                }
                let id = match remap.get(source_id) {
                    Some(&id) if id != u32::MAX => id,
                    Some(_) => {
                        let id = builder.intern_text(column, dictionary[source_id].as_str())?;
                        remap[source_id] = id;
                        id
                    }
                    None => return Err(Error::internal("dictionary id beyond its dictionary")),
                };
                ids.push(id);
                nulls.push(false);
            }
            (
                Scratch::Bytes(data, offsets, nulls),
                ColumnData::Bytes {
                    data: source_data,
                    offsets: source_offsets,
                    nulls: n,
                    ..
                },
            ) => {
                if n[local] {
                    offsets.push((0, 0));
                    nulls.push(true);
                    continue;
                }
                let (offset, length) = source_offsets[local];
                let payload = &source_data[offset as usize..(offset + length) as usize];
                offsets.push((data.len() as u64, length));
                data.extend_from_slice(payload);
                nulls.push(false);
            }
            // The input's column has another type than the output's (the
            // column's type changed after the input was sealed): the cell
            // goes through its value, cast to the output's type
            (scratch, source) => {
                let exact = handle.nanos.get(physical).and_then(Option::as_ref);
                let held = match (source.get_value(local), exact) {
                    (Value::Timestamp(_), Some((nanos, start))) => {
                        let cell = row.checked_sub(*start).and_then(|at| nanos.get(at));
                        let nanos = cell.ok_or_else(|| {
                            Error::internal("an older volume's group holds fewer cells than rows")
                        })?;
                        Value::Timestamp(DateTime::from_timestamp_nanos(*nanos))
                    }
                    (held, _) => held,
                };
                let mut value = held.coerce_to_type(data_type);
                if let (Some(changed), Value::Timestamp(t)) = (older.as_mut(), &value)
                    && !crate::core::value::timestamp_fits(t)
                    && let Ok(sealed) = crate::core::value::timestamp_sealed(t)
                {
                    *changed = true;
                    value = Value::Timestamp(sealed);
                }
                if let (Some(nulled), Value::Timestamp(t)) = (nulled.as_mut(), &value)
                    && !crate::core::value::timestamp_fits(t)
                {
                    scratch.push_null();
                    nulled.push((row_id, *t));
                    continue;
                }
                scratch.push_value(&value, &mut |text| builder.intern_text(column, text))?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{Row, SchemaBuilder};
    use crate::storage::volume::column::ROW_GROUP_SIZE;
    use crate::storage::volume::io::serialize_v4_public;
    use crate::storage::volume::stats::ColumnAggregateStats;

    fn schema() -> Schema {
        SchemaBuilder::new("t")
            .column("id", DataType::Integer, false, true)
            .column("n", DataType::Integer, true, false)
            .column("x", DataType::Float, true, false)
            .column("at", DataType::Timestamp, true, false)
            .column("ok", DataType::Boolean, true, false)
            .column("name", DataType::Text, true, false)
            .column("doc", DataType::Json, true, false)
            .build()
    }

    fn timestamp(seconds: i64) -> Value {
        Value::Timestamp(chrono::DateTime::from_timestamp(seconds, 0).unwrap())
    }

    /// Row `i` of input `salt`, with nulls, a NaN and repeated names
    fn row(salt: i64, i: i64) -> Row {
        let null_here = i % 7 == 3;
        Row::from_values(vec![
            Value::Integer(i),
            if null_here {
                Value::Null(DataType::Integer)
            } else {
                Value::Integer(salt * 1000 - i)
            },
            if i % 11 == 5 {
                Value::Float(f64::NAN)
            } else if null_here {
                Value::Null(DataType::Float)
            } else {
                Value::Float(i as f64 * 0.5 - salt as f64)
            },
            if i % 5 == 4 {
                Value::Null(DataType::Timestamp)
            } else {
                timestamp(1_700_000_000 + salt * 100_000 - i * 60)
            },
            if null_here {
                Value::Null(DataType::Boolean)
            } else {
                Value::Boolean(i % 3 == 0)
            },
            if i % 13 == 6 {
                Value::Null(DataType::Text)
            } else {
                Value::text(format!("name{}-{}", salt, i % 17))
            },
            if null_here {
                Value::Null(DataType::Json)
            } else {
                Value::json(format!("{{\"k\":{}}}", i + salt))
            },
        ])
    }

    fn eager(schema: &Schema, salt: i64, rows: i64) -> FrozenVolume {
        let mut builder = VolumeBuilder::new(schema);
        for i in 0..rows {
            builder.add_row(salt * 1_000_000 + i, &row(salt, i));
        }
        builder.finish().unwrap()
    }

    /// The same rows in their compressed form, every column deferred
    fn warm(schema: &Schema, salt: i64, rows: i64) -> FrozenVolume {
        let mut volume = eager(schema, salt, rows);
        let (_, store) = serialize_v4_public(&volume).unwrap();
        volume.columns.attach_compressed_store(store);
        volume.to_warm().unwrap()
    }

    fn identity() -> ColumnMapping {
        ColumnMapping {
            sources: Vec::new(),
            names: Vec::new(),
            is_identity: true,
        }
    }

    /// The volume `add_row` builds from the same references
    fn reference(
        schema: &Schema,
        inputs: &[(u64, Arc<FrozenVolume>)],
        mappings: &[ColumnMapping],
        refs: &[(i64, usize, usize)],
    ) -> FrozenVolume {
        let mut builder = VolumeBuilder::new(schema);
        builder.allow_any_row_order();
        for &(row_id, input, row) in refs {
            let volume = &inputs[input].1;
            let row = if mappings[input].is_identity {
                volume.get_row(row).unwrap()
            } else {
                volume.get_row_mapped(row, &mappings[input]).unwrap()
            };
            builder.add_row(row_id, &row);
        }
        builder.finish().unwrap()
    }

    fn transferred(
        schema: &Schema,
        inputs: &[(u64, Arc<FrozenVolume>)],
        mappings: &[ColumnMapping],
        refs: &[(i64, usize, usize)],
        batch: usize,
    ) -> (FrozenVolume, usize) {
        let mut transfer = Transfer::new(schema, inputs, mappings, refs).unwrap();
        let mut builder = VolumeBuilder::new(schema);
        builder.allow_any_row_order();
        transfer.begin_output();
        for chunk in refs.chunks(batch) {
            transfer.append(chunk, &mut builder).unwrap();
        }
        (builder.finish().unwrap(), transfer.peak_held_bytes())
    }

    fn assert_same_stats(a: &ColumnAggregateStats, b: &ColumnAggregateStats) {
        assert_eq!(a.sum_int, b.sum_int);
        assert_eq!(a.sum_float.to_bits(), b.sum_float.to_bits());
        assert_eq!(a.numeric_count, b.numeric_count);
        assert_eq!(a.non_null_count, b.non_null_count);
        assert_eq!(a.min, b.min);
        assert_eq!(a.max, b.max);
    }

    /// Rows, extents, stats, sortedness and row group maps agree
    fn assert_same_volume(got: &FrozenVolume, want: &FrozenVolume) {
        assert_eq!(got.meta.row_ids, want.meta.row_ids);
        assert_eq!(got.meta.row_count, want.meta.row_count);
        assert_eq!(got.meta.sorted_columns, want.meta.sorted_columns);
        assert_eq!(got.meta.stats.total_rows, want.meta.stats.total_rows);
        assert_eq!(got.meta.stats.live_rows, want.meta.stats.live_rows);
        for column in 0..want.columns.len() {
            let (g, w) = (&got.meta.zone_maps[column], &want.meta.zone_maps[column]);
            assert_eq!(
                (&g.min, &g.max, g.null_count, g.row_count),
                (&w.min, &w.max, w.null_count, w.row_count),
                "zone map of column {column}"
            );
            assert_same_stats(
                &got.meta.stats.columns[column],
                &want.meta.stats.columns[column],
            );
            let (g, w) = (
                got.columns.get(column).unwrap(),
                want.columns.get(column).unwrap(),
            );
            for row in 0..want.meta.row_count {
                let (gv, wv) = (g.get_value(row), w.get_value(row));
                let same = match (&gv, &wv) {
                    (Value::Float(a), Value::Float(b)) => a.to_bits() == b.to_bits(),
                    _ => gv == wv,
                };
                assert!(same, "column {column} row {row}: {gv:?} vs {wv:?}");
            }
        }
        assert_eq!(got.meta.row_groups.len(), want.meta.row_groups.len());
        for (g, w) in got.meta.row_groups.iter().zip(&want.meta.row_groups) {
            assert_eq!((g.start_idx, g.end_idx), (w.start_idx, w.end_idx));
            for (gz, wz) in g.zone_maps.iter().zip(&w.zone_maps) {
                assert_eq!(
                    (&gz.min, &gz.max, gz.null_count, gz.row_count),
                    (&wz.min, &wz.max, wz.null_count, wz.row_count)
                );
            }
        }
    }

    #[test]
    fn rows_from_a_warm_and_a_resident_input_move_as_add_row_would_build_them() {
        let schema = schema();
        let inputs: Vec<(u64, Arc<FrozenVolume>)> = vec![
            (1, Arc::new(warm(&schema, 1, 300))),
            (2, Arc::new(eager(&schema, 2, 200))),
        ];
        let mappings = vec![identity(), identity()];
        // Sources alternate row by row, some rows left out as dead
        let mut refs = Vec::new();
        for i in 0..300usize {
            if i % 9 != 8 {
                refs.push((1_000_000 + i as i64, 0, i));
            }
            if i < 200 && i % 10 != 0 {
                refs.push((2_000_000 + i as i64, 1, i));
            }
        }
        let mut outputs = Vec::new();
        for batch in [7, 64, TRANSFER_BATCH_ROWS] {
            outputs.push(transferred(&schema, &inputs, &mappings, &refs, batch).0);
        }
        // The warm input was not decoded whole by the transfer; the
        // reference build below decodes it
        assert!(inputs[0].1.columns.resident(5).is_none());
        let want = reference(&schema, &inputs, &mappings, &refs);
        for got in &outputs {
            assert_same_volume(got, &want);
        }
    }

    #[test]
    fn a_column_the_input_predates_takes_its_default_and_a_typed_default_its_zero() {
        let schema = schema();
        let old = SchemaBuilder::new("t")
            .column("id", DataType::Integer, false, true)
            .column("n", DataType::Integer, true, false)
            .column("x", DataType::Float, true, false)
            .column("at", DataType::Timestamp, true, false)
            .column("ok", DataType::Boolean, true, false)
            .build();
        let mut builder = VolumeBuilder::new(&old);
        for i in 0..50 {
            let full = row(3, i);
            builder.add_row(
                3_000_000 + i,
                &Row::from_values((0..5).map(|c| full.get(c).unwrap().clone()).collect()),
            );
        }
        let mut volume = builder.finish().unwrap();
        let (_, store) = serialize_v4_public(&volume).unwrap();
        volume.columns.attach_compressed_store(store);
        let inputs: Vec<(u64, Arc<FrozenVolume>)> = vec![
            (3, Arc::new(volume.to_warm().unwrap())),
            (1, Arc::new(eager(&schema, 1, 40))),
        ];
        let mappings = vec![
            ColumnMapping {
                sources: vec![
                    ColSource::Volume(0),
                    ColSource::Volume(1),
                    ColSource::Volume(2),
                    ColSource::Volume(3),
                    ColSource::Volume(4),
                    ColSource::Default(Value::text("unnamed")),
                    ColSource::Default(Value::Null(DataType::Json)),
                ],
                names: Vec::new(),
                is_identity: false,
            },
            identity(),
        ];
        let refs: Vec<(i64, usize, usize)> = (0..40)
            .flat_map(|i| [(3_000_000 + i as i64, 0, i), (1_000_000 + i as i64, 1, i)])
            .chain((40..50).map(|i| (3_000_000 + i as i64, 0, i)))
            .collect();
        let want = reference(&schema, &inputs, &mappings, &refs);
        let (got, _) = transferred(&schema, &inputs, &mappings, &refs, 16);
        assert_same_volume(&got, &want);
        assert_eq!(
            got.columns.get(5).unwrap().get_value(0),
            Value::text("unnamed")
        );
        assert!(got.columns.get(6).unwrap().is_null(0));
    }

    #[test]
    fn every_output_starts_its_own_dictionary() {
        let schema = schema();
        let inputs: Vec<(u64, Arc<FrozenVolume>)> = vec![
            (1, Arc::new(warm(&schema, 1, 120))),
            (2, Arc::new(warm(&schema, 2, 120))),
        ];
        let mappings = vec![identity(), identity()];
        let refs: Vec<(i64, usize, usize)> = (0..120usize)
            .flat_map(|i| [(1_000_000 + i as i64, 0, i), (2_000_000 + i as i64, 1, i)])
            .collect();
        let mut transfer = Transfer::new(&schema, &inputs, &mappings, &refs).unwrap();
        let mut outputs = Vec::new();
        // The second output begins with the names of the second input, so
        // its ids differ from the first output's for the same strings
        for (chunk, order) in refs.chunks(120).zip([false, true]) {
            let mut builder = VolumeBuilder::new(&schema);
            builder.allow_any_row_order();
            transfer.begin_output();
            let chunk: Vec<(i64, usize, usize)> = if order {
                chunk.iter().rev().copied().collect()
            } else {
                chunk.to_vec()
            };
            for batch in chunk.chunks(50) {
                transfer.append(batch, &mut builder).unwrap();
            }
            outputs.push((chunk, builder.finish().unwrap()));
        }
        for (chunk, output) in &outputs {
            let want = reference(&schema, &inputs, &mappings, chunk);
            assert_same_volume(output, &want);
        }
        // The first input's first name leads the first output's dictionary
        // and comes second in the second output's
        let first = outputs[0].1.columns.get(5).unwrap();
        let second = outputs[1].1.columns.get(5).unwrap();
        assert_eq!(first.get_str(0), "name1-0");
        assert_eq!(second.get_str(1), "name1-0");
        assert_eq!(first.get_dict_id(0), 0);
        assert_eq!(second.get_dict_id(1), 1);
    }

    #[test]
    fn a_batch_holds_the_groups_it_reads_and_lets_the_rest_go() {
        let schema = SchemaBuilder::new("t")
            .column("id", DataType::Integer, false, true)
            .column("name", DataType::Text, true, false)
            .build();
        let rows = 2 * ROW_GROUP_SIZE as i64 + 5_000;
        let mut builder = VolumeBuilder::new(&schema);
        for i in 0..rows {
            builder.add_row(
                i,
                &Row::from_values(vec![Value::Integer(i), Value::text(format!("n{}", i % 3))]),
            );
        }
        let mut volume = builder.finish().unwrap();
        let (_, store) = serialize_v4_public(&volume).unwrap();
        volume.columns.attach_compressed_store(store);
        let inputs: Vec<(u64, Arc<FrozenVolume>)> = vec![(1, Arc::new(volume.to_warm().unwrap()))];
        let mappings = vec![identity()];
        let refs: Vec<(i64, usize, usize)> = (0..rows as usize)
            .step_by(3)
            .map(|i| (i as i64, 0, i))
            .collect();
        let (got, peak) = transferred(&schema, &inputs, &mappings, &refs, TRANSFER_BATCH_ROWS);
        // A batch spans two groups at most, so at most two of the three
        // are held at once: a group's two columns are 8 and 4 bytes a
        // row plus a null flag each
        let one_group = ROW_GROUP_SIZE * (8 + 1) + ROW_GROUP_SIZE * (4 + 1);
        assert!(peak > 0 && peak <= 2 * one_group, "held {peak} bytes");
        assert!(inputs[0].1.columns.resident(0).is_none());
        let want = reference(&schema, &inputs, &mappings, &refs);
        assert_same_volume(&got, &want);
    }

    /// One warm input of `groups` row groups, two columns of 8 and 4
    /// bytes a row plus a null flag each
    fn warm_groups(schema: &Schema, groups: usize) -> (Vec<(u64, Arc<FrozenVolume>)>, usize) {
        let rows = (groups - 1) * ROW_GROUP_SIZE + 3 * TRANSFER_BATCH_ROWS;
        let mut builder = VolumeBuilder::new(schema);
        for i in 0..rows as i64 {
            builder.add_row(
                i,
                &Row::from_values(vec![Value::Integer(i), Value::text(format!("n{}", i % 3))]),
            );
        }
        let mut volume = builder.finish().unwrap();
        let (_, store) = serialize_v4_public(&volume).unwrap();
        volume.columns.attach_compressed_store(store);
        let one_group = ROW_GROUP_SIZE * (8 + 1) + ROW_GROUP_SIZE * (4 + 1);
        (vec![(1, Arc::new(volume.to_warm().unwrap()))], one_group)
    }

    fn two_column_schema() -> Schema {
        SchemaBuilder::new("t")
            .column("id", DataType::Integer, false, true)
            .column("name", DataType::Text, true, false)
            .build()
    }

    fn batch_of(group: usize, offset: usize) -> impl Iterator<Item = (i64, usize, usize)> {
        let first = group * ROW_GROUP_SIZE + offset;
        (first..first + TRANSFER_BATCH_ROWS).map(|i| (i as i64, 0, i))
    }

    #[test]
    fn a_group_a_later_batch_reads_stays_held_across_a_batch_without_it() {
        let schema = two_column_schema();
        let (inputs, one_group) = warm_groups(&schema, 2);
        let mappings = vec![identity()];
        // Group 0, then a batch of group 1 only, then group 0 again
        let refs: Vec<(i64, usize, usize)> = batch_of(0, 0)
            .chain(batch_of(1, 0))
            .chain(batch_of(0, TRANSFER_BATCH_ROWS))
            .collect();
        // Held through the middle batch, so two groups are held at once;
        // the shared cache may still hold a released group, so the hold
        // is observed through the handles' peak, not the decode count
        let (got, peak) = transferred(&schema, &inputs, &mappings, &refs, TRANSFER_BATCH_ROWS);
        assert!(
            peak > one_group && peak <= 2 * one_group,
            "held {peak} bytes"
        );
        let want = reference(&schema, &inputs, &mappings, &refs);
        assert_same_volume(&got, &want);
    }

    /// Runs `refs` batch by batch and returns the held groups after each
    fn held_after_each_batch(
        schema: &Schema,
        inputs: &[(u64, Arc<FrozenVolume>)],
        refs: &[(i64, usize, usize)],
    ) -> (Vec<Vec<(usize, usize)>>, usize) {
        let mappings = vec![identity()];
        let mut transfer = Transfer::new(schema, inputs, &mappings, refs).unwrap();
        let mut builder = VolumeBuilder::new(schema);
        builder.allow_any_row_order();
        transfer.begin_output();
        let mut held = Vec::new();
        for chunk in refs.chunks(TRANSFER_BATCH_ROWS) {
            transfer.append(chunk, &mut builder).unwrap();
            held.push(transfer.held_groups());
        }
        let got = builder.finish().unwrap();
        let want = reference(schema, inputs, &mappings, refs);
        assert_same_volume(&got, &want);
        (held, transfer.peak_held_bytes())
    }

    #[test]
    fn an_input_keeps_two_idle_groups_and_gives_up_the_one_used_longest_ago() {
        let schema = two_column_schema();
        let (inputs, one_group) = warm_groups(&schema, 4);
        // Every group is read again, so the last-reference rule alone
        // would hold all four: past two idle groups, the one used longest
        // ago goes (0 at the fourth batch, 1 at the fifth), the batch's
        // own group not counted; from the sixth on, each group's last
        // reference passes and the last-reference rule takes over
        let refs: Vec<(i64, usize, usize)> = batch_of(0, 0)
            .chain(batch_of(1, 0))
            .chain(batch_of(2, 0))
            .chain(batch_of(3, 0))
            .chain(batch_of(0, TRANSFER_BATCH_ROWS))
            .chain(batch_of(1, TRANSFER_BATCH_ROWS))
            .chain(batch_of(2, TRANSFER_BATCH_ROWS))
            .chain(batch_of(3, TRANSFER_BATCH_ROWS))
            .collect();
        let (held, peak) = held_after_each_batch(&schema, &inputs, &refs);
        assert_eq!(
            held,
            vec![
                vec![(0, 0)],
                vec![(0, 0), (0, 1)],
                vec![(0, 0), (0, 1), (0, 2)],
                vec![(0, 1), (0, 2), (0, 3)],
                vec![(0, 0), (0, 2), (0, 3)],
                vec![(0, 1), (0, 2), (0, 3)],
                vec![(0, 2), (0, 3)],
                vec![(0, 3)],
            ]
        );
        assert!(
            peak > 2 * one_group && peak <= 3 * one_group,
            "held {peak} bytes"
        );
    }

    #[test]
    fn the_idle_limit_does_not_count_the_groups_the_batch_reads() {
        let schema = two_column_schema();
        let (inputs, _) = warm_groups(&schema, 3);
        // A batch spanning groups 1 and 2 with group 0 idle and still to
        // be read: one idle group is within the limit, whatever the
        // batch itself holds
        let refs: Vec<(i64, usize, usize)> = batch_of(0, 0)
            .chain(batch_of(1, TRANSFER_BATCH_ROWS))
            .chain(batch_of(2, TRANSFER_BATCH_ROWS))
            .chain(batch_of(1, ROW_GROUP_SIZE - TRANSFER_BATCH_ROWS / 2))
            .chain(batch_of(0, TRANSFER_BATCH_ROWS))
            .collect();
        let (held, _) = held_after_each_batch(&schema, &inputs, &refs);
        assert_eq!(held[3], vec![(0, 0), (0, 1), (0, 2)]);
    }

    #[test]
    fn an_input_without_column_data_fails_the_transfer() {
        let schema = schema();
        let inputs: Vec<(u64, Arc<FrozenVolume>)> =
            vec![(1, Arc::new(eager(&schema, 1, 10).to_cold()))];
        let mappings = vec![identity()];
        let mut transfer = Transfer::new(&schema, &inputs, &mappings, &[(1, 0, 0)]).unwrap();
        let mut builder = VolumeBuilder::new(&schema);
        let error = transfer.append(&[(1, 0, 0)], &mut builder).unwrap_err();
        assert!(error.to_string().contains("no column data"), "{error}");
    }
}
