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

use crate::common::SmartString;
use crate::core::{Row, Value};

use super::super::column::ColumnData;
use super::super::group_cache::{GroupAsk, DECODED_GROUPS};
use super::super::row_ids::RowIds;
use super::unique::{unique_cell_hashes, unique_matches};
use super::{
    sort_unique_entries, unique_cell_hash, unique_entry, unique_key_hash, ColSource, ColumnMapping,
    LazyColumns, ScanReads, UniqueCandidates, UniqueEntry, UniqueIndexes, VolumeBlooms, VolumeFile,
    VolumeMeta, GLOBAL_EVICTION_EPOCH,
};

/// A frozen volume ready for queries.
///
/// This is the in-memory representation. Serialization to/from disk
/// is handled by io.rs (V4 format).
pub struct FrozenVolume {
    /// Column data stored as typed arrays with lazy decompression
    pub columns: LazyColumns,
    /// Shared metadata (zone maps, stats, row IDs, etc.)
    pub meta: Arc<VolumeMeta>,
    /// Bloom filters per column, for equality membership tests; eviction
    /// gives an idle volume a copy whose filters are read again on use
    pub blooms: Arc<VolumeBlooms>,
    /// Per-volume unique index: lazily built, never invalidated (volume is immutable).
    /// Key: sorted column indices for a UNIQUE constraint.
    /// Value: shared sorted entries, 8 bytes each (see `UniqueEntry`).
    pub unique_indices: Arc<UniqueIndexes>,
    /// Access epoch counter. Bumped per scan for eviction tracking.
    pub last_access_epoch: std::sync::atomic::AtomicU64,
}

/// Reads rows of one volume by index with the groups they need held
/// across the reads: a loop over many rows of a volume decodes each
/// group once, not once per row and column, and lets the groups go when
/// the reader does
pub struct RowReader {
    volume: Arc<FrozenVolume>,
    /// By physical column: the group held and its first row
    pinned: Vec<Option<(Arc<ColumnData>, usize)>>,
    /// The group `pin_held` last asked the decoded group cache for
    asked: Option<usize>,
}

impl RowReader {
    pub fn new(volume: Arc<FrozenVolume>) -> Self {
        let columns = volume.columns.len();
        Self {
            volume,
            pinned: vec![None; columns],
            asked: None,
        }
    }

    pub fn volume(&self) -> &Arc<FrozenVolume> {
        &self.volume
    }

    pub(crate) fn pin_group_column(&mut self, col: usize, start: usize, data: Arc<ColumnData>) {
        self.pinned[col] = Some((data, start));
    }

    /// Pins what the decoded group cache holds of row `idx`'s group, of the
    /// schema columns `reads` names, 32 at a time under one lock each.
    fn pin_held(&mut self, idx: usize, mapping: &ColumnMapping, reads: impl Fn(usize) -> bool) {
        const RUN: usize = 32;
        let FrozenVolume { columns, meta, .. } = &*self.volume;
        let shift = meta.group_shift();
        let group = idx >> shift;
        if self.asked == Some(group) || !columns.should_use_group_cache() {
            return;
        }
        self.asked = Some(group);
        let Some(store) = columns.compressed_store() else {
            return;
        };
        let start = group << shift;
        let pinned = &mut self.pinned;
        let cache_on = DECODED_GROUPS.budget_bytes() != 0;
        let mut asks = smallvec::SmallVec::<[GroupAsk; RUN]>::new();
        let flush = |asks: &mut smallvec::SmallVec<[GroupAsk; RUN]>, pinned: &mut [_]| {
            store.take_held(group, asks);
            for ask in asks.drain(..) {
                pinned[ask.place] = ask.held.map(|column| (column, start));
            }
        };
        let mut want = |col: usize| {
            if columns.resident(col).is_none()
                && meta.row_id_column != Some(col)
                && !matches!(&pinned[col], Some((_, held)) if *held == start)
            {
                // The last group's column is let go before the lock
                pinned[col] = None;
                if cache_on {
                    asks.push(GroupAsk {
                        column: col,
                        place: col,
                        held: None,
                    });
                    if asks.len() == RUN {
                        flush(&mut asks, pinned);
                    }
                }
            }
        };
        if mapping.is_identity {
            (0..columns.len()).filter(|&ci| reads(ci)).for_each(want);
        } else {
            for (ci, source) in mapping.sources.iter().enumerate() {
                if let ColSource::Volume(col) = source
                    && reads(ci)
                {
                    want(*col);
                }
            }
        }
        if !asks.is_empty() {
            flush(&mut asks, pinned);
        }
    }

    /// The cell of `col_idx` at `row_idx`, whose row id is `row_id` when the
    /// caller holds it already
    pub(crate) fn cell(
        &mut self,
        col_idx: usize,
        row_idx: usize,
        row_id: Option<i64>,
    ) -> std::io::Result<Value> {
        if let Some(column) = self.volume.columns.resident(col_idx) {
            return Ok(column.get_value(row_idx));
        }
        if let Some(id) = row_id
            && self.volume.meta.row_id_column == Some(col_idx)
        {
            return Ok(Value::Integer(id));
        }
        if let Some(value) = self.volume.meta.row_id_cell(col_idx, row_idx) {
            return Ok(value);
        }
        let shift = self.volume.meta.group_shift();
        let start = row_idx >> shift << shift;
        if let Some((column, held)) = &self.pinned[col_idx]
            && *held == start
        {
            return Ok(column.get_value(row_idx - start));
        }
        let store = self.volume.columns.compressed_store().ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "column data is not loaded")
        })?;
        let column = store.group_column(col_idx, row_idx >> shift)?;
        let value = column.get_value(row_idx - start);
        self.pinned[col_idx] = Some((column, start));
        Ok(value)
    }

    /// Writes into `row`, the row at `idx` through `mapping`, the schema
    /// columns `known` does not mark
    pub fn fill(
        &mut self,
        idx: usize,
        mapping: &ColumnMapping,
        known: &[bool],
        row: &mut Row,
    ) -> std::io::Result<()> {
        let is_known = |ci: usize| known.get(ci).copied().unwrap_or(false);
        self.pin_held(idx, mapping, |ci| !is_known(ci));
        for (ci, value) in row.values_mut().iter_mut().enumerate() {
            if is_known(ci) {
                continue;
            }
            *value = match mapping.sources.get(ci) {
                _ if mapping.is_identity => self.cell(ci, idx, None)?,
                Some(ColSource::Volume(col_idx)) => self.cell(*col_idx, idx, None)?,
                Some(ColSource::Default(default)) => default.clone(),
                None => continue,
            };
        }
        Ok(())
    }

    /// The row at `idx` through `mapping`, every schema column
    pub fn row(&mut self, idx: usize, mapping: &ColumnMapping) -> std::io::Result<Row> {
        self.row_with_id(idx, None, mapping)
    }

    /// `row`, for a caller that holds the row's id already
    pub fn row_with_id(
        &mut self,
        idx: usize,
        row_id: Option<i64>,
        mapping: &ColumnMapping,
    ) -> std::io::Result<Row> {
        self.pin_held(idx, mapping, |_| true);
        if mapping.is_identity {
            let mut values = Vec::with_capacity(self.volume.columns.len());
            for col_idx in 0..self.volume.columns.len() {
                values.push(self.cell(col_idx, idx, row_id)?);
            }
            return Ok(Row::from_values(values));
        }
        let mut values = Vec::with_capacity(mapping.sources.len());
        for source in &mapping.sources {
            values.push(match source {
                ColSource::Volume(col_idx) => self.cell(*col_idx, idx, row_id)?,
                ColSource::Default(value) => value.clone(),
            });
        }
        Ok(Row::from_values(values))
    }

    /// `row_with_id` reading only the schema columns `needed` marks, the
    /// others typed NULLs; every column without a mask
    pub fn row_needed(
        &mut self,
        idx: usize,
        row_id: Option<i64>,
        mapping: &ColumnMapping,
        needed: Option<&[bool]>,
    ) -> std::io::Result<Row> {
        let Some(needed) = needed else {
            return self.row_with_id(idx, row_id, mapping);
        };
        let reads = |ci: usize| needed.get(ci).copied().unwrap_or(false);
        self.pin_held(idx, mapping, reads);
        let width = match mapping.is_identity {
            true => self.volume.columns.len(),
            false => mapping.sources.len(),
        };
        let mut values = Vec::with_capacity(width);
        for ci in 0..width {
            let source = match mapping.is_identity {
                true => Ok(ci),
                false => match &mapping.sources[ci] {
                    ColSource::Volume(col_idx) => Ok(*col_idx),
                    ColSource::Default(value) => Err(value),
                },
            };
            values.push(match (source, reads(ci)) {
                (Ok(col_idx), true) => self.cell(col_idx, idx, row_id)?,
                (Ok(col_idx), false) => Value::Null(self.volume.columns.data_type(col_idx)),
                (Err(value), true) => value.clone(),
                (Err(value), false) => Value::Null(value.data_type()),
            });
        }
        Ok(Row::from_values(values))
    }
}

impl FrozenVolume {
    /// The handle of the file this volume's blocks are read from, when they
    /// are in a file rather than in RAM: a volume frozen in memory, or one
    /// whose blocks were dropped to metadata, carries none.
    pub fn file_owner(&self) -> Option<Arc<VolumeFile>> {
        self.columns.compressed_store()?.file_owner()
    }

    /// Borrow the resident physical row IDs.
    #[inline]
    pub fn row_ids(&self) -> std::io::Result<&RowIds> {
        Ok(&self.meta.row_ids)
    }

    /// Positions sorted by row id when the ids do not ascend; None when
    /// the ids themselves are in order. Decided once per volume
    pub fn row_order(&self) -> Option<&[u32]> {
        let ids = &self.meta.row_ids;
        self.meta
            .row_order
            .get_or_init(|| {
                #[cfg(feature = "test-failpoints")]
                crate::storage::failpoints::volume::row_order_asked();
                // The file's locator, when it reads and holds; else sorted
                if let Some(order) = self.meta.locator.as_ref().and_then(|l| l.read(ids)) {
                    return Some(order);
                }
                let order = ids.sorted_order();
                #[cfg(feature = "test-failpoints")]
                if order.is_some() {
                    crate::storage::failpoints::volume::row_order_built();
                }
                order
            })
            .as_deref()
    }

    /// The smallest and largest row id held, without a scan once the
    /// order is known
    pub fn id_bounds(&self) -> Option<(i64, i64)> {
        let ids = &self.meta.row_ids;
        match self.row_order() {
            None => Some((ids.first()?, ids.last()?)),
            Some(order) => Some((
                ids.at(*order.first()? as usize),
                ids.at(*order.last()? as usize),
            )),
        }
    }

    /// Whether the rows are held in the order of `key`, compared cell by
    /// cell in place; an empty key orders nothing and is always satisfied
    pub fn in_key_order(&self, key: &[usize]) -> crate::core::Result<bool> {
        super::merge::volume_in_key_order(self, key)
    }

    /// Carry the order decided for an earlier form of this volume over to
    /// this one, so a reload does not decide it again
    pub fn inherit_row_order(&self, from: &FrozenVolume) {
        if let Some(order) = from.meta.row_order.get() {
            // The copy is made only when this volume has no order yet
            self.meta.row_order.get_or_init(|| order.clone());
        }
    }

    /// Position of `row_id` in this volume in whatever order its rows were
    /// added: a binary search over ascending ids, otherwise over a
    /// permutation read from the file or built on first use
    pub fn locate(&self, row_id: i64) -> Option<usize> {
        let ids = &self.meta.row_ids;
        if ids.is_empty() {
            return None;
        }
        match self.row_order() {
            None => ids.search_ascending(row_id),
            Some(order) => {
                if row_id < ids.at(order[0] as usize)
                    || row_id > ids.at(order[order.len() - 1] as usize)
                {
                    return None;
                }
                order
                    .binary_search_by(|&i| ids.at(i as usize).cmp(&row_id))
                    .ok()
                    .map(|k| order[k] as usize)
            }
        }
    }

    /// Get a row using a precomputed column mapping.
    /// Materializes all schema columns through the mapping.
    pub fn get_row_mapped(&self, idx: usize, mapping: &ColumnMapping) -> std::io::Result<Row> {
        let mut values = Vec::with_capacity(mapping.sources.len());
        for src in &mapping.sources {
            values.push(match src {
                ColSource::Volume(vol_idx) => self.cell(*vol_idx, idx)?,
                ColSource::Default(val) => val.clone(),
            });
        }
        Ok(Row::from_values(values))
    }

    /// Get specific columns of a row using a precomputed column mapping.
    /// Only materializes the requested schema columns — skips the rest.
    pub fn get_row_mapped_projected(
        &self,
        idx: usize,
        mapping: &ColumnMapping,
        col_indices: &[usize],
    ) -> std::io::Result<Row> {
        let mut values = Vec::with_capacity(col_indices.len());
        for &ci in col_indices {
            values.push(match &mapping.sources[ci] {
                ColSource::Volume(vol_idx) => self.cell(*vol_idx, idx)?,
                ColSource::Default(val) => val.clone(),
            });
        }
        Ok(Row::from_values(values))
    }

    /// Get a row materializing only columns marked true in the mask.
    /// Other columns get typed Null (stack-only, zero allocation).
    /// The row has full schema width so filter column indices work.
    /// Uses LazyColumns::data_type() for unneeded columns to avoid decompression.
    #[inline]
    pub fn get_row_needed(&self, idx: usize, needed: &[bool]) -> std::io::Result<Row> {
        let mut values = Vec::with_capacity(self.columns.len());
        for ci in 0..self.columns.len() {
            values.push(if ci < needed.len() && needed[ci] {
                self.cell(ci, idx)?
            } else {
                Value::Null(self.columns.data_type(ci))
            });
        }
        Ok(Row::from_values(values))
    }

    /// Get a row using a mapping, materializing only needed columns.
    /// Combines schema evolution (mapping) with column pruning (mask).
    /// Uses LazyColumns::data_type() for unneeded columns to avoid decompression.
    #[inline]
    pub fn get_row_mapped_needed(
        &self,
        idx: usize,
        mapping: &ColumnMapping,
        needed: &[bool],
    ) -> std::io::Result<Row> {
        let mut values = Vec::with_capacity(mapping.sources.len());
        for (ci, src) in mapping.sources.iter().enumerate() {
            values.push(if ci < needed.len() && needed[ci] {
                match src {
                    ColSource::Volume(vol_idx) => self.cell(*vol_idx, idx)?,
                    ColSource::Default(val) => val.clone(),
                }
            } else {
                match src {
                    ColSource::Volume(vol_idx) => Value::Null(self.columns.data_type(*vol_idx)),
                    ColSource::Default(val) => Value::Null(val.data_type()),
                }
            });
        }
        Ok(Row::from_values(values))
    }

    /// Get a row as a Vec of Values (for executor compatibility).
    pub fn get_row(&self, idx: usize) -> std::io::Result<Row> {
        let mut values = Vec::with_capacity(self.columns.len());
        for ci in 0..self.columns.len() {
            values.push(self.cell(ci, idx)?);
        }
        Ok(Row::from_values(values))
    }

    /// Get specific columns of a row (projection pushdown).
    pub fn get_row_projected(&self, idx: usize, col_indices: &[usize]) -> std::io::Result<Row> {
        let mut values = Vec::with_capacity(col_indices.len());
        for &col in col_indices {
            values.push(self.cell(col, idx)?);
        }
        Ok(Row::from_values(values))
    }

    /// Check if a column is sorted (enables binary search).
    #[inline]
    pub fn is_sorted(&self, col_idx: usize) -> bool {
        self.meta.sorted_columns[col_idx]
    }

    /// The rows a built unique index over `col_indices` names for `values`,
    /// in position order, without building one: the index is taken and
    /// marked used under one read guard, which a release waits for, and
    /// searched after it. A hash names candidates only, and more than
    /// `max` of them are not listed
    pub fn built_unique_candidates(
        &self,
        col_indices: &[usize],
        values: &[&Value],
        max: usize,
    ) -> UniqueCandidates {
        let entries = {
            let indexes = self.unique_indices.read();
            let Some(entries) = indexes.get(col_indices) else {
                return UniqueCandidates::NotBuilt;
            };
            self.unique_indices.mark_used();
            Arc::clone(entries)
        };
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::volume::unique_index_taken();
        let hash = unique_key_hash(values.iter().map(|&value| unique_cell_hash(value)));
        let matches = unique_matches(&entries, hash);
        if matches.len() > max {
            return UniqueCandidates::TooMany;
        }
        UniqueCandidates::Positions(matches.iter().map(|&entry| entry as u32 as usize).collect())
    }

    /// Look up a composite unique key in this volume's per-volume hash index.
    /// Calls `f` for each matching row index. Supports volumes with duplicate values
    /// (pre-existing dupes not yet cleaned). The caller decides which match to accept
    /// (e.g., skip tombstoned rows, take first non-tombstoned).
    ///
    /// The index is built lazily on first call per column set and never invalidated
    /// (volume is immutable). Build cost: O(K) where K = this volume's row_count.
    /// Lookup cost: O(1) amortized.
    pub fn unique_lookup_all(
        &self,
        col_indices: &[usize],
        values: &[&Value],
        mut f: impl FnMut(u32) -> bool, // return true to stop early
    ) -> std::io::Result<()> {
        let hash = unique_key_hash(values.iter().map(|&value| unique_cell_hash(value)));
        let cached = {
            let indices = self.unique_indices.read();
            self.unique_indices.mark_used();
            match indices.get(col_indices) {
                Some(entries) if unique_matches(entries, hash).is_empty() => return Ok(()),
                Some(entries) => Some(Arc::clone(entries)),
                None => None,
            }
        };
        let entries = match cached {
            Some(entries) => entries,
            None => self.unique_index(col_indices)?,
        };
        for &entry in unique_matches(&entries, hash) {
            let row_idx = entry as u32;
            let mut matches = true;
            for (&ci, &val) in col_indices.iter().zip(values) {
                let vol_val = self.cell(ci, row_idx as usize)?;
                if vol_val.is_null() || vol_val != *val {
                    matches = false;
                    break;
                }
            }
            if matches && f(row_idx) {
                break;
            }
        }

        Ok(())
    }

    /// Calls `f` with the column's data from the group holding `from` on,
    /// each call with the first row's index and the rows the call covers:
    /// the whole column at once when it is decoded, otherwise one group
    /// at a time through the decoded group cache. `f` returns whether to
    /// go on
    pub fn for_each_group_from<E: From<std::io::Error>>(
        &self,
        col_idx: usize,
        from: usize,
        mut f: impl FnMut(usize, &ColumnData) -> std::result::Result<bool, E>,
    ) -> std::result::Result<(), E> {
        if let Some(column) = self.columns.resident(col_idx) {
            f(0, column)?;
            return Ok(());
        }
        let store = self.columns.compressed_store().ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "column data is not loaded")
        })?;
        let groups = store.num_groups(col_idx);
        let shift = self.meta.group_shift();
        let mut reads = ScanReads::default();
        for group in from >> shift..groups {
            let column = store.group_column_in(col_idx, group, &mut reads)?;
            if !f(group << shift, &column)? {
                return Ok(());
            }
        }
        Ok(())
    }

    /// The first row index whose value is at least `target` in a sorted
    /// integer or timestamp column, None when every value is below it.
    /// The row groups' zone maps name the group that holds it, and only
    /// that group is decoded, through the decoded group cache
    pub fn first_index_ge(&self, col_idx: usize, target: i64) -> std::io::Result<Option<usize>> {
        if let Some(column) = self.columns.resident(col_idx) {
            let first = column.binary_search_ge(target);
            return Ok((first < column.len()).then_some(first));
        }
        let store = self.columns.compressed_store().ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "column data is not loaded")
        })?;
        for group in 0..store.num_groups(col_idx) {
            let below_target = self
                .meta
                .row_groups
                .get(group)
                .and_then(|rg| rg.zone_maps.get(col_idx))
                .and_then(|zm| match &zm.max {
                    Value::Integer(max) => Some(*max),
                    Value::Timestamp(ts) => crate::core::value::timestamp_code(ts),
                    _ => None,
                })
                .is_some_and(|max| target > max);
            if below_target {
                continue;
            }
            let column = store.group_column(col_idx, group)?;
            let local = column.binary_search_ge(target);
            if local < column.len() {
                return Ok(Some((group << self.meta.group_shift()) + local));
            }
        }
        Ok(None)
    }

    /// One cell, read from the column already decoded or from the row's
    /// group through the decoded group cache, never by decoding the
    /// column whole
    pub fn cell(&self, col_idx: usize, row_idx: usize) -> std::io::Result<Value> {
        if let Some(column) = self.columns.resident(col_idx) {
            return Ok(column.get_value(row_idx));
        }
        if let Some(value) = self.meta.row_id_cell(col_idx, row_idx) {
            return Ok(value);
        }
        let store = self.columns.compressed_store().ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "column data is not loaded")
        })?;
        let shift = self.meta.group_shift();
        let group = store.group_column(col_idx, row_idx >> shift)?;
        Ok(group.get_value(row_idx & ((1 << shift) - 1)))
    }

    /// Pre-build the unique sorted index for a set of column indices, so
    /// the first lookup does not build it
    pub fn prebuild_unique_index(&self, col_indices: &[usize]) -> std::io::Result<()> {
        self.unique_index(col_indices).map(|_| ())
    }

    /// The unique index over `col_indices`, built from the key columns a
    /// row group at a time when none is: a column not decoded is read
    /// past the decoded group cache, and nothing of it is kept
    fn unique_index(&self, col_indices: &[usize]) -> std::io::Result<Arc<Vec<UniqueEntry>>> {
        let cached = self.unique_indices.read().get(col_indices).cloned();
        if let Some(entries) = cached {
            return Ok(entries);
        }
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::volume::unique_index_built();
        let rows = self.meta.row_count;
        let resident: smallvec::SmallVec<[Option<&ColumnData>; 4]> = col_indices
            .iter()
            .map(|&ci| self.columns.resident(ci))
            .collect();
        // A group at a time, a decoded column too, so the hashes held at
        // once are a group's
        let shift = self.meta.group_shift();
        let step = 1 << shift;
        let mut hashes = vec![vec![0u64; step.min(rows)]; col_indices.len()];
        let mut null = vec![false; step.min(rows)];
        let mut dictionaries = vec![None; col_indices.len()];
        let mut entries: Vec<UniqueEntry> = Vec::with_capacity(rows);
        for first in (0..rows).step_by(step) {
            let len = step.min(rows - first);
            null[..len].fill(false);
            for (col, &ci) in col_indices.iter().enumerate() {
                let group;
                let (column, start) = match resident[col] {
                    Some(column) => (column, first),
                    None => {
                        let store = self.columns.compressed_store().ok_or_else(|| {
                            std::io::Error::new(
                                std::io::ErrorKind::InvalidData,
                                "column data is not loaded",
                            )
                        })?;
                        group = store.decompress_single_group(ci, first >> shift)?;
                        (&group, 0)
                    }
                };
                unique_cell_hashes(
                    column,
                    start,
                    &mut hashes[col][..len],
                    &mut null[..len],
                    &mut dictionaries[col],
                );
            }
            for (row, _) in null[..len].iter().enumerate().filter(|&(_, &null)| !null) {
                let hash = unique_key_hash(hashes.iter().map(|column| column[row]));
                entries.push(unique_entry(hash, (first + row) as u32));
            }
        }
        let entries = Arc::new(sort_unique_entries(entries));
        let key = col_indices.to_vec();
        let replaced = self
            .unique_indices
            .write()
            .insert(key, Arc::clone(&entries));
        drop(replaced);
        Ok(entries)
    }

    /// Find the column index by name. O(1) via precomputed hashmap.
    pub fn column_index(&self, name: &str) -> Option<usize> {
        if let Some(&idx) = self.meta.column_name_map.get(name) {
            return Some(idx);
        }
        let lower = name.to_lowercase();
        self.meta.column_name_map.get(lower.as_str()).copied()
    }

    /// Return the dictionary for a dictionary-encoded column.
    /// Avoids decompressing the full column — extracts from the shared
    /// dictionary stored in the compressed block store or OnceLock slot.
    /// Returns None for non-dictionary columns and propagates cached failures.
    pub fn get_column_dictionary(
        &self,
        col_idx: usize,
    ) -> std::io::Result<Option<Arc<[SmartString]>>> {
        self.columns.get_column_dictionary(col_idx)
    }

    /// Estimate the in-memory size of this volume in bytes.
    /// Counts metadata + compressed store + loaded (decompressed) columns
    /// + the reserved capacity of the built unique indexes.
    pub fn memory_size(&self) -> usize {
        let unique: usize = self
            .unique_indices
            .read()
            .values()
            .map(|entries| entries.capacity() * std::mem::size_of::<UniqueEntry>())
            .sum();
        self.meta.memory_size() + self.blooms.memory_size() + self.columns.memory_size() + unique
    }

    /// Mark this volume as recently accessed. Stores u64::MAX as a sentinel
    /// meaning "accessed since last eviction cycle." The eviction pass resets
    /// non-evicted volumes to current_epoch, so the idle counter only starts
    /// after the last access.
    #[inline]
    pub fn mark_accessed(&self) {
        self.last_access_epoch
            .store(u64::MAX, std::sync::atomic::Ordering::Relaxed);
    }

    /// Has the volume's file removed once its last holder lets go, so a
    /// reader still holding the volume, or a store reloaded from the
    /// same file, keeps reading it; false when the volume holds no
    /// file-backed store, in which case the caller removes the file itself
    pub fn retire_file(&self) -> bool {
        self.columns
            .compressed_store()
            .is_some_and(|store| store.retire_file())
    }

    /// Whether this volume is warm (compressed blocks in RAM, no decompressed columns).
    pub fn is_warm(&self) -> bool {
        !self.columns.is_eager() && self.columns.has_compressed_store()
    }

    /// Whether this volume is cold (no column data, no compressed blocks).
    pub fn is_cold(&self) -> bool {
        !self.columns.is_eager() && !self.columns.has_compressed_store()
    }

    /// Create a warm-tier volume: shares metadata via Arc (zero copy),
    /// shares compressed store via Arc, drops decompressed columns.
    /// Scanners use per-group decompression from RAM (~1ms per column per group).
    pub fn to_warm(&self) -> Option<FrozenVolume> {
        let store = self.columns.compressed_store_arc()?.clone();
        Some(FrozenVolume {
            columns: LazyColumns::deferred_shared(store, self.meta.column_types.clone()),
            meta: Arc::clone(&self.meta),
            blooms: Arc::clone(&self.blooms),
            unique_indices: Arc::clone(&self.unique_indices),
            // Start at current epoch so warm gets MIN_IDLE_CYCLES before cold.
            last_access_epoch: std::sync::atomic::AtomicU64::new(
                GLOBAL_EVICTION_EPOCH.load(std::sync::atomic::Ordering::Relaxed),
            ),
        })
    }

    /// Create a cold-tier volume: shares metadata via Arc (zero copy),
    /// drops both decompressed columns AND compressed blocks.
    /// Must reload from disk to scan.
    pub fn to_cold(&self) -> FrozenVolume {
        FrozenVolume {
            columns: LazyColumns::metadata_only(self.meta.column_types.clone()),
            meta: Arc::clone(&self.meta),
            blooms: Arc::clone(&self.blooms),
            unique_indices: Arc::clone(&self.unique_indices),
            // Start at current epoch so cold gets MIN_IDLE_CYCLES before
            // being considered for reload/re-eviction.
            last_access_epoch: std::sync::atomic::AtomicU64::new(
                GLOBAL_EVICTION_EPOCH.load(std::sync::atomic::Ordering::Relaxed),
            ),
        }
    }
}
