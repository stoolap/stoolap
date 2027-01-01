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
use crate::core::{DataType, Operator, SumAccumulator, Value};

use super::super::column::ZoneMap;
use super::super::row_ids::RowIds;
use super::super::stats::VolumeAggregateStats;
use super::{read_exact_at, VolumeFile};

/// The extreme of a column whose NaN cells decide it
static NAN: Value = Value::Float(f64::NAN);

/// Immutable metadata shared across hot/warm/cold volume tiers.
/// Wrapped in Arc so eviction only swaps LazyColumns, zero allocation.
#[derive(Clone)]
pub struct VolumeMeta {
    /// Zone maps per column
    pub zone_maps: Vec<ZoneMap>,
    /// Pre-computed aggregate stats
    pub stats: VolumeAggregateStats,
    /// Number of live rows
    pub row_count: usize,
    /// Column names (from schema)
    pub column_names: Vec<String>,
    /// Column types (from schema)
    pub column_types: Vec<DataType>,
    /// Row IDs for each row (preserves original IDs for index compatibility)
    pub row_ids: Arc<RowIds>,
    /// Positions sorted by row id when the ids are not ascending, built on
    /// first use; None when a binary search over `row_ids` works
    pub row_order: std::sync::OnceLock<Option<Box<[u32]>>>,
    /// Where the V5 file holds `row_order`, read instead of sorting
    pub locator: Option<LocatorPlace>,
    /// Whether the time/integer columns are sorted (enables binary search)
    pub sorted_columns: Vec<bool>,
    /// The column whose cells the writer found equal to `row_ids`, none
    /// NULL; its cells are read from the ids, never decoded
    pub row_id_column: Option<usize>,
    /// Precomputed lowercase column name -> index map for O(1) lookup.
    /// Built once at construction; replaces O(C) linear scan in column_index().
    pub column_name_map: AHashMap<SmartString, usize>,
    /// Row group metadata for sub-volume zone map pruning.
    /// Empty for a volume of one group.
    pub row_groups: Vec<super::column::RowGroupMeta>,
    /// Rows per row group, a power of two: every group holds this many
    /// but the last. The writer cuts at `ROW_GROUP_SIZE`; a read takes the file's
    pub group_rows: usize,
    /// The identity of the V5 file the volume was written to or read from,
    /// which the manifest records and an open compares
    pub file_identity: std::sync::OnceLock<FileIdentity>,
    /// TIMESTAMP columns whose file, written before the wider range, holds
    /// nanoseconds that may lie outside the stored words' window: their
    /// bloom filter and side file keys are not stored words
    pub legacy_timestamps: Vec<usize>,
    /// Whether the volume's bounds and statistics are those of the cells it
    /// holds. Not known of a V4 file: v0.4.2 and earlier stored a value of
    /// another type than its column's as zero and counted it as it came
    pub bounds_of_cells: bool,
}

/// The locator section of a V5 file: its offset, its length and its CRC
#[derive(Clone)]
pub struct LocatorPlace {
    pub file: Arc<VolumeFile>,
    pub at: u64,
    pub len: u64,
    pub crc: u32,
}

impl LocatorPlace {
    /// The positions in row id order the file holds, when they read, match
    /// their CRC and order `ids`; None otherwise, for the caller to sort.
    /// In bounds and strictly ascending by distinct ids, they are a
    /// permutation
    pub(super) fn read(&self, ids: &RowIds) -> Option<Box<[u32]>> {
        if self.len != ids.len() as u64 * 4 {
            return None;
        }
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(ids.len() * 4).ok()?;
        bytes.resize(ids.len() * 4, 0);
        read_exact_at(&*self.file.block_reader().ok()?, &mut bytes, self.at).ok()?;
        if super::v5::checksum(&bytes) != self.crc {
            return None;
        }
        let order: Box<[u32]> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        let mut last = None;
        for &position in order.iter() {
            let id = ids.get(position as usize)?;
            if last.is_some_and(|last| id <= last) {
                return None;
            }
            last = Some(id);
        }
        Some(order)
    }
}

/// What tells one V5 volume file from any other: its length, its random
/// nonce and its section table's CRC
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileIdentity {
    pub len: u64,
    pub nonce: u64,
    pub table_crc: u32,
}

/// Each column's bloom filter: resident, or read from the volume's V5 file
/// on the column's first probe
pub struct VolumeBlooms {
    columns: Vec<BloomSlot>,
    /// u64::MAX when probed since the last eviction pass, and at first;
    /// else that pass's epoch
    last_use_epoch: std::sync::atomic::AtomicU64,
}

impl Default for VolumeBlooms {
    fn default() -> Self {
        Self::of(Vec::new())
    }
}

#[derive(Clone)]
enum BloomSlot {
    Resident(super::column::ColumnBloomFilter),
    InFile {
        place: BloomPlace,
        file: Arc<VolumeFile>,
        loaded: std::sync::OnceLock<super::column::ColumnBloomFilter>,
        /// Held by the one reader loading the filter; the others wait
        loading: Arc<parking_lot::Mutex<()>>,
        #[cfg(test)]
        reads: Arc<std::sync::atomic::AtomicUsize>,
    },
}

/// Where one column's bloom words lie in a V5 file, and their checksum
#[derive(Clone)]
pub(crate) struct BloomPlace {
    pub at: u64,
    pub num_bits: usize,
    pub words: usize,
    pub crc: u32,
}

impl VolumeBlooms {
    fn of(columns: Vec<BloomSlot>) -> Self {
        Self {
            columns,
            last_use_epoch: std::sync::atomic::AtomicU64::new(u64::MAX),
        }
    }

    pub fn resident(filters: Vec<super::column::ColumnBloomFilter>) -> Self {
        Self::of(filters.into_iter().map(BloomSlot::Resident).collect())
    }

    /// The filters of `file`'s bloom section, given as (encoding, offset,
    /// length), each read on its column's first probe; a file without the
    /// section has none
    pub(crate) fn from_section(
        file: &Arc<VolumeFile>,
        section: Option<(u8, u64, u64)>,
        cols: usize,
        read_at: &dyn Fn(&mut [u8], u64) -> std::io::Result<()>,
    ) -> std::io::Result<Self> {
        let places = match section {
            Some((enc, at, len)) => super::format::v5_bloom_places(enc, at, len, cols, read_at)?,
            None => (0..cols).map(|_| None).collect(),
        };
        Ok(Self::in_file(file, places))
    }

    fn in_file(file: &Arc<VolumeFile>, places: Vec<Option<BloomPlace>>) -> Self {
        let columns = places
            .into_iter()
            .map(|place| match place {
                Some(place) => BloomSlot::InFile {
                    place,
                    file: Arc::clone(file),
                    loaded: std::sync::OnceLock::new(),
                    loading: Arc::default(),
                    #[cfg(test)]
                    reads: Arc::default(),
                },
                None => BloomSlot::Resident(super::column::ColumnBloomFilter::accept_all()),
            })
            .collect();
        Self::of(columns)
    }

    /// Lets every probe of `columns` pass: their filters hash nanoseconds
    /// that are not the words a probe hashes
    pub(crate) fn accept_all_in(&mut self, columns: &[usize]) {
        for &column in columns {
            if let Some(slot) = self.columns.get_mut(column) {
                *slot = BloomSlot::Resident(super::column::ColumnBloomFilter::accept_all());
            }
        }
    }

    /// The same filters, those in the file not yet read: what an idle
    /// volume keeps once eviction lets its loaded filters go
    pub fn unloaded(&self) -> Self {
        let columns = self
            .columns
            .iter()
            .map(|slot| match slot {
                BloomSlot::Resident(filter) => BloomSlot::Resident(filter.clone()),
                BloomSlot::InFile {
                    place,
                    file,
                    #[cfg(test)]
                    reads,
                    ..
                } => BloomSlot::InFile {
                    place: place.clone(),
                    file: Arc::clone(file),
                    loaded: std::sync::OnceLock::new(),
                    loading: Arc::default(),
                    #[cfg(test)]
                    reads: Arc::clone(reads),
                },
            })
            .collect();
        Self::of(columns)
    }

    /// Whether filters read from the file went unprobed for `cycles`
    /// eviction passes up to `epoch`; a probe since the last pass starts
    /// the count again from this one
    pub(crate) fn idle_for(&self, epoch: u64, cycles: u64) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let last = self.last_use_epoch.load(Relaxed);
        if last == u64::MAX {
            self.last_use_epoch.store(epoch, Relaxed);
            return false;
        }
        epoch.saturating_sub(last) >= cycles
            && self.columns.iter().any(
                |slot| matches!(slot, BloomSlot::InFile { loaded, .. } if loaded.get().is_some()),
            )
    }

    /// Whether filters `idle_for` gave up are still unprobed
    pub(crate) fn still_idle_for(&self, epoch: u64, cycles: u64) -> bool {
        let last = self
            .last_use_epoch
            .load(std::sync::atomic::Ordering::Relaxed);
        epoch.saturating_sub(last) >= cycles
    }

    pub fn len(&self) -> usize {
        self.columns.len()
    }

    pub fn is_empty(&self) -> bool {
        self.columns.is_empty()
    }

    /// Column `col`'s filter, read from the file on first use; an error
    /// when that read fails or its words fail their CRC
    pub fn filter(&self, col: usize) -> std::io::Result<Option<&super::column::ColumnBloomFilter>> {
        let Some(slot) = self.columns.get(col) else {
            return Ok(None);
        };
        let (place, file, loaded, loading) = match slot {
            BloomSlot::Resident(filter) => return Ok(Some(filter)),
            BloomSlot::InFile {
                place,
                file,
                loaded,
                loading,
                ..
            } => (place, file, loaded, loading),
        };
        // Written only when a pass has bound it, so probes share the line
        if self
            .last_use_epoch
            .load(std::sync::atomic::Ordering::Relaxed)
            != u64::MAX
        {
            self.last_use_epoch
                .store(u64::MAX, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(filter) = loaded.get() {
            return Ok(Some(filter));
        }
        let _loading = loading.lock();
        if let Some(filter) = loaded.get() {
            return Ok(Some(filter));
        }
        #[cfg(test)]
        if let BloomSlot::InFile { reads, .. } = slot {
            reads.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::bloom_filter_read();
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(place.words * 8)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::OutOfMemory, e))?;
        bytes.resize(place.words * 8, 0);
        read_exact_at(&*file.block_reader()?, &mut bytes, place.at)?;
        if super::v5::checksum(&bytes) != place.crc {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("{:?}: V5 bloom filter CRC mismatch", file.path()),
            ));
        }
        let filter = super::column::ColumnBloomFilter::from_parts(place.num_bits, &bytes);
        Ok(Some(loaded.get_or_init(|| filter)))
    }

    /// Reads of column `col`'s words from the file so far
    #[cfg(test)]
    pub(crate) fn file_reads(&self, col: usize) -> usize {
        match self.columns.get(col) {
            Some(BloomSlot::InFile { reads, .. }) => {
                reads.load(std::sync::atomic::Ordering::Relaxed)
            }
            _ => 0,
        }
    }

    /// Whether column `col` may hold a value of hash `h`; true for a column
    /// without a filter
    pub fn might_contain_hash(&self, col: usize, h: u64) -> std::io::Result<bool> {
        Ok(self
            .filter(col)?
            .is_none_or(|filter| filter.might_contain_hash(h)))
    }

    /// Bytes of the filters in memory
    pub fn memory_size(&self) -> usize {
        self.columns
            .iter()
            .map(|slot| match slot {
                BloomSlot::Resident(filter) => filter.memory_size(),
                BloomSlot::InFile { loaded, .. } => {
                    loaded.get().map_or(0, |filter| filter.memory_size())
                }
            })
            .sum()
    }
}

impl VolumeMeta {
    /// log2 of `group_rows`: the group of row `i` is `i >> group_shift()`
    #[inline]
    pub fn group_shift(&self) -> u32 {
        self.group_rows.trailing_zeros()
    }

    /// Whether every stored word of TIMESTAMP column `col` is nanoseconds
    /// since the epoch, which arithmetic on a word needs
    pub(crate) fn words_are_nanos(&self, col: usize) -> bool {
        let far = self
            .zone_maps
            .get(col)
            .is_some_and(ZoneMap::has_far_timestamp);
        !far && !self.legacy_timestamps.contains(&col)
    }

    /// The cell at `row_idx` of `col_idx` from the row ids, when that is
    /// the column the writer found equal to them
    #[inline]
    pub fn row_id_cell(&self, col_idx: usize, row_idx: usize) -> Option<Value> {
        if self.row_id_column != Some(col_idx) {
            return None;
        }
        self.row_ids.get(row_idx).map(Value::Integer)
    }

    /// NaN cells of a physical column: the zone map counts them among its
    /// rows, the stats never count them. Zero for a non-FLOAT column, None
    /// when the column has no zone map or stats.
    pub fn nan_count(&self, col: usize) -> Option<u64> {
        if self.column_types.get(col) != Some(&DataType::Float) {
            return Some(0);
        }
        let zone = self.zone_maps.get(col)?;
        let stats = self.stats.columns.get(col)?;
        let non_null = u64::from(zone.row_count.saturating_sub(zone.null_count));
        debug_assert!(non_null >= stats.non_null_count);
        Some(non_null.saturating_sub(stats.non_null_count))
    }

    /// Adds the cells of number column `col` to `sum` from the stats, a
    /// FLOAT column's when `as_float`; false, with nothing added, when the
    /// stats do not cover them
    #[inline]
    pub(crate) fn add_stats_sum(
        &self,
        col: usize,
        as_float: bool,
        sum: &mut SumAccumulator,
    ) -> bool {
        // The stats leave NaN out; SUM and AVG take it in
        let (Some(nans), Some(stats)) = (self.nan_count(col), self.stats.columns.get(col)) else {
            return false;
        };
        let (int_part, float_part) = stats.sum_parts();
        let infinite = |v: &Value| matches!(v, Value::Float(f) if f.is_infinite());
        let non_finite = infinite(&stats.min) || infinite(&stats.max);
        sum.add_bounded_parts(
            (int_part, float_part, stats.magnitude_bound()),
            as_float,
            non_finite,
            stats.numeric_count,
        );
        if nans > 0 {
            sum.add_parts(0, f64::NAN, true, true, nans);
        }
        true
    }

    /// The least cell of `col` from the stats, the inner None when each is
    /// NULL; None when the stats do not cover the column
    #[inline]
    pub(crate) fn stats_min(&self, col: usize) -> Option<Option<&Value>> {
        let (nans, least) = (self.nan_count(col)?, &self.stats.columns.get(col)?.min);
        // The stats leave NaN out; it is the minimum only alone
        Some(match least.is_null() {
            false => Some(least),
            true => (nans > 0).then_some(&NAN),
        })
    }

    /// [`Self::stats_min`] for the greatest cell
    #[inline]
    pub(crate) fn stats_max(&self, col: usize) -> Option<Option<&Value>> {
        let (nans, greatest) = (self.nan_count(col)?, &self.stats.columns.get(col)?.max);
        // The stats leave NaN out; any NaN is the maximum
        Some(match nans > 0 {
            true => Some(&NAN),
            false => (!greatest.is_null()).then_some(greatest),
        })
    }

    /// Whether the volume's zone map shows that every row passes
    /// `col op value`, see [`ZoneMap::all_pass`]; never when its bounds may
    /// not be those of its cells, nor of a time column in the older form
    pub(crate) fn all_pass(&self, col: usize, op: Operator, value: &Value) -> bool {
        self.bounds_of_cells
            && !self.legacy_timestamps.contains(&col)
            && self
                .zone_maps
                .get(col)
                .is_some_and(|zone| zone.all_pass(op, value, self.nan_count(col) != Some(0)))
    }

    /// Estimate the in-memory size of this metadata in bytes.
    pub fn memory_size(&self) -> usize {
        let mut size = 0usize;
        size += self.row_ids.memory_size();
        // row_order: one u32 per row when the ids do not ascend
        if let Some(Some(order)) = self.row_order.get() {
            size += order.len() * 4;
        }
        // zone_maps: 2 Values (16 bytes each) + 2 u32 per column
        size += self.zone_maps.len() * (16 + 16 + 8);
        // stats: 16 bytes base + per-column (i128 + f64 + u64 + 2 Values + u64)
        size += 16 + self.stats.columns.len() * (16 + 8 + 8 + 16 + 16 + 8);
        // column_names
        for name in &self.column_names {
            size += name.len() + 24;
        }
        // column_types + sorted_columns
        size += self.column_types.len() * 2;
        size += self.sorted_columns.len();
        // column_name_map: ~72 bytes per entry (SmartString + usize + hash overhead)
        size += self.column_name_map.len() * 72;
        // row_groups: per group has start/end u32 + Vec<ZoneMap>
        for rg in &self.row_groups {
            size += 8 + rg.zone_maps.len() * (16 + 16 + 8);
        }
        size
    }
}
