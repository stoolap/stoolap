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

use std::borrow::Cow;
use std::sync::Arc;

use crate::common::SmartString;
use crate::core::DataType;

use super::super::column::{ColumnData, ROW_GROUP_SIZE};
use super::super::format::{
    deserialize_column_block, deserialize_column_block_into, serialize_column_block, COL_BYTES,
    COL_DICTIONARY,
};
use super::super::row_ids::RowIds;
use super::{read_exact_at, LazyColumns, VolumeFile};

// =============================================================================
// CompressedBlockStore: per-column per-row-group LZ4 blocks in RAM
// =============================================================================

/// Where a store's blocks live: in memory for a volume just sealed or
/// compressed from its columns, or in the volume's file, read by position
/// when a group is decoded
enum BlockSource {
    Memory(Vec<Vec<Vec<u8>>>),
    /// Blocks read through the file's kept descriptor, reopened once the
    /// file falls out of the most recently read
    File {
        file: Arc<VolumeFile>,
        /// offsets[col_idx][group_idx] and lens[col_idx][group_idx] of
        /// the compressed block in the file
        offsets: Vec<Vec<u64>>,
        lens: Vec<Vec<usize>>,
        /// A V5 file's block CRCs by column and group, checked on every
        /// read from the file; a V4 file was checked whole at open
        crcs: Option<Vec<Vec<u32>>>,
    },
}

/// The blocks a scan of one column is advised ahead by at most
pub(super) const READ_AHEAD_BLOCKS: usize = 64;

/// The bytes a scan of one column is advised ahead by at most
pub(super) const READ_AHEAD_BYTES: usize = 16 << 20;

/// The read-ahead of one reader over a store's columns: a scan, a merge or
/// a build carries one across the groups it reads in order, and a point
/// read carries none, so nothing it reads is advised
#[derive(Default)]
pub struct ScanReads {
    columns: smallvec::SmallVec<[(usize, ReadAhead); 4]>,
}

impl ScanReads {
    fn column(&mut self, col_idx: usize) -> &mut ReadAhead {
        let at = match self.columns.iter().position(|(col, _)| *col == col_idx) {
            Some(at) => at,
            None => {
                self.columns.push((col_idx, ReadAhead::default()));
                self.columns.len() - 1
            }
        };
        &mut self.columns[at].1
    }
}

/// One reader's file reads of one column: the group read last, plus one,
/// the bound below which the groups after it were advised to the OS, and
/// the reads in a row that followed their last
#[derive(Default)]
pub(super) struct ReadAhead {
    next: usize,
    pub(super) advised: usize,
    run: usize,
}

impl ReadAhead {
    /// Advises the OS of the blocks after `group` when the reader reads the
    /// column group after group, so a cold scan waits on its reads together;
    /// the window starts at 4 blocks and 1 MiB and doubles with the run, a
    /// block past the bytes left advised only in part. A read that does not
    /// follow the last advises nothing: a pruned scan reads only its blocks
    pub(super) fn read(
        &mut self,
        file: &std::fs::File,
        offsets: &[u64],
        lens: &[usize],
        group: usize,
    ) {
        let first = group + 1;
        let follows = self.next == group && group > 0;
        self.next = first;
        if !follows {
            (self.advised, self.run) = (first, 0);
            return;
        }
        let run = self.run.min(4);
        self.run += 1;
        let (max_blocks, max_bytes) = (
            (4 << run).min(READ_AHEAD_BLOCKS),
            ((1 << 20) << run).min(READ_AHEAD_BYTES),
        );
        let advised = self.advised.clamp(first, lens.len());
        let ahead: usize = lens[first..advised].iter().sum();
        if advised - first >= max_blocks / 2 || ahead >= max_bytes / 2 {
            return;
        }
        let (mut end, mut bytes) = (advised, ahead);
        while end < lens.len() && end - first < max_blocks && bytes < max_bytes {
            advise_read(file, offsets[end], lens[end].min(max_bytes - bytes));
            bytes += lens[end];
            end += 1;
        }
        self.advised = end;
    }
}

#[cfg(test)]
thread_local! {
    /// The (offset, length) of every read this thread advised
    pub(super) static ADVISED: std::cell::RefCell<Vec<(u64, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Asks the OS to start reading `len` bytes at `offset`; a hint, so a
/// refusal is ignored, and a platform without one does nothing
fn advise_read(file: &std::fs::File, offset: u64, len: usize) {
    #[cfg(test)]
    ADVISED.with(|advised| advised.borrow_mut().push((offset, len)));
    #[cfg(target_os = "macos")]
    {
        use std::os::unix::io::AsRawFd;
        let mut advice = libc::radvisory {
            ra_offset: offset as libc::off_t,
            ra_count: len.min(i32::MAX as usize) as libc::c_int,
        };
        // SAFETY: the descriptor is open for the call's duration, held by
        // `file`, and F_RDADVISE reads only the radvisory it is given
        unsafe { libc::fcntl(file.as_raw_fd(), libc::F_RDADVISE, &mut advice) };
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        use std::os::unix::io::AsRawFd;
        // SAFETY: the descriptor is open for the call's duration, held by
        // `file`; the call takes plain integers
        unsafe {
            libc::posix_fadvise(
                file.as_raw_fd(),
                offset as libc::off_t,
                len as libc::off_t,
                libc::POSIX_FADV_WILLNEED,
            )
        };
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "android")))]
    let _ = (file, offset, len);
}

/// The entries of a volume's dictionary columns, one run after another in
/// column order
pub struct SharedDict(DictEntries);

enum DictEntries {
    Strings(Vec<SmartString>),
    Text(Arc<DictText>),
}

/// A V5 dictionary section's entries as read: where each entry ends in
/// `text`, valid UTF-8 cut on character boundaries
struct DictText {
    ends: Box<[u32]>,
    text: String,
}

impl DictText {
    /// Where entry `i` starts in `text`
    fn start_of(&self, i: usize) -> usize {
        i.checked_sub(1).map_or(0, |i| self.ends[i] as usize)
    }
}

impl From<Vec<SmartString>> for SharedDict {
    fn from(strings: Vec<SmartString>) -> Self {
        Self(DictEntries::Strings(strings))
    }
}

impl SharedDict {
    /// Entries a reader has checked: `ends` ascend, each within `text` and
    /// on a character boundary
    pub(crate) fn text(ends: Box<[u32]>, text: String) -> Self {
        Self(DictEntries::Text(Arc::new(DictText { ends, text })))
    }

    /// Each dictionary column's entries, `ranges` (column, first, end)
    fn columns(self, ranges: &[(usize, usize, usize)]) -> Vec<(usize, ColumnDict)> {
        ranges
            .iter()
            .map(|&(col, start, end)| {
                let dict = match &self.0 {
                    DictEntries::Strings(strings) => ColumnDict {
                        built: std::sync::OnceLock::from(Arc::from(&strings[start..end])),
                        text: parking_lot::Mutex::new(None),
                    },
                    DictEntries::Text(text) => ColumnDict {
                        built: std::sync::OnceLock::new(),
                        text: parking_lot::Mutex::new(Some((Arc::clone(text), start, end))),
                    },
                };
                (col, dict)
            })
            .collect()
    }
}

/// One dictionary column's entries; from a V5 file they are built from its
/// text on first use and the text given up
struct ColumnDict {
    built: std::sync::OnceLock<Arc<[SmartString]>>,
    text: parking_lot::Mutex<Option<(Arc<DictText>, usize, usize)>>,
}

impl ColumnDict {
    fn entries(&self) -> &Arc<[SmartString]> {
        self.built.get_or_init(|| {
            let Some((dict, start, end)) = self.text.lock().take() else {
                return Arc::from(Vec::new());
            };
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::volume::dictionary_built();
            let mut from = dict.start_of(start);
            dict.ends[start..end]
                .iter()
                .map(|&to| {
                    let entry = SmartString::from(&dict.text[from..to as usize]);
                    from = to as usize;
                    entry
                })
                .collect()
        })
    }

    /// Runs `search` over each entry's text, read from the file's text
    /// while the entries are not built, so a search builds none
    fn search_texts<S: SearchTexts>(&self, search: S) -> S::Out {
        if self.built.get().is_none() {
            let held = self.text.lock().clone();
            if let Some((dict, start, end)) = held {
                let mut from = dict.start_of(start);
                return search.over(dict.ends[start..end].iter().map(|&to| {
                    let entry = &dict.text.as_bytes()[from..to as usize];
                    from = to as usize;
                    #[cfg(feature = "test-failpoints")]
                    crate::storage::failpoints::volume::dictionary_text_visited();
                    entry
                }));
            }
        }
        search.over(self.entries().iter().map(|entry| entry.as_bytes()))
    }

    fn built_size(&self) -> usize {
        self.built
            .get()
            .map_or(0, |built| built.iter().map(|s| s.len() + 24).sum())
    }
}

/// A search over the bytes of a dictionary's entry texts, in entry order
pub(crate) trait SearchTexts {
    type Out;
    fn over<'t>(self, texts: impl Iterator<Item = &'t [u8]>) -> Self::Out;
}

/// Bytes of the store's dictionaries: each column's built strings, and the
/// text the columns share, whole, while any of them still holds it
fn dictionary_memory(dicts: &[(usize, ColumnDict)]) -> usize {
    let mut size = 0;
    let mut text: Option<Arc<DictText>> = None;
    for (_, dict) in dicts {
        size += dict.built_size();
        if let Some((held, _, _)) = &*dict.text.lock()
            && !text.as_ref().is_some_and(|t| Arc::ptr_eq(t, held))
        {
            size += held.text.capacity() + held.ends.len() * 4;
            text = Some(Arc::clone(held));
        }
    }
    size
}

/// Holds LZ4-compressed column data in RAM. Each column is split into row-group-
/// sized blocks (64K rows). Decompression from RAM runs at ~4 GB/s, negligible
/// compared to disk I/O. This is the backing store for LazyColumns.
pub struct CompressedBlockStore {
    /// The compressed block of every (column, group), in memory or in the file
    source: BlockSource,
    /// decompressed_lens[col_idx][group_idx] = exact decompressed size
    decompressed_lens: Vec<Vec<usize>>,
    /// Column type tags (COL_INT64, COL_FLOAT64, etc.) for deserialization
    col_type_tags: Vec<u8>,
    /// Ext type per column (only meaningful for COL_BYTES columns)
    col_ext_types: Vec<u8>,
    /// Per dictionary column: its entries' Arc, shared across all group
    /// decompressions, which clone the Arc instead of the strings
    col_dicts: Vec<(usize, ColumnDict)>,
    /// Rows per group, the volume's group size
    group_size: usize,
    /// Total row count across all groups
    row_count: usize,
    /// The column whose cells equal the volume's row ids, with the ids:
    /// its groups are built from them, its blocks never decoded
    row_id_column: Option<(usize, Arc<RowIds>)>,
    /// Process-unique id, the key of this store's entries in the decoded
    /// group cache
    id: usize,
    /// TIMESTAMP columns whose blocks hold nanoseconds outside the stored
    /// words' window: `VolumeMeta::legacy_timestamps`, decoded to words
    legacy_timestamps: Vec<usize>,
    /// Groups decoded from this store's blocks, whatever kept them
    #[cfg(test)]
    decoded_groups: std::sync::atomic::AtomicU64,
}

/// Nanoseconds since the epoch read from a file written before the wider
/// range, turned into the stored words the rest of the engine reads
fn stored_words_of_nanos(words: &mut [i64]) {
    for word in words {
        *word = crate::core::value::timestamp_code_of_nanos(*word);
    }
}

/// Ids for block stores; the decoded group cache keys its entries by them
fn next_store_id() -> usize {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

impl Drop for CompressedBlockStore {
    fn drop(&mut self) {
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::volume::block_store_dropped();
        super::group_cache::DECODED_GROUPS.remove_store(self.id);
    }
}

impl CompressedBlockStore {
    /// One column of one row group, decoded once and shared through the
    /// decoded group cache while the budget holds it
    pub fn group_column(
        &self,
        col_idx: usize,
        group_idx: usize,
    ) -> std::io::Result<Arc<ColumnData>> {
        self.cached_group_column(col_idx, group_idx, None)
    }

    /// `group_column` for a reader that goes through the groups in order:
    /// a file read that follows its last one of the column advises the OS
    /// of the reads ahead
    pub fn group_column_in(
        &self,
        col_idx: usize,
        group_idx: usize,
        reads: &mut ScanReads,
    ) -> std::io::Result<Arc<ColumnData>> {
        self.cached_group_column(col_idx, group_idx, Some(reads.column(col_idx)))
    }

    /// Puts the groups `group_idx` of `columns` the decoded group cache holds
    /// into their slots of `pinned`, emptied before, all under one lock of it
    pub(super) fn pin_held_columns(
        &self,
        columns: &[usize],
        group_idx: usize,
        pinned: &mut [Option<(Arc<ColumnData>, usize)>],
    ) {
        #[cfg(feature = "test-failpoints")]
        if (columns.iter())
            .any(|&col| crate::storage::failpoints::volume::group_decode_fails(col, group_idx))
        {
            return;
        }
        let Ok(group) = u32::try_from(group_idx) else {
            return;
        };
        let start = group_idx * self.group_size;
        super::group_cache::DECODED_GROUPS.take_held(self.id, columns, group, start, pinned);
    }

    /// Builds the groups of `column` from `row_ids` instead of decoding its
    /// blocks: the volume's row id column, whose cells the writer found
    /// equal to them, none NULL
    pub(crate) fn build_from_row_ids(&mut self, column: Option<usize>, row_ids: &Arc<RowIds>) {
        self.row_id_column = column.map(|col_idx| (col_idx, Arc::clone(row_ids)));
    }

    /// Group `group_idx` of `col_idx` from the row ids, when it is the
    /// column built from them
    fn row_id_group(
        &self,
        col_idx: usize,
        group_idx: usize,
    ) -> Option<std::io::Result<ColumnData>> {
        let (column, ids) = self.row_id_column.as_ref().filter(|(c, _)| *c == col_idx)?;
        let start = group_idx.saturating_mul(self.group_size);
        let end = start.saturating_add(self.group_size).min(ids.len());
        Some(match start < end {
            true => Ok(ColumnData::Int64 {
                values: ids.to_vec(start..end),
                nulls: vec![false; end - start],
            }),
            false => Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("group {group_idx} of column {column} is out of range"),
            )),
        })
    }

    fn cached_group_column(
        &self,
        col_idx: usize,
        group_idx: usize,
        ahead: Option<&mut ReadAhead>,
    ) -> std::io::Result<Arc<ColumnData>> {
        let key_col = u32::try_from(col_idx).map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "column index out of range",
            )
        })?;
        let key_group = u32::try_from(group_idx).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "group index out of range")
        })?;
        #[cfg(feature = "test-failpoints")]
        if crate::storage::failpoints::volume::group_decode_fails(col_idx, group_idx) {
            return Err(std::io::Error::other("damaged group block"));
        }
        super::group_cache::DECODED_GROUPS.get_or_decode((self.id, key_col, key_group), || {
            if let Some(column) = self.row_id_group(col_idx, group_idx) {
                return column;
            }
            #[cfg(test)]
            self.decoded_groups
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::volume::group_column_decoded(col_idx, group_idx);
            self.decompress_group_in(col_idx, group_idx, ahead)
        })
    }

    /// How many groups were decoded from this store's blocks so far
    #[cfg(test)]
    pub fn decoded_groups(&self) -> u64 {
        self.decoded_groups
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Compress existing columns into per-group LZ4 blocks.
    /// Used when sealing (VolumeBuilder::finish() → eager columns → V4 write).
    pub fn compress_columns(columns: &LazyColumns, row_count: usize) -> std::io::Result<Self> {
        Self::compress_columns_opts(columns, row_count, ROW_GROUP_SIZE, true)
    }

    /// Build per-group blocks from columns. When `compress` is true, blocks are
    /// LZ4-compressed (blocks that don't shrink are stored raw). When false,
    /// all blocks are stored raw (same V4 layout, no LZ4 overhead).
    pub fn compress_columns_opts(
        columns: &LazyColumns,
        row_count: usize,
        group_size: usize,
        compress: bool,
    ) -> std::io::Result<Self> {
        let col_count = columns.len();
        let num_groups = if row_count == 0 {
            0
        } else {
            row_count.div_ceil(group_size)
        };

        // Phase 1: Sequential — extract per-column metadata (type tags, dict, ext types).
        // Must be sequential because shared_dict accumulates across columns.
        let mut shared_dict: Vec<SmartString> = Vec::new();
        let mut dict_ranges = Vec::new();
        let mut col_type_tags = Vec::with_capacity(col_count);
        let mut col_ext_types = Vec::with_capacity(col_count);

        for col_idx in 0..col_count {
            let col = columns.get(col_idx)?;
            let type_tag = match col {
                ColumnData::Int64 { .. } => super::format::COL_INT64,
                ColumnData::Float64 { .. } => super::format::COL_FLOAT64,
                ColumnData::TimestampWords { .. } => super::format::COL_TIMESTAMP,
                ColumnData::Boolean { .. } => super::format::COL_BOOLEAN,
                ColumnData::Dictionary { .. } => COL_DICTIONARY,
                ColumnData::Bytes { .. } => COL_BYTES,
            };
            col_type_tags.push(type_tag);
            col_ext_types.push(match col {
                ColumnData::Bytes { ext_type, .. } => *ext_type as u8,
                _ => 0,
            });
            if let ColumnData::Dictionary { dictionary, .. } = col {
                let start = shared_dict.len();
                shared_dict.extend(dictionary.iter().cloned());
                dict_ranges.push((col_idx, start, shared_dict.len()));
            }
        }

        // Phase 2: Serialize column blocks (optionally LZ4-compressed).
        let compress_blocks = |col: &ColumnData| -> (Vec<Vec<u8>>, Vec<usize>) {
            let mut col_blocks = Vec::with_capacity(num_groups);
            let mut col_decomp_lens = Vec::with_capacity(num_groups);
            let mut start = 0;
            while start < row_count {
                let end = (start + group_size).min(row_count);
                let raw = serialize_column_block(col, start, end);
                col_decomp_lens.push(raw.len());
                if compress {
                    let compressed = lz4rip::compress(&raw);
                    if compressed.len() < raw.len() {
                        col_blocks.push(compressed);
                    } else {
                        col_blocks.push(raw);
                    }
                } else {
                    col_blocks.push(raw);
                }
                start = end;
            }
            (col_blocks, col_decomp_lens)
        };

        #[cfg(feature = "parallel")]
        let (all_blocks, all_decomp_lens) = {
            use rayon::prelude::*;
            let results: Vec<(Vec<Vec<u8>>, Vec<usize>)> = (0..col_count)
                .into_par_iter()
                .map(|col_idx| columns.get(col_idx).map(compress_blocks))
                .collect::<std::io::Result<_>>()?;
            let mut all_blocks = Vec::with_capacity(col_count);
            let mut all_decomp_lens = Vec::with_capacity(col_count);
            for (blocks, lens) in results {
                all_blocks.push(blocks);
                all_decomp_lens.push(lens);
            }
            (all_blocks, all_decomp_lens)
        };

        #[cfg(not(feature = "parallel"))]
        let (all_blocks, all_decomp_lens) = {
            let mut all_blocks = Vec::with_capacity(col_count);
            let mut all_decomp_lens = Vec::with_capacity(col_count);
            for col_idx in 0..col_count {
                let (blocks, lens) = compress_blocks(columns.get(col_idx)?);
                all_blocks.push(blocks);
                all_decomp_lens.push(lens);
            }
            (all_blocks, all_decomp_lens)
        };

        let col_dicts = SharedDict::from(shared_dict).columns(&dict_ranges);
        Ok(Self {
            source: BlockSource::Memory(all_blocks),
            decompressed_lens: all_decomp_lens,
            col_type_tags,
            col_ext_types,
            col_dicts,
            group_size,
            row_count,
            row_id_column: None,
            id: next_store_id(),
            legacy_timestamps: Vec::new(),
            #[cfg(test)]
            decoded_groups: std::sync::atomic::AtomicU64::new(0),
        })
    }

    /// Build a CompressedBlockStore from pre-compressed blocks (V4 file read).
    /// No decompression happens — blocks are stored as-is from the file.
    #[allow(clippy::too_many_arguments)]
    pub fn from_raw_blocks(
        blocks: Vec<Vec<Vec<u8>>>,
        decompressed_lens: Vec<Vec<usize>>,
        col_type_tags: Vec<u8>,
        col_ext_types: Vec<u8>,
        shared_dict: Vec<SmartString>,
        dict_ranges: Vec<(usize, usize, usize)>,
        group_size: usize,
        row_count: usize,
    ) -> Self {
        let col_dicts = SharedDict::from(shared_dict).columns(&dict_ranges);
        Self {
            source: BlockSource::Memory(blocks),
            decompressed_lens,
            col_type_tags,
            col_ext_types,
            col_dicts,
            group_size,
            row_count,
            row_id_column: None,
            id: next_store_id(),
            legacy_timestamps: Vec::new(),
            #[cfg(test)]
            decoded_groups: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Keep compressed blocks on disk using an existing shared file owner.
    #[allow(clippy::too_many_arguments)]
    pub fn from_shared_file(
        file: std::sync::Arc<VolumeFile>,
        offsets: Vec<Vec<u64>>,
        compressed_lens: Vec<Vec<usize>>,
        decompressed_lens: Vec<Vec<usize>>,
        col_type_tags: Vec<u8>,
        col_ext_types: Vec<u8>,
        shared_dict: impl Into<SharedDict>,
        dict_ranges: Vec<(usize, usize, usize)>,
        group_size: usize,
        row_count: usize,
    ) -> Self {
        let col_dicts = shared_dict.into().columns(&dict_ranges);
        Self {
            source: BlockSource::File {
                file,
                offsets,
                lens: compressed_lens,
                crcs: None,
            },
            decompressed_lens,
            col_type_tags,
            col_ext_types,
            col_dicts,
            group_size,
            row_count,
            row_id_column: None,
            id: next_store_id(),
            legacy_timestamps: Vec::new(),
            #[cfg(test)]
            decoded_groups: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Checks every block read from the file against `crcs`, by column and
    /// group as the offsets are
    pub(crate) fn check_blocks(&mut self, block_crcs: Vec<Vec<u32>>) {
        if let BlockSource::File { crcs, .. } = &mut self.source {
            *crcs = Some(block_crcs);
        }
    }

    /// Reads the blocks of `columns` as nanoseconds since the epoch and
    /// hands out their stored words
    pub(crate) fn read_legacy_timestamps(&mut self, columns: Vec<usize>) {
        self.legacy_timestamps = columns;
    }

    /// The cells of group `group` of `col_idx` as its blocks hold them, not
    /// turned into stored words: None unless they are nanoseconds
    pub(crate) fn group_nanos(
        &self,
        col_idx: usize,
        group: usize,
    ) -> std::io::Result<Option<Vec<i64>>> {
        if !self.legacy_timestamps.contains(&col_idx) {
            return Ok(None);
        }
        let num_groups = self.column_groups(col_idx)?;
        let mut block_buf = Vec::new();
        let block = self.block(col_idx, group, &mut block_buf, None)?;
        let tag = super::format::COL_TIMESTAMP;
        let kind = DataType::Timestamp;
        match self.decode_block(col_idx, group, block, tag, num_groups, None, kind)? {
            ColumnData::TimestampWords { values, .. } => Ok(Some(values)),
            _ => Ok(None),
        }
    }

    /// Whether the blocks live in the volume's file rather than in RAM
    pub fn is_file_backed(&self) -> bool {
        matches!(self.source, BlockSource::File { .. })
    }

    /// The handle of the file the blocks are read from, when they are in one
    /// rather than in RAM.
    pub fn file_owner(&self) -> Option<Arc<VolumeFile>> {
        match &self.source {
            BlockSource::File { file, .. } => Some(Arc::clone(file)),
            BlockSource::Memory(_) => None,
        }
    }

    /// Removes the volume's file once its last holder lets go, whichever
    /// store holds it; false when the blocks are not in a file
    pub fn retire_file(&self) -> bool {
        match &self.source {
            BlockSource::File { file, .. } => {
                file.retire();
                true
            }
            BlockSource::Memory(_) => false,
        }
    }

    /// The number of groups of a column, from wherever the blocks live
    fn column_groups(&self, col_idx: usize) -> std::io::Result<usize> {
        let groups = match &self.source {
            BlockSource::Memory(blocks) => blocks.get(col_idx).map(Vec::len),
            BlockSource::File { lens, .. } => lens.get(col_idx).map(Vec::len),
        };
        groups.ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "column index out of range",
            )
        })
    }

    /// The compressed block of (column, group): a slice of the store's
    /// memory, or read from the file into `scratch`, the reads after it
    /// advised when `ahead` follows a run
    fn block<'s>(
        &'s self,
        col_idx: usize,
        group_idx: usize,
        scratch: &'s mut Vec<u8>,
        ahead: Option<&mut ReadAhead>,
    ) -> std::io::Result<&'s [u8]> {
        let missing =
            || std::io::Error::new(std::io::ErrorKind::InvalidInput, "group index out of range");
        match &self.source {
            BlockSource::Memory(blocks) => blocks
                .get(col_idx)
                .and_then(|col| col.get(group_idx))
                .map(Vec::as_slice)
                .ok_or_else(missing),
            BlockSource::File {
                file,
                offsets,
                lens,
                crcs,
            } => {
                let offset = *offsets
                    .get(col_idx)
                    .and_then(|col| col.get(group_idx))
                    .ok_or_else(missing)?;
                let len = *lens
                    .get(col_idx)
                    .and_then(|col| col.get(group_idx))
                    .ok_or_else(missing)?;
                scratch.clear();
                scratch
                    .try_reserve_exact(len)
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::OutOfMemory, e))?;
                scratch.resize(len, 0);
                #[cfg(any(test, feature = "test-failpoints"))]
                crate::storage::failpoints::volume::block_file_read();
                let reader = file.block_reader()?;
                if let (Some(ahead), Some(offsets), Some(lens)) =
                    (ahead, offsets.get(col_idx), lens.get(col_idx))
                {
                    ahead.read(&reader, offsets, lens, group_idx);
                }
                read_exact_at(&reader, scratch, offset)?;
                if let Some(crcs) = crcs {
                    let want = crcs.get(col_idx).and_then(|col| col.get(group_idx));
                    if want != Some(&super::v5::checksum(scratch)) {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            format!(
                                "{:?}: block CRC mismatch at column {col_idx}, group {group_idx}",
                                file.path()
                            ),
                        ));
                    }
                }
                Ok(scratch.as_slice())
            }
        }
    }

    /// Decompress a single column from RAM. Concatenates all row-group blocks.
    /// Runs at ~4 GB/s (LZ4 from RAM), typically <1ms per column.
    pub fn decompress_column(&self, col_idx: usize) -> std::io::Result<ColumnData> {
        let num_groups = self.column_groups(col_idx)?;
        let mut block_buf = Vec::new();
        let type_tag = *self.col_type_tags.get(col_idx).ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "missing column type tag")
        })?;
        let ext_type = self
            .col_ext_types
            .get(col_idx)
            .and_then(|&tag| DataType::from_u8(tag))
            .ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "invalid extension type tag",
                )
            })?;
        if self.group_size == 0
            || num_groups != self.row_count.div_ceil(self.group_size)
            || self.decompressed_lens.get(col_idx).map(Vec::len) != Some(num_groups)
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid column block geometry",
            ));
        }

        // Find pre-built dictionary Arc for this column (Arc clone = ~5ns)
        let dict: Option<Arc<[SmartString]>> = if type_tag == COL_DICTIONARY {
            self.col_dicts
                .iter()
                .find(|(ci, _)| *ci == col_idx)
                .map(|(_, dict)| Arc::clone(dict.entries()))
        } else {
            None
        };

        if num_groups == 1 {
            let block = self.block(col_idx, 0, &mut block_buf, None)?;
            return self.decompress_block(col_idx, 0, block, type_tag, num_groups, dict, ext_type);
        }
        // Every group in order: the reads ahead are advised
        let mut ahead = ReadAhead::default();

        // Validate all group lengths before reserving the full-column buffers.
        let mut max_decomp = 0;
        for gi in 0..num_groups {
            let (len, _) = self.block_layout(col_idx, gi, type_tag, num_groups)?;
            max_decomp = max_decomp.max(len);
        }
        let mut lz4_buf = Vec::new();
        lz4_buf
            .try_reserve_exact(max_decomp)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::OutOfMemory, e))?;
        Ok(match type_tag {
            super::format::COL_INT64 => {
                let mut all_values = Vec::with_capacity(self.row_count);
                let mut all_nulls = Vec::with_capacity(self.row_count);
                for gi in 0..num_groups {
                    let block = self.block(col_idx, gi, &mut block_buf, Some(&mut ahead))?;
                    self.decompress_block_into(
                        col_idx,
                        gi,
                        block,
                        type_tag,
                        num_groups,
                        &mut lz4_buf,
                        &mut all_nulls,
                        Some(&mut all_values),
                        None,
                        None,
                        None,
                        None,
                        None,
                    )?;
                }
                ColumnData::Int64 {
                    values: all_values,
                    nulls: all_nulls,
                }
            }
            super::format::COL_FLOAT64 => {
                let mut all_values = Vec::with_capacity(self.row_count);
                let mut all_nulls = Vec::with_capacity(self.row_count);
                for gi in 0..num_groups {
                    let block = self.block(col_idx, gi, &mut block_buf, Some(&mut ahead))?;
                    self.decompress_block_into(
                        col_idx,
                        gi,
                        block,
                        type_tag,
                        num_groups,
                        &mut lz4_buf,
                        &mut all_nulls,
                        None,
                        Some(&mut all_values),
                        None,
                        None,
                        None,
                        None,
                    )?;
                }
                ColumnData::Float64 {
                    values: all_values,
                    nulls: all_nulls,
                }
            }
            super::format::COL_TIMESTAMP => {
                let mut all_values = Vec::with_capacity(self.row_count);
                let mut all_nulls = Vec::with_capacity(self.row_count);
                for gi in 0..num_groups {
                    let block = self.block(col_idx, gi, &mut block_buf, Some(&mut ahead))?;
                    self.decompress_block_into(
                        col_idx,
                        gi,
                        block,
                        type_tag,
                        num_groups,
                        &mut lz4_buf,
                        &mut all_nulls,
                        Some(&mut all_values),
                        None,
                        None,
                        None,
                        None,
                        None,
                    )?;
                }
                ColumnData::TimestampWords {
                    values: all_values,
                    nulls: all_nulls,
                }
            }
            super::format::COL_BOOLEAN => {
                let mut all_values = Vec::with_capacity(self.row_count);
                let mut all_nulls = Vec::with_capacity(self.row_count);
                for gi in 0..num_groups {
                    let block = self.block(col_idx, gi, &mut block_buf, Some(&mut ahead))?;
                    self.decompress_block_into(
                        col_idx,
                        gi,
                        block,
                        type_tag,
                        num_groups,
                        &mut lz4_buf,
                        &mut all_nulls,
                        None,
                        None,
                        None,
                        Some(&mut all_values),
                        None,
                        None,
                    )?;
                }
                ColumnData::Boolean {
                    values: all_values,
                    nulls: all_nulls,
                }
            }
            COL_DICTIONARY => {
                let mut all_ids = Vec::with_capacity(self.row_count);
                let mut all_nulls = Vec::with_capacity(self.row_count);
                for gi in 0..num_groups {
                    let block = self.block(col_idx, gi, &mut block_buf, Some(&mut ahead))?;
                    self.decompress_block_into(
                        col_idx,
                        gi,
                        block,
                        type_tag,
                        num_groups,
                        &mut lz4_buf,
                        &mut all_nulls,
                        None,
                        None,
                        Some(&mut all_ids),
                        None,
                        None,
                        None,
                    )?;
                }
                let dictionary = dict.unwrap_or_else(|| Arc::from(Vec::<SmartString>::new()));
                // One pass over the ids clears a valid column; the null-aware
                // scan runs only when some id is out of range
                let out_of_range = all_ids
                    .iter()
                    .copied()
                    .max()
                    .is_some_and(|max_id| max_id as usize >= dictionary.len());
                if out_of_range
                    && all_ids
                        .iter()
                        .zip(&all_nulls)
                        .any(|(&id, &is_null)| !is_null && id as usize >= dictionary.len())
                {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "dictionary id out of range",
                    ));
                }
                ColumnData::Dictionary {
                    ids: all_ids,
                    dictionary,
                    nulls: all_nulls,
                }
            }
            COL_BYTES => {
                let mut all_data = Vec::new();
                let mut all_offsets = Vec::with_capacity(self.row_count);
                let mut all_nulls = Vec::with_capacity(self.row_count);
                for gi in 0..num_groups {
                    let block = self.block(col_idx, gi, &mut block_buf, Some(&mut ahead))?;
                    self.decompress_block_into(
                        col_idx,
                        gi,
                        block,
                        type_tag,
                        num_groups,
                        &mut lz4_buf,
                        &mut all_nulls,
                        None,
                        None,
                        None,
                        None,
                        Some(&mut all_data),
                        Some(&mut all_offsets),
                    )?;
                }
                ColumnData::Bytes {
                    data: all_data,
                    offsets: all_offsets,
                    ext_type,
                    nulls: all_nulls,
                }
            }
            _ => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "unknown column type tag",
                ));
            }
        })
    }

    fn block_layout(
        &self,
        col_idx: usize,
        gi: usize,
        type_tag: u8,
        num_groups: usize,
    ) -> std::io::Result<(usize, usize)> {
        let decomp_len = *self
            .decompressed_lens
            .get(col_idx)
            .and_then(|lens| lens.get(gi))
            .ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "missing block length")
            })?;
        let group_rows = self.group_row_count(gi, num_groups)?;
        let row_bytes = match type_tag {
            super::format::COL_INT64
            | super::format::COL_FLOAT64
            | super::format::COL_TIMESTAMP => 9,
            super::format::COL_BOOLEAN => 2,
            COL_DICTIONARY => 5,
            COL_BYTES => 0,
            _ => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "unknown column type tag",
                ));
            }
        };
        if (row_bytes != 0 && group_rows.checked_mul(row_bytes) != Some(decomp_len))
            || decomp_len > isize::MAX as usize
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid column block length",
            ));
        }
        if type_tag == COL_BYTES
            && group_rows
                .checked_mul(17)
                .and_then(|len| len.checked_add(16))
                .is_none_or(|len| len > decomp_len)
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid bytes block length",
            ));
        }
        Ok((decomp_len, group_rows))
    }

    /// Decompress and deserialize a single block with context in error messages.
    #[allow(clippy::too_many_arguments)]
    fn decompress_block(
        &self,
        col_idx: usize,
        gi: usize,
        block: &[u8],
        type_tag: u8,
        num_groups: usize,
        dict: Option<Arc<[SmartString]>>,
        ext_type: DataType,
    ) -> std::io::Result<ColumnData> {
        let mut column =
            self.decode_block(col_idx, gi, block, type_tag, num_groups, dict, ext_type)?;
        if let ColumnData::TimestampWords { values, .. } = &mut column
            && self.legacy_timestamps.contains(&col_idx)
        {
            stored_words_of_nanos(values);
        }
        Ok(column)
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_block(
        &self,
        col_idx: usize,
        gi: usize,
        block: &[u8],
        type_tag: u8,
        num_groups: usize,
        dict: Option<Arc<[SmartString]>>,
        ext_type: DataType,
    ) -> std::io::Result<ColumnData> {
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::volume::block_decoded();
        let (decomp_len, group_rows) = self.block_layout(col_idx, gi, type_tag, num_groups)?;
        let raw_bytes = if block.len() == decomp_len {
            return deserialize_column_block(
                Cow::Borrowed(block),
                type_tag,
                group_rows,
                dict,
                ext_type,
            );
        } else {
            let mut raw = Vec::new();
            raw.try_reserve_exact(decomp_len)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::OutOfMemory, e))?;
            raw.resize(decomp_len, 0);
            let decoded_len = lz4rip::decompress_into(block, &mut raw).map_err(|e| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "corrupt block: col={}, group={}/{}: {}",
                        col_idx, gi, num_groups, e
                    ),
                )
            })?;
            if decoded_len != decomp_len {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "LZ4 decoded length does not match block length",
                ));
            }
            raw
        };
        deserialize_column_block(Cow::Owned(raw_bytes), type_tag, group_rows, dict, ext_type)
    }

    /// Decompress and deserialize a single block, appending directly into
    /// the caller's output buffers. No intermediate `ColumnData` is created.
    /// `lz4_buf` is a reusable scratch buffer for LZ4 decompression — resized
    /// as needed but never freed between groups, eliminating per-group allocs.
    #[allow(clippy::too_many_arguments)]
    fn decompress_block_into(
        &self,
        col_idx: usize,
        gi: usize,
        block: &[u8],
        type_tag: u8,
        num_groups: usize,
        lz4_buf: &mut Vec<u8>,
        nulls_out: &mut Vec<bool>,
        mut i64_out: Option<&mut Vec<i64>>,
        f64_out: Option<&mut Vec<f64>>,
        u32_out: Option<&mut Vec<u32>>,
        bool_out: Option<&mut Vec<bool>>,
        bytes_data_out: Option<&mut Vec<u8>>,
        bytes_offsets_out: Option<&mut Vec<(u64, u64)>>,
    ) -> std::io::Result<()> {
        let from = i64_out.as_ref().map_or(0, |words| words.len());
        self.decode_block_into(
            col_idx,
            gi,
            block,
            type_tag,
            num_groups,
            lz4_buf,
            nulls_out,
            i64_out.as_deref_mut(),
            f64_out,
            u32_out,
            bool_out,
            bytes_data_out,
            bytes_offsets_out,
        )?;
        if type_tag == super::format::COL_TIMESTAMP
            && self.legacy_timestamps.contains(&col_idx)
            && let Some(words) = i64_out
        {
            stored_words_of_nanos(&mut words[from..]);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_block_into(
        &self,
        col_idx: usize,
        gi: usize,
        block: &[u8],
        type_tag: u8,
        num_groups: usize,
        lz4_buf: &mut Vec<u8>,
        nulls_out: &mut Vec<bool>,
        i64_out: Option<&mut Vec<i64>>,
        f64_out: Option<&mut Vec<f64>>,
        u32_out: Option<&mut Vec<u32>>,
        bool_out: Option<&mut Vec<bool>>,
        bytes_data_out: Option<&mut Vec<u8>>,
        bytes_offsets_out: Option<&mut Vec<(u64, u64)>>,
    ) -> std::io::Result<()> {
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::volume::block_decoded();
        let (decomp_len, group_rows) = self.block_layout(col_idx, gi, type_tag, num_groups)?;
        if block.len() == decomp_len {
            return deserialize_column_block_into(
                block,
                type_tag,
                group_rows,
                nulls_out,
                i64_out,
                f64_out,
                u32_out,
                bool_out,
                bytes_data_out,
                bytes_offsets_out,
            );
        }
        // Reuse caller's LZ4 scratch buffer (grows once, reused across groups).
        if lz4_buf.len() < decomp_len {
            lz4_buf.resize(decomp_len, 0);
        }
        let decoded_len =
            lz4rip::decompress_into(block, &mut lz4_buf[..decomp_len]).map_err(|e| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "corrupt block: col={}, group={}/{}: {}",
                        col_idx, gi, num_groups, e
                    ),
                )
            })?;
        if decoded_len != decomp_len {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "LZ4 decoded length does not match block length",
            ));
        }
        deserialize_column_block_into(
            &lz4_buf[..decomp_len],
            type_tag,
            group_rows,
            nulls_out,
            i64_out,
            f64_out,
            u32_out,
            bool_out,
            bytes_data_out,
            bytes_offsets_out,
        )
    }

    /// Decompress a single row group for one column, past the decoded group
    /// cache. Returns the ColumnData covering only that group's rows
    /// (0..group_row_count).
    pub fn decompress_single_group(
        &self,
        col_idx: usize,
        group_idx: usize,
    ) -> std::io::Result<ColumnData> {
        self.row_id_group(col_idx, group_idx)
            .unwrap_or_else(|| self.decompress_group_in(col_idx, group_idx, None))
    }

    /// `decompress_single_group`, its file read part of `ahead`'s run
    fn decompress_group_in(
        &self,
        col_idx: usize,
        group_idx: usize,
        ahead: Option<&mut ReadAhead>,
    ) -> std::io::Result<ColumnData> {
        let num_groups = self.column_groups(col_idx)?;
        let mut block_buf = Vec::new();
        let block = self.block(col_idx, group_idx, &mut block_buf, ahead)?;
        let type_tag = *self.col_type_tags.get(col_idx).ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "missing column type tag")
        })?;
        let ext_type = self
            .col_ext_types
            .get(col_idx)
            .and_then(|&tag| DataType::from_u8(tag))
            .ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "invalid extension type tag",
                )
            })?;
        let dict: Option<Arc<[SmartString]>> = if type_tag == COL_DICTIONARY {
            self.col_dicts
                .iter()
                .find(|(ci, _)| *ci == col_idx)
                .map(|(_, dict)| Arc::clone(dict.entries()))
        } else {
            None
        };
        self.decompress_block(
            col_idx, group_idx, block, type_tag, num_groups, dict, ext_type,
        )
    }

    /// Look up a string in a Dictionary column's shared dictionary.
    /// Returns the dict_id without decompressing any column blocks.
    pub fn dict_lookup(&self, col_idx: usize, value: &str) -> Option<u32> {
        super::column::dictionary_position(self.dictionary_entries(col_idx)?, value)
            .map(|pos| pos as u32)
    }

    pub(crate) fn dictionary_entries(&self, col_idx: usize) -> Option<&[SmartString]> {
        if self.col_type_tags[col_idx] != COL_DICTIONARY {
            return None;
        }
        let dict = self.col_dicts.iter().find(|(ci, _)| *ci == col_idx)?;
        Some(dict.1.entries())
    }

    /// Runs `search` over the entry texts of dictionary column `col_idx`,
    /// building no entries; None when the column is no dictionary
    pub(crate) fn search_dictionary<S: SearchTexts>(
        &self,
        col_idx: usize,
        search: S,
    ) -> Option<S::Out> {
        if self.col_type_tags[col_idx] != COL_DICTIONARY {
            return None;
        }
        let dict = self.col_dicts.iter().find(|(ci, _)| *ci == col_idx)?;
        Some(dict.1.search_texts(search))
    }

    /// Binary search on a sorted column using row-group zone maps.
    /// Decompresses only the group(s) containing the target value.
    /// Returns a proven global row index, or None when optional group metadata
    /// cannot support narrowing. Invalid geometry and decode failures propagate.
    pub fn binary_search_ge(
        &self,
        col_idx: usize,
        target: i64,
        row_groups: &[super::column::RowGroupMeta],
    ) -> std::io::Result<Option<usize>> {
        self.binary_search_impl(col_idx, target, row_groups, false)
    }

    pub fn binary_search_gt(
        &self,
        col_idx: usize,
        target: i64,
        row_groups: &[super::column::RowGroupMeta],
    ) -> std::io::Result<Option<usize>> {
        self.binary_search_impl(col_idx, target, row_groups, true)
    }

    fn binary_search_impl(
        &self,
        col_idx: usize,
        target: i64,
        row_groups: &[super::column::RowGroupMeta],
        strict: bool,
    ) -> std::io::Result<Option<usize>> {
        let num_groups = self.column_groups(col_idx)?;
        match self.col_type_tags.get(col_idx).copied() {
            Some(super::format::COL_INT64 | super::format::COL_TIMESTAMP) => {}
            Some(
                super::format::COL_FLOAT64
                | super::format::COL_BOOLEAN
                | COL_DICTIONARY
                | COL_BYTES,
            ) => {
                return Ok(None);
            }
            _ => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "invalid column type tag",
                ))
            }
        }
        if self.group_size == 0 || num_groups != self.row_count.div_ceil(self.group_size) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid row group geometry",
            ));
        }
        if num_groups == 0 {
            return Ok(Some(0));
        }

        if !row_groups.is_empty() {
            if row_groups.len() != num_groups {
                return Ok(None);
            }
            for (gi, rg) in row_groups.iter().enumerate() {
                let start = gi * self.group_size;
                let group_rows = (self.row_count - start).min(self.group_size);
                if rg.start_idx as usize != start || rg.end_idx as usize != start + group_rows {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "invalid row group bounds",
                    ));
                }
                let Some(zm) = rg.zone_maps.get(col_idx) else {
                    return Ok(None);
                };
                let max_i64 = match &zm.max {
                    crate::core::Value::Integer(v) => *v,
                    crate::core::Value::Timestamp(ts) => {
                        crate::core::value::timestamp_code(ts).unwrap_or(i64::MAX)
                    }
                    _ => return Ok(None),
                };
                if target > max_i64 {
                    continue;
                }
                let col = self.group_column(col_idx, gi)?;
                let local = if strict {
                    col.binary_search_gt(target)
                } else {
                    col.binary_search_ge(target)
                };
                if local < group_rows {
                    return Ok(Some(start + local));
                }
            }
            return Ok(Some(self.row_count));
        }

        if num_groups == 1 {
            let col = self.group_column(col_idx, 0)?;
            return Ok(Some(if strict {
                col.binary_search_gt(target)
            } else {
                col.binary_search_ge(target)
            }));
        }

        Ok(None)
    }

    /// Number of groups for a given column.
    pub fn num_groups(&self, col_idx: usize) -> usize {
        self.column_groups(col_idx).unwrap_or(0)
    }

    /// Number of rows in a specific group.
    fn group_row_count(&self, group_idx: usize, num_groups: usize) -> std::io::Result<usize> {
        if self.group_size == 0
            || num_groups != self.row_count.div_ceil(self.group_size)
            || group_idx >= num_groups
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid row group geometry",
            ));
        }
        Ok((self.row_count - group_idx * self.group_size).min(self.group_size))
    }

    /// Number of columns.
    pub fn col_count(&self) -> usize {
        self.col_type_tags.len()
    }

    /// Return the shared dictionary Arc for a dictionary-encoded column.
    /// Returns None if the column is not dictionary-encoded.
    /// This avoids decompressing any column blocks.
    pub fn get_column_dictionary(&self, col_idx: usize) -> Option<&Arc<[SmartString]>> {
        if col_idx >= self.col_type_tags.len() || self.col_type_tags[col_idx] != COL_DICTIONARY {
            return None;
        }
        self.col_dicts
            .iter()
            .find(|(ci, _)| *ci == col_idx)
            .map(|(_, dict)| dict.entries())
    }

    /// Total compressed bytes in RAM.
    pub fn memory_size(&self) -> usize {
        let mut size = 0;
        if let BlockSource::Memory(blocks) = &self.source {
            for col_blocks in blocks {
                for block in col_blocks {
                    size += block.len();
                }
            }
        }
        size + dictionary_memory(&self.col_dicts)
    }

    /// Access raw compressed blocks (for V4 write without re-compression).
    /// Empty for a file-backed store, whose blocks are in the volume's file
    pub fn raw_blocks(&self) -> &[Vec<Vec<u8>>] {
        match &self.source {
            BlockSource::Memory(blocks) => blocks,
            BlockSource::File { .. } => &[],
        }
    }

    /// Column type tags.
    pub fn col_type_tags(&self) -> &[u8] {
        &self.col_type_tags
    }

    /// Column ext types.
    pub fn col_ext_types(&self) -> &[u8] {
        &self.col_ext_types
    }

    /// Group size.
    pub fn group_size(&self) -> usize {
        self.group_size
    }

    /// Decompressed sizes per block.
    pub fn decompressed_lens(&self) -> &[Vec<usize>] {
        &self.decompressed_lens
    }
}
