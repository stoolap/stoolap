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

//! Scanner implementation for frozen volumes.
//!
//! Implements the `Scanner` trait so frozen volumes can be used by the executor
//! through the same interface as live tables. The scanner supports:
//! - Column projection (only reconstruct Values for needed columns)
//! - Range filtering on sorted columns (binary search start position)
//! - Zone map pruning (skip entire volume if predicate doesn't match)
//!
//! This is the bridge between the column-major volume storage and the
//! row-major executor. Values are reconstructed lazily, one row at a time.

use std::sync::Arc;

use super::writer::SearchTexts;
use crate::common::deadline::{Deadline, DeadlineSite, CHARGE_BEAT};
use crate::common::smart_string::cmp_bytes;
use crate::common::SmartString;
use crate::core::value::float_word;
use crate::core::{Error, Result, Row, Value};
use crate::storage::expression::passes;
use crate::storage::mvcc::registry::{CommitCut, StatementView};
use crate::storage::traits::Scanner;

use super::hidden_rows::{HiddenRows, ShownWindow};
use super::writer::FrozenVolume;

// =============================================================================
// Columnar pre-filter: typed predicates evaluated directly on column data.
// Avoids full Value reconstruction for rows that don't match.
// =============================================================================

/// Typed target for columnar pre-filter comparison.
/// Operates on raw column data without constructing Value objects.
enum TypedTarget {
    Int64(i64),
    Float64(f64),
    Bool(bool),
    /// Compared with a dictionary row's string, byte by byte as the filter
    /// does; boxed so the target stays as small as the numeric ones
    Text(Box<crate::common::SmartString>),
}

/// A predicate that can be evaluated directly on typed column data.
/// Extracted from the WHERE clause during `set_filter()`.
/// Safety invariant: must never reject a row that should match.
struct ColumnPredicate {
    col_idx: usize,
    op: crate::core::Operator,
    target: TypedTarget,
}

/// Decoded blocks of one row group, by volume column
type GroupBlocks = smallvec::SmallVec<[(usize, Arc<super::column::ColumnData>); 4]>;

/// A skip key of a column whose raw cells are not `i64`
enum OtherKey {
    /// A FLOAT by its order word
    Float(u64),
    Text(SmartString),
}

/// Cache holding decompressed columns for a single row group.
/// Avoids decompressing the entire column when only a few groups are needed.
struct GroupColumnCache {
    group_idx: usize,
    /// Decoded columns for this group (only needed columns populated),
    /// shared with the decoded group cache
    columns: Vec<Option<Arc<super::column::ColumnData>>>,
    /// Global row index where this group starts
    group_start: usize,
}

impl GroupColumnCache {
    /// Get column data and local row index for a global row index; None
    /// when the cache holds another column or another group, which the
    /// caller then reads from the whole column. The cache can be behind
    /// the row when the volume's columns became resident during the scan
    /// and the group cache stopped being refreshed
    #[inline(always)]
    fn col_and_local(
        &self,
        col_idx: usize,
        global_idx: usize,
    ) -> Option<(&super::column::ColumnData, usize)> {
        let col = self.columns.get(col_idx)?.as_deref()?;
        let local = global_idx.checked_sub(self.group_start)?;
        (local < col.len()).then_some((col, local))
    }
}

/// Scanner over a frozen volume that implements the `Scanner` trait.
///
/// Reconstructs rows lazily from column-major data, projecting only
/// the requested columns. Skips rows marked as deleted in the segment-scoped
/// delete vector. Optionally evaluates a predicate to skip non-matching rows
/// without full Value construction.
/// A side file walk as a scanner carries it: the plan, the walk once
/// started, and the rows served, counted once when the state goes
struct SideState {
    plan: super::secondary::SidePlan,
    walk: Option<super::secondary::SideWalk>,
    rows: u64,
    done: bool,
}

impl Drop for SideState {
    fn drop(&mut self) {
        if self.rows > 0 {
            super::secondary::READS.count(&super::secondary::READS.rows, self.rows);
        }
    }
}

/// Whether the rows of `volume` that `zone_maps` bound, a row group's or
/// the whole volume's, hold no row `comparisons` can match, a comparison's
/// column found in the volume by `column`: the rule a filtered scan skips
/// its groups by
pub(crate) fn zone_rules_out(
    volume: &FrozenVolume,
    zone_maps: &[super::column::ZoneMap],
    comparisons: &[(&str, crate::core::Operator, &Value)],
    column: impl Fn(&str) -> Option<usize>,
) -> bool {
    comparisons.iter().any(|&(col_name, op, value)| {
        let Some(col_idx) = column(col_name).filter(|&idx| idx < zone_maps.len()) else {
            return false;
        };
        let zm = &zone_maps[col_idx];
        let nans = volume.meta.nan_count(col_idx) != Some(0);
        match op {
            crate::core::Operator::Eq => !zm.may_contain_eq(value, nans),
            crate::core::Operator::Gt | crate::core::Operator::Gte => {
                !zm.may_contain_gte(value, nans)
            }
            crate::core::Operator::Lt | crate::core::Operator::Lte => {
                !zm.may_contain_lte(value, nans)
            }
            _ => false,
        }
    })
}

pub(crate) fn dictionary_text_key(op: crate::core::Operator, value: &Value) -> Option<&str> {
    match (op, value) {
        (crate::core::Operator::Eq, Value::Text(text)) => Some(text.as_str()),
        _ => None,
    }
}

/// The dictionary ids the text equalities of `comparisons` ask of
/// `volume`, each column found through `column`, its dictionary read from
/// `store` when given, else from the loaded column; None when a value is
/// in no dictionary of its column, so no row of the volume matches
pub(crate) fn dictionary_asks<'c>(
    volume: &FrozenVolume,
    store: Option<&super::writer::CompressedBlockStore>,
    comparisons: &[(&'c str, crate::core::Operator, &'c Value)],
    (deadline, site): (Deadline, DeadlineSite),
    column: impl Fn(&str) -> Option<usize>,
) -> Result<Option<Vec<(usize, u32)>>> {
    let mut filters = Vec::new();
    for &(col_name, op, value) in comparisons {
        if let Some(value) = dictionary_text_key(op, value)
            && let Some(col_idx) = column(col_name)
        {
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::volume::dictionary_searched();
            let search = DictionaryId {
                value,
                deadline,
                site,
            };
            let dict_id = match store {
                Some(st) => st.search_dictionary(col_idx, search),
                None => volume
                    .columns
                    .get(col_idx)?
                    .dictionary_entries()
                    .map(|entries| search.over(entries.iter().map(|entry| entry.as_bytes()))),
            }
            .unwrap_or_else(|| search.over(std::iter::empty()))?;
            match dict_id {
                Some(id) => filters.push((col_idx, id)),
                None => return Ok(None),
            }
        }
    }
    Ok(Some(filters))
}

/// The position of `value` among a dictionary's entry texts, charging
/// the entries passed over to the deadline
#[derive(Clone, Copy)]
struct DictionaryId<'v> {
    value: &'v str,
    deadline: Deadline,
    site: DeadlineSite,
}

impl SearchTexts for DictionaryId<'_> {
    type Out = Result<Option<u32>>;

    fn over<'t>(self, mut texts: impl Iterator<Item = &'t [u8]>) -> Self::Out {
        let Self {
            value,
            deadline,
            site,
        } = self;
        let value = value.as_bytes();
        if deadline.is_none() {
            return Ok(texts.position(|entry| entry == value).map(|pos| pos as u32));
        }
        let (mut seen, mut charged) = (0, 0);
        for entry in texts {
            seen += 1;
            if entry == value {
                deadline.charge(site, seen - charged)?;
                return Ok(Some(seen as u32 - 1));
            }
            if seen - charged == CHARGE_BEAT {
                deadline.charge(site, CHARGE_BEAT)?;
                charged = seen;
            }
        }
        if seen > charged {
            deadline.charge(site, seen - charged)?;
        }
        deadline.check()?;
        Ok(None)
    }
}

/// Sets `candidates` to the rows in `[lo, hi)` of the group starting at
/// `group_start` that pass every dictionary filter; false when a filter
/// column is no dictionary here. With `store` only the group's filter
/// columns are decoded, and come back for the group's load; without,
/// `column_at` gives a column and a row's local index
pub(crate) fn dictionary_group_candidates<'a>(
    store: Option<&super::writer::CompressedBlockStore>,
    dict_filters: &[(usize, u32)],
    (group_start, group_idx, lo, hi): (usize, usize, usize, usize),
    reads: &mut super::writer::ScanReads,
    column_at: impl Fn(usize, usize) -> Result<(&'a super::column::ColumnData, usize)>,
    candidates: &mut Vec<usize>,
) -> Result<(bool, GroupBlocks)> {
    // One block per column, however many filters name it
    let mut blocks = GroupBlocks::new();
    if let Some(st) = store {
        for &(col_idx, _) in dict_filters {
            if blocks.iter().all(|&(c, _)| c != col_idx) {
                let col = st
                    .group_column_in(col_idx, group_idx, reads)
                    .map_err(Error::from)?;
                blocks.push((col_idx, col));
            }
        }
    }
    candidates.clear();
    let decided = {
        let filters: smallvec::SmallVec<[super::column::DictFilter<'_>; 4]> = dict_filters
            .iter()
            .map(
                |&(col_idx, expected)| match blocks.iter().find(|&&(c, _)| c == col_idx) {
                    Some((_, col)) => Ok((&**col, lo - group_start, expected)),
                    None => {
                        let (col, local_lo) = column_at(col_idx, lo)?;
                        Ok((col, local_lo, expected))
                    }
                },
            )
            .collect::<Result<_>>()?;
        super::column::ColumnData::dict_matching_offsets(&filters, hi - lo, candidates).is_some()
    };
    if decided {
        for idx in candidates.iter_mut() {
            *idx += lo;
        }
    }
    Ok((decided, blocks))
}

/// The row a scanner stands on, never across two cache lines: it is taken by
/// one load right after its two words are stored, and a load of two lines
/// waits until those stores reach the cache
#[repr(align(16))]
struct CurrentRow(Row);

pub struct VolumeScanner {
    /// Shared reference to the frozen volume
    volume: Arc<FrozenVolume>,
    /// The volume's `group_shift`, read once for the per-row walks
    group_shift: u32,
    /// This scan's file reads, for the OS to read ahead of its groups
    reads: std::cell::RefCell<super::writer::ScanReads>,
    /// Column indices to project (empty = all columns)
    project_cols: Vec<usize>,
    /// Pre-computed flag: true when project_cols is an identity mapping over
    /// all volume columns. Avoids recomputing this check on every row.
    is_full_projection: bool,
    /// Current scan position
    current_idx: usize,
    /// End position (exclusive) — may be less than row_count for filtered scans
    end_idx: usize,
    /// Current reconstructed row
    current_row: CurrentRow,
    /// Where the current row lies in the volume
    current_pos: usize,
    /// Whether we have a valid current row
    has_current: bool,
    /// Precomputed column mapping (None = volume matches current schema).
    /// When set and not identity, replaces per-row name-based normalization
    /// with per-row index lookup through the mapping.
    column_mapping: Option<super::writer::ColumnMapping>,
    /// Any error that occurred
    error: Option<Error>,
    /// Optional predicate filter (from WHERE clause pushdown)
    filter: Option<Box<dyn crate::storage::expression::Expression>>,
    /// Whether the filter can raise an error, taken once when it is set
    filter_fallible: bool,
    /// Pre-resolved dictionary filters: (col_idx, dict_id) pairs.
    /// Enables O(1) u32 comparison per row instead of full Value reconstruction.
    dict_filters: Vec<(usize, u32)>,
    /// Pre-computed matching row indices (when dictionary filters narrow enough).
    /// When set, iteration skips the linear scan entirely.
    matching_indices: Option<Vec<usize>>,
    /// Current position in matching_indices.
    match_idx: usize,
    /// The side file walk decided for this volume: its reader is taken
    /// when the scanner starts and let go when the walk ends, so volumes
    /// waiting their turn hold no reservation; set, the scanner reads the
    /// walk's rows alone
    side: Option<SideState>,
    /// Pre-computed inter-volume visibility bitmap.
    /// Bit i is set (1) if row at index i is visible (not overridden by a newer volume).
    /// Stored as packed u64 words: word w covers rows [w*64 .. w*64+63].
    /// When None, all rows are assumed visible (no inter-volume dedup needed).
    visibility_bitmap: Option<Arc<Vec<u64>>>,
    /// The rows this read of the table passes over in all its volumes; None
    /// when there is none
    hidden: Option<Arc<HiddenRows>>,
    /// Its committed tombstones, held here for a lookup per row
    committed_tombstones: super::manifest::TombstoneSet,
    /// Whether every row's id is asked for among the hidden ones, and
    /// whether some of those are not tombstones
    asks_row_ids: bool,
    asks_others: bool,
    /// How many more rows a linear scan asks for before it reads the marks
    /// of all hidden rows
    asks_left: usize,
    /// The original budget, to report completed asks once per group.
    asks_budget: usize,
    /// The rows a linear scan shows among the next 64 at most, loaded as it
    /// reaches them when some may be hidden
    shown: ShownWindow,
    /// The statement view of the read: a tombstone counts only when it sees
    /// the commit
    pub view: Option<StatementView>,
    /// The commits a tombstone counts for: those complete before the read's
    /// hot rows were read, or a snapshot's
    pub cut: CommitCut,
    /// Charged with the rows the scan reads, kept or not, a group at a time
    pub deadline: Deadline,
    /// Typed pre-filter predicates extracted from the WHERE clause.
    /// Evaluated directly on column data without Value construction.
    typed_predicates: Vec<ColumnPredicate>,
    /// Precomputed set of columns needed for filter + projection.
    /// When set, the filter path materializes only these columns instead
    /// of all columns. Built in set_filter() from filter's referenced
    /// columns ∪ project_cols. None = materialize all (fallback).
    needed_cols: Option<Vec<bool>>,
    /// The mask names the columns the caller reads, not the projection
    wanted: bool,
    /// Pre-computed row group skip decisions. group_idx → can skip entirely.
    /// None = no row groups (small volume or no filter). Computed in set_filter().
    row_group_skips: Option<Vec<bool>>,
    /// Per-group column cache: decompresses only needed columns for the current
    /// group instead of the entire column. Active when the volume has a compressed
    /// store (V4 format). Dramatically reduces decompression work for selective scans.
    group_cache: Option<GroupColumnCache>,
    /// Cached end of the current row group (exclusive index). Avoids per-row
    /// integer division in the slow-path scan loop. Recomputed only on group
    /// boundary crossings. 0 means "not yet initialized".
    next_group_boundary: usize,
    /// Walk the range from its end down to its start
    reverse: bool,
    /// The caller consumes rows in the volume's order and may stop early, so
    /// the eager dictionary pre-scan over the whole range is not done
    ordered_walk: bool,
    /// Stop when the raw key of the row under the cursor is past this bound:
    /// (physical column, key, ascending). Only meaningful on a sorted column.
    stop_key: Option<(usize, i64, bool)>,
    /// The row whose key passed `stop_key`, once one did
    stopped_at: Option<usize>,
    /// Pass over, without building it, a row whose raw key is past this
    /// bound; the same form as `stop_key`, for a column in any order
    skip_key: Option<(usize, i64, bool)>,
    /// `skip_key` for a FLOAT or TEXT column
    skip_other: Option<(usize, OtherKey, bool)>,
    /// Rows of the current group that pass the dictionary filters, ascending,
    /// found in one pass over the raw ids; consumed from the back on a
    /// reverse walk
    group_candidates: Vec<usize>,
    /// The group `group_candidates` was computed for
    candidates_group: Option<usize>,
    /// The group a reverse walk last entered: pruned, filtered and loaded
    /// once, not again for each of its rows
    reverse_group: Option<usize>,
}

impl VolumeScanner {
    /// Where the row the scanner stands on lies in the volume
    pub fn position(&self) -> usize {
        self.current_pos
    }

    /// Rows in the volume's order, from the start (ascending) or from the end
    /// (descending), without the eager dictionary pre-scan over the range
    pub fn set_ordered_walk(&mut self, ascending: bool) {
        self.ordered_walk = true;
        self.reverse = !ascending;
    }

    /// Stop as soon as the row under the cursor has a key past `bound`
    /// (below it walking backwards, above it walking forwards). The column
    /// must be sorted in the volume; only integer and timestamp keys count.
    pub fn set_stop_key(&mut self, col_idx: usize, bound: &Value, ascending: bool) {
        if let Some(key) = self.raw_key(col_idx, bound, ascending) {
            self.stop_key = Some(key);
        }
    }

    /// The row whose key passed the stop key, where the walk ended; None
    /// while none has. Set once per opening of the scanner
    pub fn stopped_at(&self) -> Option<usize> {
        self.stopped_at
    }

    /// Whether the filter's zone maps rule out the row group holding row
    /// `idx`, which the scanner then passes without reading a row
    pub fn skips_group_of(&self, idx: usize) -> bool {
        let group = idx >> self.group_shift;
        (self.row_group_skips.as_ref()).is_some_and(|skips| skips.get(group) == Some(&true))
    }

    /// Pass over each row whose key is past `bound`, as `set_stop_key`
    /// decides it, without building the row; the column may be in any order
    pub fn set_skip_key(&mut self, col_idx: usize, bound: &Value, ascending: bool) {
        use crate::core::DataType;
        if let Some(key) = self.raw_key(col_idx, bound, ascending) {
            self.skip_key = Some(key);
            return;
        }
        let other = match (bound, self.volume.columns.data_type(col_idx)) {
            (Value::Float(f), DataType::Float) => OtherKey::Float(float_word(*f)),
            (Value::Text(text), DataType::Text) => OtherKey::Text(text.clone()),
            _ => return,
        };
        self.skip_other = Some((col_idx, other, ascending));
    }

    /// `bound` as the raw key of an integer or timestamp column
    fn raw_key(
        &self,
        col_idx: usize,
        bound: &Value,
        ascending: bool,
    ) -> Option<(usize, i64, bool)> {
        let target = match (bound, self.volume.columns.data_type(col_idx)) {
            (Value::Integer(v), crate::core::DataType::Integer) => *v,
            (Value::Timestamp(dt), crate::core::DataType::Timestamp) => {
                crate::core::value::timestamp_code(dt)?
            }
            _ => return None,
        };
        Some((col_idx, target, ascending))
    }

    /// True when the row at `idx` lies past the stop key
    fn past_stop_key(&self, idx: usize) -> Result<bool> {
        self.past_key(self.stop_key, idx)
    }

    /// True when the row at `idx` lies past the skip key
    fn past_skip_key(&self, idx: usize) -> Result<bool> {
        match self.skip_key {
            Some(_) => self.past_key(self.skip_key, idx),
            None => self.past_other_key(idx),
        }
    }

    /// `past_skip_key` for a FLOAT or TEXT column
    #[inline(never)]
    fn past_other_key(&self, idx: usize) -> Result<bool> {
        let Some((col_idx, target, ascending)) = &self.skip_other else {
            return Ok(false);
        };
        let (col, local) = self.col_and_idx(*col_idx, idx)?;
        if col.is_null(local) {
            return Ok(false);
        }
        let order = match target {
            OtherKey::Float(target) => float_word(col.get_f64(local)).cmp(target),
            OtherKey::Text(target) => cmp_bytes(col.get_str(local).as_bytes(), target.as_bytes()),
        };
        Ok(if *ascending {
            order.is_gt()
        } else {
            order.is_lt()
        })
    }

    fn past_key(&self, key: Option<(usize, i64, bool)>, idx: usize) -> Result<bool> {
        let Some((col_idx, target, ascending)) = key else {
            return Ok(false);
        };
        let (col, local) = self.col_and_idx(col_idx, idx)?;
        if col.is_null(local) {
            return Ok(false);
        }
        let key = col.get_i64(local);
        Ok(if ascending {
            key > target
        } else {
            key < target
        })
    }

    /// The rows in `[lo, hi)` that pass every dictionary filter, in one pass
    /// over the raw ids of the group; None when a filter column is not a
    /// dictionary column here and the rows must be tested one by one. Read
    /// group by group, only the filter columns of the group are decoded, and
    /// they come back with the answer for the group's load to take over
    fn dictionary_candidates(
        &self,
        group_idx: usize,
        lo: usize,
        hi: usize,
    ) -> Result<(Option<Vec<usize>>, GroupBlocks)> {
        let store = if self.volume.columns.should_use_group_cache() {
            self.volume.columns.compressed_store()
        } else {
            None
        };
        let mut candidates = Vec::new();
        let (decided, blocks) = dictionary_group_candidates(
            store,
            &self.dict_filters,
            (group_idx << self.group_shift, group_idx, lo, hi),
            &mut self.reads.borrow_mut(),
            |col_idx, idx| self.col_and_idx(col_idx, idx),
            &mut candidates,
        )?;
        Ok((decided.then_some(candidates), blocks))
    }

    /// The reverse walk: the newest row of the range first. Row groups are
    /// entered from their end; a pruned group is skipped whole; with
    /// dictionary filters the group's candidates are found in one pass.
    fn next_reverse(&mut self) -> Result<bool> {
        let use_group_cache = self.volume.columns.should_use_group_cache();
        if !use_group_cache && self.group_cache.is_some() {
            self.group_cache = None;
        }
        while self.current_idx < self.end_idx {
            let idx = self.end_idx - 1;
            let group_idx = idx >> self.group_shift;
            let group_start = group_idx << self.group_shift;
            if self.reverse_group != Some(group_idx) {
                let cached = self.group_cache.as_ref().map(|c| c.group_idx);
                if cached != Some(group_idx)
                    && let Some(ref skips) = self.row_group_skips
                    && group_idx < skips.len()
                    && skips[group_idx]
                {
                    self.end_idx = group_start.max(self.current_idx);
                    continue;
                }
                let rows = self.end_idx - group_start.max(self.current_idx);
                self.deadline.charge(DeadlineSite::StorageRead, rows)?;
                let mut blocks = GroupBlocks::new();
                if !self.dict_filters.is_empty() && self.candidates_group != Some(group_idx) {
                    let lo = group_start.max(self.current_idx);
                    let (found, filter_blocks) =
                        self.dictionary_candidates(group_idx, lo, self.end_idx)?;
                    blocks = filter_blocks;
                    match found {
                        Some(candidates) => {
                            self.group_candidates = candidates;
                            self.candidates_group = Some(group_idx);
                        }
                        None => {
                            self.group_candidates.clear();
                            self.candidates_group = None;
                        }
                    }
                }
                if cached != Some(group_idx)
                    && use_group_cache
                    && !(self.candidates_group == Some(group_idx)
                        && self.group_candidates.is_empty())
                {
                    self.load_group_cache_with(group_idx, blocks);
                    if self.error.is_some() {
                        self.has_current = false;
                        return Ok(false);
                    }
                }
                self.reverse_group = Some(group_idx);
            }
            let idx = if self.candidates_group == Some(group_idx) {
                match self.group_candidates.pop() {
                    Some(idx) => idx,
                    None => {
                        // The group holds no more candidates: leave it whole
                        self.end_idx = group_start.max(self.current_idx);
                        continue;
                    }
                }
            } else {
                idx
            };
            if self.stop_key.is_some() && self.past_stop_key(idx)? {
                self.stopped_at = Some(idx);
                self.end_idx = self.current_idx;
                self.has_current = false;
                return Ok(false);
            }
            self.end_idx = idx;
            if self.should_skip_row(idx) || self.past_skip_key(idx)? {
                continue;
            }
            if self.candidates_group != Some(group_idx)
                && !self.dict_filters.is_empty()
                && self.dict_filters_reject(idx)?
            {
                continue;
            }
            if !self.typed_predicates.is_empty() && !self.evaluate_typed_predicates(idx)? {
                continue;
            }
            if !self.materialize_row(idx)? {
                continue;
            }
            self.current_pos = idx;
            self.has_current = true;
            return Ok(true);
        }
        self.has_current = false;
        Ok(false)
    }
    /// Compute whether `project_cols` is an identity mapping over all volume columns.
    /// Extracted as a helper so both constructors share the same logic.
    #[inline]
    fn compute_is_full_projection(project_cols: &[usize], num_cols: usize) -> bool {
        project_cols.len() == num_cols && project_cols.iter().enumerate().all(|(i, &c)| c == i)
    }

    /// Create a scanner over all rows in the volume.
    pub fn new(
        volume: Arc<FrozenVolume>,
        project_cols: Vec<usize>,
        _delete_vector: Option<()>,
    ) -> Result<Self> {
        let end_idx = volume.row_ids()?.len();
        let project = if project_cols.is_empty() {
            (0..volume.columns.len()).collect()
        } else {
            project_cols
        };
        let is_full_projection = Self::compute_is_full_projection(&project, volume.columns.len());
        // Stamp with current global eviction epoch so the volume ages correctly.
        volume.mark_accessed();
        let mut s = Self {
            end_idx,
            group_shift: volume.meta.group_shift(),
            reads: Default::default(),
            volume,
            project_cols: project,
            is_full_projection,
            current_idx: 0,
            current_row: CurrentRow(Row::new()),
            current_pos: 0,
            has_current: false,
            error: None,
            filter: None,
            filter_fallible: false,
            column_mapping: None,
            dict_filters: Vec::new(),
            matching_indices: None,
            side: None,
            match_idx: 0,
            visibility_bitmap: None,
            hidden: None,
            committed_tombstones: Default::default(),
            asks_row_ids: false,
            asks_others: false,
            asks_left: usize::MAX,
            asks_budget: usize::MAX,
            shown: Default::default(),
            view: None,
            cut: CommitCut::every(),
            deadline: Deadline::NONE,
            typed_predicates: Vec::new(),
            needed_cols: None,
            wanted: false,
            row_group_skips: None,
            group_cache: None,
            next_group_boundary: 0,
            reverse: false,
            ordered_walk: false,
            stop_key: None,
            stopped_at: None,
            skip_key: None,
            skip_other: None,
            group_candidates: Vec::new(),
            candidates_group: None,
            reverse_group: None,
        };
        if !s.is_full_projection && s.volume.columns.should_use_group_cache() {
            let mut mask = vec![false; s.volume.columns.len()];
            for &ci in &s.project_cols {
                if ci < mask.len() {
                    mask[ci] = true;
                }
            }
            s.needed_cols = Some(mask);
        }
        Ok(s)
    }

    /// Create a scanner with a start/end range (for binary-search narrowing).
    pub fn with_range(
        volume: Arc<FrozenVolume>,
        project_cols: Vec<usize>,
        start_idx: usize,
        end_idx: usize,
        _delete_vector: Option<()>,
    ) -> Result<Self> {
        volume.row_ids()?;
        let project = if project_cols.is_empty() {
            (0..volume.columns.len()).collect()
        } else {
            project_cols
        };
        let is_full_projection = Self::compute_is_full_projection(&project, volume.columns.len());
        volume.mark_accessed();
        let mut s = Self {
            group_shift: volume.meta.group_shift(),
            reads: Default::default(),
            volume,
            project_cols: project,
            is_full_projection,
            current_idx: start_idx,
            end_idx,
            current_row: CurrentRow(Row::new()),
            current_pos: 0,
            has_current: false,
            error: None,
            filter: None,
            filter_fallible: false,
            column_mapping: None,
            dict_filters: Vec::new(),
            matching_indices: None,
            side: None,
            match_idx: 0,
            visibility_bitmap: None,
            hidden: None,
            committed_tombstones: Default::default(),
            asks_row_ids: false,
            asks_others: false,
            asks_left: usize::MAX,
            asks_budget: usize::MAX,
            shown: Default::default(),
            view: None,
            cut: CommitCut::every(),
            deadline: Deadline::NONE,
            typed_predicates: Vec::new(),
            needed_cols: None,
            wanted: false,
            row_group_skips: None,
            group_cache: None,
            next_group_boundary: 0,
            reverse: false,
            ordered_walk: false,
            stop_key: None,
            stopped_at: None,
            skip_key: None,
            skip_other: None,
            group_candidates: Vec::new(),
            candidates_group: None,
            reverse_group: None,
        };
        if !s.is_full_projection && s.volume.columns.should_use_group_cache() {
            let mut mask = vec![false; s.volume.columns.len()];
            for &ci in &s.project_cols {
                if ci < mask.len() {
                    mask[ci] = true;
                }
            }
            s.needed_cols = Some(mask);
        }
        Ok(s)
    }

    /// Sets the rows to pass over, shared with the other volumes' scanners
    pub(crate) fn set_hidden_rows(&mut self, hidden: &Arc<HiddenRows>) {
        // An empty set hides nothing, so a row's id is read only when one is not
        self.asks_row_ids = !hidden.is_empty();
        self.asks_others = !hidden.others.is_empty();
        self.committed_tombstones = hidden.tombstones.clone();
        self.hidden = self.asks_row_ids.then(|| Arc::clone(hidden));
    }

    /// Set a pre-computed inter-volume visibility bitmap.
    /// Bit i is 1 if the row at position i in this volume is visible (not overridden by
    /// a newer volume). Bit i being 0 means a newer volume has a row with the same row_id,
    /// so this row should be skipped without materialization.
    pub fn set_visibility_bitmap(&mut self, bitmap: Option<Arc<Vec<u64>>>) {
        self.visibility_bitmap = bitmap;
    }

    /// Create an empty scanner (for zone-map-pruned volumes that match nothing).
    #[cfg(test)]
    pub fn empty() -> Self {
        Self {
            volume: Arc::new(FrozenVolume {
                columns: super::writer::LazyColumns::empty(),
                meta: Arc::new(super::writer::VolumeMeta {
                    zone_maps: Vec::new(),
                    stats: super::stats::VolumeAggregateStats::new(0),
                    row_count: 0,
                    column_names: Vec::new(),
                    column_types: Vec::new(),
                    row_ids: Arc::new(super::row_ids::RowIds::from(Vec::new())),
                    row_order: std::sync::OnceLock::new(),
                    locator: None,
                    sorted_columns: Vec::new(),
                    row_id_column: None,
                    column_name_map: ahash::AHashMap::new(),
                    row_groups: Vec::new(),
                    group_rows: super::column::ROW_GROUP_SIZE,
                    file_identity: std::sync::OnceLock::new(),
                    legacy_timestamps: Vec::new(),
                    bounds_of_cells: true,
                }),
                blooms: Arc::default(),
                unique_indices: std::sync::Arc::new(super::writer::UniqueIndexes::new(
                    crate::common::KeyMap::default(),
                )),
                last_access_epoch: std::sync::atomic::AtomicU64::new(0),
            }),
            group_shift: super::column::ROW_GROUP_SIZE.trailing_zeros(),
            reads: Default::default(),
            project_cols: Vec::new(),
            is_full_projection: true,
            current_idx: 0,
            end_idx: 0,
            current_row: CurrentRow(Row::new()),
            current_pos: 0,
            has_current: false,
            error: None,
            filter: None,
            filter_fallible: false,
            column_mapping: None,
            dict_filters: Vec::new(),
            matching_indices: None,
            side: None,
            match_idx: 0,
            visibility_bitmap: None,
            hidden: None,
            committed_tombstones: Default::default(),
            asks_row_ids: false,
            asks_others: false,
            asks_left: usize::MAX,
            asks_budget: usize::MAX,
            shown: Default::default(),
            view: None,
            cut: CommitCut::every(),
            deadline: Deadline::NONE,
            typed_predicates: Vec::new(),
            needed_cols: None,
            wanted: false,
            row_group_skips: None,
            group_cache: None,
            next_group_boundary: 0,
            reverse: false,
            ordered_walk: false,
            stop_key: None,
            stopped_at: None,
            skip_key: None,
            skip_other: None,
            group_candidates: Vec::new(),
            candidates_group: None,
            reverse_group: None,
        }
    }

    /// Set a predicate filter on this scanner.
    /// Automatically extracts dictionary-based fast filters for text equality predicates.
    pub fn set_filter(&mut self, filter: Box<dyn crate::storage::expression::Expression>) {
        if let Err(error) = self.prepare_filter(filter) {
            self.error = Some(error);
            self.has_current = false;
            self.current_idx = self.end_idx;
        }
    }

    fn prepare_filter(
        &mut self,
        filter: Box<dyn crate::storage::expression::Expression>,
    ) -> Result<()> {
        self.filter_fallible = filter.can_fail();
        // Extract dictionary filters for fast pre-filtering.
        // Uses CompressedBlockStore's shared dict when available (no column decompression).
        let comparisons = filter.collect_comparisons();
        // Pre-compute row group skip decisions from per-group zone maps.
        // For each group, if ANY comparison's zone map says "no match",
        // the entire group can be skipped. Decided before the dictionary
        // filters below, which decode a column block per group they visit
        if !self.volume.meta.row_groups.is_empty() && !comparisons.is_empty() {
            let skips: Vec<bool> = self
                .volume
                .meta
                .row_groups
                .iter()
                .map(|rg| {
                    zone_rules_out(&self.volume, &rg.zone_maps, &comparisons, |name| {
                        self.filter_column(name)
                    })
                })
                .collect();
            // Only store if at least one group can be skipped
            if skips.iter().any(|&s| s) {
                self.row_group_skips = Some(skips);
            }
        }
        // Only use CompressedBlockStore for dict lookup / group scan when
        // columns are NOT already loaded (deferred volumes from disk).
        // After seal/compaction, eager() pre-loads all OnceLock
        // slots — direct column access is faster than re-decompressing.
        let store = if self.volume.columns.should_use_group_cache() {
            self.volume.columns.compressed_store()
        } else {
            None
        };
        // A side walk names the rows, so the dictionary is not searched
        let searched = if self.side.is_some() {
            &[][..]
        } else {
            &comparisons[..]
        };
        match dictionary_asks(
            &self.volume,
            store,
            searched,
            (self.deadline, DeadlineSite::StorageRead),
            |name| self.filter_column(name),
        )? {
            Some(filters) => self.dict_filters = filters,
            None => {
                self.current_idx = self.end_idx;
                self.filter = Some(filter);
                return Ok(());
            }
        }
        // Pre-compute matching row indices from dictionary filters.
        // Skip pre-computation when match rate is too high (>10%) to avoid
        // large Vec allocation — use streaming dict filter in the slow path instead.
        // An ordered walk may stop after a few rows, so it never pays for the
        // whole range up front.
        if !self.dict_filters.is_empty()
            && !self.ordered_walk
            && self.side.is_none()
            && self.matching_indices.is_none()
        {
            let scan_range = self.end_idx - self.current_idx;
            let selectivity_cap = scan_range / 10; // 10% threshold
            let matches = if let Some(st) = store {
                let mut m = Vec::new();
                let first_col = self.dict_filters[0].0;
                let num_grp = st.num_groups(first_col);
                let mut exceeded = false;
                for gi in 0..num_grp {
                    let gs = gi << self.group_shift;
                    let ge = ((gi + 1) << self.group_shift).min(self.end_idx);
                    if gs >= self.end_idx || ge <= self.current_idx || self.group_pruned(gi) {
                        continue;
                    }
                    let rows = ge - gs.max(self.current_idx);
                    self.deadline.charge(DeadlineSite::StorageRead, rows)?;
                    let mut group_cols = Vec::with_capacity(self.dict_filters.len());
                    let mut failed = None;
                    for &(ci, _) in &self.dict_filters {
                        match st.group_column_in(ci, gi, &mut self.reads.borrow_mut()) {
                            Ok(col) => group_cols.push(col),
                            Err(e) => {
                                failed = Some(Error::from(e));
                                break;
                            }
                        }
                    }
                    if let Some(error) = failed {
                        self.current_idx = self.end_idx;
                        self.error = Some(error);
                        self.filter = Some(filter);
                        return Ok(());
                    }
                    let lo = gs.max(self.current_idx);
                    let filters: smallvec::SmallVec<[super::column::DictFilter<'_>; 4]> = self
                        .dict_filters
                        .iter()
                        .zip(group_cols.iter())
                        .map(|(&(_, eid), col)| (&**col, lo - gs, eid))
                        .collect();
                    let first = m.len();
                    if super::column::ColumnData::dict_matching_offsets(&filters, ge - lo, &mut m)
                        .is_none()
                    {
                        m.truncate(first);
                        for i in lo..ge {
                            let local = i - gs;
                            let ok = self.dict_filters.iter().zip(group_cols.iter()).all(
                                |(&(_, eid), col)| {
                                    !col.is_null(local) && col.get_dict_id(local) == eid
                                },
                            );
                            if ok {
                                m.push(i);
                            }
                        }
                    } else {
                        for idx in &mut m[first..] {
                            *idx += lo;
                        }
                    }
                    if m.len() > selectivity_cap {
                        exceeded = true;
                        break;
                    }
                }
                if exceeded {
                    None
                } else {
                    Some(m)
                }
            } else {
                let mut m = Vec::new();
                let dict_columns =
                    self.dict_filters
                        .iter()
                        .map(|&(ci, eid)| self.volume.columns.get(ci).map(|col| (col, eid)))
                        .collect::<std::io::Result<
                            smallvec::SmallVec<[(&super::column::ColumnData, u32); 4]>,
                        >>()?;
                // One row group at a time, so a filter that matches most rows
                // stops at the selectivity cap instead of listing them all
                let mut lo = self.current_idx;
                let mut vectorized = true;
                while lo < self.end_idx && m.len() <= selectivity_cap {
                    // One chunk per row group, ending at the group's own
                    // boundary, so a range starting inside a group does not
                    // carry the skip of that group into the next
                    let gi = lo >> self.group_shift;
                    let hi = ((gi + 1) << self.group_shift).min(self.end_idx);
                    if self.group_pruned(gi) {
                        lo = hi;
                        continue;
                    }
                    self.deadline.charge(DeadlineSite::StorageRead, hi - lo)?;
                    let filters: smallvec::SmallVec<[super::column::DictFilter<'_>; 4]> =
                        dict_columns
                            .iter()
                            .map(|&(col, eid)| (col, lo, eid))
                            .collect();
                    let first = m.len();
                    if super::column::ColumnData::dict_matching_offsets(&filters, hi - lo, &mut m)
                        .is_none()
                    {
                        m.truncate(first);
                        vectorized = false;
                        break;
                    }
                    for idx in &mut m[first..] {
                        *idx += lo;
                    }
                    lo = hi;
                }
                if !vectorized {
                    m.clear();
                    let rows = self.end_idx - self.current_idx;
                    self.deadline.charge(DeadlineSite::StorageRead, rows)?;
                    for i in self.current_idx..self.end_idx {
                        let ok = dict_columns
                            .iter()
                            .all(|&(col, eid)| !col.is_null(i) && col.get_dict_id(i) == eid);
                        if ok {
                            m.push(i);
                        }
                        if m.len() > selectivity_cap {
                            break;
                        }
                    }
                }
                if m.len() > selectivity_cap {
                    None
                } else {
                    Some(m)
                }
            };
            self.matching_indices = matches;
        }
        // Extract typed pre-filter predicates using data_type() (no column decompression).
        for &(col_name, op, value) in &comparisons {
            if !matches!(
                op,
                crate::core::Operator::Eq
                    | crate::core::Operator::Ne
                    | crate::core::Operator::Gt
                    | crate::core::Operator::Gte
                    | crate::core::Operator::Lt
                    | crate::core::Operator::Lte
            ) {
                continue;
            }
            let col_idx = match self.filter_column(col_name) {
                Some(idx) => idx,
                None => continue,
            };
            let col_dt = self.volume.columns.data_type(col_idx);
            let target = match (value, col_dt) {
                (Value::Integer(v), crate::core::DataType::Integer) => TypedTarget::Int64(*v),
                (Value::Float(v), crate::core::DataType::Float) => TypedTarget::Float64(*v),
                (Value::Boolean(v), crate::core::DataType::Boolean) => TypedTarget::Bool(*v),
                // A bound with no stored word is left to the filter
                (Value::Timestamp(dt), crate::core::DataType::Timestamp) => {
                    match crate::core::value::timestamp_code(dt) {
                        Some(code) => TypedTarget::Int64(code),
                        None => continue,
                    }
                }
                // Only lossless integers: `i as f64` rounds above 2^53 and
                // the pre-filter must never reject rows the full filter
                // accepts
                (Value::Integer(v), crate::core::DataType::Float)
                    if crate::core::value::lossless_f64_from_i64(*v).is_some() =>
                {
                    TypedTarget::Float64(*v as f64)
                }
                // A column the dictionary filter already checks by id is left to it
                (Value::Text(s), crate::core::DataType::Text)
                    if !self.dict_filters.iter().any(|&(ci, _)| ci == col_idx) =>
                {
                    TypedTarget::Text(Box::new(s.clone()))
                }
                _ => continue,
            };
            self.typed_predicates.push(ColumnPredicate {
                col_idx,
                op,
                target,
            });
        }

        // Try to extract which columns the filter references.
        // If successful, combine with project_cols to build a bitmask
        // of columns needed during filter evaluation. This enables
        // column pruning: only those columns are materialized from the
        // column store, skipping expensive Text/JSON clones for
        // unreferenced columns.
        let mut filter_cols = Vec::new();
        if filter.collect_column_indices(&mut filter_cols) {
            let num_cols = self.volume.columns.len();
            // Use the larger of volume columns and mapping sources length
            // to handle schema-evolved volumes.
            let mask_len = if let Some(ref m) = self.column_mapping {
                m.sources.len().max(num_cols)
            } else {
                num_cols
            };
            let mut mask = match self.needed_cols.take() {
                Some(mut mask) if self.wanted => {
                    mask.resize(mask_len.max(mask.len()), false);
                    mask
                }
                _ => vec![false; mask_len],
            };
            for &ci in &filter_cols {
                if ci < mask.len() {
                    mask[ci] = true;
                }
            }
            if !self.wanted {
                for &ci in &self.project_cols {
                    if ci < mask.len() {
                        mask[ci] = true;
                    }
                }
            }
            self.needed_cols = Some(mask);
        } else if !self.wanted {
            // Cannot determine filter columns — materialize all columns
            // so the filter evaluates against real data, not Null.
            self.needed_cols = None;
        }

        self.filter = Some(filter);
        Ok(())
    }

    /// The volume column a filter's column name stands for under the
    /// current schema: through the column mapping when the volume predates
    /// the schema, since the volume may still hold a dropped column of the
    /// same name, and None for a column the volume does not hold, which
    /// the full filter evaluates on the materialized row
    fn filter_column(&self, name: &str) -> Option<usize> {
        match &self.column_mapping {
            Some(mapping) => mapping.volume_column(&self.volume, name),
            None => self.volume.column_index(name),
        }
    }

    /// Whether the zone maps ruled row group `gi` out for this filter
    #[inline]
    fn group_pruned(&self, gi: usize) -> bool {
        self.row_group_skips
            .as_ref()
            .is_some_and(|skips| skips.get(gi).copied().unwrap_or(false))
    }

    /// Evaluate typed pre-filter predicates directly on column data.
    /// Returns false only if the row definitely does not match (safe rejection).
    /// NULL columns conservatively pass through (the full filter handles NULL logic).
    #[inline]
    fn evaluate_typed_predicates(&self, idx: usize) -> Result<bool> {
        for pred in &self.typed_predicates {
            let (col, local) = self.col_and_idx(pred.col_idx, idx)?;
            if col.is_null(local) {
                // NULL: conservatively pass through (might match under SQL NULL semantics).
                // The full filter will handle it correctly.
                continue;
            }
            let matches = match &pred.target {
                TypedTarget::Int64(target) => {
                    let val = col.get_i64(local);
                    match pred.op {
                        crate::core::Operator::Eq => val == *target,
                        crate::core::Operator::Ne => val != *target,
                        crate::core::Operator::Gt => val > *target,
                        crate::core::Operator::Gte => val >= *target,
                        crate::core::Operator::Lt => val < *target,
                        crate::core::Operator::Lte => val <= *target,
                        _ => true,
                    }
                }
                TypedTarget::Float64(target) => {
                    use crate::core::value::{f64_eq, f64_ge, f64_gt, f64_le, f64_lt, f64_ne};
                    let val = col.get_f64(local);
                    match pred.op {
                        crate::core::Operator::Eq => f64_eq(val, *target),
                        crate::core::Operator::Ne => f64_ne(val, *target),
                        crate::core::Operator::Gt => f64_gt(val, *target),
                        crate::core::Operator::Gte => f64_ge(val, *target),
                        crate::core::Operator::Lt => f64_lt(val, *target),
                        crate::core::Operator::Lte => f64_le(val, *target),
                        _ => true,
                    }
                }
                TypedTarget::Bool(target) => {
                    let val = col.get_bool(local);
                    match pred.op {
                        crate::core::Operator::Eq => val == *target,
                        crate::core::Operator::Ne => val != *target,
                        _ => true,
                    }
                }
                // Only a dictionary column holds the strings; any other passes
                TypedTarget::Text(target) if col.dict_ids().is_some() => {
                    let val = col.get_str(local);
                    match pred.op {
                        crate::core::Operator::Eq => val == target.as_str(),
                        crate::core::Operator::Ne => val != target.as_str(),
                        crate::core::Operator::Gt => val > target.as_str(),
                        crate::core::Operator::Gte => val >= target.as_str(),
                        crate::core::Operator::Lt => val < target.as_str(),
                        crate::core::Operator::Lte => val <= target.as_str(),
                        _ => true,
                    }
                }
                TypedTarget::Text(_) => true,
            };
            if !matches {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Set a precomputed column mapping for schema-evolved volumes.
    /// Kept when the mapping is not the identity, or carries names a
    /// filter must resolve through; rows go through it only in the first
    /// case (see `row_mapping`)
    pub fn set_column_mapping(&mut self, mapping: super::writer::ColumnMapping) {
        if !mapping.is_identity || !mapping.names.is_empty() {
            // The mask names schema columns: widen it to the schema the
            // mapping describes, so a column added after the volume was
            // sealed keeps its place in the projection
            if !mapping.is_identity
                && let Some(mask) = self.needed_cols.as_mut()
            {
                let len = mapping.sources.len().max(mask.len());
                mask.resize(len, false);
                if !self.wanted {
                    for &ci in &self.project_cols {
                        if ci < len {
                            mask[ci] = true;
                        }
                    }
                }
            }
            self.column_mapping = Some(mapping);
        }
    }

    /// The columns the caller reads, the filter's included, by schema
    /// position: the rest of a row comes back as typed NULLs. Set after
    /// the mapping, before the filter, whose columns are added to it
    /// when it can name them
    /// Reads the rows a side file's walk names, in the walk's order, with
    /// every skip rule and the filter applied to each; the range and the
    /// dictionary pre-filter are set aside. Set before the filter, so the
    /// filter's dictionary pre-scan is not done for rows the walk names.
    pub fn set_side_plan(&mut self, plan: super::secondary::SidePlan) {
        self.side = Some(SideState {
            plan,
            walk: None,
            rows: 0,
            done: false,
        });
        self.matching_indices = None;
    }

    /// Whether the side plan set on the scanner is still what it reads:
    /// false once the walk's reader was refused and the range was scanned
    pub fn side_walked(&self) -> bool {
        self.side.is_some()
    }

    /// Reads only these positions, ascending, with every skip rule and the
    /// filter applied to each. Set before the filter, so the filter's
    /// dictionary pre-scan does not replace them
    pub fn set_positions(&mut self, positions: Vec<usize>) {
        self.side = None;
        self.matching_indices = Some(positions);
        self.match_idx = 0;
    }

    pub fn set_needed_cols(&mut self, needed: &[bool]) {
        let len = needed
            .len()
            .max(self.volume.columns.len())
            .max(self.column_mapping.as_ref().map_or(0, |m| m.sources.len()));
        let mut mask = vec![false; len];
        mask[..needed.len()].copy_from_slice(needed);
        self.needed_cols = Some(mask);
        self.wanted = true;
    }

    /// The mapping rows are read through: none when the columns are in
    /// place and only names differ
    #[inline(always)]
    fn row_mapping(&self) -> Option<&super::writer::ColumnMapping> {
        self.column_mapping
            .as_ref()
            .filter(|mapping| !mapping.is_identity)
    }

    /// Get (column_data, local_index) for a global row index.
    /// Uses group cache when available, falls back to full volume columns.
    #[inline(always)]
    fn col_and_idx(
        &self,
        col_idx: usize,
        global_idx: usize,
    ) -> Result<(&super::column::ColumnData, usize)> {
        Self::column_at(self.group_cache.as_ref(), &self.volume, col_idx, global_idx)
    }

    /// [`Self::col_and_idx`] over the scanner's group `cache` and `volume`
    /// alone, for a caller that writes its row while it reads them
    #[inline(always)]
    fn column_at<'a>(
        cache: Option<&'a GroupColumnCache>,
        volume: &'a FrozenVolume,
        col_idx: usize,
        global_idx: usize,
    ) -> Result<(&'a super::column::ColumnData, usize)> {
        if let Some(cache) = cache
            && let Some(pair) = cache.col_and_local(col_idx, global_idx)
        {
            return Ok(pair);
        }
        Ok((volume.columns.get(col_idx)?, global_idx))
    }

    /// Load group cache for a new row group. Decompresses only the columns
    /// needed for filtering + projection from the compressed store.
    fn load_group_cache(&mut self, group_idx: usize) {
        self.load_group_cache_with(group_idx, GroupBlocks::new());
    }

    /// As `load_group_cache`, taking over blocks of the group already decoded
    fn load_group_cache_with(&mut self, group_idx: usize, mut decoded: GroupBlocks) {
        let store = match self.volume.columns.compressed_store() {
            Some(s) => s,
            None => {
                // No compressed store: clear stale cache so materialize_row
                // falls through to the full-column path instead of using
                // a cache from a previous group with wrong group_start.
                self.group_cache = None;
                return;
            }
        };
        let col_count = self.volume.columns.len();
        let group_start = group_idx << self.group_shift;

        // The volume columns the rows need: the mask names schema columns,
        // which a mapping resolves to the volume's
        let mut wanted = vec![false; col_count];
        match (self.needed_cols.as_deref(), self.row_mapping()) {
            (Some(needed), Some(mapping)) => {
                for (ci, src) in mapping.sources.iter().enumerate() {
                    if let super::writer::ColSource::Volume(v) = src
                        && needed.get(ci).copied().unwrap_or(false)
                        && *v < col_count
                    {
                        wanted[*v] = true;
                    }
                }
            }
            (Some(needed), None) => {
                for (ci, &need) in needed.iter().enumerate() {
                    if need && ci < col_count {
                        wanted[ci] = true;
                    }
                }
            }
            (None, Some(mapping)) => {
                for src in &mapping.sources {
                    if let super::writer::ColSource::Volume(v) = src
                        && *v < col_count
                    {
                        wanted[*v] = true;
                    }
                }
            }
            (None, None) => wanted.iter_mut().for_each(|w| *w = true),
        }
        let mut columns: Vec<Option<Arc<super::column::ColumnData>>> = vec![None; col_count];
        for (ci, need) in wanted.into_iter().enumerate() {
            if !need {
                continue;
            }
            if let Some(pos) = decoded.iter().position(|&(c, _)| c == ci) {
                columns[ci] = Some(decoded.swap_remove(pos).1);
                continue;
            }
            match store.group_column_in(ci, group_idx, &mut self.reads.borrow_mut()) {
                Ok(col) => columns[ci] = Some(col),
                Err(e) => {
                    self.error = Some(Error::from(e));
                    return;
                }
            }
        }

        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::group_cache_loaded();
        self.group_cache = Some(GroupColumnCache {
            group_idx,
            columns,
            group_start,
        });
    }

    // =========================================================================
    // Shared helpers for both fast path (matching_indices) and slow path
    // (linear scan). Extracted to eliminate code duplication — a single source
    // of truth for skip checks and row materialization.
    // =========================================================================

    /// Check tombstones and pending deletes for a row index. Returns true if
    /// the row should be skipped.
    #[inline(always)]
    fn should_skip_row(&self, idx: usize) -> bool {
        // Check pre-computed inter-volume visibility bitmap first (O(1) bit check).
        // A clear bit means a newer volume owns this row_id — skip without materialization.
        if self.overridden(idx) {
            return true;
        }
        if !self.asks_row_ids {
            return false;
        }
        let rid = self.volume.meta.row_ids.at(idx);
        if let Some(commit_seq) = self.committed_tombstones.get(&rid)
            && self.cut.shows(commit_seq as i64, self.view.as_ref())
        {
            return true;
        }
        self.asks_others
            && (self.hidden.as_ref()).is_some_and(|hidden| hidden.others.contains(&rid))
    }

    /// Whether a newer volume has the row at `idx`: its bit in the
    /// inter-volume visibility bitmap is clear
    #[inline(always)]
    fn overridden(&self, idx: usize) -> bool {
        self.visibility_bitmap.as_ref().is_some_and(|bits| {
            let word = bits.get(idx >> 6);
            word.is_some_and(|word| word >> (idx & 63) & 1 == 0)
        })
    }

    /// Loads which rows the scan shows from its position on, 64 at most and
    /// none past their row group: their ids looked up, or read from the marks
    /// once it has asked for as many rows as those cost
    #[inline(never)]
    fn load_shown(&mut self) -> Result<()> {
        if self.stop_key.is_some() && self.past_stop_key(self.current_idx)? {
            self.stopped_at = Some(self.current_idx);
            self.current_idx = self.end_idx;
            return Ok(());
        }
        let Some(hidden) = &self.hidden else {
            return Ok(());
        };
        let (from, ids) = (self.current_idx, &self.volume.meta.row_ids);
        let sees = self.cut.shows_each(self.view.as_ref());
        let left = self.next_group_boundary - from;
        if self.asks_left < left.min(64) {
            let marks = hidden.marks(sees, self.deadline)?;
            let positions = from..from + left.min(64);
            // Most windows look no id up, so the cut is read only by one that does
            let sees = |seq| self.cut.shows(seq as i64, self.view.as_ref());
            self.shown.read((hidden, marks, sees), ids, positions);
            self.asks_row_ids = false;
        } else {
            let rows = left.min(self.shown.ahead());
            self.asks_left -= rows;
            self.shown.ask((hidden, sees), ids, from..from + rows);
        }
        Ok(())
    }

    fn finish_scan_asks(&mut self) {
        let asked = self.asks_budget - self.asks_left;
        if asked != 0
            && let Some(hidden) = &self.hidden
        {
            hidden.record_scan_asks(asked);
            self.asks_budget = self.asks_left;
        }
    }

    /// Check dictionary pre-filters for a row index. Returns true if the row
    /// does NOT match (should be skipped). Only called when dict_filters is
    /// non-empty.
    #[inline(always)]
    fn dict_filters_reject(&self, idx: usize) -> Result<bool> {
        for &(col_idx, expected_id) in &self.dict_filters {
            let (col, local) = self.col_and_idx(col_idx, idx)?;
            if col.is_null(local) || col.get_dict_id(local) != expected_id {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Materialize a row at `idx`, evaluate the filter (if any), and write
    /// the result into `self.current_row`. Returns false if the filter
    /// rejects the row.
    #[inline(always)]
    fn materialize_row(&mut self, idx: usize) -> Result<bool> {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::row_materialized();
        // The needed columns of the volume's own layout are written into the
        // scanner's row, from the row group's cache or the volume, and the
        // filter judges the row there
        if self.is_full_projection
            && self.row_mapping().is_none()
            && let Some(needed) = self.needed_cols.as_deref()
        {
            let cache = self.group_cache.as_ref();
            Self::write_needed(cache, &self.volume, needed, idx, &mut self.current_row.0)?;
            return match &self.filter {
                Some(filter) => passes(filter.as_ref(), self.filter_fallible, &self.current_row.0),
                None => Ok(true),
            };
        }
        if self.group_cache.is_some() {
            return self.materialize_row_from_cache(idx);
        }

        if let Some(ref filter) = self.filter {
            let full_row = match (&self.needed_cols, self.row_mapping()) {
                (Some(mask), Some(mapping)) => {
                    self.volume.get_row_mapped_needed(idx, mapping, mask)
                }
                (Some(mask), None) => self.volume.get_row_needed(idx, mask),
                (None, Some(mapping)) => self.volume.get_row_mapped(idx, mapping),
                (None, None) => self.volume.get_row(idx),
            }?;
            if !passes(filter.as_ref(), self.filter_fallible, &full_row)? {
                return Ok(false);
            }
            if self.is_full_projection {
                self.current_row.0 = full_row;
            } else {
                self.current_row.0 = Row::from_values(
                    self.project_cols
                        .iter()
                        .map(|&col| {
                            full_row
                                .get(col)
                                .cloned()
                                .unwrap_or(Value::Null(crate::core::DataType::Null))
                        })
                        .collect(),
                );
            }
        } else if let Some(mapping) = self.row_mapping() {
            self.current_row.0 = if !self.is_full_projection {
                self.volume
                    .get_row_mapped_projected(idx, mapping, &self.project_cols)?
            } else if let Some(mask) = &self.needed_cols {
                self.volume.get_row_mapped_needed(idx, mapping, mask)?
            } else {
                self.volume.get_row_mapped(idx, mapping)?
            };
        } else if !self.is_full_projection {
            self.current_row.0 = self.volume.get_row_projected(idx, &self.project_cols)?;
        } else {
            self.current_row.0 = self.volume.get_row(idx)?;
        }
        Ok(true)
    }

    /// The `needed` columns of row `idx` written over `row`, keeping its
    /// allocation: `row` is empty, or the last row this wrote from `volume`
    /// with the same `needed`, which holds the unneeded columns' NULLs
    /// already. Kept out of the scan loops that call it
    #[inline(never)]
    fn write_needed(
        cache: Option<&GroupColumnCache>,
        volume: &FrozenVolume,
        needed: &[bool],
        idx: usize,
        row: &mut Row,
    ) -> Result<()> {
        let width = volume.columns.len();
        let values = row.values_mut();
        if values.len() == width {
            for (ci, value) in values.iter_mut().enumerate() {
                if ci < needed.len() && needed[ci] {
                    let (col, local) = Self::column_at(cache, volume, ci, idx)?;
                    *value = col.get_value(local);
                } else {
                    debug_assert!(
                        matches!(value, Value::Null(t) if *t == volume.columns.data_type(ci)),
                        "an unneeded column holds a value"
                    );
                }
            }
            return Ok(());
        }
        let mut fresh = Vec::with_capacity(width);
        for ci in 0..width {
            fresh.push(if ci < needed.len() && needed[ci] {
                let (col, local) = Self::column_at(cache, volume, ci, idx)?;
                col.get_value(local)
            } else {
                Value::Null(volume.columns.data_type(ci))
            });
        }
        *row = Row::from_values(fresh);
        Ok(())
    }

    /// Build a row from the per-group column cache (avoids full-column decompression).
    fn materialize_row_from_cache(&mut self, idx: usize) -> Result<bool> {
        let col_count = self.volume.columns.len();

        // Build full-width row from cache; through the mapping when the
        // volume's columns are not the schema's
        let full_row = if let Some(mapping) = self.row_mapping() {
            let mut values = Vec::with_capacity(mapping.sources.len());
            for (ci, src) in mapping.sources.iter().enumerate() {
                let needed = self
                    .needed_cols
                    .as_ref()
                    .is_none_or(|mask| mask.get(ci).copied().unwrap_or(false));
                values.push(match (src, needed) {
                    (super::writer::ColSource::Volume(v), true) => {
                        let (col, local) = self.col_and_idx(*v, idx)?;
                        col.get_value(local)
                    }
                    (super::writer::ColSource::Volume(v), false) => {
                        Value::Null(self.volume.columns.data_type(*v))
                    }
                    (super::writer::ColSource::Default(val), true) => val.clone(),
                    (super::writer::ColSource::Default(val), false) => Value::Null(val.data_type()),
                });
            }
            Row::from_values(values)
        } else if let Some(ref needed) = self.needed_cols {
            let mut values = Vec::with_capacity(col_count);
            for ci in 0..col_count {
                values.push(if ci < needed.len() && needed[ci] {
                    let (col, local) = self.col_and_idx(ci, idx)?;
                    col.get_value(local)
                } else {
                    Value::Null(self.volume.columns.data_type(ci))
                });
            }
            Row::from_values(values)
        } else {
            let mut values = Vec::with_capacity(col_count);
            for ci in 0..col_count {
                let (col, local) = self.col_and_idx(ci, idx)?;
                values.push(col.get_value(local));
            }
            Row::from_values(values)
        };

        // Apply filter if present
        if let Some(ref filter) = self.filter
            && !passes(filter.as_ref(), self.filter_fallible, &full_row)?
        {
            return Ok(false);
        }

        // Project
        if self.is_full_projection {
            self.current_row.0 = full_row;
        } else {
            self.current_row.0 = Row::from_values(
                self.project_cols
                    .iter()
                    .map(|&col| {
                        full_row
                            .get(col)
                            .cloned()
                            .unwrap_or(Value::Null(crate::core::DataType::Null))
                    })
                    .collect(),
            );
        }
        Ok(true)
    }
}

impl VolumeScanner {
    fn next_row(&mut self) -> Result<bool> {
        if self.error.is_some() {
            self.has_current = false;
            return Ok(false);
        }
        if self.reverse {
            return self.next_reverse();
        }

        // Fast path: use pre-computed matching indices (from dictionary filters).
        let use_group_cache_fast = self.volume.columns.should_use_group_cache();
        // The volume's columns can become resident between two rows (a
        // reader of every column promotes them); the group cache is then
        // no longer refreshed and must not be read for rows past its group
        if !use_group_cache_fast && self.group_cache.is_some() {
            self.group_cache = None;
        }
        // The walk's reader is taken when the scanner starts; refused, the
        // volume is read by the plain scan below, before any row was produced
        if let Some(side) = self.side.as_mut() {
            if side.done {
                self.has_current = false;
                return Ok(false);
            }
            if side.walk.is_none() {
                match side.plan.walk(super::secondary::SIDE_WINDOW) {
                    Ok(walk) => side.walk = Some(walk),
                    Err(error) if super::secondary::is_refused(&error) => {
                        super::secondary::READS.count(&super::secondary::READS.refused, 1);
                        self.side = None;
                    }
                    Err(error) => {
                        self.has_current = false;
                        return Err(crate::core::Error::internal(format!(
                            "side index read failed: {error}"
                        )));
                    }
                }
            }
        }
        if self.matching_indices.is_some() || self.side.is_some() {
            loop {
                let idx = if let Some(side) = self.side.as_mut() {
                    let next = side
                        .walk
                        .as_mut()
                        .map_or(Ok(None), |walk| walk.next_position());
                    match next {
                        Ok(Some(i)) => i,
                        Ok(None) => {
                            // The walk is over: its reader and reservation go now
                            side.walk = None;
                            side.done = true;
                            self.has_current = false;
                            return Ok(false);
                        }
                        Err(error) => {
                            self.has_current = false;
                            return Err(crate::core::Error::internal(format!(
                                "side index read failed: {error}"
                            )));
                        }
                    }
                } else {
                    match self.matching_indices.as_ref() {
                        Some(indices) if self.match_idx < indices.len() => {
                            let i = indices[self.match_idx];
                            self.match_idx += 1;
                            i
                        }
                        _ => {
                            self.has_current = false;
                            return Ok(false);
                        }
                    }
                };

                self.deadline.charge(DeadlineSite::StorageRead, 1)?;
                if self.should_skip_row(idx) {
                    continue;
                }

                // Load group cache on group transition (matching_indices are sorted)
                if use_group_cache_fast {
                    let gi = idx >> self.group_shift;
                    let need_load = self.group_cache.as_ref().is_none_or(|c| c.group_idx != gi);
                    if need_load {
                        self.load_group_cache(gi);
                        if self.error.is_some() {
                            self.has_current = false;
                            return Ok(false);
                        }
                    }
                }

                if self.past_skip_key(idx)? {
                    continue;
                }
                if !self.typed_predicates.is_empty() && !self.evaluate_typed_predicates(idx)? {
                    continue;
                }
                if !self.materialize_row(idx)? {
                    continue;
                }

                if let Some(side) = self.side.as_mut() {
                    side.rows += 1;
                }
                self.current_pos = idx;
                self.has_current = true;
                return Ok(true);
            }
        }

        // Slow path: linear scan with row-group skipping + per-group decompression
        let use_group_cache = self.volume.columns.should_use_group_cache();
        while self.current_idx < self.end_idx {
            // Row-group boundary: skip pruned groups + load group cache
            if self.current_idx >= self.next_group_boundary {
                let group_idx = self.current_idx >> self.group_shift;
                self.next_group_boundary = ((group_idx + 1) << self.group_shift).min(self.end_idx);

                // Zone map skip
                if let Some(ref skips) = self.row_group_skips
                    && group_idx < skips.len()
                    && skips[group_idx]
                {
                    if let Some(hidden) = &self.hidden {
                        hidden.begin(self.next_group_boundary - self.current_idx);
                    }
                    self.current_idx = self.next_group_boundary;
                    continue;
                }
                let rows = self.next_group_boundary - self.current_idx;
                self.deadline.charge(DeadlineSite::StorageRead, rows)?;
                if self.asks_row_ids
                    && let Some(hidden) = &self.hidden
                {
                    self.asks_left = hidden.asks_before_marks(
                        &self.volume.meta.row_ids,
                        rows,
                        self.asks_budget - self.asks_left,
                    );
                    self.asks_budget = self.asks_left;
                }

                // Load per-group cache (V4 only)
                if use_group_cache {
                    self.load_group_cache(group_idx);
                    if self.error.is_some() {
                        self.has_current = false;
                        return Ok(false);
                    }
                }
            }

            if self.hidden.is_some() {
                match self.shown.next_from(self.current_idx) {
                    Some(at) => self.current_idx = at,
                    None if self.current_idx < self.shown.end() => {
                        self.current_idx = self.shown.end();
                        continue;
                    }
                    None => {
                        self.load_shown()?;
                        continue;
                    }
                }
            }

            if self.stop_key.is_some() && self.past_stop_key(self.current_idx)? {
                self.stopped_at = Some(self.current_idx);
                self.current_idx = self.end_idx;
                self.has_current = false;
                return Ok(false);
            }

            if self.overridden(self.current_idx) || self.past_skip_key(self.current_idx)? {
                self.current_idx += 1;
                continue;
            }

            let idx = self.current_idx;

            if !self.dict_filters.is_empty() && self.dict_filters_reject(idx)? {
                self.current_idx += 1;
                continue;
            }
            if !self.typed_predicates.is_empty() && !self.evaluate_typed_predicates(idx)? {
                self.current_idx += 1;
                continue;
            }
            if !self.materialize_row(idx)? {
                self.current_idx += 1;
                continue;
            }

            self.current_pos = idx;
            self.has_current = true;
            self.current_idx += 1;
            return Ok(true);
        }

        self.has_current = false;
        Ok(false)
    }
}

impl Drop for VolumeScanner {
    fn drop(&mut self) {
        self.finish_scan_asks();
    }
}

impl Scanner for VolumeScanner {
    fn next(&mut self) -> bool {
        match self.next_row() {
            Ok(true) => true,
            Ok(false) => {
                self.finish_scan_asks();
                // A truncate or drop under the view leaves the scan without its end
                if self.view.as_ref().is_some_and(StatementView::overtaken) {
                    self.error = Some(Error::ViewOvertaken);
                }
                false
            }
            Err(error) => {
                self.error = Some(error);
                self.has_current = false;
                false
            }
        }
    }

    fn row(&self) -> &Row {
        &self.current_row.0
    }

    fn err(&self) -> Option<&Error> {
        self.error.as_ref()
    }

    fn close(&mut self) -> Result<()> {
        self.finish_scan_asks();
        self.has_current = false;
        // The side walk's reader and reservation go with the scanner's use
        self.side = None;
        // The scan ends, and the statement's view goes with it: the result
        // over the scanner may live on after its close
        self.matching_indices = None;
        self.current_idx = self.end_idx;
        self.view = None;
        Ok(())
    }

    fn take_row(&mut self) -> Row {
        self.has_current = false;
        std::mem::take(&mut self.current_row.0)
    }

    fn take_row_with_id(&mut self) -> (i64, Row) {
        let rid = self.current_row_id();
        self.has_current = false;
        (rid, std::mem::take(&mut self.current_row.0))
    }

    fn current_row_id(&self) -> i64 {
        self.volume.meta.row_ids.get(self.current_pos).unwrap_or(0)
    }

    fn estimated_count(&self) -> Option<usize> {
        Some(self.end_idx.saturating_sub(self.current_idx))
    }
}

/// Scanner that merges results from multiple sources (hot buffer + volumes).
///
/// This is the key integration point: a query over a table with frozen volumes
/// first scans the volumes (column-major, possibly zone-map-pruned), then
/// scans the hot buffer (current live rows). The executor sees a single
/// unified Scanner.
pub struct MergingScanner {
    /// Scanners to merge (processed in order: volumes first, hot buffer last)
    sources: Vec<Box<dyn Scanner>>,
    /// Index of the current active source
    current_source: usize,
    /// The error the scan stopped on, kept when a close lets go of the sources
    error: Option<Error>,
}

impl MergingScanner {
    /// Create a merging scanner from multiple sources.
    ///
    /// Sources are scanned in order. Typically:
    /// `[volume_0_scanner, volume_1_scanner, ..., hot_buffer_scanner]`
    pub fn new(sources: Vec<Box<dyn Scanner>>) -> Self {
        Self {
            sources,
            current_source: 0,
            error: None,
        }
    }
}

impl Scanner for MergingScanner {
    fn next(&mut self) -> bool {
        while self.current_source < self.sources.len() {
            if self.sources[self.current_source].next() {
                return true;
            }
            // Check for errors before moving to next source
            if self.sources[self.current_source].err().is_some() {
                return false;
            }
            self.current_source += 1;
        }
        false
    }

    fn row(&self) -> &Row {
        debug_assert!(
            self.current_source < self.sources.len(),
            "row() called after iteration completed"
        );
        self.sources[self.current_source].row()
    }

    fn current_row_id(&self) -> i64 {
        if self.current_source < self.sources.len() {
            self.sources[self.current_source].current_row_id()
        } else {
            0
        }
    }

    fn err(&self) -> Option<&Error> {
        match self.sources.get(self.current_source) {
            Some(source) => source.err(),
            None => self.error.as_ref(),
        }
    }

    fn close(&mut self) -> Result<()> {
        if self.error.is_none() {
            self.error = self.err().cloned();
        }
        let mut closed = Ok(());
        for source in &mut self.sources {
            let result = source.close();
            if closed.is_ok() {
                closed = result;
            }
        }
        // The sources go with the close, and with them the volumes and the
        // statement's view they hold: the result over the scanner may live on
        self.sources.clear();
        self.current_source = 0;
        closed
    }

    fn take_row(&mut self) -> Row {
        debug_assert!(
            self.current_source < self.sources.len(),
            "take_row() called after iteration completed"
        );
        self.sources[self.current_source].take_row()
    }

    fn take_row_with_id(&mut self) -> (i64, Row) {
        debug_assert!(
            self.current_source < self.sources.len(),
            "take_row_with_id() called after iteration completed"
        );
        self.sources[self.current_source].take_row_with_id()
    }

    fn estimated_count(&self) -> Option<usize> {
        let mut total = 0usize;
        for source in &self.sources {
            total += source.estimated_count()?;
        }
        Some(total)
    }
}

/// Scanner backed by a pre-collected RowVec.
///
/// Used by SegmentedTable::scan() to wrap eagerly-collected hot rows.
/// This enables scan() to derive the cold skip set from actual hot results,
/// preventing the race where remove_moved_rows runs between skip set
/// construction and hot scanner execution.
pub struct RowVecScanner {
    rows: crate::core::RowVec,
    index: usize,
    empty_row: Row,
}

impl RowVecScanner {
    pub fn new(rows: crate::core::RowVec) -> Self {
        Self {
            rows,
            index: 0,
            empty_row: Row::new(),
        }
    }
}

impl Scanner for RowVecScanner {
    fn next(&mut self) -> bool {
        if self.index < self.rows.len() {
            self.index += 1;
            true
        } else {
            false
        }
    }

    fn row(&self) -> &Row {
        if self.index > 0 && self.index <= self.rows.len() {
            &self.rows[self.index - 1].1
        } else {
            &self.empty_row
        }
    }

    fn current_row_id(&self) -> i64 {
        if self.index > 0 && self.index <= self.rows.len() {
            self.rows[self.index - 1].0
        } else {
            0
        }
    }

    fn take_row(&mut self) -> Row {
        self.row().clone()
    }

    fn take_row_with_id(&mut self) -> (i64, Row) {
        if self.index > 0 && self.index <= self.rows.len() {
            let (id, ref row) = self.rows[self.index - 1];
            (id, row.clone())
        } else {
            (0, Row::new())
        }
    }

    fn err(&self) -> Option<&Error> {
        None
    }

    fn close(&mut self) -> Result<()> {
        Ok(())
    }

    fn estimated_count(&self) -> Option<usize> {
        Some(self.rows.len())
    }
}

#[cfg(test)]
mod tests {
    use super::super::writer::VolumeBuilder;
    use super::*;
    use crate::core::{DataType, SchemaBuilder};

    fn make_test_volume() -> Arc<FrozenVolume> {
        let schema = SchemaBuilder::new("test")
            .column("id", DataType::Integer, false, true)
            .column("name", DataType::Text, false, false)
            .column("price", DataType::Float, false, false)
            .build();

        let mut builder = VolumeBuilder::with_capacity(&schema, 5);
        builder.add_row(
            1,
            &Row::from_values(vec![
                Value::Integer(1),
                Value::text("apple"),
                Value::Float(1.50),
            ]),
        );
        builder.add_row(
            2,
            &Row::from_values(vec![
                Value::Integer(2),
                Value::text("banana"),
                Value::Float(0.75),
            ]),
        );
        builder.add_row(
            3,
            &Row::from_values(vec![
                Value::Integer(3),
                Value::text("cherry"),
                Value::Float(3.00),
            ]),
        );
        builder.add_row(
            4,
            &Row::from_values(vec![
                Value::Integer(4),
                Value::text("date"),
                Value::Float(5.00),
            ]),
        );
        builder.add_row(
            5,
            &Row::from_values(vec![
                Value::Integer(5),
                Value::text("elderberry"),
                Value::Float(8.00),
            ]),
        );
        Arc::new(builder.finish().unwrap())
    }

    #[test]
    fn test_full_scan() {
        let vol = make_test_volume();
        let mut scanner = VolumeScanner::new(vol, vec![], None).unwrap();

        let mut count = 0;
        while scanner.next() {
            let row = scanner.row();
            assert_eq!(row.len(), 3);
            count += 1;
        }
        assert_eq!(count, 5);
        assert!(scanner.err().is_none());
    }

    #[test]
    fn test_projected_scan() {
        let vol = make_test_volume();
        // Only scan name and price (columns 1, 2)
        let mut scanner = VolumeScanner::new(vol, vec![1, 2], None).unwrap();

        assert!(scanner.next());
        let row = scanner.row();
        assert_eq!(row.len(), 2);
        assert_eq!(row.get(0), Some(&Value::text("apple")));
        assert_eq!(row.get(1), Some(&Value::Float(1.50)));
    }

    #[test]
    fn test_range_scan() {
        let vol = make_test_volume();
        // Scan rows 2..4 (indices 2, 3)
        let mut scanner = VolumeScanner::with_range(Arc::clone(&vol), vec![], 2, 4, None).unwrap();

        let mut count = 0;
        let mut ids = Vec::new();
        while scanner.next() {
            if let Some(Value::Integer(id)) = scanner.row().get(0) {
                ids.push(*id);
            }
            count += 1;
        }
        assert_eq!(count, 2);
        assert_eq!(ids, vec![3, 4]); // rows at index 2 and 3
    }

    #[test]
    fn test_empty_scanner() {
        let mut scanner = VolumeScanner::empty();
        assert!(!scanner.next());
        assert!(scanner.err().is_none());
    }

    #[test]
    fn test_take_row() {
        let vol = make_test_volume();
        let mut scanner = VolumeScanner::new(vol, vec![0], None).unwrap();

        assert!(scanner.next());
        let row = scanner.take_row();
        assert_eq!(row.get(0), Some(&Value::Integer(1)));
    }

    #[test]
    fn test_merging_scanner() {
        let vol = make_test_volume();

        // Create two scanners: first 2 rows, then last 2 rows
        let scanner1 =
            Box::new(VolumeScanner::with_range(Arc::clone(&vol), vec![0], 0, 2, None).unwrap());
        let scanner2 =
            Box::new(VolumeScanner::with_range(Arc::clone(&vol), vec![0], 3, 5, None).unwrap());

        let mut merger = MergingScanner::new(vec![scanner1, scanner2]);

        let mut ids = Vec::new();
        while merger.next() {
            if let Some(Value::Integer(id)) = merger.row().get(0) {
                ids.push(*id);
            }
        }
        assert_eq!(ids, vec![1, 2, 4, 5]); // rows 0,1 from first, rows 3,4 from second
        assert!(merger.err().is_none());
    }

    #[test]
    fn a_closed_scanner_gives_no_more_rows_and_lets_go_of_its_volume() {
        let vol = make_test_volume();
        let mut scanner = VolumeScanner::new(Arc::clone(&vol), vec![0], None).unwrap();
        assert!(scanner.next());
        scanner.close().unwrap();
        assert!(!scanner.next(), "a volume scan gave a row after close");

        let mut merger = MergingScanner::new(vec![
            Box::new(VolumeScanner::new(Arc::clone(&vol), vec![0], None).unwrap()),
            Box::new(VolumeScanner::new(Arc::clone(&vol), vec![0], None).unwrap()),
        ]);
        assert!(merger.next());
        merger.close().unwrap();
        assert!(!merger.next(), "a merging scan gave a row after close");
        assert_eq!(
            Arc::strong_count(&vol),
            2,
            "the closed merging scan still holds its volumes"
        );
        drop(scanner);
    }

    /// A source whose scan fails at once when `fails`, and whose close
    /// fails when `close_fails`; `closed` records its close
    struct Failing {
        fails: Option<Error>,
        close_fails: bool,
        closed: Arc<std::sync::atomic::AtomicBool>,
        row: Row,
    }

    impl Scanner for Failing {
        fn next(&mut self) -> bool {
            false
        }
        fn row(&self) -> &Row {
            &self.row
        }
        fn err(&self) -> Option<&Error> {
            self.fails.as_ref()
        }
        fn close(&mut self) -> Result<()> {
            self.closed
                .store(true, std::sync::atomic::Ordering::Relaxed);
            match self.close_fails {
                true => Err(Error::internal("close failed")),
                false => Ok(()),
            }
        }
    }

    #[test]
    fn a_closed_merging_scan_keeps_the_error_its_scan_stopped_on() {
        let closed = [(); 2].map(|_| Arc::new(std::sync::atomic::AtomicBool::new(false)));
        let mut merger = MergingScanner::new(vec![
            Box::new(Failing {
                fails: Some(Error::internal("scan failed")),
                close_fails: true,
                closed: Arc::clone(&closed[0]),
                row: Row::new(),
            }),
            Box::new(Failing {
                fails: None,
                close_fails: false,
                closed: Arc::clone(&closed[1]),
                row: Row::new(),
            }),
        ]);
        let scan_error = |merger: &MergingScanner| merger.err().map(|e| e.to_string());
        assert!(!merger.next());
        let stopped_on = scan_error(&merger);
        assert!(stopped_on
            .as_deref()
            .is_some_and(|e| e.contains("scan failed")));

        let close = merger.close().expect_err("the first source's close fails");
        assert!(close.to_string().contains("close failed"), "{close}");
        assert!(
            closed
                .iter()
                .all(|c| c.load(std::sync::atomic::Ordering::Relaxed)),
            "a source was dropped without its close"
        );
        assert_eq!(scan_error(&merger), stopped_on, "the close lost the error");

        merger.close().unwrap();
        assert_eq!(scan_error(&merger), stopped_on, "a second close lost it");
        assert!(!merger.next());
    }

    #[test]
    fn test_estimated_count() {
        let vol = make_test_volume();
        let scanner = VolumeScanner::new(Arc::clone(&vol), vec![], None).unwrap();
        assert_eq!(scanner.estimated_count(), Some(5));

        let scanner = VolumeScanner::with_range(vol, vec![], 2, 4, None).unwrap();
        assert_eq!(scanner.estimated_count(), Some(2));
    }

    fn null_types(row: &Row) -> Vec<Option<DataType>> {
        row.iter()
            .map(|value| match value {
                Value::Null(t) => Some(*t),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_row_written_again_with_its_mask_reads_as_a_new_one() {
        let vol = make_test_volume();
        let needed = [false, true, true];
        let mut row = Row::new();
        for idx in [0, 1, 4, 0] {
            VolumeScanner::write_needed(None, &vol, &needed, idx, &mut row).unwrap();
            let fresh = vol.get_row_needed(idx, &needed).unwrap();
            assert_eq!(row.as_slice(), fresh.as_slice(), "row {idx}");
            assert_eq!(null_types(&row), null_types(&fresh), "row {idx}");
        }
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "an unneeded column holds a value")]
    fn a_row_of_another_volume_is_refused() {
        let vol = make_test_volume();
        let schema = SchemaBuilder::new("other")
            .column("id", DataType::Integer, false, true)
            .column("a", DataType::Integer, false, false)
            .column("b", DataType::Integer, false, false)
            .build();
        let mut builder = VolumeBuilder::with_capacity(&schema, 1);
        builder.add_row(1, &Row::from_values((1..=3).map(Value::Integer).collect()));
        let other = builder.finish().unwrap();
        let needed = [true, false, false];
        let mut row = vol.get_row_needed(0, &needed).unwrap();
        let _ = VolumeScanner::write_needed(None, &other, &needed, 0, &mut row);
    }
}
