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

//! SegmentedTable: wraps an MVCCTable (hot buffer) with immutable segments.
//!
//! Write operations delegate to the inner MVCCTable unchanged.
//! Read operations merge results from segments + hot buffer.
//! Aggregation pushdowns use pre-computed segment stats when possible.
//!
//! Key design: volume rows do NOT live in normal MVCC secondary indexes.
//! Hot indexes only cover hot rows. Cold data has its own immutable access
//! path via segment zone maps, binary search, dictionary pre-filters, and
//! (future) segment sidecars.
//!
//! This is the Table trait implementation that makes the executor unaware
//! of whether data lives in memory or frozen segments.

use std::sync::Arc;

use crate::common::deadline::{Deadline, DeadlineSite, CHARGE_BEAT};
use crate::common::names::eq_names;
use crate::common::{CompactArc, I64Set};
use crate::common::{KeyMap, KeySet};

use crate::core::value::compare_floats;
use crate::core::{
    DataType, IndexType, Result, Row, RowVec, Schema, SumAccumulator, Value, ValueMap, ValueSet,
};
use crate::executor::expression::{ArgumentProgram, ArgumentRun, ExpressionBatch};
use crate::functions::aggregate::{CompiledAggregate, GroupedAggregates};
use crate::storage::expression::{passes, ComputedConditionExpr, Expression};
use crate::storage::index::id_list::GroupIds;
use crate::storage::mvcc::commit_log::ReadPoint;
use crate::storage::mvcc::index_plan::{self, IndexPlan};
use crate::storage::mvcc::registry::{CommitCut, StatementView};
use crate::storage::mvcc::txn_gate::{GateRef, TxnGate};
use crate::storage::mvcc::version_store::{
    aggregate_bucketed_row, aggregate_row, column_calls, grouped_aggregates, plain_columns,
    AggregateCall, AggregateInput, AggregateOp, ExpressionCalls, GroupBy, LayoutToken, PlainCalls,
    RowCalls, EVERY_WRITE,
};
use crate::storage::traits::table::{NewKey, ScanAccess};
use crate::storage::traits::{
    row_setter, CapturedGroups, ColdChange, FoundVersions, Index, IndexJudge, InsertCheck,
    PlannedUpdate, QueryResult, RowSetter, Scanner, SetRow, Table, VersionMark,
};

use super::column::ZoneMap;
use super::manifest::{Pending, SegmentManager};
use super::row_ids::{GroupRowIds, RowIds};
use super::scanner::{zone_rules_out, RowVecScanner, VolumeScanner};
use super::side_index::{resolve, ByteRange, Capability, Domain, KeyKind, Resolved, SideIndexDef};
use super::writer::FrozenVolume;

/// What a volume's side file decided for a read: the volume goes through
/// the scan, has no candidate at all, or is read at the walk's positions
enum SideDecision {
    Scan,
    Empty,
    Walk(Box<super::secondary::SidePlan>),
}

/// A sealed row found by its id, with the segment map it was found in, so
/// the row reads through the mapping of the segment that holds it
struct SegmentRow {
    segs: Arc<crate::common::KeyMap<u64, super::manifest::ColdSegment>>,
    seg_id: u64,
    volume: Arc<FrozenVolume>,
    idx: usize,
}

impl SegmentRow {
    fn mapping(&self) -> Result<&super::writer::ColumnMapping> {
        self.segs
            .get(&self.seg_id)
            .map(|cs| &cs.mapping)
            .ok_or_else(|| crate::core::Error::internal("a found row's segment left its map"))
    }
}

/// The tombstones and the volumes an aggregate reads, taken together
type ColdView = (
    Arc<crate::common::KeyMap<i64, u64>>,
    Arc<Vec<(u64, super::manifest::ColdSegment)>>,
);

/// The cut and the cold snapshot a run of row lookups answers by
type SegmentLookup = (CommitCut, super::manifest::ColdSnapshot);

/// The sealed rows' keys under a unique index being built, each with the
/// row holding it
type SealedKeys = ahash::AHashMap<Vec<Value>, i64>;

/// How many positions below `rows` have their bit set
fn shown_count(bits: &[u64], rows: usize) -> u64 {
    let (full, tail) = (rows / 64, rows % 64);
    let ones = |words: &[u64]| words.iter().map(|w| w.count_ones() as u64).sum::<u64>();
    let last = bits
        .get(full)
        .filter(|_| tail > 0)
        .map_or(0, |w| (w & ((1u64 << tail) - 1)).count_ones());
    ones(&bits[..full.min(bits.len())]) + last as u64
}

/// The positions below `rows` whose bit is set, a word at a time; every
/// position when there are no bits
#[derive(Clone)]
struct ShownPositions<'a> {
    bits: Option<&'a [u64]>,
    rows: usize,
    /// The next word to read, the first position of the word in hand, and
    /// its bits not yet handed out
    at: usize,
    base: usize,
    word: u64,
}

impl Iterator for ShownPositions<'_> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        let Some(bits) = self.bits else {
            let i = self.at;
            self.at += 1;
            return (i < self.rows).then_some(i);
        };
        while self.word == 0 {
            self.word = *bits.get(self.at)?;
            self.base = self.at * 64;
            self.at += 1;
        }
        let i = self.base + self.word.trailing_zeros() as usize;
        self.word &= self.word - 1;
        (i < self.rows).then_some(i)
    }
}

/// `positions` charged a run at a time: past the deadline they end, the
/// error left in `stopped`
struct ChargedPositions<'a> {
    positions: ShownPositions<'a>,
    deadline: Deadline,
    unpaid: usize,
    stopped: &'a mut Option<crate::core::Error>,
}

impl Iterator for ChargedPositions<'_> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        if self.unpaid == CHARGE_BEAT {
            self.unpaid = 0;
            if let Err(e) = self.deadline.charge(DeadlineSite::StorageRead, CHARGE_BEAT) {
                *self.stopped = Some(e);
                return None;
            }
        }
        self.unpaid += 1;
        self.positions.next()
    }
}

/// What a volume's built unique index decided for a read: nothing, and the
/// side file decides; no candidate; or the candidates' positions, ascending
enum UniqueDecision {
    Pass,
    Empty,
    Positions(Vec<usize>),
}

/// A unique index's schema columns in its order, each with the position of
/// its value in a key over the columns a caller names
type UniqueOrder = smallvec::SmallVec<[(usize, usize); 4]>;

/// A unique key a read sets in full: its schema columns and their values,
/// in key order
struct UniqueKey<'a> {
    columns: smallvec::SmallVec<[usize; 4]>,
    values: smallvec::SmallVec<[&'a Value; 4]>,
}

/// Whether a volume's side file is asked for a key range at all, decided
/// from the directory before any page is read
enum SideAdmission {
    Empty,
    Scan,
    Probe(Arc<super::secondary::IndexFile>),
}

/// What a read asks of the volumes' side files, worked out once per read:
/// the index the comparisons bound and its key range
struct SideAsk {
    def: SideIndexDef,
    keys: AskKeys,
}

/// Every index a read's comparisons bound, the one asked when no side file
/// counts first
type SideAsks = smallvec::SmallVec<[SideAsk; 2]>;

/// What a filter's comparisons ask of every volume, prepared once per read
struct ReachAsks<'a> {
    comparisons: &'a [(&'a str, crate::core::Operator, &'a Value)],
    bloom_hashes: Vec<Option<u64>>,
    sides: SideAsks,
    unique_keys: Vec<UniqueKey<'a>>,
}

/// The rows of one volume a filter can match, decided before its data is
/// read: a built unique index's positions, else the range zone maps and an
/// equality on a sorted column leave, walked through the side file when it
/// counts fewer rows
struct VolumeReach {
    start: usize,
    end: usize,
    walk: Option<Box<super::secondary::SidePlan>>,
    positions: Option<Vec<usize>>,
}

/// A volume's reach with the range its zone maps, blooms and sorted columns
/// leave before any index is asked, None when they rule the volume out
type PrunedReach = (Option<(usize, usize)>, Option<VolumeReach>);

impl VolumeReach {
    /// Calls `each` with every position the reach names: its positions, its
    /// opened `walk`'s, or those of `range` when it has neither
    fn each_position(
        &self,
        walk: Option<super::secondary::SideWalk>,
        range: (usize, usize),
        each: &mut dyn FnMut(usize) -> Result<()>,
    ) -> Result<()> {
        if let Some(positions) = &self.positions {
            return positions.iter().try_for_each(|&i| each(i));
        }
        if let Some(mut walk) = walk {
            while let Some(i) = walk.next_position().map_err(side_read_failed)? {
                each(i)?;
            }
            return Ok(());
        }
        (range.0..range.1).try_for_each(each)
    }
}

/// Which sealed rows of a walk the hot store decides: every hot id gathered
/// once, or each row asked as the walk meets it, charging the statement's
/// deadline the versions a snapshot's ask passes
enum HotDecides {
    Gathered(KeySet<i64>),
    ByRow(Deadline),
}

/// A walk naming fewer sealed rows than the hot rows over this asks each
/// row of the hot store instead of gathering every hot id
const HOT_BY_ROW_SHARE: usize = 8;

/// A volume a walk reaches, loaded, with the range its reach reads once loaded
struct WalkVolume<'v> {
    seg_id: u64,
    cs: &'v super::manifest::ColdSegment,
    vol: Arc<FrozenVolume>,
    reach: VolumeReach,
    range: (usize, usize),
}

impl WalkVolume<'_> {
    /// The rows the reach names, its loaded range's when it names no positions
    fn candidates(&self) -> usize {
        match (&self.reach.positions, &self.reach.walk) {
            (Some(positions), _) => positions.len(),
            (None, Some(walk)) => usize::try_from(walk.candidates()).unwrap_or(usize::MAX),
            (None, None) => self.range.1 - self.range.0,
        }
    }

    /// Visits every position the reach names, charging it to `deadline` at
    /// `site`. Text equalities narrow a plain range by row group, without
    /// reading filter blocks of a group `shows` finds entirely hidden; when
    /// `settled`, a row `shows` hid stays hidden and is not a candidate.
    fn each_candidate(
        &self,
        walk: Option<super::secondary::SideWalk>,
        texts: &[(&str, crate::core::Operator, &Value)],
        (deadline, site): (Deadline, DeadlineSite),
        (shows, settled): (&mut dyn FnMut(usize) -> Result<bool>, bool),
        visit: &mut dyn FnMut(usize, &mut super::writer::RowReader) -> Result<()>,
    ) -> Result<()> {
        let vol = &self.vol;
        let mut reader = super::writer::RowReader::new(Arc::clone(vol));
        let mut charged_visits = 0;
        let mut each = |i, charged_end, reader: &mut super::writer::RowReader| {
            if i >= charged_end {
                deadline.charge(site, 1)?;
            } else if !deadline.is_none() {
                charged_visits += 1;
                if charged_visits == CHARGE_BEAT {
                    deadline.check()?;
                    charged_visits = 0;
                }
            }
            visit(i, reader)
        };
        if self.reach.positions.is_some()
            || walk.is_some()
            || SegmentedTable::range_beats_side(vol, self.range.0, self.range.1)
        {
            return self
                .reach
                .each_position(walk, self.range, &mut |i| each(i, 0, &mut reader));
        }
        let store = if vol.columns.should_use_group_cache() {
            vol.columns.compressed_store()
        } else {
            None
        };
        // Through the mapping: the volume may hold a dropped or renamed
        // column under this name
        let Some(filters) =
            super::scanner::dictionary_asks(vol, store, texts, (deadline, site), |name| {
                self.cs.mapping.volume_column(vol, name)
            })?
        else {
            return Ok(());
        };
        if filters.is_empty() {
            return self
                .reach
                .each_position(None, self.range, &mut |i| each(i, 0, &mut reader));
        }
        let shift = vol.meta.group_shift();
        let mut reads = super::writer::ScanReads::default();
        let mut candidates = Vec::new();
        let (mut lo, end) = self.range;
        while lo < end {
            let group_idx = lo >> shift;
            let hi = ((group_idx + 1) << shift).min(end);
            // The group's filter blocks are read only for a row it shows
            let mut shown = false;
            let mut charged_end = lo;
            for from in (lo..hi).step_by(CHARGE_BEAT) {
                let to = (from + CHARGE_BEAT).min(hi);
                charged_end = to;
                for i in from..to {
                    #[cfg(feature = "test-failpoints")]
                    crate::test_failpoints::write_group_visibility_probed();
                    if shows(i)? {
                        charged_end = i + 1;
                        shown = true;
                        break;
                    }
                }
                let count = charged_end - from;
                deadline.charge(site, count)?;
                if count < CHARGE_BEAT {
                    deadline.check()?;
                }
                if shown {
                    break;
                }
            }
            if !shown {
                lo = hi;
                continue;
            }
            let group_start = group_idx << shift;
            // The probe ended at the first row the group shows
            let from = if settled { charged_end - 1 } else { lo };
            let (decided, blocks) = super::scanner::dictionary_group_candidates(
                store,
                &filters,
                (group_start, group_idx, from, hi),
                &mut reads,
                |col_idx, idx| Ok((vol.columns.get(col_idx)?, idx)),
                &mut candidates,
            )?;
            if !decided || !candidates.is_empty() {
                for (col, block) in blocks {
                    reader.pin_group_column(col, group_start, block);
                }
            }
            if decided {
                #[cfg(feature = "test-failpoints")]
                crate::test_failpoints::write_group_narrowed(candidates.len());
                // Charge only unprobed rows that `each` will not visit.
                let first_uncharged = candidates.partition_point(|&i| i < charged_end);
                let skipped = hi - charged_end - (candidates.len() - first_uncharged);
                if skipped != 0 {
                    deadline.charge(site, skipped)?;
                }
                candidates
                    .iter()
                    .try_for_each(|&i| each(i, charged_end, &mut reader))?;
            } else {
                (lo..hi).try_for_each(|i| each(i, charged_end, &mut reader))?;
            }
            lo = hi;
        }
        Ok(())
    }
}

/// The comparisons of the conditions `where_expr` asks before the first that
/// can fail, None when none can: a row a dictionary leaves out by them is
/// one the filter ends at before any error is raised
fn before_any_failure<'a>(
    where_expr: Option<&'a dyn Expression>,
    comparisons: &[(&str, crate::core::Operator, &Value)],
) -> Option<Vec<(&'a str, crate::core::Operator, &'a Value)>> {
    let expr = where_expr.filter(|expr| expr.can_fail())?;
    if !comparisons
        .iter()
        .any(|&(_, op, value)| super::scanner::dictionary_text_key(op, value).is_some())
    {
        return Some(Vec::new());
    }
    Some(expr.get_and_operands().map_or_else(Vec::new, |children| {
        children
            .iter()
            .take_while(|child| !child.can_fail())
            .flat_map(|child| child.collect_comparisons())
            .collect()
    }))
}

#[cold]
fn side_read_failed(error: std::io::Error) -> crate::core::Error {
    crate::core::Error::internal(format!("side index read failed: {error}"))
}

/// A visit of each side index definition a table holds
type SideDefs<'a> = &'a dyn Fn(&mut dyn FnMut(SideIndexDef));

/// The side file probes one estimate takes over all its counts before it
/// leaves the rest to the statistics
pub(crate) const SEALED_PROBES: usize = 256;

/// A table's volumes as an estimate counts them, captured once for all its
/// counts, with the rows they hold that no statement sees: the deleted ones
/// and the copies a seal left without authority
pub(crate) struct SealedView {
    cold: super::manifest::ColdSnapshot,
    hidden: u64,
    volumes: Arc<SegmentManager>,
    /// The settled seal generation taken before the capture
    generation: u64,
}

/// The view `sealed_equal_count` counts `volumes` in; None while one of
/// them hides rows behind another's, which a side file cannot tell apart,
/// or while the seal fence cannot be read without waiting
pub(crate) fn sealed_view(volumes: Arc<SegmentManager>) -> Option<SealedView> {
    let generation = volumes.try_settled_seal_generation()?;
    let cold = volumes.cold_snapshot();
    #[cfg(feature = "test-failpoints")]
    crate::test_failpoints::estimate_cold_view_taken();
    // Tombstones and dead copies as the snapshot captured them with its volumes
    let mut hidden = cold.ts.len() as u64;
    for (_, cs) in cold.volumes() {
        if cs.visible.is_some() {
            return None;
        }
        hidden += cs.dead.as_ref().map_or(0, |dead| dead.len() as u64);
    }
    Some(SealedView {
        cold,
        hidden,
        volumes,
        generation,
    })
}

/// How many sealed rows of `view`, of a table of `schema` and the side
/// index definitions `side_defs`, have `column` equal to `value`, as each
/// volume's side file counts them by its key pages, read through the page
/// cache with no lock held, or estimates them by its directory where the
/// cache refuses a page. None when a volume holds no side file entry that
/// counts them, when the rows the view hides could be half the count, or
/// when `probes` runs out
pub(crate) fn sealed_equal_count(
    (schema, side_defs): (&Schema, &[SideIndexDef]),
    view: &SealedView,
    column: &str,
    value: &Value,
    probes: &std::cell::Cell<usize>,
) -> Option<u64> {
    let defs = |each: &mut dyn FnMut(SideIndexDef)| side_defs.iter().cloned().for_each(each);
    let comparison = [(column, crate::core::Operator::Eq, value)];
    let asks = SegmentedTable::side_asks_of(schema, &defs, &comparison);
    let ask = asks.first()?;
    let keys = ask.keys.range();
    let identity = ask.def.identity;
    let mut total = 0u64;
    for (_, cs) in view.cold.volumes() {
        probes.set(probes.get().checked_sub(1)?);
        let side = cs.side_for(&ask.def, keys.capability())?;
        if SegmentedTable::range_misses_nan(cs, &ask.def, &keys) {
            return None;
        }
        let exact = match keys {
            KeyRange::I64(low, high) if low == high => side.equal(identity, low),
            KeyRange::I64(..) => return None,
            KeyRange::Bytes { lower, upper, .. } => {
                side.range_bytes(identity, lower, upper).map(Some)
            }
        };
        let estimate = || match keys {
            KeyRange::I64(low, high) => side.candidate_estimate(identity, low, high),
            KeyRange::Bytes { lower, upper, .. } => {
                side.byte_candidate_estimate(identity, lower, upper)
            }
        };
        total += match exact {
            Ok(found) => found.map_or(0, |(start, end)| end.saturating_sub(start)),
            Err(_) => estimate().ok()?.unwrap_or(0),
        };
    }
    // A seal since the capture may have moved rows the hot count read before
    if view.volumes.seal_generation() != view.generation {
        return None;
    }
    // The live matches lie between the count and the count less the hidden
    (total == 0 || view.hidden.saturating_mul(2) < total).then_some(total)
}

thread_local! {
    /// Each ask's estimated positions in the volume being decided, with its
    /// place among the asks: one buffer a thread keeps for every volume it
    /// decides, so the ordering allocates nothing per volume
    static COUNTED_ASKS: std::cell::Cell<Vec<(u64, usize)>> = const {
        std::cell::Cell::new(Vec::new())
    };
}

enum AskKeys {
    /// An ordered i64 entry's keys in `[low, high]`, empty when low is above
    I64(i64, i64),
    /// An ordered-bytes entry's keys in a byte range
    Bytes(ByteRange, Capability),
}

impl AskKeys {
    fn range(&self) -> KeyRange<'_> {
        match self {
            AskKeys::I64(low, high) => KeyRange::I64(*low, *high),
            AskKeys::Bytes(range, capability) => KeyRange::Bytes {
                lower: range.lower(),
                upper: range.upper(),
                capability: *capability,
            },
        }
    }
}

/// The position range `reader`'s entry holds for `keys`
fn positions_of(
    reader: &super::secondary::Reader,
    keys: KeyRange<'_>,
) -> std::io::Result<(u64, u64)> {
    match keys {
        KeyRange::I64(low, high) if low == high => Ok(reader.equal(low)?.unwrap_or((0, 0))),
        KeyRange::I64(low, high) if low > high => Ok((0, 0)),
        KeyRange::I64(low, high) => reader.range(low, high),
        KeyRange::Bytes { lower, upper, .. } => reader.range_bytes(lower, upper),
    }
}

/// `AskKeys` borrowed, so a key probe asks with its own reused buffer
#[derive(Clone, Copy)]
enum KeyRange<'a> {
    I64(i64, i64),
    Bytes {
        lower: &'a [u8],
        upper: Option<&'a [u8]>,
        capability: Capability,
    },
}

impl KeyRange<'_> {
    fn capability(&self) -> Capability {
        match self {
            KeyRange::I64(low, high) if low == high => Capability::Equality,
            KeyRange::I64(..) => Capability::Range,
            KeyRange::Bytes { capability, .. } => *capability,
        }
    }
}

/// The index serves a volume when the candidates are at most this share
/// of its rows: one in twenty to start, to be measured
const SIDE_SCAN_SHARE: u64 = super::secondary::SCAN_SHARE;

/// Times a statement releases the seal fence to read cold volumes a seal,
/// compaction or eviction left unread before it gives up
pub(crate) const COLD_READ_RETRIES: usize = 3;

/// Times a count without a view is taken from the two layers' counts before
/// it counts the rows: each try waits for no commit
const ROW_COUNT_TRIES: usize = 8;

/// A side file read that failed is the statement's error
fn side_error(error: std::io::Error) -> crate::core::Error {
    crate::core::Error::internal(format!("side index read failed: {error}"))
}

/// Starts a decided walk for a loop that reads the volume now; refused,
/// the volume goes through the scan, counted
fn start_walk(plan: &super::secondary::SidePlan) -> Result<Option<super::secondary::SideWalk>> {
    use super::secondary::{is_refused, READS, SIDE_WINDOW};
    match plan.walk(SIDE_WINDOW) {
        Ok(walk) => Ok(Some(walk)),
        Err(error) if is_refused(&error) => {
            READS.count(&READS.refused, 1);
            Ok(None)
        }
        Err(error) => Err(crate::core::Error::internal(format!(
            "side index read failed: {error}"
        ))),
    }
}

/// The column an aggregate's walk over side-file candidates reads for call
/// `op`: a walk reads one column of a row group, so neither an ordered call
/// nor an expression
fn walk_column(op: AggregateOp, input: &AggregateInput) -> Option<usize> {
    match op.order_key() {
        Some(_) => None,
        None => input.column(),
    }
}

/// One row held by [`TopK`]: ordered so that the worst row of the k is the
/// greatest, which puts it on top of a max-heap.
struct Ranked {
    key: Value,
    row_id: i64,
    row: Held,
    ascending: bool,
    nulls_first: bool,
}

/// A row [`TopK`] holds: whole, or a sealed row with only its key and
/// WHERE columns, the rest read once it is kept
enum Held {
    Row(Row),
    /// The volume, by its place in the read's list, the row's position, and
    /// the columns read so far
    Sealed(usize, usize, Row),
}

impl Ranked {
    fn beats(&self, other: &Self) -> std::cmp::Ordering {
        rank_order(
            self.ascending,
            self.nulls_first,
            (&self.key, self.row_id),
            (&other.key, other.row_id),
        )
    }
}

/// Which of two `(key, row id)` rows a top-k keeps first: by the ORDER BY
/// rule, ties by row id, the oldest first in either order, as the sort of
/// every row keeps them
fn rank_order(
    ascending: bool,
    nulls_first: bool,
    (key, row_id): (&Value, i64),
    (other_key, other_id): (&Value, i64),
) -> std::cmp::Ordering {
    crate::core::value::compare_order_key(Some(key), Some(other_key), ascending, Some(nulls_first))
        .then(row_id.cmp(&other_id))
}

impl PartialEq for Ranked {
    fn eq(&self, other: &Self) -> bool {
        self.beats(other) == std::cmp::Ordering::Equal
    }
}

impl Eq for Ranked {}

impl PartialOrd for Ranked {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Ranked {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.beats(other)
    }
}

/// The sealed rows an ordered walk passes before it judges what is left
const TOP_K_WALK_BUDGET: usize = 65_536;

/// About how many rows a walk passes, its filter read on each, for the cost
/// of one row an index read finds
const TOP_K_WALK_ROWS_PER_READ: usize = 8;

/// Whether a walk that passed `walked` sealed rows and found `found` of the
/// `needed` its WHERE passes is past its budget, with more left to walk
/// than the `read` the volumes' own read of the WHERE costs. The walk is
/// judged by the share of rows passed that the WHERE kept, and passes at
/// most the `left` rows it has not reached
fn walk_costs_more(
    (found, needed): (usize, usize),
    (walked, left): (usize, usize),
    read: usize,
) -> bool {
    if walked < TOP_K_WALK_BUDGET {
        return false;
    }
    let share = (found as f64 + 1.0) / walked as f64;
    let walk = (needed.saturating_sub(found) as f64 / share).min(left as f64);
    walk > read as f64
}

/// How a top-k walk of one volume meets the rows tying the worst key of a
/// full heap
enum TieCut {
    /// Each row is offered
    Off,
    /// A reverse walk of a sorted volume stops at the first such row and
    /// names its position, so the run of that key is read from its start,
    /// the oldest rows first
    Mark(Option<usize>),
    /// A forward walk of that run, its ids ascending, stops at the first row
    /// the heap refuses: each row after it is newer
    Refused,
}

/// The first row of `range` whose key in the sorted column `vcol` is `key`
/// or above, by binary search; None when the column holds no raw key to
/// search by
fn sorted_run_start(
    vol: &FrozenVolume,
    vcol: usize,
    key: &Value,
    (start, end): (usize, usize),
) -> Result<Option<usize>> {
    let target = match (key, vol.columns.data_type(vcol)) {
        (Value::Integer(i), DataType::Integer) => *i,
        (Value::Timestamp(ts), DataType::Timestamp) => {
            match crate::core::value::timestamp_code(ts) {
                Some(code) => code,
                None => return Ok(None),
            }
        }
        _ => return Ok(None),
    };
    let store = match vol.columns.should_use_group_cache() {
        true => vol.columns.compressed_store(),
        false => None,
    };
    let first = match store {
        Some(store) => store.binary_search_ge(vcol, target, &vol.meta.row_groups)?,
        None => Some(vol.columns.get(vcol)?.binary_search_ge(target)),
    };
    Ok(first.map(|first| first.clamp(start, end)))
}

/// The best `k` rows seen so far by one column, ties broken by row id,
/// the oldest row first.
struct TopK {
    k: usize,
    col: usize,
    ascending: bool,
    nulls_first: bool,
    /// The first k rows, heaped only when a row better than their worst
    /// arrives: rows that come best first never need the heap
    filling: Vec<Ranked>,
    /// Where the worst of `filling` is
    worst: usize,
    heap: std::collections::BinaryHeap<Ranked>,
}

impl TopK {
    fn new(k: usize, col: usize, ascending: bool, nulls_first: bool) -> Self {
        Self {
            k,
            col,
            ascending,
            nulls_first,
            filling: Vec::with_capacity(k.saturating_add(1).min(4096)),
            worst: 0,
            heap: std::collections::BinaryHeap::new(),
        }
    }

    /// The row ids of the rows held
    fn row_ids(&self) -> impl Iterator<Item = i64> + '_ {
        self.filling
            .iter()
            .chain(self.heap.iter())
            .map(|r| r.row_id)
    }

    fn offer(&mut self, row_id: i64, row: Row) {
        let Some(key) = row.get(self.col) else {
            return;
        };
        if self.admits(key, row_id) {
            let key = key.clone();
            self.keep(key, row_id, Held::Row(row));
        }
    }

    /// Keeps a row the caller found `admits` takes, by its key
    fn keep(&mut self, key: Value, row_id: i64, row: Held) {
        let filling = self.heap.is_empty() && self.filling.len() < self.k;
        let candidate = Ranked {
            key,
            row_id,
            row,
            ascending: self.ascending,
            nulls_first: self.nulls_first,
        };
        if filling {
            if self
                .filling
                .get(self.worst)
                .is_none_or(|worst| candidate.cmp(worst) == std::cmp::Ordering::Greater)
            {
                self.worst = self.filling.len();
            }
            self.filling.push(candidate);
            return;
        }
        if self.heap.is_empty() {
            self.heap = std::mem::take(&mut self.filling).into();
        }
        self.heap.pop();
        self.heap.push(candidate);
    }

    /// Whether a row of `key` would be kept: fewer than k are held, or it
    /// beats the worst of them
    fn admits(&self, key: &Value, row_id: i64) -> bool {
        if self.heap.is_empty() && self.filling.len() < self.k {
            return true;
        }
        self.worst().is_some_and(|worst| {
            rank_order(
                self.ascending,
                self.nulls_first,
                (key, row_id),
                (&worst.key, worst.row_id),
            ) == std::cmp::Ordering::Less
        })
    }

    /// The worst of the k rows, once k are held
    fn worst(&self) -> Option<&Ranked> {
        if !self.heap.is_empty() {
            return self.heap.peek();
        }
        if self.filling.len() < self.k {
            return None;
        }
        self.filling.get(self.worst)
    }

    /// The key a row must beat once k rows are held
    fn worst_key(&self) -> Option<&Value> {
        self.worst().map(|r| &r.key)
    }

    /// Rows still to take before k are held
    fn missing(&self) -> usize {
        if self.heap.is_empty() {
            self.k.saturating_sub(self.filling.len())
        } else {
            0
        }
    }

    /// Whether k rows are held and the worst has a key a side file holds:
    /// then no NULL or NaN row can beat it, both sorting after every key
    fn worst_is_keyed(&self) -> bool {
        self.worst_key()
            .is_some_and(|key| !key.is_null() && !matches!(key, Value::Float(f) if f.is_nan()))
    }

    /// The row ids held from the read's volume `slot`, into `out` sorted
    fn held_from(&self, slot: usize, out: &mut Vec<i64>) {
        out.clear();
        for ranked in self.filling.iter().chain(self.heap.iter()) {
            if matches!(ranked.row, Held::Sealed(at, ..) if at == slot) {
                out.push(ranked.row_id);
            }
        }
        out.sort_unstable();
    }

    /// Which of two keys comes first in the statement's order
    fn order(&self, a: &Value, b: &Value) -> std::cmp::Ordering {
        crate::core::value::compare_order_key(
            Some(a),
            Some(b),
            self.ascending,
            Some(self.nulls_first),
        )
    }

    /// Which of two zones to read first: one without a bound, then by bound
    fn bound_order(&self, a: Option<&Value>, b: Option<&Value>) -> std::cmp::Ordering {
        match (a, b) {
            (Some(a), Some(b)) => self.order(a, b),
            (a, b) => b.is_none().cmp(&a.is_none()),
        }
    }

    /// The row groups of `vol` a walk by schema column `vcol` opens, as
    /// (start, end, bound), in bound order and clipped to `start..end`: a
    /// group the zone maps of `vcol` rule out is left out, and a volume
    /// without group metadata is one group. Bounded when `group_bounds`,
    /// NULLs kept out when `null_free`
    fn walk_groups<'v>(
        &self,
        vol: &'v FrozenVolume,
        vcol: usize,
        (group_bounds, null_free): (bool, bool),
        (start, end): (usize, usize),
    ) -> Vec<(usize, usize, Option<&'v Value>)> {
        let mut groups: Vec<(usize, usize, Option<&Value>)> = vol
            .meta
            .row_groups
            .iter()
            .filter_map(|rg| {
                let bound = match rg.zone_maps.get(vcol) {
                    Some(zm) if group_bounds => match self.zone_bound(zm, null_free) {
                        ZoneBound::Empty => return None,
                        ZoneBound::Unbounded => None,
                        ZoneBound::Key(key) => Some(key),
                    },
                    _ => None,
                };
                Some((rg.start_idx as usize, rg.end_idx as usize, bound))
            })
            .collect();
        if vol.meta.row_groups.is_empty() {
            groups.push((0, vol.meta.row_count, None));
        }
        for group in &mut groups {
            group.0 = group.0.max(start);
            group.1 = group.1.min(end);
        }
        groups.retain(|g| g.0 < g.1);
        // Bound order, not physical order: a volume written out of time order
        // has its best group anywhere. A group without a bound goes first.
        groups.sort_by(|a, b| self.bound_order(a.2, b.2));
        groups
    }

    /// True once k rows are held and no row bounded by `bound` can beat the worst
    fn cannot_improve(&self, bound: &Value) -> bool {
        self.worst()
            .is_some_and(|worst| self.order(bound, &worst.key) == std::cmp::Ordering::Greater)
    }

    /// The rows in order, the first `offset` dropped, a sealed one completed
    /// by `fill` from its volume and position; sealed rows are completed in
    /// volume and position order, so a reader decodes each group once
    fn into_rows(
        self,
        offset: usize,
        mut fill: impl FnMut(usize, usize, &mut Row) -> Result<()>,
    ) -> Result<RowVec> {
        let mut ranked = if self.heap.is_empty() {
            self.filling
        } else {
            self.heap.into_vec()
        };
        ranked.sort_unstable();
        let mut rows = RowVec::with_capacity(ranked.len().saturating_sub(offset));
        let mut sealed: Vec<(usize, usize, usize)> = Vec::new();
        for (at, kept) in ranked.into_iter().skip(offset).enumerate() {
            let row = match kept.row {
                Held::Row(row) => row,
                Held::Sealed(volume, position, row) => {
                    sealed.push((volume, position, at));
                    row
                }
            };
            rows.push((kept.row_id, row));
        }
        sealed.sort_unstable();
        for (volume, position, at) in sealed {
            if let Some((_, row)) = rows.get_mut(at) {
                fill(volume, position, row)?;
            }
        }
        Ok(rows)
    }

    /// The best key a row of `zone` can hold in this order, NULL when one of
    /// its NULLs comes first; `null_free` when the WHERE keeps NULL out
    fn zone_bound<'z>(&self, zone: &'z ZoneMap, null_free: bool) -> ZoneBound<'z> {
        const NULL: Value = Value::Null(DataType::Null);
        if self.nulls_first && !null_free && zone.null_count > 0 {
            return ZoneBound::Key(&NULL);
        }
        let best = if self.ascending { &zone.min } else { &zone.max };
        match (best.is_null(), zone.null_count < zone.row_count) {
            (false, _) => ZoneBound::Key(best),
            // NaN, which no zone map bounds
            (true, true) => ZoneBound::Unbounded,
            (true, false) if null_free => ZoneBound::Empty,
            (true, false) => ZoneBound::Key(&NULL),
        }
    }
}

/// Completes the sealed rows a top-k read keeps, which come in volume and
/// position order: one volume's reader is held at a time, and its decoded
/// groups go when the next volume's rows begin
struct KeptRows<'a> {
    volumes: &'a [(Arc<FrozenVolume>, super::writer::ColumnMapping)],
    /// The schema columns the scan already read
    known: &'a [bool],
    reader: Option<(usize, super::writer::RowReader)>,
}

impl KeptRows<'_> {
    fn fill(&mut self, volume: usize, position: usize, row: &mut Row) -> Result<()> {
        let (vol, mapping) = &self.volumes[volume];
        if self.reader.as_ref().is_none_or(|(at, _)| *at != volume) {
            self.reader = Some((volume, super::writer::RowReader::new(Arc::clone(vol))));
        }
        match self.reader.as_mut() {
            Some((_, reader)) => Ok(reader.fill(position, mapping, self.known, row)?),
            None => Ok(()),
        }
    }
}

/// What a zone map says of the rows a top-k read can take from its zone
enum ZoneBound<'z> {
    /// None of them
    Empty,
    /// Any of them may come first
    Unbounded,
    /// None comes before this key
    Key(&'z Value),
}

/// A table backed by immutable segments (historical) + an MVCCTable (hot buffer).
///
/// The executor sees a single Table interface. Reads merge across all sources.
/// Writes go exclusively to the hot buffer (MVCCTable).
///
/// Visibility: cold segment rows are skipped via per-volume skip sets built
/// from hot row_ids and tombstones. Newer volumes shadow older ones.
///
/// Normal secondary indexes exist only for hot rows. Volume rows are never
/// inserted into hot indexes. Constraint checks (PK/UNIQUE) against cold data
/// use segment metadata (zone maps, sorted columns, dictionary pre-filters).
///
/// What an UPDATE has prepared so far, across the rounds a landing seal
/// makes it take
#[derive(Default)]
struct ColdPrepare {
    /// The rows the setter ran on, with the volume each was read from
    visited: KeyMap<i64, u64>,
    /// The volumes walked whole at a settled generation
    seen_segments: KeySet<u64>,
    changes: Vec<ColdChange>,
    /// The rows the setter matched and left as they are, with the volume's
    /// copy each was read as
    same: Vec<(i64, Row)>,
    /// The ids named by the statement that no cold volume holds
    hot_ids: Vec<i64>,
}

/// What the last round of a statement read, so the claims skip the checks
/// nothing since can have changed
#[derive(Default)]
struct RoundSeen {
    /// The hot store's publish epoch before the round's hot checks
    quiet: Option<u64>,
    /// The committed tombstones the round read with no snapshot filter
    tombstones: Option<Arc<KeyMap<i64, u64>>>,
}

/// What the cold half of an UPDATE prepared, held with the seal fence
struct PreparedCold<'m> {
    held: HeldRound<'m>,
    changes: Vec<ColdChange>,
    /// The rows the setter matched and left as they are, with their copy
    same: Vec<(i64, Row)>,
    /// The ids named by the statement that no cold volume holds
    hot_ids: Vec<i64>,
    /// Every row the setter ran on, changed or not
    visited: KeyMap<i64, u64>,
}

/// A sealed row a DELETE takes away, with the volume it was read from and
/// that volume's copy
struct ColdDelete {
    row_id: i64,
    seg_id: u64,
    old_row: Row,
}

/// The sealed rows of one DELETE: one row, the `pk = k` case, stays inline
type ColdDeleteRows = smallvec::SmallVec<[ColdDelete; 1]>;

/// The schema positions of `index`'s columns
fn unique_positions(index: &dyn Index) -> smallvec::SmallVec<[usize; 4]> {
    index.column_ids().iter().map(|&id| id as usize).collect()
}

/// Whether one of `changes` gives its sealed row another key of a unique
/// index of `hot` that is not the primary key
fn cold_keys_changed(hot: &dyn Table, changes: &[ColdChange]) -> Result<bool> {
    let mut changed = false;
    hot.for_each_unique_non_pk_index(&mut |index| {
        let at = index.column_ids();
        changed |= changes.iter().any(|change| {
            at.iter()
                .any(|&id| change.old_row.get(id as usize) != change.new_row.get(id as usize))
        });
        Ok(())
    })?;
    Ok(changed)
}

/// What a DELETE has prepared so far, across the rounds a landing seal
/// makes it take
#[derive(Default)]
struct ColdDeletes {
    /// The rows earlier rounds prepared, filled only once a round repeats
    prepared: KeySet<i64>,
    /// The volumes walked whole at a settled generation
    seen_segments: KeySet<u64>,
    deletes: ColdDeleteRows,
    /// The ids named that no cold volume holds, when the caller wants them
    hot_ids: Option<Vec<i64>>,
    /// The hot store's publish epoch before the last round's hot checks
    quiet: Option<u64>,
}

/// What the cold half of a DELETE prepared, held with the seal fence
struct PreparedDeletes<'m> {
    _held: HeldRound<'m>,
    deletes: ColdDeleteRows,
    /// None when the table has no volume: every id named is the hot store's
    hot_ids: Option<Vec<i64>>,
    seen: RoundSeen,
}

/// One round of `cold_rounds`: its snapshot, the commits its tombstones
/// count by, its number and the volumes registered at its settled generation
type ColdRound<'a> = dyn FnMut(
        &super::manifest::StatementSnapshot,
        &CommitCut,
        usize,
        smallvec::SmallVec<[u64; 4]>,
    ) -> Result<()>
    + 'a;

/// The seal fence of a round that stood, the snapshot it read through and
/// whether its cut counted every tombstone the snapshot holds; the loads
/// are published and the snapshot let go after the fence
struct HeldRound<'m> {
    guard: Option<super::manifest::SealRead<'m>>,
    snap: Option<super::manifest::StatementSnapshot>,
    whole: bool,
    mgr: &'m super::manifest::SegmentManager,
}

impl Drop for HeldRound<'_> {
    fn drop(&mut self) {
        self.guard = None;
        if let Some(snap) = self.snap.take() {
            self.mgr.publish_loaded(snap.take_loaded());
        }
    }
}

pub struct SegmentedTable {
    /// The hot buffer (current in-memory MVCC table for writes)
    hot: Box<dyn Table>,
    /// Segment manager (shared, engine-owned): segments, tombstones, manifest
    segment_mgr: Arc<SegmentManager>,
    /// The commits a snapshot transaction reads, taken as it began: a
    /// tombstone or a born volume counts only when the cut sees its commit.
    /// None for a read committed handle
    snapshot: Option<CommitCut>,
    /// The statement view this handle's reads are held to, the same one its
    /// hot table reads through: a tombstone counts only when it sees the commit
    view: Option<StatementView>,
    schema_generation: u64,
    /// The transaction's gate, which admits each statement once for both
    /// layers; the hot table it owns has none
    gate: Option<GateRef>,
    /// The write order the transaction's pending tombstones are read at, the
    /// one its hot table reads the transaction's rows at
    cut: i64,
}

impl SegmentedTable {
    /// Up to `limit` visible rows past `offset` that `where_expr` keeps, the
    /// hot ones first, read by `access`
    fn limited_cold_and_hot_unordered(
        &self,
        where_expr: Option<&dyn Expression>,
        limit: usize,
        offset: usize,
        access: ScanAccess<'_>,
        deadline: Deadline,
    ) -> Result<RowVec> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("seg.collect_rows_with_limit_unordered");
        let hot_rows = |hot: &dyn Table, target: usize, offset: usize| {
            hot.collect_access_rows_with_limit_unordered(
                access, where_expr, target, offset, deadline,
            )
        };
        if let Some(result) = self.unsealed(|hot| hot_rows(hot, limit, offset)) {
            return result;
        }

        let target = limit + offset;
        let fallible = where_expr.is_some_and(|expr| expr.can_fail());

        // The hot rows are read before the cold view is taken, so a seal
        // landing between them would show its rows twice
        self.settled_across_seals(|| {
            let cut = self.read_cut();
            // Unordered: hot rows first with early termination.
            // Only scan up to `target` hot rows — avoids O(hot_rows) for small LIMITs.
            let hot_rows = hot_rows(&*self.hot, target, 0)?;
            if hot_rows.len() >= target {
                return Ok(hot_rows.into_iter().skip(offset).take(limit).collect());
            }
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::test_failpoints::hot_rows_taken();

            // Need cold rows. Build hot_skip and scan with early termination.
            // Optimization: avoid materializing rows that fall within the offset.
            // Hot rows already collected cover some of the offset+limit range.
            // For the cold scan, track a skip counter to avoid get_row() for offset rows.
            let hot_count = hot_rows.len();
            let cold_skip = offset.saturating_sub(hot_count);
            // Short of the target, the hot read returned every hot row it
            // shows: those, not the hot store's ids, hide their sealed copies
            let mut hot_skip: KeySet<i64> =
                KeySet::with_capacity_and_hasher(hot_count, Default::default());
            for &(id, _) in &hot_rows {
                hot_skip.insert(id);
            }
            let mut result: RowVec = if hot_count > offset {
                hot_rows.into_iter().skip(offset).collect()
            } else {
                RowVec::new()
            };
            let remaining = limit.saturating_sub(result.len()) + cold_skip;

            self.segment_mgr
                .check_schema_generation(self.schema_generation)?;
            let view = self.born_snapshot(&cut);
            self.segment_mgr
                .check_schema_generation(self.schema_generation)?;
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::test_failpoints::cold_volumes_taken();
            let tombstones_arc = &view.ts;
            self.segment_mgr
                .insert_pending_tombstones_into(self.pending(), &mut hot_skip);

            let mut collected = 0usize;
            let mut cold_skipped = 0usize;

            // Zone-map + bloom filter setup for pruning.
            let comparisons = where_expr
                .map(|e| e.collect_comparisons())
                .unwrap_or_default();
            let asks = self.reach_asks(&comparisons)?;

            'outer: for (seg_id, cs) in view.volumes() {
                let vol = &cs.volume;
                // The rows a read of the filter reads, decided before the
                // volume's data is touched
                let Some(reach) = self.volume_reach(cs, &asks)? else {
                    continue;
                };
                let mut walk = reach.walk.as_deref().map(start_walk).transpose()?.flatten();

                // Load cold volume on demand after pruning.
                let loaded;
                let vol: &Arc<FrozenVolume> = if vol.is_cold() {
                    if walk.is_some() {
                        super::secondary::READS.count(&super::secondary::READS.reloads, 1);
                    }
                    loaded = match self.load_volume_of_view(&view, seg_id)? {
                        Some(v) => v,
                        None => continue,
                    };
                    &loaded
                } else {
                    vol.mark_accessed();
                    vol
                };

                let walking = walk.is_some();
                let Some((start, end)) = Self::reach_range(cs, vol, (&reach, walking), &asks)?
                else {
                    continue;
                };
                let positions = reach.positions;
                let mut reader = super::writer::RowReader::new(Arc::clone(vol));
                let row_ids = vol.row_ids()?;
                let indexed = walk.is_some();
                let mut served = 0u64;
                let (mut listed, mut plain) = (0usize, start);
                // The walk or the positions name the rows; else every position
                // of the range in turn
                let mut next_position = move || -> Result<Option<usize>> {
                    if let Some(walk) = walk.as_mut() {
                        walk.next_position().map_err(side_read_failed)
                    } else if let Some(positions) = positions.as_ref() {
                        let next = positions.get(listed).copied();
                        listed += 1;
                        Ok(next)
                    } else if plain < end {
                        plain += 1;
                        Ok(Some(plain - 1))
                    } else {
                        Ok(None)
                    }
                };

                while let Some(i) = next_position()? {
                    deadline.charge(DeadlineSite::StorageRead, 1)?;
                    let row_id = row_ids.at(i);
                    if !self.shows_cold_row(cs, i, row_id, tombstones_arc, &hot_skip, &cut) {
                        continue;
                    }
                    // For rows with a WHERE clause, we must evaluate the filter
                    // even during the skip phase to get correct offset counting.
                    if where_expr.is_some() {
                        let row = reader.row(i, &cs.mapping)?;
                        if let Some(expr) = where_expr
                            && !passes(expr, fallible, &row)?
                        {
                            continue;
                        }
                        // Skip without storing if still in offset range
                        if cold_skipped < cold_skip {
                            cold_skipped += 1;
                        } else {
                            result.push((row_id, row));
                        }
                    } else {
                        // No WHERE: skip without materializing the row
                        if cold_skipped < cold_skip {
                            cold_skipped += 1;
                        } else {
                            let row = reader.row(i, &cs.mapping)?;
                            result.push((row_id, row));
                        }
                    }
                    if indexed {
                        served += 1;
                    }
                    collected += 1;
                    if collected >= remaining {
                        super::secondary::READS.count(&super::secondary::READS.rows, served);
                        break 'outer;
                    }
                }
                super::secondary::READS.count(&super::secondary::READS.rows, served);
            }

            Ok(result)
        })
    }

    /// The hot rows `where_expr` keeps, read by `access`
    fn hot_rows(
        &self,
        where_expr: Option<&dyn Expression>,
        access: ScanAccess<'_>,
        deadline: Deadline,
    ) -> Result<RowVec> {
        self.hot.collect_access_rows(access, where_expr, deadline)
    }

    /// Every visible row `where_expr` keeps, the cold ones and the hot ones,
    /// the hot ones read by `access`, charging `deadline` per row read
    fn collect_cold_and_hot(
        &self,
        where_expr: Option<&dyn Expression>,
        access: ScanAccess<'_>,
        deadline: Deadline,
    ) -> Result<RowVec> {
        let hot_only = |hot: &dyn Table| hot.collect_access_rows(access, where_expr, deadline);
        if let Some(result) = self.unsealed(hot_only) {
            return result;
        }

        self.across_seals(|generation| {
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::test_failpoints::merged_read_began();
            // Scan hot FIRST to get a consistent snapshot. The skip set is
            // derived from actual hot results, not a separate B-tree read.
            // This prevents the race where remove_moved_rows runs between
            // building the skip set and scanning hot.
            let cut = self.read_cut();
            let hot_rows = self.hot_rows(where_expr, access, deadline)?;

            let mut skip: KeySet<i64> =
                KeySet::with_capacity_and_hasher(hot_rows.len(), Default::default());
            for &(id, _) in &hot_rows {
                skip.insert(id);
            }
            self.segment_mgr
                .insert_pending_tombstones_into(self.pending(), &mut skip);

            let Some(mut all_rows) =
                self.collect_cold_rows(where_expr, skip, generation, None, &cut, deadline)?
            else {
                return Ok(None);
            };
            for entry in hot_rows {
                all_rows.push(entry);
            }
            Ok(Some(all_rows))
        })
    }

    /// How many rows `collect_cold_and_hot(None, Seq)` returns: the hot
    /// rows, and the sealed rows counted by their ids, no row built for them
    fn count_cold_and_hot(&self, deadline: Deadline) -> Result<usize> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("seg.count_cold_and_hot");
        if let Some(result) = self.unsealed(|hot| {
            hot.collect_access_rows(ScanAccess::Seq, None, deadline)
                .map(|r| r.len())
        }) {
            return result;
        }

        self.across_seals(|generation| {
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::test_failpoints::merged_read_began();
            let cut = self.read_cut();
            let hot_rows = self.hot_rows(None, ScanAccess::Seq, deadline)?;

            let mut skip: KeySet<i64> =
                KeySet::with_capacity_and_hasher(hot_rows.len(), Default::default());
            for &(id, _) in &hot_rows {
                skip.insert(id);
            }
            self.segment_mgr
                .insert_pending_tombstones_into(self.pending(), &mut skip);

            let Some(cold) = self.count_cold_rows(&skip, generation, &cut, deadline)? else {
                return Ok(None);
            };
            Ok(Some(cold + hot_rows.len()))
        })
    }

    /// The sealed rows `collect_cold_rows(None, ..)` returns, counted from
    /// the volumes' row ids; None when a seal moved past `generation`
    fn count_cold_rows(
        &self,
        hot_skip: &KeySet<i64>,
        generation: u64,
        cut: &CommitCut,
        deadline: Deadline,
    ) -> Result<Option<usize>> {
        self.segment_mgr
            .check_schema_generation(self.schema_generation)?;
        let view = self.born_snapshot(cut);
        self.segment_mgr
            .check_schema_generation(self.schema_generation)?;
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::test_failpoints::merged_read_collected();
        if self.seal_moved(generation) {
            return Ok(None);
        }
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::test_failpoints::cold_volumes_taken();

        let tombstones = &view.ts;
        let volumes: Vec<_> = view.volumes().collect();
        let count_volume = |(_, cs): &(u64, &super::manifest::ColdSegment)| -> Result<usize> {
            let shown_rows = ShownRows(self.shown_rows(cs, tombstones, hot_skip, cut, deadline)?);
            let mut shown = 0;
            for rows in row_groups(0..cs.volume.row_ids()?.len()) {
                deadline.charge(DeadlineSite::StorageRead, rows.len())?;
                shown += rows.filter(|&i| shown_rows.has(i)).count();
            }
            Ok(shown)
        };
        #[cfg(feature = "parallel")]
        if volumes.len() >= 4 {
            use rayon::prelude::*;
            return volumes
                .par_iter()
                .map(count_volume)
                .sum::<Result<usize>>()
                .map(Some);
        }
        volumes
            .iter()
            .map(count_volume)
            .sum::<Result<usize>>()
            .map(Some)
    }

    /// Create a segmented table from a hot buffer and a segment manager.
    pub fn new(hot: Box<dyn Table>, segment_mgr: Arc<SegmentManager>) -> Self {
        let schema_generation = segment_mgr.schema_generation();
        Self::from_captured_schema(hot, segment_mgr, None, schema_generation)
    }

    /// Create a segmented table read by a snapshot whose commits are `cut`
    pub fn with_snapshot(
        hot: Box<dyn Table>,
        segment_mgr: Arc<SegmentManager>,
        cut: CommitCut,
    ) -> Self {
        let schema_generation = segment_mgr.schema_generation();
        Self::from_captured_schema(hot, segment_mgr, Some(cut), schema_generation)
    }

    pub(crate) fn from_captured_schema(
        hot: Box<dyn Table>,
        segment_mgr: Arc<SegmentManager>,
        snapshot: Option<CommitCut>,
        schema_generation: u64,
    ) -> Self {
        Self {
            hot,
            segment_mgr,
            snapshot,
            view: None,
            schema_generation,
            gate: None,
            cut: EVERY_WRITE,
        }
    }

    /// The table admits its statements through `gate`
    pub(crate) fn with_txn_gate(mut self, gate: Option<GateRef>) -> Self {
        self.gate = gate;
        self
    }

    /// The table's cold reads see `view`, which its hot table reads through
    pub(crate) fn with_view(mut self, view: Option<StatementView>) -> Self {
        self.view = view;
        self
    }

    /// The table reads the transaction's pending tombstones as they stood at
    /// the write order `cut`, as its hot table reads the transaction's rows
    pub(crate) fn with_cut(mut self, cut: i64) -> Self {
        self.cut = cut;
        self
    }

    /// The transaction's pending tombstones this table's reads see
    fn pending(&self) -> Pending {
        Pending {
            txn_id: self.txn_id(),
            cut: self.cut,
        }
    }

    /// Whether this handle may see older rows than the newest committed
    /// ones: under a snapshot or a statement view
    #[inline]
    fn reads_back_in_time(&self) -> bool {
        self.snapshot.is_some() || self.view.is_some()
    }

    /// Whether the hot store's index on `column`, the one its bounds read,
    /// is a B-tree
    fn hot_btree_on(&self, column: &str) -> bool {
        self.hot
            .get_index_on_column(column)
            .is_some_and(|index| index.index_type() == IndexType::BTree)
    }

    /// Whether the volumes' bounds of a column (zone maps, statistics) order
    /// its values by the sort order; a JSON or VECTOR column's bounds do not
    fn bounds_order(&self, col_idx: Option<usize>) -> bool {
        let schema = self.hot.schema();
        col_idx
            .and_then(|idx| schema.columns.get(idx))
            .is_some_and(|c| c.data_type.is_orderable())
    }

    /// `bounds_order` for a column named as the index shortcuts name it
    fn bounds_order_named(&self, column: &str) -> bool {
        let idx = self
            .hot
            .schema()
            .column_index_map()
            .get(&column.to_lowercase())
            .copied();
        self.bounds_order(idx)
    }

    /// Whether every row the volumes' zone maps count is a row they show:
    /// no tombstone, dead copy, overlap or copy a newer volume hides
    fn zone_maps_count_shown_rows(&self) -> bool {
        self.segment_mgr.seal_overlap() == 0
            && !self.segment_mgr.has_unborn()
            && self.segment_mgr.is_tombstone_set_empty()
            && !self.segment_mgr.has_dead_copies()
            && self
                .segment_mgr
                .deduped_row_count()
                .is_ok_and(|rows| rows == self.segment_mgr.total_row_count())
    }

    /// Runs `read`, a shortcut over the newest committed state, while no
    /// commit publishes across it: one that moves a row between the hot and
    /// the sealed reads would tear the answer. Under a view, only while the
    /// view sees every commit the table published. None stands down
    fn read_newest<T>(&self, read: impl FnOnce() -> Result<Option<T>>) -> Result<Option<T>> {
        if self.snapshot.is_some() {
            return Ok(None);
        }
        let Some(epoch) = self.hot.publish_epoch_if_quiet() else {
            return Ok(None);
        };
        if self.view.is_some() && !self.hot.sees_newest() {
            return Ok(None);
        }
        let answer = read()?;
        Ok(answer.filter(|_| self.hot.publish_epoch_if_quiet() == Some(epoch)))
    }

    /// `across_seals` for a shortcut over the newest committed state
    fn newest_across_seals<T>(
        &self,
        read: impl FnMut(u64) -> Result<Option<Option<T>>>,
    ) -> Result<Option<T>> {
        self.read_newest(|| self.across_seals(read))
    }

    /// Create a segmented table with no segments (equivalent to plain MVCCTable).
    #[cfg(test)]
    pub fn hot_only(hot: Box<dyn Table>) -> Self {
        Self {
            segment_mgr: Arc::new(SegmentManager::new("", None)),
            hot,
            snapshot: None,
            view: None,
            schema_generation: 0,
            gate: None,
            cut: EVERY_WRITE,
        }
    }

    /// Runs `f` on the hot table while no rows are sealed. The seal fence is
    /// held across the check and the call, so the first seal cannot remove
    /// hot rows in between. None once segments exist. Readers that merge hot
    /// and cold values hold the fence for their whole body instead.
    fn unsealed<T>(&self, f: impl FnOnce(&dyn Table) -> T) -> Option<T> {
        let _seal_guard = self.segment_mgr.acquire_seal_read();
        let begun = self.segment_mgr.destructions_begun();
        if self.segment_mgr.is_destruction_in_progress() || self.segment_mgr.has_segments() {
            return None;
        }
        let out = f(&*self.hot);
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::unsealed_read();
        // A truncate that took volumes away under this call leaves it None
        (!self.destruction_since(begun)).then_some(out)
    }

    /// Whether a truncate is taking rows away now or began one since `begun`
    /// was read
    fn destruction_since(&self, begun: u64) -> bool {
        self.segment_mgr.is_destruction_in_progress()
            || self.segment_mgr.destructions_begun() != begun
    }

    /// Err once a truncate or drop overtook the handle's view: reading again
    /// through it would read what the destruction left. Without a view the
    /// read is taken again on the newest state
    fn view_held(&self) -> Result<()> {
        self.view.as_ref().map_or(Ok(()), StatementView::held)
    }

    /// Waits, holding no lock, until no truncate is taking rows away
    fn wait_out_destruction(&self) {
        let mut noted = false;
        while self.segment_mgr.is_destruction_in_progress() {
            if !noted {
                #[cfg(feature = "test-failpoints")]
                crate::test_failpoints::destruction_waited();
                noted = true;
            }
            std::thread::yield_now();
        }
    }

    /// Runs `read`, which takes the hot and the sealed rows in steps, until
    /// no truncate took rows away between its first step and its last
    fn clear_of_destruction<T>(&self, mut read: impl FnMut() -> Result<T>) -> Result<T> {
        loop {
            let begun = self.segment_mgr.destructions_begun();
            if self.segment_mgr.is_destruction_in_progress() {
                self.view_held()?;
                self.wait_out_destruction();
                continue;
            }
            let out = read()?;
            if !self.destruction_since(begun) {
                return Ok(out);
            }
            self.view_held()?;
            self.wait_out_destruction();
        }
    }

    /// Runs `collect` over a hot store and a cold view that no seal moved
    /// rows between. A seal registers its volume and removes the hot rows
    /// under the write fence and moves the generation there, so the
    /// generation read under the read fence before and after the collection
    /// is the same only when no seal ran inside it; a changed one drops the
    /// result and collects again, every attempt held to the same rule. The
    /// fence is never held across a collection, so a read never delays a
    /// seal; under seals landing faster than a collection runs, the read
    /// keeps collecting until one is clear.
    fn settled_across_seals<T>(&self, mut collect: impl FnMut() -> Result<T>) -> Result<T> {
        loop {
            let before = Self::settled_generation(&self.segment_mgr);
            if self.segment_mgr.is_destruction_in_progress() {
                self.view_held()?;
                self.wait_out_destruction();
                continue;
            }
            let collected = collect()?;
            let destroyed = self.segment_mgr.is_destruction_in_progress();
            let after = Self::settled_generation(&self.segment_mgr);
            if !destroyed && before == after {
                return Ok(collected);
            }
            if destroyed {
                self.view_held()?;
            }
            self.wait_out_destruction();
        }
    }

    /// Runs `read` with the generation of a settled state until the read
    /// reports, as Some, that its cold view came from that generation. A
    /// seal moves it before its volume is visible and removes hot rows only
    /// after, so a read whose hot rows and cold view straddle a seal sees it
    /// move; a seal that starts once the view is taken leaves the read alone
    fn across_seals<T>(&self, mut read: impl FnMut(u64) -> Result<Option<T>>) -> Result<T> {
        loop {
            let begun = self.segment_mgr.destructions_begun();
            let generation = Self::settled_generation(&self.segment_mgr);
            if self.segment_mgr.is_destruction_in_progress() {
                self.view_held()?;
                self.wait_out_destruction();
                continue;
            }
            match read(generation)? {
                Some(out) => {
                    if !self.destruction_since(begun) {
                        return Ok(out);
                    }
                    self.view_held()?;
                }
                #[cfg(feature = "test-failpoints")]
                None => crate::test_failpoints::seal_retried(),
                #[cfg(not(feature = "test-failpoints"))]
                None => {}
            }
            self.wait_out_destruction();
        }
    }

    /// Whether a seal published a volume since `generation` was read
    fn seal_moved(&self, generation: u64) -> bool {
        self.segment_mgr.seal_generation() != generation
    }

    /// The sealed state an aggregate reads: the tombstones before the
    /// volumes, since a compaction removes those it applied only after it
    /// published, then into `hot_skip` the hot ids that hide sealed copies.
    /// `lazy` leaves cold volumes unloaded. The caller checks the seal
    /// generation after it
    fn cold_view(&self, hot_skip: &mut KeySet<i64>, lazy: bool) -> Result<ColdView> {
        let view = self.cold_volumes(lazy)?;
        self.hide_hot_copies(hot_skip);
        Ok(view)
    }

    /// The tombstones, then the volumes, of `cold_view`, with no hot ids
    fn cold_volumes(&self, lazy: bool) -> Result<ColdView> {
        let tombstones = self.segment_mgr.tombstone_set_arc();
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::cold_view_begun();
        let volumes = if lazy {
            self.segment_mgr.get_volumes_newest_first_lazy()
        } else {
            self.segment_mgr.get_volumes_newest_first()?
        };
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::cold_view_taken();
        Ok((tombstones, self.newest_born(volumes)))
    }

    /// Adds to `hot_skip` the hot ids and pending tombstones that hide
    /// sealed copies, read after the volumes they hide rows of
    fn hide_hot_copies(&self, hot_skip: &mut KeySet<i64>) {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("seg.hide_hot_copies");
        self.hot.collect_hot_row_ids_into(hot_skip);
        self.segment_mgr
            .insert_pending_tombstones_into(self.pending(), hot_skip);
    }

    /// Cold rows read through this handle's mappings are in its schema
    /// when the schema generation is still the handle's and settled
    fn check_cold(&self) -> Result<()> {
        self.segment_mgr
            .check_schema_generation(self.schema_generation)
    }

    /// The distinct values of column `col_idx` the statement sees, NULL
    /// among them when `with_null`; None when the hot rows of a column with
    /// no hot index cannot be enumerated, under a snapshot, or in a seal's overlap
    fn distinct_column(
        &self,
        col_idx: usize,
        with_null: bool,
        deadline: Deadline,
    ) -> Result<Option<ValueSet>> {
        if self.snapshot.is_some() || self.segment_mgr.seal_overlap() > 0 {
            return Ok(None);
        }
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("seg.distinct_column");
        self.newest_across_seals(|generation| {
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::test_failpoints::merged_read_began();
            let schema = self.hot.schema();
            let Some(column) = schema.columns.get(col_idx) else {
                return Ok(Some(None));
            };
            let data_type = column.data_type;
            let mut distinct = ValueSet::default();
            match self.hot.get_partition_values(&column.name, deadline)? {
                Some(values) => {
                    distinct.extend(values.into_iter().filter(|v| with_null || !v.is_null()))
                }
                // Local writes leave the count blind to a row over a deleted id
                None if self.hot.has_local_changes() || self.hot.row_count(deadline)? > 0 => {
                    return Ok(Some(None))
                }
                None => {}
            }
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::hot_and_cold_reads_split();
            let mut hot_skip: KeySet<i64> = KeySet::default();
            let (tombstones, volumes) = self.cold_view(&mut hot_skip, false)?;
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::test_failpoints::merged_read_collected();
            if self.seal_moved(generation) {
                return Ok(None);
            }
            let cut = self.read_cut();
            let default = self.column_default(col_idx);
            let side = self
                .order_side_def(col_idx)
                .filter(|def| def.kind == KeyKind::OrderedI64);
            for (_, cs) in volumes.iter() {
                self.volume_distinct(
                    cs,
                    side.as_ref(),
                    (col_idx, data_type, &default, with_null),
                    (&tombstones, &hot_skip, &cut),
                    &mut distinct,
                    deadline,
                )?;
            }
            self.check_cold()?;
            Ok(Some(Some(distinct)))
        })
    }

    /// Adds the values of `cs` the statement sees to `distinct`: the volume's
    /// dictionary when it hides no row, else the keys of `side` the rows
    /// shown hold, else their dictionary ids or values. A volume hidden whole is not decoded
    fn volume_distinct(
        &self,
        cs: &super::manifest::ColdSegment,
        side: Option<&SideIndexDef>,
        (col_idx, data_type, default, with_null): (usize, DataType, &Value, bool),
        (tombstones, hot_skip, cut): (&KeyMap<i64, u64>, &KeySet<i64>, &CommitCut),
        distinct: &mut ValueSet,
        deadline: Deadline,
    ) -> Result<()> {
        let vol = &cs.volume;
        let rows = vol.meta.row_count;
        let shown = self.shown_rows(cs, tombstones, hot_skip, cut, deadline)?;
        let positions = ShownPositions {
            bits: shown.as_deref(),
            rows,
            at: 0,
            base: 0,
            word: 0,
        };
        if positions.clone().next().is_none() {
            return Ok(());
        }
        let phys = match cs.mapping.sources.get(col_idx) {
            Some(super::writer::ColSource::Volume(phys)) => *phys,
            _ => {
                if with_null || !default.is_null() {
                    distinct.insert(default.clone());
                }
                return Ok(());
            }
        };
        if shown.is_none()
            && let Some(dictionary) = vol.get_column_dictionary(phys)?
        {
            for texts in dictionary.chunks(CHARGE_BEAT) {
                deadline.charge(DeadlineSite::StorageRead, texts.len())?;
                distinct.extend(texts.iter().map(|text| Value::Text(text.clone())));
            }
            let zone = vol.meta.zone_maps.get(phys);
            if with_null && zone.is_some_and(|zone| zone.null_count > 0) {
                distinct.insert(Value::null(data_type));
            }
            return Ok(());
        }
        if let Some(def) = side {
            let column = (phys, data_type, with_null);
            if Self::side_distinct(cs, def, shown.as_deref(), column, distinct, deadline)? {
                return Ok(());
            }
        }
        let column = vol.columns.get(phys)?;
        // Values mostly distinct in a sample go to the set whole, hashed once
        const SAMPLE: usize = 4096;
        let sample = positions.clone().take(SAMPLE);
        let (sampled, rows_sampled) =
            (column.first_of_each(sample.clone()).0.len(), sample.count());
        let dictionary = matches!(column, super::column::ColumnData::Dictionary { .. });
        let spread = !dictionary && sampled * 2 > rows_sampled;
        if deadline.is_none() {
            Self::add_values(column, positions, spread, with_null, distinct);
            return Ok(());
        }
        let mut stopped = None;
        let positions = ChargedPositions {
            positions,
            deadline,
            unpaid: 0,
            stopped: &mut stopped,
        };
        Self::add_values(column, positions, spread, with_null, distinct);
        stopped.map_or(Ok(()), Err)
    }

    /// Adds the values `column` holds at `positions` to `distinct`: every
    /// one when `spread`, else the first of each
    fn add_values(
        column: &super::column::ColumnData,
        positions: impl Iterator<Item = usize>,
        spread: bool,
        with_null: bool,
        distinct: &mut ValueSet,
    ) {
        if spread {
            for i in positions.filter(|&i| with_null || !column.is_null(i)) {
                distinct.insert(column.get_value(i));
            }
            return;
        }
        let (firsts, null) = column.first_of_each(positions);
        distinct.extend(firsts.into_iter().map(|i| column.get_value(i)));
        if let Some(i) = null.filter(|_| with_null) {
            distinct.insert(column.get_value(i));
        }
    }

    /// Adds the keys of `def`'s entry in the side file of `cs` that `shown`
    /// holds, or all, to `distinct`, NULL too when `with_null` and a shown row
    /// holds one; false, adding nothing, when the entry is not served or misses a non-null row
    fn side_distinct(
        cs: &super::manifest::ColdSegment,
        def: &SideIndexDef,
        shown: Option<&[u64]>,
        (phys, data_type, with_null): (usize, DataType, bool),
        distinct: &mut ValueSet,
        deadline: Deadline,
    ) -> Result<bool> {
        use super::secondary::{is_refused, READS};
        let mut stopped = None;
        let mut paid = |units: usize| match deadline.charge(DeadlineSite::StorageRead, units) {
            Ok(()) => true,
            Err(error) => {
                stopped = Some(error);
                false
            }
        };
        let Some(side) = cs.side_for(def, Capability::Range) else {
            return Ok(false);
        };
        let (Some(entry), Some(zone)) = (
            side.directory().entry(def.identity),
            cs.volume.meta.zone_maps.get(phys),
        ) else {
            return Ok(false);
        };
        // A NaN has no key
        if entry.n_positions + zone.null_count as u64 != cs.volume.meta.row_count as u64 {
            return Ok(false);
        }
        let reader = match side.reader(def.identity, 1) {
            Ok(reader) => reader,
            Err(error) if is_refused(&error) => {
                READS.count(&READS.refused, 1);
                return Ok(false);
            }
            Err(error) => return Err(side_error(error)),
        };
        let value: fn(i64) -> Value = match def.components.first().map(|c| c.domain) {
            Some(Domain::Integer) => Value::Integer,
            Some(Domain::Float) => |key| Value::Float(super::side_index::float_of_key(key)),
            Some(Domain::Timestamp) => super::writer::timestamp_value,
            _ => return Ok(false),
        };
        let null = match shown {
            None => {
                distinct.reserve(entry.n_keys as usize);
                reader
                    .each_key_page(|keys| {
                        let more = paid(keys.len());
                        if more {
                            distinct.extend(keys.iter().map(|&key| value(key)));
                        }
                        more
                    })
                    .map_err(side_error)?;
                zone.null_count > 0
            }
            Some(bits) => {
                let rows = shown_count(bits, cs.volume.meta.row_count);
                let shown = |p: u32| {
                    bits.get(p as usize >> 6)
                        .is_some_and(|w| w >> (p & 63) & 1 != 0)
                };
                distinct.reserve(rows.min(entry.n_keys) as usize);
                // A refusal comes before any key, so the scan still answers
                let keyed = match reader.each_shown_key(
                    shown,
                    |key| {
                        distinct.insert(value(key));
                    },
                    |positions| paid(positions as usize),
                ) {
                    Ok(keyed) => keyed,
                    Err(error) if is_refused(&error) => {
                        READS.count(&READS.refused, 1);
                        return Ok(false);
                    }
                    Err(error) => return Err(side_error(error)),
                };
                // Shown rows past the shown keyed positions hold NULL
                zone.null_count > 0 && rows > keyed
            }
        };
        if let Some(error) = stopped {
            return Err(error);
        }
        if with_null && null {
            distinct.insert(Value::null(data_type));
        }
        Ok(true)
    }

    /// The positions of `cs` the statement sees, as bits; None when it sees
    /// every row. Each tombstoned or hot id is located in the volume, or,
    /// when their searches would read more than one pass over the rows,
    /// each row's id is looked up
    fn shown_rows(
        &self,
        cs: &super::manifest::ColdSegment,
        tombstones: &KeyMap<i64, u64>,
        hot_skip: &KeySet<i64>,
        cut: &CommitCut,
        deadline: Deadline,
    ) -> Result<Option<Vec<u64>>> {
        let vol = &cs.volume;
        let rows = vol.meta.row_count;
        let hidden = tombstones.len() + hot_skip.len();
        if cs.visible.is_none() && hidden == 0 {
            return Ok(None);
        }
        let mut bits = match &cs.visible {
            Some(bits) => bits.to_vec(),
            None => vec![u64::MAX; rows.div_ceil(64)],
        };
        let mut cleared = false;
        let mut hide = |i: usize| {
            bits[i >> 6] &= !(1u64 << (i & 63));
            cleared = true;
        };
        let search_reads = (usize::BITS - rows.leading_zeros()) as usize;
        if hidden.saturating_mul(search_reads) <= rows {
            let mut unpaid = 0;
            for (&id, &seq) in tombstones.iter() {
                unpaid += 1;
                if unpaid == CHARGE_BEAT {
                    unpaid = 0;
                    deadline.charge(DeadlineSite::StorageRead, CHARGE_BEAT)?;
                }
                if let Some(i) = vol
                    .locate(id)
                    .filter(|_| self.is_tombstone_visible(seq, cut))
                {
                    hide(i);
                }
            }
            for &id in hot_skip.iter() {
                unpaid += 1;
                if unpaid == CHARGE_BEAT {
                    unpaid = 0;
                    deadline.charge(DeadlineSite::StorageRead, CHARGE_BEAT)?;
                }
                if let Some(i) = vol.locate(id) {
                    hide(i);
                }
            }
        } else {
            let row_ids = vol.row_ids()?;
            let mut ids = Vec::new();
            for start in (0..row_ids.len()).step_by(CHARGE_BEAT) {
                let end = (start + CHARGE_BEAT).min(row_ids.len());
                deadline.charge(DeadlineSite::StorageRead, end - start)?;
                row_ids.copy_into(start..end, &mut ids);
                for (at, &id) in (start..).zip(&ids) {
                    if hot_skip.contains(&id) || self.is_row_tombstoned(tombstones, id, cut) {
                        hide(at);
                    }
                }
            }
        }
        Ok((cs.visible.is_some() || cleared).then_some(bits))
    }

    /// Reload through the captured file owner even after segment retirement.
    fn load_volume_of_view(
        &self,
        view: &super::manifest::ColdSnapshot,
        seg_id: u64,
    ) -> Result<Option<Arc<super::writer::FrozenVolume>>> {
        self.load_captured(seg_id, view.file(seg_id))
    }

    /// Loads a captured segment's volume through the file it captured, so a
    /// segment the map has since dropped still loads
    fn load_captured(
        &self,
        seg_id: u64,
        file: Option<&Arc<super::writer::VolumeFile>>,
    ) -> Result<Option<Arc<super::writer::FrozenVolume>>> {
        match file {
            Some(handle) => self.segment_mgr.ensure_pinned_volume(seg_id, handle),
            None => self.segment_mgr.ensure_volume(seg_id),
        }
    }

    /// Groups of `index` in key order, up to `max_rows` rows and `max_bytes`
    /// of keys and ids. A group that does not fit is left out whole, so what
    /// comes back is a prefix of the index. None when the index is closed.
    fn capture_groups(
        index: &dyn Index,
        max_rows: usize,
        max_bytes: usize,
    ) -> Result<Option<CapturedGroups>> {
        let mut keys: Vec<Value> = Vec::new();
        let mut ids: Vec<i64> = Vec::new();
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        let mut bytes = 0usize;
        let mut full = false;
        let walked = index.for_each_group(&mut |key: &Value, row_ids: GroupIds<'_>| {
            // Sized before anything is copied: a group that does not fit
            // leaves the capture whole
            let cost = Self::capture_cost(key, row_ids.len());
            if ids.len() + row_ids.len() > max_rows || bytes + cost > max_bytes {
                full = true;
                return Ok(false);
            }
            let start = ids.len();
            for page in row_ids.pages() {
                ids.extend_from_slice(page);
            }
            ranges.push((start, ids.len()));
            keys.push(key.clone());
            bytes += cost;
            Ok(true)
        });
        match walked {
            Some(Ok(())) => {}
            Some(Err(e)) => return Err(e),
            None => return Ok(None),
        }
        let mut capture = CapturedGroups::new(keys, ids, ranges);
        if !full {
            capture.mark_complete();
        }
        Ok(Some(capture))
    }

    /// What a group costs the capture: its key, and eight bytes per row id.
    fn capture_cost(key: &Value, rows: usize) -> usize {
        let key_bytes = match key {
            Value::Text(text) => text.len(),
            _ => std::mem::size_of::<Value>(),
        };
        key_bytes + rows * std::mem::size_of::<i64>()
    }

    /// Get the transaction ID for per-txn tombstone tracking.
    fn txn_id(&self) -> i64 {
        self.hot.txn_id()
    }

    /// The commits a read's tombstones count by, taken before it reads the
    /// hot store: a commit completing in between shows its rows hot, so the
    /// read sees the row in one layer. A snapshot counts the commits its hot
    /// versions are read by, those complete as it began; a view decides alone
    fn read_cut(&self) -> CommitCut {
        match &self.snapshot {
            Some(cut) => cut.clone(),
            None if self.view.is_some() => CommitCut::every(),
            None => self.hot.commit_cut(),
        }
    }

    /// Whether a tombstone hides its sealed row from this handle: its
    /// commit is one `cut` counts, and one the statement view sees.
    /// Under a snapshot the cut counts the commits at or below it, so the
    /// original cold row stays visible to an older snapshot.
    #[inline]
    fn is_tombstone_visible(&self, commit_seq: u64, cut: &CommitCut) -> bool {
        self.sees_commit(commit_seq as i64, cut)
    }

    /// Whether this handle's reads at `cut` see the commit `commit_seq`:
    /// one `cut` counts and the statement view sees
    #[inline]
    fn sees_commit(&self, commit_seq: i64, cut: &CommitCut) -> bool {
        cut.sees(commit_seq)
            && self
                .view
                .as_ref()
                .is_none_or(|view| view.sees_commit(commit_seq))
    }

    /// Whether this handle's reads at `cut` see the rows of `cs`: none of a
    /// volume whose publishing commit they do not see
    #[inline]
    fn shows_volume(&self, cs: &super::manifest::ColdSegment, cut: &CommitCut) -> bool {
        cs.born.is_none_or(|seq| self.sees_commit(seq, cut))
    }

    /// `volumes` without those this handle's reads at `cut` do not see
    fn born_volumes(
        &self,
        volumes: Arc<Vec<(u64, super::manifest::ColdSegment)>>,
        cut: &CommitCut,
    ) -> Arc<Vec<(u64, super::manifest::ColdSegment)>> {
        if !self.segment_mgr.has_unborn()
            || volumes.iter().all(|(_, cs)| self.shows_volume(cs, cut))
        {
            return volumes;
        }
        Arc::new(
            volumes
                .iter()
                .filter(|(_, cs)| self.shows_volume(cs, cut))
                .cloned()
                .collect(),
        )
    }

    /// `born_volumes` at the cut this handle's reads count by now
    fn newest_born(
        &self,
        volumes: Arc<Vec<(u64, super::manifest::ColdSegment)>>,
    ) -> Arc<Vec<(u64, super::manifest::ColdSegment)>> {
        if !self.segment_mgr.has_unborn() {
            return volumes;
        }
        self.born_volumes(volumes, &self.read_cut())
    }

    /// The cold snapshot of the volumes this handle's reads at `cut` see
    fn born_snapshot(&self, cut: &CommitCut) -> super::manifest::ColdSnapshot {
        let mut view = self.segment_mgr.cold_snapshot();
        self.retain_born(&mut view.seg_ids, &view.segs, cut);
        view
    }

    /// Drops from `seg_ids` the volumes of `segs` this handle's reads at
    /// `cut` do not see
    fn retain_born(
        &self,
        seg_ids: &mut smallvec::SmallVec<[u64; 4]>,
        segs: &KeyMap<u64, super::manifest::ColdSegment>,
        cut: &CommitCut,
    ) {
        if self.segment_mgr.has_unborn() {
            seg_ids.retain(|id| segs.get(id).is_none_or(|cs| self.shows_volume(cs, cut)));
        }
    }

    /// Check if a row_id is tombstoned and visible to this snapshot.
    #[inline]
    fn is_row_tombstoned(
        &self,
        tombstones: &KeyMap<i64, u64>,
        row_id: i64,
        cut: &CommitCut,
    ) -> bool {
        tombstones
            .get(&row_id)
            .is_some_and(|&seq| self.is_tombstone_visible(seq, cut))
    }

    /// Whether this handle shows the sealed row at position `i` of `cs`,
    /// row `row_id`: live in its volume, not tombstoned for its reads at
    /// `cut`, and not left to a hot copy or a pending delete in `hot_skip`
    #[inline(always)]
    fn shows_cold_row(
        &self,
        cs: &super::manifest::ColdSegment,
        i: usize,
        row_id: i64,
        tombstones: &KeyMap<i64, u64>,
        hot_skip: &KeySet<i64>,
        cut: &CommitCut,
    ) -> bool {
        self.cold_row_live(cs, i, row_id, tombstones, cut) && !hot_skip.contains(&row_id)
    }

    /// Whether the sealed row at position `i` of `cs` is live in its volume
    /// and not tombstoned for this handle's reads at `cut`
    #[inline(always)]
    fn cold_row_live(
        &self,
        cs: &super::manifest::ColdSegment,
        i: usize,
        row_id: i64,
        tombstones: &KeyMap<i64, u64>,
        cut: &CommitCut,
    ) -> bool {
        cs.is_visible(i) && !self.is_row_tombstoned(tombstones, row_id, cut)
    }

    /// [`Self::shows_cold_row`] with the hot store's part asked as `decides`
    /// answers it
    fn shows_cold_row_by(
        &self,
        cs: &super::manifest::ColdSegment,
        (i, row_id): (usize, i64),
        tombstones: &KeyMap<i64, u64>,
        decides: &HotDecides,
        cut: &CommitCut,
    ) -> Result<bool> {
        Ok(match decides {
            HotDecides::Gathered(hot_skip) => {
                self.shows_cold_row(cs, i, row_id, tombstones, hot_skip, cut)
            }
            HotDecides::ByRow(deadline) => {
                self.cold_row_live(cs, i, row_id, tombstones, cut)
                    && !self.hot_decides_row(row_id, *deadline)?
                    && !self
                        .segment_mgr
                        .is_pending_tombstone(self.pending(), row_id)
            }
        })
    }

    /// Whether a hot version decides the sealed row `row_id` for a write
    /// through this handle. Under a snapshot only one it sees does, as for
    /// its reads: a row committed since it began stays sealed for it, so
    /// the claim meets the change as a write conflict. `deadline` is
    /// charged the versions that ask passes
    fn hot_decides_row(&self, row_id: i64, deadline: Deadline) -> Result<bool> {
        if self.snapshot.is_some() {
            return self.hot.has_visible_row(row_id, deadline);
        }
        self.hot.has_decided_row(row_id)
    }

    /// The volumes of `volumes` a walk has not walked whole yet that `asks`
    /// reach, each loaded with the rows its reach names, a cold one through
    /// `snap`'s captured owner; `deadline` is checked before each volume
    fn walk_reaches<'v>(
        &self,
        snap: &super::manifest::StatementSnapshot,
        volumes: &'v [(u64, super::manifest::ColdSegment)],
        seen: &KeySet<u64>,
        asks: &ReachAsks<'_>,
        deadline: Deadline,
    ) -> Result<Vec<WalkVolume<'v>>> {
        let mut reaches = Vec::new();
        for (seg_id, cs) in volumes {
            deadline.check()?;
            if seen.contains(seg_id) {
                continue;
            }
            let Some(reach) = self.volume_reach(cs, asks)? else {
                continue;
            };
            let vol = snap.volume(&self.segment_mgr, *seg_id, cs)?;
            if let Some(range) = Self::reach_range(cs, &vol, (&reach, false), asks)? {
                let seg_id = *seg_id;
                reaches.push(WalkVolume {
                    seg_id,
                    cs,
                    vol,
                    reach,
                    range,
                });
            }
        }
        Ok(reaches)
    }

    /// The side walk `reached` names, opened, with `left`, the rows the
    /// volumes not walked yet name, taken past it. A refused reader leaves
    /// its range to walk instead, so a walk asking row by row decides again
    /// over that range and the volumes after it
    fn open_walk(
        &self,
        reached: &WalkVolume<'_>,
        left: &mut usize,
        decides: &mut HotDecides,
    ) -> Result<Option<super::secondary::SideWalk>> {
        *left = left.saturating_sub(reached.candidates());
        let Some(plan) = reached.reach.walk.as_deref() else {
            return Ok(None);
        };
        let walk = start_walk(plan)?;
        if walk.is_none()
            && let HotDecides::ByRow(deadline) = *decides
        {
            *decides = self.hot_decides(*left + (reached.range.1 - reached.range.0), deadline)?;
        }
        Ok(walk)
    }

    /// How a walk naming about `candidates` sealed rows learns which of them
    /// the hot store decides: each asked as a walk by ids asks it, when they
    /// are few beside the hot rows, else every hot id gathered once; under a
    /// snapshot, as [`Self::hot_decides_row`] asks, those it sees, or each
    /// asked when the hot store cannot gather them
    fn hot_decides(&self, candidates: usize, deadline: Deadline) -> Result<HotDecides> {
        if candidates.saturating_mul(HOT_BY_ROW_SHARE) < self.hot.row_count_hint() {
            return Ok(HotDecides::ByRow(deadline));
        }
        let mut hot_skip: KeySet<i64> =
            KeySet::with_capacity_and_hasher(10_000, Default::default());
        if self.snapshot.is_some() {
            if !self
                .hot
                .collect_seen_row_ids_into(&mut hot_skip, deadline)?
            {
                return Ok(HotDecides::ByRow(deadline));
            }
        } else {
            self.hot.collect_hot_row_ids_into(&mut hot_skip);
        }
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::hot_ids_gathered_for_write();
        self.segment_mgr
            .insert_pending_tombstones_into(self.pending(), &mut hot_skip);
        Ok(HotDecides::Gathered(hot_skip))
    }

    /// One round of `get_active_row_ids` across seals: the ids this handle
    /// shows, hot and sealed; `TIMED` charges `deadline` a run of sealed
    /// rows at a time
    #[inline(always)]
    fn active_ids_round<const TIMED: bool>(
        &self,
        generation: u64,
        deadline: Deadline,
    ) -> Result<Option<Vec<i64>>> {
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::test_failpoints::merged_read_began();
        let cut = self.read_cut();
        let hot_ids = self.hot.get_active_row_ids(deadline)?;

        if !self.segment_mgr.has_segments() {
            return Ok(Some(hot_ids));
        }

        // Build hot_skip from hot row_ids + pending tombstones.
        // Committed tombstones are kept as a shared Arc (no clone).
        let volumes = self.born_volumes(self.segment_mgr.get_volumes_newest_first()?, &cut);
        let tombstones_arc = self.segment_mgr.tombstone_set_arc();
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::test_failpoints::merged_read_collected();
        if self.seal_moved(generation) {
            return Ok(None);
        }
        let mut hot_skip: KeySet<i64> =
            KeySet::with_capacity_and_hasher(10_000, Default::default());
        for id in &hot_ids {
            hot_skip.insert(*id);
        }
        self.segment_mgr
            .insert_pending_tombstones_into(self.pending(), &mut hot_skip);

        let mut ids = Vec::new();
        for (_, cs) in volumes.iter() {
            let vol = &cs.volume;
            if TIMED {
                let row_ids = vol.row_ids()?;
                for start in (0..row_ids.len()).step_by(CHARGE_BEAT) {
                    let end = (start + CHARGE_BEAT).min(row_ids.len());
                    deadline.charge(DeadlineSite::StorageRead, end - start)?;
                    for (i, id) in (start..).zip(row_ids.iter_range(start..end)) {
                        if self.shows_cold_row(cs, i, id, &tombstones_arc, &hot_skip, &cut) {
                            ids.push(id);
                        }
                    }
                }
            } else {
                for (i, id) in vol.row_ids()?.iter().enumerate() {
                    if self.shows_cold_row(cs, i, id, &tombstones_arc, &hot_skip, &cut) {
                        ids.push(id);
                    }
                }
            }
        }
        ids.extend(hot_ids);
        Ok(Some(ids))
    }

    /// [`Self::active_ids_round`] charged, compiled apart so the untimed
    /// loop holds no charge
    #[inline(never)]
    fn active_ids_round_timed(
        &self,
        generation: u64,
        deadline: Deadline,
    ) -> Result<Option<Vec<i64>>> {
        self.active_ids_round::<true>(generation, deadline)
    }

    /// Adds to `result` the rows of the sealed `volume` this handle shows
    /// whose column `col_idx`, `default` where the volume lacks it, holds
    /// `value`; `TIMED` charges `deadline` a run of rows at a time, those
    /// looked at for the first shown one included
    #[inline(always)]
    fn partition_rows_of<const TIMED: bool>(
        &self,
        (seg_id, cs): &(u64, super::manifest::ColdSegment),
        (col_idx, partition_value, default_val): (usize, &Value, &Value),
        (tombstones, hot_skip, cut): (&KeyMap<i64, u64>, &KeySet<i64>, &CommitCut),
        result: &mut RowVec,
        deadline: Deadline,
    ) -> Result<()> {
        let wants_null = partition_value.is_null();
        let vol = &cs.volume;
        let mapping = &cs.mapping;
        // Resolve partition column through mapping (handles DROP COLUMN ordinal shifts)
        let phys_col = if col_idx < mapping.sources.len() {
            match &mapping.sources[col_idx] {
                super::writer::ColSource::Volume(idx) => Some(*idx),
                super::writer::ColSource::Default(_) => None,
            }
        } else {
            None
        };
        // Skip volume if missing column and default doesn't match target
        if phys_col.is_none() && default_val != partition_value {
            return Ok(());
        }
        // Zone-map prune on partition column (metadata, works for cold)
        if let Some(zone) = phys_col.and_then(|pc| vol.meta.zone_maps.get(pc)) {
            let may_hold = if wants_null {
                zone.null_count > 0
            } else {
                zone.may_contain_eq(
                    partition_value,
                    phys_col.and_then(|pc| vol.meta.nan_count(pc)) != Some(0),
                )
            };
            if !may_hold {
                return Ok(());
            }
        }
        let row_ids = vol.row_ids()?;
        let shown = |i: usize| {
            cs.is_visible(i)
                && !self.is_row_tombstoned(tombstones, row_ids.at(i), cut)
                && !hot_skip.contains(&row_ids.at(i))
        };
        let rows = vol.meta.row_count;
        let first = if TIMED {
            let mut first = None;
            for from in (0..rows).step_by(CHARGE_BEAT) {
                let to = (from + CHARGE_BEAT).min(rows);
                deadline.charge(DeadlineSite::StorageRead, to - from)?;
                first = (from..to).find(|&i| shown(i));
                if first.is_some() {
                    break;
                }
            }
            first
        } else {
            (0..rows).find(|&i| shown(i))
        };
        let Some(start) = first else {
            return Ok(());
        };
        // Load cold volume on demand after pruning, through the file
        // the view captured
        let loaded;
        let vol: &Arc<FrozenVolume> = if vol.is_cold() {
            loaded = match self.load_captured(*seg_id, cs.file.as_ref())? {
                Some(v) => v,
                None => return Ok(()),
            };
            &loaded
        } else {
            vol.mark_accessed();
            vol
        };

        let column = phys_col.map(|pc| vol.columns.get(pc)).transpose()?;
        let mut reader = super::writer::RowReader::new(Arc::clone(vol));
        let mut unpaid = 0usize;
        for (i, rid) in row_ids.iter().enumerate().skip(start) {
            if TIMED {
                unpaid += 1;
                if unpaid == CHARGE_BEAT {
                    unpaid = 0;
                    deadline.charge(DeadlineSite::StorageRead, CHARGE_BEAT)?;
                }
            }
            if !cs.is_visible(i) {
                continue;
            }
            if self.is_row_tombstoned(tombstones, rid, cut) || hot_skip.contains(&rid) {
                continue;
            }
            let matches = if let Some(col) = column {
                if col.is_null(i) {
                    wants_null
                } else {
                    &col.get_value(i) == partition_value
                }
            } else {
                // Missing column → all rows have default, already checked match above
                true
            };
            if matches {
                let row = reader.row(i, mapping)?;
                result.push((rid, row));
            }
        }
        if TIMED {
            deadline.charge(DeadlineSite::StorageRead, unpaid)?;
        }
        Ok(())
    }

    /// One round of `get_rows_for_partition_value` across seals: the rows,
    /// hot and sealed, whose column `partition.0` holds `partition.1`;
    /// `TIMED` charges `deadline` a run of rows at a time
    #[inline(always)]
    fn partition_round<const TIMED: bool>(
        &self,
        generation: u64,
        (column_name, partition_value): (&str, &Value),
        deadline: Deadline,
    ) -> Result<Option<Option<RowVec>>> {
        let cut = self.read_cut();
        if !self.segment_mgr.has_segments() {
            let hot =
                self.hot
                    .get_rows_for_partition_value(column_name, partition_value, deadline)?;
            return Ok((!self.seal_moved(generation)).then_some(hot));
        }

        if self.segment_mgr.seal_overlap() > 0 {
            return Ok(Some(None));
        }

        let schema = self.hot.schema();
        let col_idx = match schema.column_index_map().get(&column_name.to_lowercase()) {
            Some(&idx) => idx,
            None => return Ok(Some(None)),
        };

        // Get hot rows for this partition value; a hot side that cannot
        // answer, with local writes among others, leaves it to the scan
        let Some(mut result) =
            self.hot
                .get_rows_for_partition_value(column_name, partition_value, deadline)?
        else {
            return Ok(Some(None));
        };

        // Build hot_skip: hot row_ids + tombstones + pending tombstones
        // Lazy: prune by zone maps on the partition column before loading cold volumes.
        let mut hot_skip: KeySet<i64> =
            KeySet::with_capacity_and_hasher(10_000, Default::default());
        let (tombstones_arc, volumes) = self.cold_view(&mut hot_skip, true)?;
        if self.seal_moved(generation) {
            return Ok(None);
        }

        let default_val = self.column_default(col_idx);
        let key = (col_idx, partition_value, &default_val);
        let skip = (&*tombstones_arc, &hot_skip, &cut);
        for volume in volumes.iter() {
            self.partition_rows_of::<TIMED>(volume, key, skip, &mut result, deadline)?;
        }

        self.check_cold()?;
        Ok(Some(Some(result)))
    }

    /// [`Self::partition_round`] charged, compiled apart so the untimed
    /// loop holds no charge
    #[inline(never)]
    fn partition_round_timed(
        &self,
        generation: u64,
        partition: (&str, &Value),
        deadline: Deadline,
    ) -> Result<Option<Option<RowVec>>> {
        self.partition_round::<true>(generation, partition, deadline)
    }

    /// Whether `cs` shows any of its rows, read a row group at a time
    fn shows_any_row(
        &self,
        cs: &super::manifest::ColdSegment,
        row_ids: &RowIds,
        tombstones: &KeyMap<i64, u64>,
        hot_skip: &KeySet<i64>,
        cut: &CommitCut,
        deadline: Deadline,
    ) -> Result<bool> {
        for mut rows in row_groups(0..cs.volume.meta.row_count) {
            deadline.charge(DeadlineSite::StorageAggregate, rows.len())?;
            if rows.any(|i| self.shows_cold_row(cs, i, row_ids.at(i), tombstones, hot_skip, cut)) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Get the schema default for a column, or typed NULL if no default.
    #[inline]
    fn column_default(&self, col_idx: usize) -> Value {
        Self::schema_column_default(self.hot.schema(), col_idx)
    }

    fn schema_column_default(schema: &Schema, col_idx: usize) -> Value {
        if col_idx < schema.columns.len() {
            crate::storage::mvcc::table::absent_cell(&schema.columns[col_idx])
        } else {
            Value::Null(crate::core::DataType::Null)
        }
    }

    /// Get the number of frozen segments.
    #[cfg(test)]
    pub fn segment_count(&self) -> usize {
        self.segment_mgr.segment_count()
    }

    /// Get the segment manager.
    pub fn segment_manager(&self) -> &Arc<SegmentManager> {
        &self.segment_mgr
    }

    /// The keys of the sealed rows a unique index takes in, each with its
    /// row; two rows holding the same key refuse the index. Read with
    /// commits running and the volumes held by the DDL guard: a commit can
    /// only take a row out of these since, by a tombstone or a hot version.
    /// None when a column is not found
    fn sealed_unique_keys(&self, index_name: &str, columns: &[&str]) -> Result<Option<SealedKeys>> {
        let schema = self.hot.schema();
        let col_indices: Vec<usize> = columns
            .iter()
            .filter_map(|c| {
                schema
                    .columns
                    .iter()
                    .position(|sc| sc.name_lower == c.to_lowercase())
            })
            .collect();
        if col_indices.len() != columns.len() {
            return Ok(None);
        }

        // An index build leaves out every row a published tombstone names,
        // whatever this handle's snapshot: the index holds the newest rows
        let volumes = self.segment_mgr.get_volumes_newest_first()?;
        let ts = self.segment_mgr.tombstone_set_arc();
        let mut seen_values: ahash::AHashMap<Vec<Value>, i64> = ahash::AHashMap::new();

        // Rows a committed hot version shadows. Pending versions do not
        // count, the building transaction's own or one another published
        // before its commit: the index stands whether they commit or roll
        // back, and a rollback brings the sealed row back
        let mut hot_skip: KeySet<i64> =
            KeySet::with_capacity_and_hasher(10_000, Default::default());
        self.hot.collect_committed_row_ids_into(&mut hot_skip);

        for (_, cs) in volumes.iter() {
            let vol = &cs.volume;
            // Use column mapping to translate schema indices to physical volume indices.
            // After DROP COLUMN + ADD COLUMN, schema positions may not match volume layout.
            let mapping = &cs.mapping;
            let row_ids = vol.row_ids()?;
            let Some(start) = (0..vol.meta.row_count).find(|&i| {
                cs.is_visible(i)
                    && !ts.contains_key(&row_ids.at(i))
                    && !hot_skip.contains(&row_ids.at(i))
            }) else {
                continue;
            };
            let physical_columns = col_indices.iter().map(|&ci| match mapping.sources.get(ci) {
                Some(super::writer::ColSource::Volume(phys)) => vol.columns.get(*phys).map(Some),
                _ => Ok(None),
            }).collect::<std::io::Result<smallvec::SmallVec<[Option<&super::column::ColumnData>; 4]>>>()?;
            for (i, rid) in row_ids.iter().enumerate().skip(start) {
                if !cs.is_visible(i) {
                    continue;
                }
                if ts.contains_key(&rid) {
                    continue;
                }
                // Skip rows shadowed by hot buffer or pending transaction changes
                if hot_skip.contains(&rid) {
                    continue;
                }
                let values: Vec<Value> = col_indices
                    .iter()
                    .zip(&physical_columns)
                    .map(|(&ci, col)| {
                        use super::writer::ColSource;
                        if let Some(col) = col {
                            col.get_value(i)
                        } else if let Some(ColSource::Default(v)) = mapping.sources.get(ci) {
                            v.clone()
                        } else {
                            self.column_default(ci)
                        }
                    })
                    .collect();
                if values.iter().any(|v| v.is_null()) {
                    continue;
                }
                if let Some(&existing_rid) = seen_values.get(&values) {
                    return Err(crate::core::Error::UniqueConstraint {
                        index: index_name.to_string(),
                        column: columns.join(", "),
                        value: values.into(),
                        row_id: existing_rid,
                    });
                }
                seen_values.insert(values, rid);
            }
        }
        Ok(Some(seen_values))
    }

    /// Refuses a unique index whose rows `hot`, as the hot store filled it
    /// with commits held off, hold a key of `sealed`: a sealed row counts
    /// while no published tombstone or hot version (its own row's among
    /// them) stands for it now
    fn judge_hot_against_sealed(
        &self,
        index_name: &str,
        columns: &[&str],
        sealed: &SealedKeys,
        hot: &[(i64, Vec<Value>)],
    ) -> Result<()> {
        if hot.is_empty() || sealed.is_empty() {
            return Ok(());
        }
        let ts = self.segment_mgr.tombstone_set_arc();
        // Gathered at the first hot key a sealed row holds
        let mut shadowed: Option<KeySet<i64>> = None;
        for (_, key) in hot {
            if key.iter().any(Value::is_null) {
                continue;
            }
            let Some(&holder) = sealed.get(key) else {
                continue;
            };
            let shadowed = shadowed.get_or_insert_with(|| {
                let mut ids = KeySet::default();
                self.hot.collect_hot_row_ids_into(&mut ids);
                ids
            });
            if !ts.contains_key(&holder) && !shadowed.contains(&holder) {
                return Err(crate::core::Error::UniqueConstraint {
                    index: index_name.to_string(),
                    column: columns.join(", "),
                    value: key.clone().into(),
                    row_id: holder,
                });
            }
        }
        Ok(())
    }

    /// The engine's DDL guard for an index build, so the volumes stay as
    /// the build reads them: a write conflict when it is held elsewhere for
    /// 2 s, and the schema error when a column changed since this handle
    /// read its schema
    fn hold_volumes(&self) -> Result<Option<parking_lot::ReentrantMutexGuard<'_, ()>>> {
        let held = (self.segment_mgr)
            .hold_volumes(std::time::Duration::from_secs(2))
            .map_err(|()| {
                crate::core::Error::write_conflict(
                    self.name(),
                    None,
                    None,
                    "another change held the database while an index waited for it",
                )
            })?;
        self.segment_mgr
            .check_schema_generation(self.schema_generation)?;
        Ok(held)
    }

    /// Builds an index, the volumes held: the hot store fills it with
    /// commits held off and adds the sealed rows to an HNSW index before
    /// adding it. A unique one is judged: the sealed rows' keys are read
    /// with commits running, then the hot rows are judged against them
    fn create_judged(
        &self,
        name: &str,
        columns: &[&str],
        is_unique: bool,
        create: impl FnOnce(&mut IndexJudge<'_>) -> Result<()>,
    ) -> Result<()> {
        if !self.segment_mgr.has_segments() {
            return create(&mut IndexJudge::new(&mut |_| Ok(()), false));
        }
        let sealed = match is_unique {
            true => self.sealed_unique_keys(name, columns)?,
            false => None,
        };
        #[cfg(feature = "test-failpoints")]
        if is_unique {
            crate::test_failpoints::index_sealed_keys_read();
        }
        let mut check = |hot: &[(i64, Vec<Value>)]| match &sealed {
            Some(sealed) => self.judge_hot_against_sealed(name, columns, sealed, hot),
            None => Ok(()),
        };
        let mut fill = |index: &dyn Index| self.fill_hnsw_from_sealed(index);
        create(&mut IndexJudge::new(&mut check, is_unique).filling(&mut fill))
    }

    /// Adds the sealed rows to an HNSW index the hot store filled, with
    /// commits held off: every row as it stands now, so none a published
    /// tombstone or a hot version replaced. The building transaction's own
    /// pending deletes leave the rows in, as a rollback brings them back.
    /// Errors propagate, so a unique HNSW index refuses a sealed duplicate
    fn fill_hnsw_from_sealed(&self, index: &dyn Index) -> Result<()> {
        if index.index_type() != IndexType::Hnsw {
            return Ok(());
        }
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::index_sealed_fill();
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::test_failpoints::index_filled_from_cold();
        let schema = self.hot.schema();
        let col_indices: Vec<usize> = index
            .column_names()
            .iter()
            .filter_map(|c| {
                schema
                    .columns
                    .iter()
                    .position(|sc| sc.name_lower == c.to_lowercase())
            })
            .collect();
        if col_indices.is_empty() {
            return Ok(());
        }
        let volumes = self.segment_mgr.get_volumes_newest_first()?;
        let ts = self.segment_mgr.tombstone_set_arc();
        let mut hot_ids: KeySet<i64> = KeySet::with_capacity_and_hasher(10_000, Default::default());
        self.hot.collect_hot_row_ids_into(&mut hot_ids);
        let replaced = |rid: i64| ts.contains_key(&rid) || hot_ids.contains(&rid);
        for (_, cs) in volumes.iter() {
            let vol = &cs.volume;
            // Use column mapping to translate schema indices to physical volume indices.
            let mapping = &cs.mapping;
            let row_ids = vol.row_ids()?;
            let Some(start) =
                (0..vol.meta.row_count).find(|&i| cs.is_visible(i) && !replaced(row_ids.at(i)))
            else {
                continue;
            };
            let physical_columns = col_indices.iter().map(|&ci| match mapping.sources.get(ci) {
                Some(super::writer::ColSource::Volume(phys)) => vol.columns.get(*phys).map(Some),
                _ => Ok(None),
            }).collect::<std::io::Result<smallvec::SmallVec<[Option<&super::column::ColumnData>; 4]>>>()?;
            for (i, rid) in row_ids.iter().enumerate().skip(start) {
                if !cs.is_visible(i) || replaced(rid) {
                    continue;
                }
                let values: Vec<Value> = col_indices
                    .iter()
                    .zip(&physical_columns)
                    .map(|(&ci, col)| {
                        use super::writer::ColSource;
                        if let Some(col) = col {
                            col.get_value(i)
                        } else if let Some(ColSource::Default(v)) = mapping.sources.get(ci) {
                            v.clone()
                        } else {
                            self.column_default(ci)
                        }
                    })
                    .collect();
                if !values.iter().any(|v| v.is_null()) {
                    index.add(&values, rid, rid)?;
                }
            }
        }
        Ok(())
    }

    /// Get a fast approximate row count across all segments.
    /// Does NOT deduplicate overlapping row_ids. Use for hints only.
    fn segment_row_count_hint(&self) -> usize {
        self.segment_mgr.total_row_count()
    }

    /// Find the first visible cold row matching a set of equality predicates.
    ///
    /// This is used by both unique constraint checks and ON CONFLICT probing so
    /// volume-backed upserts can find the conflicting cold row_id directly.
    /// Delegates to SegmentManager which handles tombstone filtering internally.
    fn find_segment_row_id_by_values(
        &self,
        col_indices: &[usize],
        values: &[&Value],
    ) -> Result<Option<i64>> {
        let snapshot = self.segment_mgr.cold_snapshot();
        Self::find_segment_row_id_by_values_with_snapshot(
            &*self.hot,
            &self.segment_mgr,
            self.cut,
            &snapshot,
            None,
            col_indices,
            values,
        )
    }

    /// The visible cold row holding `values`, read with `hot` and the
    /// transaction's pending tombstones at `cut`
    fn find_segment_row_id_by_values_with_snapshot(
        hot: &dyn Table,
        segment_mgr: &SegmentManager,
        cut: i64,
        snapshot: &super::manifest::ColdSnapshot,
        loads: Option<&super::manifest::ColdLoads>,
        col_indices: &[usize],
        values: &[&Value],
    ) -> Result<Option<i64>> {
        if col_indices.is_empty() || col_indices.len() != values.len() {
            return Ok(None);
        }

        let defaults: smallvec::SmallVec<[Value; 4]> = col_indices
            .iter()
            .map(|&ci| Self::schema_column_default(hot.schema(), ci))
            .collect();
        let rid = match segment_mgr.find_key_holder_with_snapshot(
            snapshot,
            loads,
            col_indices,
            values,
            &defaults,
            &|seq| hot.committing_at(seq).is_some(),
        )? {
            Some(rid) => rid,
            None => return Ok(None),
        };
        // A row a commit not yet visible deleted holds the key until it is:
        // its writer is the key's holder
        if let Some(&seq) = snapshot.ts.get(&rid) {
            return match hot.committing_at(seq) {
                Some(writer) => Err(crate::storage::traits::table::cold_holder_conflict(
                    hot.name(),
                    rid,
                    writer,
                )),
                // Visible since: the key is free
                None => Ok(None),
            };
        }

        let pending = Pending {
            txn_id: hot.txn_id(),
            cut,
        };
        let deleted = || segment_mgr.is_pending_tombstone(pending, rid);
        Ok((hot.cold_row_holds(rid, col_indices, values, &deleted)).then_some(rid))
    }

    /// Check PK and UNIQUE constraints against segment data before INSERT.
    ///
    /// Uses zone maps, bloom filters, dictionary pre-filters, and binary search
    /// on sorted columns for fast rejection. No index population needed.
    /// Check cold unique constraints for UPDATE, excluding the row being updated.
    /// See [`super::manifest::SegmentManager::settled_seal_generation`]
    fn settled_generation(mgr: &super::manifest::SegmentManager) -> u64 {
        mgr.settled_seal_generation()
    }

    /// The generation and the volumes of a settled state, read together
    /// under the fence
    fn settled_state(mgr: &super::manifest::SegmentManager) -> (u64, smallvec::SmallVec<[u64; 4]>) {
        let _fence = mgr.acquire_seal_read();
        (mgr.seal_generation(), mgr.cold_snapshot().seg_ids)
    }

    /// Refuses an insert through a handle whose schema the volumes moved past,
    /// before any row of it is judged
    fn check_insert_schema(&self) -> Result<()> {
        if self.segment_mgr.has_segments()
            && !self
                .segment_mgr
                .schema_generation_is(self.schema_generation)
        {
            return Err(self.segment_mgr.schema_changed());
        }
        Ok(())
    }

    /// Inserts `row` in the hot store's order: admitted with its id taken,
    /// its keys then checked in the volumes and the hot rows, then written.
    /// `kept` is given the row as stored
    fn insert_in_order(&mut self, row: Row, kept: &mut dyn FnMut(&Row)) -> Result<i64> {
        self.check_insert_schema()?;
        let key_at = self.hot.schema().pk_column_index();
        let generated = key_at.is_some_and(|at| row.get(at).is_some_and(Value::is_null));
        let Self {
            hot,
            segment_mgr,
            schema_generation,
            cut,
            snapshot: read,
            ..
        } = self;
        let (mgr, schema_generation, cut) = (&**segment_mgr, *schema_generation, *cut);
        let read = read.as_ref();
        // A volume published after this may hold the id the admission takes
        let admitted_at = mgr.seal_generation();
        // The fence, then the snapshot it lets go after, held until the write
        let mut held = None;
        let mut check = |hot: &dyn Table, row: &Row, new_key: NewKey<'_>| {
            let key_unread = (generated || key_at.is_none()) && mgr.has_segments();
            let unique_at = key_unread.then(|| hot.unique_generation()).flatten();
            let unkeyed = unique_at.is_some() && Self::no_unique_key(hot, row)?;
            #[cfg(feature = "test-failpoints")]
            if unkeyed {
                crate::test_failpoints::insert_row_classified();
            }
            // Still so under the fence when no volume and no unique index came since
            let unchanged =
                || mgr.seal_generation() == admitted_at && hot.unique_generation() == unique_at;
            let (read, seal_guard, _) = Self::fence_after_cold_check(
                mgr,
                schema_generation,
                unkeyed.then_some(unchanged),
                |snapshot, loads, generation| {
                    let unsealed_since = generated && generation == admitted_at;
                    Self::check_segment_constraints_with_snapshot(
                        (hot, new_key),
                        mgr,
                        (cut, read),
                        snapshot,
                        loads,
                        row,
                        unsealed_since,
                    )
                },
            )?;
            held = Some((seal_guard, read));
            Ok(())
        };
        let row_id = hot.insert_checked(row, &mut InsertCheck::new(&mut check, kept))?;
        // Checked at this generation, trivially when no volume exists yet
        mgr.record_txn_seal_generation(hot.txn_id());
        Ok(row_id)
    }

    /// Whether every unique index besides the key has a NULL of `row`, so no
    /// volume holds a row it conflicts with
    fn no_unique_key(hot: &dyn Table, row: &Row) -> Result<bool> {
        if !row.iter().any(Value::is_null) {
            return Ok(!hot.has_unique_non_pk_indexes());
        }
        let mut none = true;
        hot.for_each_unique_non_pk_index(&mut |index| {
            none &= (index.column_ids().iter())
                .any(|&id| row.get(id as usize).is_none_or(Value::is_null));
            Ok(())
        })?;
        Ok(none)
    }

    /// Runs `check` outside the fence on a cold snapshot at a settled
    /// generation, which it is given, its volumes loaded through the
    /// snapshot's owners. Under the fence the schema is checked first, then
    /// the generation; the check's result stands when it is the same. The
    /// snapshot comes back to be let go after the fence; three rounds that
    /// move are a conflict. `idle` tells, under the fence, that the check
    /// would read nothing
    fn fence_after_cold_check<'m, T>(
        mgr: &'m super::manifest::SegmentManager,
        schema_generation: u64,
        idle: Option<impl FnOnce() -> bool>,
        mut check: impl FnMut(
            &super::manifest::ColdSnapshot,
            &super::manifest::ColdLoads,
            u64,
        ) -> Result<T>,
    ) -> Result<(
        Option<super::manifest::ColdSnapshot>,
        super::manifest::SealRead<'m>,
        Option<T>,
    )> {
        if !mgr.has_segments() || idle.is_some() {
            let guard = mgr.acquire_seal_read();
            if !mgr.has_segments() {
                return Ok((None, guard, None));
            }
            if idle.is_some_and(|idle| idle()) && mgr.schema_generation_is(schema_generation) {
                return Ok((None, guard, None));
            }
            drop(guard);
        }
        for _ in 0..COLD_READ_RETRIES {
            let generation = Self::settled_generation(mgr);
            let snapshot = mgr.cold_snapshot();
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::insert_cold_snapshot_taken();
            let loads = super::manifest::ColdLoads::default();
            let checked = check(&snapshot, &loads, generation);
            mgr.publish_loaded(loads.take());
            let guard = mgr.acquire_seal_read();
            #[cfg(feature = "test-failpoints")]
            let section = crate::test_failpoints::RecheckFenceSection::enter();
            if !mgr.schema_generation_is(schema_generation) {
                #[cfg(feature = "test-failpoints")]
                drop(section);
                drop(guard);
                return Err(mgr.schema_changed());
            }
            if mgr.seal_generation() == generation {
                let checked = checked?;
                return Ok((Some(snapshot), guard, Some(checked)));
            }
            #[cfg(feature = "test-failpoints")]
            drop(section);
            drop(guard);
        }
        Err(Self::cold_reads_unsettled(mgr))
    }

    /// The manager names the table as a rename left it, which a handle taken
    /// before the rename does not
    fn write_conflict(mgr: &SegmentManager, row_id: i64) -> crate::core::Error {
        let name = mgr.table_name();
        let table = name.as_str();
        crate::core::Error::write_conflict(
            table,
            Some(row_id),
            None,
            format!("row {row_id} of table '{table}' was changed by another transaction while the statement read it"),
        )
    }

    /// The keys a primary key equality, or a primary key IN list, among the
    /// conjuncts of `where_expr` names, when `access` reads the rows by them
    /// and the table holds volumes to find them in
    fn named_keys(
        &self,
        access: ScanAccess<'_>,
        where_expr: Option<&dyn Expression>,
    ) -> Option<crate::core::RowIdVec> {
        use crate::storage::mvcc::table::{pk_conjunct_id, pk_list_ids};
        let expr = where_expr?;
        if !self.segment_mgr.has_segments() {
            return None;
        }
        let schema = self.hot.schema();
        match access {
            ScanAccess::Index(IndexPlan::Key) => pk_conjunct_id(expr, schema).map(|id| {
                let mut ids = crate::core::RowIdVec::new();
                ids.push(id);
                ids
            }),
            ScanAccess::Index(IndexPlan::Keys) => {
                let mut scope = smallvec::SmallVec::new();
                index_plan::conjuncts(expr, schema, &mut scope);
                pk_list_ids(&scope, schema)
            }
            _ => None,
        }
    }

    /// Prepares the cold rows an UPDATE changes outside the seal fence and
    /// returns the fence once neither a seal nor any publication moved the
    /// volumes since; each round walks only the volumes the snapshot gained,
    /// and three that do not stand are a write conflict. With `ids` the rows
    /// are the ones named that `where_expr` passes, and the ids no cold
    /// volume holds come back for the hot store
    fn prepare_cold_updates<'m>(
        &self,
        mgr: &'m super::manifest::SegmentManager,
        ids: Option<&[i64]>,
        where_expr: Option<&dyn Expression>,
        setter: &mut RowSetter<'_>,
        deadline: Deadline,
    ) -> Result<PreparedCold<'m>> {
        if !mgr.has_segments() {
            let guard = mgr.acquire_seal_read();
            if !mgr.has_segments() {
                return Ok(PreparedCold {
                    held: HeldRound {
                        guard: Some(guard),
                        snap: None,
                        whole: true,
                        mgr,
                    },
                    changes: Vec::new(),
                    same: Vec::new(),
                    hot_ids: ids.map(<[i64]>::to_vec).unwrap_or_default(),
                    visited: KeyMap::default(),
                });
            }
            drop(guard);
        }
        let comparisons = where_expr
            .filter(|_| ids.is_none())
            .map(|e| e.collect_comparisons())
            .unwrap_or_default();
        let asks = self.reach_asks(&comparisons)?;
        let mut prep = ColdPrepare::default();
        let held = self.cold_rounds(mgr, &mut |snap, cut, round, settled| {
            prep.hot_ids.clear();
            if round > 0 {
                self.revalidate_prepared(snap, cut, &mut prep, deadline)?;
            }
            match ids {
                Some(ids) => {
                    let by_ids = (ids, where_expr, deadline);
                    self.prepare_cold_rows_by_id(snap, cut, by_ids, setter, &mut prep)?
                }
                None => self.prepare_cold_rows_where(
                    snap, cut, where_expr, &asks, setter, &mut prep, deadline,
                )?,
            }
            // A volume registered at a settled generation is walked whole;
            // one a seal added meanwhile may have hidden rows still hot
            prep.seen_segments.extend(settled);
            Ok(())
        })?;
        Ok(PreparedCold {
            held,
            changes: prep.changes,
            same: prep.same,
            hot_ids: prep.hot_ids,
            visited: prep.visited,
        })
    }

    /// Runs `round` on statement snapshots outside the seal fence until one
    /// stands under it: the schema unchanged, then no seal and no
    /// publication moved the volumes since. Three that do not stand are a
    /// write conflict. `round` gets its number and the volumes registered
    /// at the round's settled generation
    fn cold_rounds<'m>(
        &self,
        mgr: &'m super::manifest::SegmentManager,
        round: &mut ColdRound<'_>,
    ) -> Result<HeldRound<'m>> {
        // The cold volumes read so far, carried from round to round
        let mut carried = Vec::new();
        for number in 0..COLD_READ_RETRIES {
            let (generation, settled) = Self::settled_state(mgr);
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::test_failpoints::cold_round_snapshot_starting();
            let mut snap = mgr.statement_snapshot();
            // Taken after the snapshot: every tombstone it holds is of a
            // commit the cut counts as complete or in flight
            let cut = self.read_cut();
            if mgr.has_unborn() {
                snap.seg_ids_newest_first.retain(|id| {
                    snap.segs
                        .get(id)
                        .is_none_or(|cs| self.shows_volume(cs, &cut))
                });
            }
            // The rows are read through these mappings
            self.check_cold()?;
            snap.adopt(std::mem::take(&mut carried));
            round(&snap, &cut, number, settled)?;
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::test_failpoints::cold_round_prepared();
            // Under the fence only memory is read; a column change comes
            // first, so a seal landing with it is never taken for the cause
            let guard = mgr.acquire_seal_read();
            #[cfg(feature = "test-failpoints")]
            let section = crate::test_failpoints::RecheckFenceSection::enter();
            if !mgr.schema_generation_is(self.schema_generation) {
                #[cfg(feature = "test-failpoints")]
                drop(section);
                drop(guard);
                return Err(mgr.schema_changed());
            }
            if mgr.seal_generation() == generation && mgr.segments_are(&snap.segs) {
                #[cfg(feature = "test-failpoints")]
                drop(section);
                #[cfg(any(test, feature = "test-failpoints"))]
                crate::test_failpoints::cold_round_settled();
                return Ok(HeldRound {
                    guard: Some(guard),
                    snap: Some(snap),
                    whole: cut.whole(),
                    mgr,
                });
            }
            #[cfg(feature = "test-failpoints")]
            drop(section);
            drop(guard);
            carried = snap.take_loaded();
        }
        Err(Self::cold_reads_unsettled(mgr))
    }

    /// The committed tombstones a round that stood read, when this handle
    /// reads them with no snapshot filter and its cut counted every one
    fn unfiltered_tombstones(&self, held: &HeldRound<'_>) -> Option<Arc<KeyMap<i64, u64>>> {
        if self.snapshot.is_some() || !held.whole {
            return None;
        }
        held.snap.as_ref().map(|snap| Arc::clone(&snap.tombstones))
    }

    /// The rows prepared in earlier rounds are still the rows they were
    /// read from: a hot version or a tombstone since is another
    /// transaction's change; a row moved to another volume is the same
    /// row when it reads the same, as compaction leaves it, and a
    /// change otherwise
    fn revalidate_prepared(
        &self,
        snap: &super::manifest::StatementSnapshot,
        cut: &CommitCut,
        prep: &mut ColdPrepare,
        deadline: Deadline,
    ) -> Result<()> {
        let ColdPrepare {
            changes,
            same,
            visited,
            ..
        } = prep;
        let read = (changes
            .iter()
            .map(|change| (change.row_id, &change.old_row)))
        .chain(same.iter().map(|(row_id, row)| (*row_id, row)));
        for row in read {
            let read_from = visited.entry(row.0).or_insert(u64::MAX);
            self.revalidate_row(snap, cut, row, read_from, deadline)?;
        }
        Ok(())
    }

    /// A prepared row is still the row it was read from in `snap`: gone or
    /// hot is another transaction's change; moved, it must be stored the
    /// same, bit for bit
    fn revalidate_row(
        &self,
        snap: &super::manifest::StatementSnapshot,
        cut: &CommitCut,
        (row_id, old_row): (i64, &Row),
        read_from: &mut u64,
        deadline: Deadline,
    ) -> Result<()> {
        let Some((seg_id, cs, idx)) = self.find_segment_row_in(snap, cut, row_id, deadline)? else {
            return Err(Self::write_conflict(&self.segment_mgr, row_id));
        };
        if *read_from != seg_id {
            let mut reader = super::writer::RowReader::new(Arc::clone(&cs.volume));
            let row = reader.row(idx, &cs.mapping)?;
            let stored_as_read = row.len() == old_row.len()
                && row
                    .iter()
                    .zip(old_row.iter())
                    .all(|(now, read)| now.stored_identical(read));
            if !stored_as_read {
                return Err(Self::write_conflict(&self.segment_mgr, row_id));
            }
            *read_from = seg_id;
        }
        Ok(())
    }

    /// One round over the rows named that no round set yet and `where_expr`
    /// passes, each id charged against `deadline`
    fn prepare_cold_rows_by_id(
        &self,
        snap: &super::manifest::StatementSnapshot,
        cut: &CommitCut,
        (ids, where_expr, deadline): (&[i64], Option<&dyn Expression>, Deadline),
        setter: &mut RowSetter<'_>,
        prep: &mut ColdPrepare,
    ) -> Result<()> {
        let fallible = where_expr.is_some_and(|expr| expr.can_fail());
        let mut cached: Option<(super::writer::RowReader, super::writer::ColumnMapping)> = None;
        for &row_id in ids {
            deadline.charge(DeadlineSite::StorageUpdate, 1)?;
            // A row an earlier round ran the setter on is never set again; a
            // changed one that left the volumes is refused by revalidation
            if prep.visited.contains_key(&row_id) {
                continue;
            }
            let Some((seg_id, cs, idx)) = self.find_segment_row_in(snap, cut, row_id, deadline)?
            else {
                prep.hot_ids.push(row_id);
                continue;
            };
            // One reader per volume for the statement: the groups it
            // reads stay held across the rows; mapping from the SAME
            // snapshot segment
            if !cached
                .as_ref()
                .is_some_and(|(reader, _)| Arc::ptr_eq(reader.volume(), &cs.volume))
            {
                cached = Some((
                    super::writer::RowReader::new(Arc::clone(&cs.volume)),
                    cs.mapping.clone(),
                ));
            }
            let (reader, mapping) = cached
                .as_mut()
                .map(|(reader, mapping)| (reader, &*mapping))
                .expect("reader just set");
            let row = reader.row(idx, mapping)?;
            if let Some(expr) = where_expr
                && !passes(expr, fallible, &row)?
            {
                continue;
            }
            self.prepare_cold_row(seg_id, row_id, row, setter, prep)?;
        }
        Ok(())
    }

    /// One round over the rows the filter selects, in the volumes not
    /// walked whole yet
    #[allow(clippy::too_many_arguments)]
    fn prepare_cold_rows_where(
        &self,
        snap: &super::manifest::StatementSnapshot,
        cut: &CommitCut,
        where_expr: Option<&dyn Expression>,
        asks: &ReachAsks<'_>,
        setter: &mut RowSetter<'_>,
        prep: &mut ColdPrepare,
        deadline: Deadline,
    ) -> Result<()> {
        let tombstones_arc = Arc::clone(&snap.tombstones);
        let volumes = snap.volumes_newest_first();
        let reaches = self.walk_reaches(snap, &volumes, &prep.seen_segments, asks, deadline)?;
        // Only the volumes ask it: without one, the hot store is not asked
        if reaches.is_empty() {
            return Ok(());
        }
        let mut left = reaches.iter().map(WalkVolume::candidates).sum();
        let mut decides = self.hot_decides(left, deadline)?;
        let fallible = where_expr.is_some_and(|expr| expr.can_fail());
        let leading = before_any_failure(where_expr, asks.comparisons);
        let texts = leading.as_deref().unwrap_or(asks.comparisons);
        for reached in &reaches {
            let walk = self.open_walk(reached, &mut left, &mut decides)?;
            let WalkVolume {
                seg_id, cs, vol, ..
            } = reached;
            let mapping = cs.mapping.clone();
            let row_ids = vol.row_ids()?;
            let site = (deadline, DeadlineSite::StorageUpdate);
            let shows = &mut |i| {
                self.shows_cold_row_by(cs, (i, row_ids.at(i)), &tombstones_arc, &decides, cut)
            };
            // Asked row by row, a hot version may leave while the walk runs
            let settled = matches!(decides, HotDecides::Gathered(_));
            reached.each_candidate(walk, texts, site, (shows, settled), &mut |i, reader| {
                let row_id = row_ids.at(i);
                if !self.shows_cold_row_by(cs, (i, row_id), &tombstones_arc, &decides, cut)?
                    || prep.visited.contains_key(&row_id)
                {
                    return Ok(());
                }
                let row = reader.row(i, &mapping)?;
                #[cfg(feature = "test-failpoints")]
                crate::test_failpoints::cold_update_row_walked();
                if let Some(expr) = where_expr
                    && !passes(expr, fallible, &row)?
                {
                    return Ok(());
                }
                self.prepare_cold_row(*seg_id, row_id, row, setter, prep)
            })?;
        }
        Ok(())
    }

    /// Runs the setter on one cold row and keeps its new version, or the
    /// row as read when the setter left it as it is
    fn prepare_cold_row(
        &self,
        seg_id: u64,
        row_id: i64,
        row: Row,
        setter: &mut RowSetter<'_>,
        prep: &mut ColdPrepare,
    ) -> Result<()> {
        let old_row = row.clone();
        let (mut new_row, set) = setter(row_id, row)?;
        match set {
            SetRow::Skipped => {
                prep.visited.insert(row_id, seg_id);
                return Ok(());
            }
            SetRow::Same => {
                prep.visited.insert(row_id, seg_id);
                prep.same.push((row_id, old_row));
                return Ok(());
            }
            SetRow::Changed => {}
        }
        // The unique keys the commit checks are the ones the publish writes
        self.hot.validate_row(&mut new_row)?;
        prep.visited.insert(row_id, seg_id);
        prep.changes.push(ColdChange {
            row_id,
            old_row,
            new_row,
        });
        Ok(())
    }

    /// Claims every prepared row under the fence before anything is
    /// written, so no other transaction can change one from here on; a
    /// row already claimed by another, or with a hot version since it
    /// was prepared, is that transaction's, and the statement fails,
    /// letting go of the claims it took
    fn claim_prepared<T>(
        hot: &dyn Table,
        mgr: &super::manifest::SegmentManager,
        rows: &[T],
        row_id: impl Fn(&T) -> i64,
        seen: &RoundSeen,
    ) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        let mut claimed = 0;
        let mut claim = |id| {
            hot.try_claim_row(id)?;
            claimed += 1;
            Ok(())
        };
        let result = Self::claim_each(hot, mgr, rows, &row_id, seen, &mut claim);
        if result.is_err() {
            for row in &rows[..claimed] {
                hot.release_claim(row_id(row));
            }
        }
        result
    }

    /// Claims the sealed rows `plan` changes and holds the ones it leaves
    /// as they are, under the fence `held` keeps, and returns the holds it
    /// took; a refusal lets go of what the statement claimed
    fn claim_planned(
        &self,
        plan: &PlannedUpdate,
        held: &HeldRound<'_>,
        deadline: Deadline,
    ) -> Result<Vec<i64>> {
        let seen = RoundSeen {
            quiet: None,
            tombstones: (!plan.cold.is_empty() || !plan.cold_same.is_empty())
                .then(|| self.unfiltered_tombstones(held))
                .flatten(),
        };
        let hot = self.hot.as_ref();
        Self::claim_prepared(hot, &self.segment_mgr, &plan.cold, |c| c.row_id, &seen)?;
        let holds = Self::hold_prepared(hot, &self.segment_mgr, &plan.cold_same, &seen, deadline);
        if holds.is_err() {
            for change in &plan.cold {
                hot.release_claim(change.row_id);
            }
        }
        holds
    }

    /// Holds the claims of the prepared rows the statement left as they
    /// are, checked as `claim_prepared` checks its rows, and returns the
    /// holds it took; a statement that fails, or the deadline passing,
    /// gives them back
    fn hold_prepared(
        hot: &dyn Table,
        mgr: &super::manifest::SegmentManager,
        rows: &[(i64, Row)],
        seen: &RoundSeen,
        deadline: Deadline,
    ) -> Result<Vec<i64>> {
        let mut taken = Vec::with_capacity(rows.len());
        if rows.is_empty() {
            return Ok(taken);
        }
        let mut hold = |id| {
            deadline.charge(DeadlineSite::StorageUpdate, 1)?;
            if hot.hold_claim_row(id)? {
                taken.push(id);
            }
            Ok(())
        };
        match Self::claim_each(hot, mgr, rows, &|row| row.0, seen, &mut hold) {
            Ok(()) => Ok(taken),
            Err(e) => {
                for id in taken {
                    hot.release_held_claim(id);
                }
                Err(e)
            }
        }
    }

    /// Claims, with `claim`, and checks the rows in order
    fn claim_each<T>(
        hot: &dyn Table,
        mgr: &super::manifest::SegmentManager,
        rows: &[T],
        row_id: &impl Fn(&T) -> i64,
        seen: &RoundSeen,
        claim: &mut impl FnMut(i64) -> Result<()>,
    ) -> Result<()> {
        let quiet = seen.quiet;
        for row in rows {
            let id = row_id(row);
            claim(id)?;
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::test_failpoints::cold_claim_taken();
            if quiet.is_none() && hot.has_row_id(id)? {
                return Err(Self::write_conflict(mgr, id));
            }
        }
        // No version published since the round read the hot store: no
        // prepared row has a hot version, and none is checked one by one
        if quiet.is_some() && hot.publish_epoch_if_quiet() != quiet {
            for row in rows {
                let id = row_id(row);
                if hot.has_row_id(id)? {
                    return Err(Self::write_conflict(mgr, id));
                }
            }
        }
        // A delete committed since the round leaves a tombstone even once
        // its hot version is collected; no snapshot filter applies here
        let committed = mgr.tombstone_set_arc();
        // The same set a round read unfiltered skipped every row it holds
        if seen
            .tombstones
            .as_ref()
            .is_some_and(|read| Arc::ptr_eq(read, &committed))
        {
            return Ok(());
        }
        if let Some(id) = rows
            .iter()
            .map(row_id)
            .find(|id| committed.contains_key(id))
        {
            return Err(Self::write_conflict(mgr, id));
        }
        Ok(())
    }

    /// Updates the rows named for a statement already admitted
    fn update_admitted_by_row_ids(
        &mut self,
        row_ids: &[i64],
        setter: &mut RowSetter<'_>,
        deadline: Deadline,
    ) -> Result<i32> {
        let txn_id = self.txn_id();
        // The cold rows named are read, set and checked outside the fence;
        // the ids no cold volume holds are the hot store's
        let prepared =
            self.prepare_cold_updates(&self.segment_mgr, Some(row_ids), None, setter, deadline)?;
        let mut plan = PlannedUpdate {
            cold: prepared.changes,
            cold_same: prepared.same,
            deadline,
            ..PlannedUpdate::default()
        };
        let held = self.claim_planned(&plan, &prepared.held, deadline)?;
        let planned = if prepared.hot_ids.is_empty() {
            Ok(())
        } else {
            self.hot.plan_update_by_row_ids_with_deadline(
                &prepared.hot_ids,
                setter,
                &mut plan,
                deadline,
            )
        };
        let mgr = &self.segment_mgr;
        Self::publish_prepared(&mut self.hot, mgr, txn_id, (plan, held), planned)
    }

    /// Writes a plan whose sealed rows are claimed through the hot store,
    /// each sealed row under its own id, and `held`, the holds the
    /// statement took of its rows left as they are. A plan that failed, or
    /// a refused publish, lets go of the claims and holds it took
    fn publish_prepared(
        hot: &mut Box<dyn Table>,
        segment_mgr: &super::manifest::SegmentManager,
        txn_id: i64,
        (mut plan, held): (PlannedUpdate, Vec<i64>),
        planned: Result<()>,
    ) -> Result<i32> {
        // A new key, a hot row's or a sealed one's, is checked against the
        // volumes when the statement ends, so it may swap keys among its rows
        plan.compare_hot_keys = segment_mgr.has_segments();
        // Rows left as they are write no key and record no generation
        let wrote = !plan.cold.is_empty() || !plan.hot.is_empty();
        let published = planned.and_then(|()| {
            let cold_keys_changed =
                !plan.cold.is_empty() && cold_keys_changed(hot.as_ref(), &plan.cold)?;
            let count = hot.publish_update(&mut plan)?;
            Ok((count, cold_keys_changed))
        });
        let (count, cold_keys_changed) = match published {
            Ok(published) => published,
            Err(e) => {
                for change in &plan.cold {
                    hot.release_claim(change.row_id);
                }
                for &row_id in &held {
                    hot.release_held_claim(row_id);
                }
                return Err(e);
            }
        };
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::hot_published();
        // The hot versions shadow the cold ones from here on
        for change in &plan.cold {
            segment_mgr.add_pending_tombstone(txn_id, change.row_id);
        }
        if plan.hot_keys_changed || cold_keys_changed {
            segment_mgr.mark_txn_unchecked(txn_id);
        } else if wrote {
            segment_mgr.record_txn_seal_generation(txn_id);
        }
        Ok(count)
    }

    /// Checks an admitted row's keys against the volumes, read with `hot` and
    /// the pending tombstones at `cut`, and by a snapshot transaction's
    /// `read`, whose deleted row's key `new_key` judges; `skip_pk` when its
    /// primary key was generated and no volume was published since
    #[allow(clippy::too_many_arguments)]
    fn check_segment_constraints_with_snapshot(
        (hot, new_key): (&dyn Table, NewKey<'_>),
        segment_mgr: &SegmentManager,
        (cut, read): (i64, Option<&CommitCut>),
        snapshot: &super::manifest::ColdSnapshot,
        loads: &super::manifest::ColdLoads,
        row: &Row,
        skip_pk: bool,
    ) -> Result<()> {
        let schema = hot.schema();

        // 1. PK constraint: binary search on sorted INT column. A snapshot
        // still sees a row deleted since it began
        let sees = read.map(|read| move |seq: u64| read.sees(seq as i64));
        if !skip_pk
            && let Some(pk_idx) = schema.pk_column_index()
            && let Some(pk_value) = row.get(pk_idx)
            && !pk_value.is_null()
            && let Some(row_id) = segment_mgr.check_value_seen_with_snapshot(
                snapshot,
                loads,
                pk_idx,
                pk_value,
                sees.as_ref()
                    .map(|sees| sees as super::manifest::SeesCommit<'_>),
            )?
        {
            // A row this txn deleted is no key conflict; the
            // row's unique keys are still checked below
            let pending = Pending {
                txn_id: hot.txn_id(),
                cut,
            };
            if !segment_mgr.is_pending_tombstone(pending, row_id) {
                // A row the snapshot sees and another transaction deleted
                // since: its key is taken when the row was written again,
                // and the write conflicts with the delete otherwise, as an
                // UPDATE or DELETE of the row does
                if snapshot.ts.contains_key(&row_id) {
                    new_key(row_id)?;
                    let name = segment_mgr.table_name();
                    let table = name.as_str();
                    return Err(crate::core::Error::write_conflict(
                        table,
                        Some(row_id),
                        None,
                        format!("row {row_id} of table '{table}' was deleted by another transaction since this transaction's snapshot"),
                    ));
                }
                return Err(crate::core::Error::PrimaryKeyConstraint { row_id });
            }
        }

        // 2. UNIQUE constraints: scan cold segments with pruning
        if !hot.has_unique_non_pk_indexes() {
            return Ok(());
        }
        let check_unique = |idx_name: &str, col_names: &[String], col_indices: &[usize]| {
            // Coerce values to schema column types before comparing with cold segments.
            // Prepared statements may pass TEXT for TIMESTAMP columns — the row is
            // coerced later in prepare_insert, but we need the correct types NOW for
            // zone map / bloom / dict pruning and value comparison to work.
            let coerced: smallvec::SmallVec<[Value; 4]> = col_indices
                .iter()
                .filter_map(|&idx| {
                    let val = row.get(idx)?;
                    let target_type = schema.columns[idx].data_type;
                    Some(val.coerce_to_type(target_type))
                })
                .collect();
            if coerced.len() != col_indices.len() || coerced.iter().any(|v| v.is_null()) {
                return Ok(());
            }
            let values: smallvec::SmallVec<[&Value; 4]> = coerced.iter().collect();

            if let Some(conflict_row_id) = Self::find_segment_row_id_by_values_with_snapshot(
                hot,
                segment_mgr,
                cut,
                snapshot,
                Some(loads),
                col_indices,
                &values,
            )? {
                drop(values);
                return Err(crate::core::Error::UniqueConstraint {
                    index: idx_name.to_string(),
                    column: col_names.join(", "),
                    value: coerced.into_vec().into(),
                    row_id: conflict_row_id,
                });
            }
            Ok(())
        };
        hot.for_each_unique_non_pk_index(&mut |index| {
            check_unique(index.name(), index.column_names(), &unique_positions(index))
        })
    }

    /// Pre-compute bloom filter hashes for equality comparisons.
    /// Call once before the volume loop to avoid redundant hashing per volume.
    fn precompute_bloom_hashes(
        comparisons: &[(&str, crate::core::Operator, &Value)],
    ) -> Vec<Option<u64>> {
        comparisons
            .iter()
            .map(|&(_, op, value)| {
                if op == crate::core::Operator::Eq {
                    super::column::ColumnBloomFilter::probe_hash(value)
                } else {
                    None
                }
            })
            .collect()
    }

    /// Zone map pruning + binary search narrowing on a single volume.
    /// Returns (should_skip, start, end).
    /// `bloom_hashes` are pre-computed per-comparison to avoid redundant hashing.
    /// Whether a volume's side file serves the statement's comparisons, decided
    /// before the volume's data is touched, on the captured segment alone:
    /// the comparisons must bound one column the catalog indexes (one
    /// equality, or a lower and an upper bound), of the asks the one whose
    /// side file entry counts the fewest positions, the segment's side file
    /// must cover that column under the index's current identity, a reader's
    /// working reservation must be admitted, and the exact candidate count
    /// from the boundary pages must be a small share of the volume's rows.
    /// Everything else sends the volume through the scan, counted by why.
    fn side_decision(
        &self,
        cs: &super::manifest::ColdSegment,
        asks: &[SideAsk],
    ) -> Result<SideDecision> {
        match asks {
            [] => Ok(SideDecision::Scan),
            [only] => self.ask_decision(cs, only, true),
            _ => {
                let mut counted = COUNTED_ASKS.with(std::cell::Cell::take);
                let decided = self.decide_fewest_first(cs, asks, &mut counted);
                COUNTED_ASKS.with(|held| held.set(counted));
                decided
            }
        }
    }

    /// [`Self::side_decision`] for several asks, tried in the order
    /// `fewest_first` gives them in `counted`: a count the directory
    /// misjudged sends the volume on to the next
    fn decide_fewest_first(
        &self,
        cs: &super::manifest::ColdSegment,
        asks: &[SideAsk],
        counted: &mut Vec<(u64, usize)>,
    ) -> Result<SideDecision> {
        use super::secondary::READS;
        if !self.fewest_first(cs, asks, counted)? {
            READS.count(&READS.misses, 1);
            return Ok(SideDecision::Empty);
        }
        let last = counted.len() - 1;
        for (tried, &(_, at)) in counted.iter().enumerate() {
            match self.ask_decision(cs, &asks[at], tried == last)? {
                SideDecision::Scan => {}
                decided => return Ok(decided),
            }
        }
        Ok(SideDecision::Scan)
    }

    /// [`Self::side_decision`] for the one ask `ask`, its scans counted when
    /// it is the `last` the volume tries
    fn ask_decision(
        &self,
        cs: &super::manifest::ColdSegment,
        ask: &SideAsk,
        last: bool,
    ) -> Result<SideDecision> {
        use super::secondary::{is_refused, SidePlan, READS};
        let SideAsk { def, keys } = ask;
        let reserve = super::secondary::reader_bytes(super::secondary::SIDE_WINDOW);
        let keys = keys.range();
        let side = match self.side_admits(cs, def, keys, reserve, last)? {
            SideAdmission::Empty => return Ok(SideDecision::Empty),
            SideAdmission::Scan => return Ok(SideDecision::Scan),
            SideAdmission::Probe(side) => side,
        };
        let rows = cs.volume.meta.row_count as u64;
        // The probe reads the boundary pages through a reader of its own,
        // let go before the decision is handed on: the walk takes its
        // reservation when it starts
        let scanned = |counter| {
            if last {
                READS.count(counter, 1);
            }
            Ok(SideDecision::Scan)
        };
        let reader = match side.reader(def.identity, 1) {
            Ok(reader) => reader,
            Err(error) if is_refused(&error) => return scanned(&READS.refused),
            Err(error) => return Err(side_error(error)),
        };
        READS.count(&READS.probes, 1);
        let range = positions_of(&reader, keys).map_err(side_error)?;
        let count = range.1 - range.0;
        if count == 0 {
            READS.count(&READS.misses, 1);
            return Ok(SideDecision::Empty);
        }
        if count * SIDE_SCAN_SHARE > rows.max(1) {
            #[cfg(feature = "test-failpoints")]
            if last {
                crate::test_failpoints::side_scan_decided();
            }
            return scanned(&READS.cost_scans);
        }
        READS.count(&READS.candidates, count);
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::side_walk_decided(count);
        drop(reader);
        Ok(SideDecision::Walk(Box::new(SidePlan::new(
            Arc::clone(&side),
            def.identity,
            range,
        ))))
    }

    /// The single-column ordered index on schema column `column`, the one of
    /// smaller identity among several
    fn order_side_def(&self, column: usize) -> Option<SideIndexDef> {
        let domain = Domain::of(self.hot.schema().columns.get(column)?.data_type)?;
        let mut found: Option<SideIndexDef> = None;
        self.hot.for_each_side_index_def(&mut |def| {
            let ordered = matches!(def.kind, KeyKind::OrderedI64 | KeyKind::OrderedBytes);
            let on_column = matches!(def.components.as_slice(),
                [only] if only.column as usize == column && only.domain == domain);
            if ordered && on_column && found.as_ref().is_none_or(|f| def.identity < f.identity) {
                found = Some(def);
            }
        });
        found
    }

    /// The position range of `def`'s keys in `side` that meet the
    /// comparisons, the whole entry when they bound none; None when the
    /// reader is refused
    fn side_positions(
        &self,
        side: &Arc<super::secondary::IndexFile>,
        def: &SideIndexDef,
        comparisons: &[(&str, crate::core::Operator, &Value)],
    ) -> Result<Option<(u64, u64)>> {
        use super::secondary::{is_refused, READS};
        let reader = match side.reader(def.identity, 1) {
            Ok(reader) => reader,
            Err(error) if is_refused(&error) => {
                READS.count(&READS.refused, 1);
                return Ok(None);
            }
            Err(error) => return Err(side_error(error)),
        };
        let schema = self.hot.schema();
        let range = match def.kind {
            KeyKind::OrderedI64 => {
                let (low, high) =
                    Self::i64_bounds(schema, comparisons, def).unwrap_or((i64::MIN, i64::MAX));
                positions_of(&reader, KeyRange::I64(low, high))
            }
            _ => match Self::byte_bounds(schema, comparisons, def) {
                Some((range, _)) => reader.range_bytes(range.lower(), range.upper()),
                None => reader.range_bytes(&[], None),
            },
        };
        range.map(Some).map_err(side_error)
    }

    /// Offers a volume's rows to a top-k by its side file's ranges in key
    /// order: k positions, then twice as many a round, none past the worst
    /// once k are held; a round is false when its scanner read the volume
    /// whole. False when the volume must still be scanned: a refused reader,
    /// the scan share passed, or `unkeyed` rows while the worst is no key.
    fn top_k_side_rounds(
        &self,
        cs: &super::manifest::ColdSegment,
        def: &SideIndexDef,
        comparisons: &[(&str, crate::core::Operator, &Value)],
        unkeyed: bool,
        keep: &mut TopK,
        round: &mut dyn FnMut(&mut TopK, super::secondary::SidePlan) -> Result<bool>,
    ) -> Result<bool> {
        use super::secondary::SidePlan;
        use crate::core::Operator;
        let Some(side) = cs.side_for(def, Capability::Range) else {
            return Ok(false);
        };
        let schema = self.hot.schema();
        let Some(column) = def
            .leading()
            .and_then(|c| schema.columns.get(c.column as usize))
        else {
            return Ok(false);
        };
        // Descending, a NaN the range takes in comes before every key
        if !keep.ascending {
            let (low, high) =
                Self::i64_bounds(schema, comparisons, def).unwrap_or((i64::MIN, i64::MAX));
            if Self::range_misses_nan(cs, def, &KeyRange::I64(low, high)) {
                return Ok(false);
            }
        }
        let Some((mut low, mut high)) = self.side_positions(side, def, comparisons)? else {
            return Ok(false);
        };
        let share = cs.volume.meta.row_count as u64 / SIDE_SCAN_SHARE;
        let (mut walked, mut chunk) = (0, keep.k as u64);
        while low < high {
            // Once k are held, only the keys up to the worst, ties included
            if keep.missing() == 0 {
                let worst = keep.worst_key().cloned();
                let mut up_to_worst = comparisons.to_vec();
                if let Some(worst) = &worst {
                    let op = if keep.ascending {
                        Operator::Lte
                    } else {
                        Operator::Gte
                    };
                    up_to_worst.push((column.name_lower.as_str(), op, worst));
                }
                let Some((from, to)) = self.side_positions(side, def, &up_to_worst)? else {
                    return Ok(false);
                };
                (low, high) = if keep.ascending {
                    (low, to.min(high))
                } else {
                    (from.max(low), high)
                };
                if low >= high {
                    break;
                }
            }
            let take = chunk.min(high - low);
            walked += take;
            if walked > share {
                return Ok(false);
            }
            let range = if keep.ascending {
                (low, low + take)
            } else {
                (high - take, high)
            };
            if !round(keep, SidePlan::new(Arc::clone(side), def.identity, range))? {
                return Ok(true);
            }
            if keep.ascending {
                low += take;
            } else {
                high -= take;
            }
            chunk = take.saturating_mul(2);
        }
        Ok(!unkeyed || keep.worst_is_keyed())
    }

    /// The non-PK unique keys whose every column the comparisons set by an
    /// equality to a value of the column's own type, with those values in
    /// key order. None under a snapshot; nothing is allocated for a key the
    /// comparisons leave incomplete
    fn unique_keys_for<'a>(
        &self,
        comparisons: &[(&str, crate::core::Operator, &'a Value)],
    ) -> Result<Vec<UniqueKey<'a>>> {
        use crate::core::DataType;
        if comparisons.is_empty()
            || self.snapshot.is_some()
            || !self.hot.has_unique_non_pk_indexes()
        {
            return Ok(Vec::new());
        }
        let schema = self.hot.schema();
        let set_value = |name: &str| -> Option<(usize, &'a Value)> {
            let col = schema.get_column_index(name)?;
            let column = &schema.columns[col];
            let &(_, _, value) = comparisons.iter().find(|(compared, op, _)| {
                *op == crate::core::Operator::Eq && eq_names(compared, &column.name)
            })?;
            matches!(
                (column.data_type, value),
                (DataType::Integer, Value::Integer(_))
                    | (DataType::Text, Value::Text(_))
                    | (DataType::Timestamp, Value::Timestamp(_))
                    | (DataType::Boolean, Value::Boolean(_))
            )
            .then_some((col, value))
        };
        let mut keys = Vec::new();
        self.hot.for_each_unique_non_pk_index(&mut |index| {
            let columns = index.column_names();
            if columns.iter().all(|name| set_value(name).is_some()) {
                let (columns, values) = columns.iter().filter_map(|name| set_value(name)).unzip();
                keys.push(UniqueKey { columns, values });
            }
            Ok(())
        })?;
        Ok(keys)
    }

    /// The rows of `cs` a built unique index names for one of `keys`; Pass
    /// when a key column comes from a default or no such index is built
    fn unique_decision(
        &self,
        cs: &super::manifest::ColdSegment,
        keys: &[UniqueKey<'_>],
    ) -> UniqueDecision {
        use super::writer::{ColSource, UniqueCandidates};
        'keys: for key in keys {
            let mut physical: smallvec::SmallVec<[usize; 4]> = smallvec::SmallVec::new();
            for &col in &key.columns {
                let Some(ColSource::Volume(source)) = cs.mapping.sources.get(col) else {
                    continue 'keys;
                };
                physical.push(*source);
            }
            let max = (cs.volume.meta.row_count / SIDE_SCAN_SHARE as usize).max(1);
            match cs
                .volume
                .built_unique_candidates(&physical, &key.values, max)
            {
                UniqueCandidates::NotBuilt | UniqueCandidates::TooMany => continue,
                UniqueCandidates::Positions(positions) if positions.is_empty() => {
                    return UniqueDecision::Empty;
                }
                UniqueCandidates::Positions(positions) => {
                    #[cfg(any(test, feature = "test-failpoints"))]
                    crate::test_failpoints::unique_read_candidates(positions.len());
                    return UniqueDecision::Positions(positions);
                }
            }
        }
        UniqueDecision::Pass
    }

    /// The index whose column the comparisons bound, with the key range they
    /// leave, empty (low above high) when no value meets them. A comparison
    /// the keys cannot answer is left to the filter; None when none bounds
    /// an indexed column, and the scan decides.
    fn side_bounds<'d>(
        &self,
        comparisons: &[(&str, crate::core::Operator, &Value)],
        defs: &'d [SideIndexDef],
    ) -> Option<(&'d SideIndexDef, i64, i64)> {
        if defs.is_empty() || comparisons.is_empty() {
            return None;
        }
        let schema = self.hot.schema();
        defs.iter()
            .find_map(|def| Some((def, Self::i64_bounds(schema, comparisons, def)?)))
            .map(|(def, (low, high))| (def, low, high))
    }

    /// `side_bounds` for the one index `def`, when its keys are ordered i64
    fn i64_bounds(
        schema: &Schema,
        comparisons: &[(&str, crate::core::Operator, &Value)],
        def: &SideIndexDef,
    ) -> Option<(i64, i64)> {
        if def.kind != KeyKind::OrderedI64 {
            return None;
        }
        let component = def.leading()?;
        let name = schema
            .columns
            .get(component.column as usize)
            .map(|c| c.name_lower.as_str())?;
        let (mut low, mut high) = (i64::MIN, i64::MAX);
        let mut bounded = false;
        for &(col_name, op, value) in comparisons {
            if !eq_names(col_name, name) {
                continue;
            }
            // The comparisons all hold, so their key ranges intersect
            let (l, h) = match resolve(component.domain, op, value) {
                Resolved::Key(k) => (k, k),
                Resolved::Range(l, h) => (l, h),
                Resolved::Empty => (1, 0),
                Resolved::Fallback => continue,
            };
            bounded = true;
            low = low.max(l);
            high = high.min(h);
        }
        bounded.then_some((low, high))
    }

    /// How far the comparisons fix `def`'s key, by column names alone: the
    /// leading components set by an equality, and whether the next one is
    /// compared at all. Nothing is encoded here
    fn key_shape(
        schema: &Schema,
        comparisons: &[(&str, crate::core::Operator, &Value)],
        def: &SideIndexDef,
    ) -> (usize, bool) {
        let compared = |column: u32, equal: bool| {
            schema.columns.get(column as usize).is_some_and(|c| {
                comparisons.iter().any(|(name, op, _)| {
                    (!equal || *op == crate::core::Operator::Eq) && eq_names(name, &c.name_lower)
                })
            })
        };
        let equal = def
            .components
            .iter()
            .take_while(|c| compared(c.column, true))
            .count();
        let next = def
            .components
            .get(equal)
            .is_some_and(|c| compared(c.column, false));
        (equal, next)
    }

    /// `def`'s key range `[lower, upper)` under the comparisons and what it
    /// asks of the entry: equality on the whole key, a range on the
    /// component after the leading equalities, or those equalities alone
    /// as a prefix. None when the comparisons bound none of it
    fn byte_bounds(
        schema: &Schema,
        comparisons: &[(&str, crate::core::Operator, &Value)],
        def: &SideIndexDef,
    ) -> Option<(ByteRange, Capability)> {
        use super::side_index::{component_range, encoded_len, push_equal, Encoded};
        let name_of = |column: u32| {
            schema
                .columns
                .get(column as usize)
                .map(|c| c.name_lower.as_str())
        };
        // The buffer takes both bounds at once: twice the longest key the
        // comparisons can make
        let longest = |component: &super::side_index::Component, equal: bool| {
            let name = name_of(component.column)?;
            comparisons
                .iter()
                .filter(|(column, op, _)| {
                    (!equal || *op == crate::core::Operator::Eq) && eq_names(column, name)
                })
                .map(|&(_, _, value)| encoded_len(component.domain, value))
                .max()
        };
        let mut need = 0;
        for component in &def.components {
            match longest(component, true) {
                Some(len) => need += len,
                None => {
                    need += longest(component, false).unwrap_or(0);
                    break;
                }
            }
        }
        let mut prefix = Vec::with_capacity(2 * need);
        let mut equal = 0;
        for component in &def.components {
            let Some(name) = name_of(component.column) else {
                break;
            };
            let mut pushed = false;
            for &(column, op, value) in comparisons {
                if op != crate::core::Operator::Eq || !eq_names(column, name) {
                    continue;
                }
                match push_equal(component.domain, value, &mut prefix) {
                    Encoded::Pushed => {
                        pushed = true;
                        break;
                    }
                    Encoded::Empty => return Some((ByteRange::empty(), Capability::Equality)),
                    Encoded::Fallback => {}
                }
            }
            if !pushed {
                break;
            }
            equal += 1;
        }
        if equal == def.components.len() {
            return Some((ByteRange::starting_with(prefix), Capability::Equality));
        }
        let next = def.components[equal];
        if let Some(name) = name_of(next.column) {
            let on_next = comparisons
                .iter()
                .filter(|(column, _, _)| eq_names(column, name))
                .map(|&(_, op, value)| (op, value));
            prefix = match component_range(next.domain, prefix, on_next) {
                Ok(range) => return Some((range, Capability::Range)),
                Err(prefix) => prefix,
            };
        }
        (equal > 0).then(|| (ByteRange::starting_with(prefix), Capability::Prefix))
    }

    /// Whether the volume may hold a NaN under the FLOAT key `def` orders:
    /// the entry keeps no NaN row, and NaN meets every range open above
    fn may_hold_unkeyed_nan(cs: &super::manifest::ColdSegment, def: &SideIndexDef) -> bool {
        let Some(leading) = def.leading().filter(|c| c.domain == Domain::Float) else {
            return false;
        };
        let column = leading.column as usize;
        let physical = if cs.mapping.is_identity {
            Some(column)
        } else {
            match cs.mapping.sources.get(column) {
                Some(super::writer::ColSource::Volume(v)) => Some(*v),
                _ => None,
            }
        };
        physical.is_none_or(|p| cs.volume.meta.nan_count(p) != Some(0))
    }

    /// Whether `keys` read from the side file would miss a NaN of the
    /// volume that the range takes in: one open above
    fn range_misses_nan(
        cs: &super::manifest::ColdSegment,
        def: &SideIndexDef,
        keys: &KeyRange<'_>,
    ) -> bool {
        matches!(keys, KeyRange::I64(_, i64::MAX)) && Self::may_hold_unkeyed_nan(cs, def)
    }

    /// Whether a volume's side file is asked for `keys` under `def`,
    /// decided before any page is read: the file must hold the index's
    /// entry over the volume's column, the directory must not rule the
    /// range out or estimate more candidates than the scan share, and a
    /// volume one position page holds must have its pages admissible beside
    /// `reserve`, the working space the reader will still take, since it is
    /// scanned about as fast as its pages are read from the file. Counted
    /// by why when not, a scan only when it is the `last` the volume tries.
    fn side_admits(
        &self,
        cs: &super::manifest::ColdSegment,
        def: &SideIndexDef,
        keys: KeyRange<'_>,
        reserve: usize,
        last: bool,
    ) -> Result<SideAdmission> {
        use super::secondary::READS;
        let scanned = |counter| {
            if last {
                READS.count(counter, 1);
            }
            Ok(SideAdmission::Scan)
        };
        let capability = keys.capability();
        let Some(side) = cs.side_for(def, capability) else {
            return scanned(&READS.ineligible);
        };
        if Self::range_misses_nan(cs, def, &keys) {
            return scanned(&READS.ineligible);
        }
        let identity = def.identity;
        let rows = cs.volume.meta.row_count as u64;
        let estimate = match keys {
            KeyRange::I64(low, high) => side.candidate_estimate(identity, low, high),
            KeyRange::Bytes { lower, upper, .. } => {
                side.byte_candidate_estimate(identity, lower, upper)
            }
        };
        let Some(estimate) = estimate.map_err(side_error)? else {
            READS.count(&READS.misses, 1);
            return Ok(SideAdmission::Empty);
        };
        if estimate * SIDE_SCAN_SHARE > rows.max(1) {
            #[cfg(feature = "test-failpoints")]
            if last {
                crate::test_failpoints::side_scan_decided();
            }
            return scanned(&READS.cost_scans);
        }
        if rows <= super::secondary::POSITIONS_PER_PAGE as u64
            && !match keys {
                KeyRange::I64(low, high) => side.pages_admissible(identity, low, high, reserve),
                KeyRange::Bytes { lower, upper, .. } => {
                    side.byte_pages_admissible(identity, lower, upper, reserve)
                }
            }
            .map_err(side_error)?
        {
            return scanned(&READS.page_scans);
        }
        Ok(SideAdmission::Probe(Arc::clone(side)))
    }

    /// What the read's comparisons ask of the side files, taken once per
    /// read with the cold view, every index they bound: first the index
    /// whose key they fix furthest, an ordered i64 one on a tie, the smaller
    /// identity among equals; each volume reads the one of them its side
    /// file counts the fewest positions for
    fn side_asks(&self, comparisons: &[(&str, crate::core::Operator, &Value)]) -> SideAsks {
        let defs = |each: &mut dyn FnMut(SideIndexDef)| self.hot.for_each_side_index_def(each);
        Self::side_asks_of(self.hot.schema(), &defs, comparisons)
    }

    /// `side_asks` over the side index definitions `defs` visits, the
    /// columns of `schema`
    fn side_asks_of(
        schema: &Schema,
        defs: SideDefs<'_>,
        comparisons: &[(&str, crate::core::Operator, &Value)],
    ) -> SideAsks {
        let mut asks = SideAsks::new();
        if comparisons.is_empty() {
            return asks;
        }
        let mut i64_all: smallvec::SmallVec<[(SideIndexDef, i64, i64); 2]> =
            smallvec::SmallVec::new();
        let mut bytes_all: smallvec::SmallVec<[((usize, bool), SideIndexDef); 2]> =
            smallvec::SmallVec::new();
        let before = |def: &SideIndexDef, held: &SideIndexDef| def.identity < held.identity;
        defs(&mut |def| match def.kind {
            KeyKind::OrderedI64 => {
                if let Some((low, high)) = Self::i64_bounds(schema, comparisons, &def) {
                    let first = i64_all.first().is_none_or(|(held, ..)| before(&def, held));
                    match first {
                        true => i64_all.insert(0, (def, low, high)),
                        false => i64_all.push((def, low, high)),
                    }
                }
            }
            KeyKind::OrderedBytes => {
                let shape = Self::key_shape(schema, comparisons, &def);
                if shape > (0, false) {
                    let first = bytes_all.first().is_none_or(|(held_shape, held)| {
                        shape > *held_shape || (shape == *held_shape && before(&def, held))
                    });
                    match first {
                        true => bytes_all.insert(0, (shape, def)),
                        false => bytes_all.push((shape, def)),
                    }
                }
            }
        });
        let i64_shape = i64_all.first().map(|(_, low, high)| match low.cmp(high) {
            std::cmp::Ordering::Greater => (usize::MAX, false),
            std::cmp::Ordering::Equal => (1, false),
            std::cmp::Ordering::Less => (0, true),
        });
        let mut bytes_first = None;
        let bytes: SideAsks = bytes_all
            .into_iter()
            .filter_map(|(shape, def)| {
                let (range, capability) = Self::byte_bounds(schema, comparisons, &def)?;
                bytes_first.get_or_insert(Some(shape) > i64_shape);
                Some(SideAsk {
                    def,
                    keys: AskKeys::Bytes(range, capability),
                })
            })
            .collect();
        let i64_asks = i64_all.into_iter().map(|(def, low, high)| SideAsk {
            def,
            keys: AskKeys::I64(low, high),
        });
        match bytes_first == Some(true) {
            true => {
                asks.extend(bytes);
                asks.extend(i64_asks);
            }
            false => {
                asks.extend(i64_asks);
                asks.extend(bytes);
            }
        }
        asks
    }

    /// Fills `counted` with the places in `asks` by the positions the
    /// directory counts for their side file entry in `cs`, fewest first,
    /// without reading a page; those the directory cannot count after them,
    /// in their order. False when one rules every row of the volume out
    fn fewest_first(
        &self,
        cs: &super::manifest::ColdSegment,
        asks: &[SideAsk],
        counted: &mut Vec<(u64, usize)>,
    ) -> Result<bool> {
        counted.clear();
        for (at, ask) in asks.iter().enumerate() {
            let keys = ask.keys.range();
            let side = cs.side_for(&ask.def, keys.capability());
            let Some(side) = side.filter(|_| !Self::range_misses_nan(cs, &ask.def, &keys)) else {
                counted.push((u64::MAX, at));
                continue;
            };
            let identity = ask.def.identity;
            let estimate = match keys {
                KeyRange::I64(low, high) => side.candidate_estimate(identity, low, high),
                KeyRange::Bytes { lower, upper, .. } => {
                    side.byte_candidate_estimate(identity, lower, upper)
                }
            };
            let Some(estimate) = estimate.map_err(side_error)? else {
                return Ok(false);
            };
            counted.push((estimate, at));
        }
        counted.sort_unstable();
        Ok(true)
    }

    /// The single-column TEXT entry a key probe of `column` asks
    fn text_probe_def<'d>(
        &self,
        column: &str,
        defs: &'d [SideIndexDef],
    ) -> Option<&'d SideIndexDef> {
        let schema = self.hot.schema();
        defs.iter().find(|def| {
            def.kind == KeyKind::OrderedBytes
                && matches!(def.components.as_slice(), [only] if only.domain == Domain::Text
                    && schema.columns.get(only.column as usize)
                        .is_some_and(|c| eq_names(&c.name_lower, column)))
        })
    }

    /// Whether no key of `keys` holds more than the scan share of a volume's
    /// rows in `view` by the counts its side file lists, which name every
    /// key the reads refuse by count, so the refusal is found before any
    /// page is read. A volume without a side file or a list (version 4) is
    /// left to the reads. A TEXT key is encoded into `buf`
    fn cold_keys_admitted(
        &self,
        view: &super::manifest::ColdSnapshot,
        column: &str,
        keys: &[Value],
        defs: &[SideIndexDef],
        buf: &mut super::secondary::KeyBuffer,
    ) -> Result<bool> {
        let Some(first) = keys.iter().find(|key| !key.is_null()) else {
            return Ok(true);
        };
        let comparisons = [(column, crate::core::Operator::Eq, first)];
        let Some((def, _, _)) = self.side_bounds(&comparisons, defs) else {
            return match self.text_probe_def(column, defs) {
                Some(def) => self.cold_text_keys_admitted(view, def, keys, buf),
                None => Ok(true),
            };
        };
        for (_, cs) in view.volumes() {
            let Some(side) = cs.side_for(def, Capability::Equality) else {
                continue;
            };
            let heavy = side
                .directory()
                .entry(def.identity)
                .and_then(|entry| entry.heavy_keys.as_deref())
                .unwrap_or_default();
            if heavy.is_empty() {
                continue;
            }
            // The share the reads refuse by: of the volume's rows, NULLs too
            let rows = cs.volume.meta.row_count as u64;
            let domain = def.leading().map(|c| c.domain);
            let refused = keys.iter().any(|key| {
                let key = match domain.map(|d| resolve(d, crate::core::Operator::Eq, key)) {
                    Some(Resolved::Key(k)) => k,
                    _ => return false,
                };
                heavy
                    .binary_search_by_key(&key, |(k, _)| *k)
                    .is_ok_and(|at| heavy[at].1 * SIDE_SCAN_SHARE > rows.max(1))
            });
            if refused {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// `cold_keys_admitted` for the TEXT entry `def`
    fn cold_text_keys_admitted(
        &self,
        view: &super::manifest::ColdSnapshot,
        def: &SideIndexDef,
        keys: &[Value],
        buf: &mut super::secondary::KeyBuffer,
    ) -> Result<bool> {
        for (_, cs) in view.volumes() {
            let Some(side) = cs.side_for(def, Capability::Equality) else {
                continue;
            };
            let Some(entry) = side.directory().entry(def.identity) else {
                continue;
            };
            let rows = cs.volume.meta.row_count as u64;
            let refused_by = |key: &[u8]| {
                entry
                    .bytes
                    .heavy()
                    .any(|(stored, count)| stored == key && count * SIDE_SCAN_SHARE > rows.max(1))
            };
            if entry.bytes.heavy().next().is_none() {
                continue;
            }
            for key in keys {
                // A key no page holds is no heavy key; a key the ledger
                // cannot hold is refused as a heavy one is
                if let Value::Text(text) = key {
                    let Some(len) = super::side_index::text_key_len(text.as_bytes()) else {
                        continue;
                    };
                    if !buf.text(text.as_bytes(), len) {
                        return Ok(false);
                    }
                    #[cfg(any(test, feature = "test-failpoints"))]
                    crate::test_failpoints::text_probe_key_held(buf.reserved_bytes());
                    if refused_by(buf.bytes()) {
                        return Ok(false);
                    }
                }
            }
        }
        Ok(true)
    }

    /// The unique index over exactly `columns`: each of its columns in its
    /// order, with the position of that column's value in a key over
    /// `columns`; None without one
    fn unique_over(&self, columns: &[&str]) -> Result<Option<UniqueOrder>> {
        let schema = self.hot.schema();
        let mut found = None;
        self.hot.for_each_unique_non_pk_index(&mut |index| {
            let names = index.column_names();
            if found.is_none() && names.len() == columns.len() {
                found = (names.iter())
                    .map(|name| {
                        let at = columns.iter().position(|column| eq_names(column, name))?;
                        Some((schema.get_column_index(name)?, at))
                    })
                    .collect::<Option<UniqueOrder>>();
            }
            Ok(())
        })?;
        Ok(found)
    }

    /// One key's ids from every volume in `view`, from each volume's built
    /// index over the `unique` columns. Unanswered for a volume whose index
    /// is not built, which a read never builds, and for a value not of its
    /// column's type or of a FLOAT column, whose hash an equal value misses
    fn cold_tuple_candidates(
        &self,
        view: &super::manifest::ColdSnapshot,
        unique: &UniqueOrder,
        key: &[Value],
        max: usize,
        out: &mut Vec<i64>,
    ) -> Result<Option<crate::storage::traits::CappedEqual>> {
        use crate::core::DataType;
        use crate::storage::traits::CappedEqual;
        let schema = self.hot.schema();
        let mut unique_key = UniqueKey {
            columns: smallvec::SmallVec::new(),
            values: smallvec::SmallVec::new(),
        };
        for &(col, at) in unique {
            let data_type = schema.columns[col].data_type;
            if key[at].data_type() != data_type || data_type == DataType::Float {
                return Ok(None);
            }
            unique_key.columns.push(col);
            unique_key.values.push(&key[at]);
        }
        let start = out.len();
        for (_, cs) in view.volumes() {
            match self.unique_decision(cs, std::slice::from_ref(&unique_key)) {
                UniqueDecision::Empty => {}
                UniqueDecision::Pass => {
                    out.truncate(start);
                    return Ok(None);
                }
                UniqueDecision::Positions(positions) => {
                    let row_ids = cs.volume.row_ids()?;
                    out.extend(positions.iter().map(|&at| row_ids.at(at)));
                    if out.len() - start > max {
                        out.truncate(start);
                        return Ok(Some(CappedEqual::OverCap));
                    }
                }
            }
        }
        Ok(Some(CappedEqual::Copied))
    }

    /// One key's ids from every volume's side file in `view`, newest volume
    /// first, under the index identities in `scratch`; each volume admitted
    /// as the scan admits it and read through one reader on the caller's
    /// own space, its window the cap left. A volume the side file cannot
    /// serve, or a reader the ledger refuses, leaves the probe unanswered;
    /// a page that fails to read is the statement's error. The ids come
    /// from the resident row id column, so no volume is reloaded here.
    fn cold_equality_candidates(
        &self,
        view: &super::manifest::ColdSnapshot,
        column: &str,
        key: &Value,
        max: usize,
        out: &mut Vec<i64>,
        scratch: &mut crate::storage::traits::ProbeScratch,
    ) -> Result<Option<crate::storage::traits::CappedEqual>> {
        use super::secondary::{is_refused, READS};
        use crate::storage::traits::CappedEqual;
        let comparisons = [(column, crate::core::Operator::Eq, key)];
        // A TEXT key is asked as its byte range, encoded into the scratch
        let (def, low, high, text) = match self.side_bounds(&comparisons, &scratch.defs) {
            Some((def, low, high)) => (def, low, high, None),
            None => {
                let Value::Text(text) = key else {
                    return Ok(None);
                };
                let Some(def) = self.text_probe_def(column, &scratch.defs) else {
                    return Ok(None);
                };
                let Some(len) = super::side_index::text_key_len(text.as_bytes()) else {
                    return Ok(None);
                };
                let Some(split) = scratch.key.text_range(text.as_bytes(), len) else {
                    return Ok(None);
                };
                #[cfg(any(test, feature = "test-failpoints"))]
                crate::test_failpoints::text_probe_key_held(scratch.key.reserved_bytes());
                (def, 0, 0, Some(split))
            }
        };
        // The bloom filter hashes a value's own bits and type: the key it
        // asks for must be stored exactly so, not as -0.0 for 0.0, as another
        // NaN or as an INTEGER for a FLOAT
        let stored_as_asked = match (def.leading().map(|c| c.domain), key) {
            (Some(Domain::Integer), Value::Integer(_))
            | (Some(Domain::Timestamp), Value::Timestamp(_))
            | (Some(Domain::Text), Value::Text(_))
            | (Some(Domain::Boolean), Value::Boolean(_)) => true,
            (Some(Domain::Float), Value::Float(f)) => *f != 0.0 && !f.is_nan(),
            _ => false,
        };
        let bloom =
            [stored_as_asked.then(|| super::column::ColumnBloomFilter::hash_value_static(key))];
        let keys = match text {
            Some(split) => KeyRange::Bytes {
                lower: &scratch.key.bytes()[..split],
                upper: Some(&scratch.key.bytes()[split..]),
                capability: Capability::Equality,
            },
            None => KeyRange::I64(low, high),
        };
        // A volume no side file stands for leaves the probe unanswered
        // before any volume's pages are read
        scratch.pruned.clear();
        for (_, cs) in view.volumes() {
            // Before the volume's bloom filter, which may be read from its
            // file: the clock is read each time, as a read takes long
            scratch.deadline.check()?;
            let (skip, _, _) = Self::prune_volume(&cs.volume, &cs.mapping, &comparisons, &bloom)?;
            if !skip
                && (cs.side_for(def, keys.capability()).is_none()
                    || Self::range_misses_nan(cs, def, &keys))
            {
                READS.count(&READS.ineligible, 1);
                return Ok(None);
            }
            scratch.pruned.push(skip);
        }
        let start = out.len();
        for (at, (_, cs)) in view.volumes().enumerate() {
            if scratch.pruned.get(at).copied().unwrap_or(true) {
                continue;
            }
            scratch.deadline.check()?;
            // The reader is built on the space the caller keeps, so the pages
            // are admitted beside what that space does not hold yet
            let left = max - (out.len() - start);
            // The walk reads in windows, so a large `max` needs no larger window
            let window = left.min(super::secondary::SIDE_WINDOW);
            let reserve = super::secondary::reader_bytes(window)
                .saturating_sub(scratch.reader.reserved_bytes());
            let side = match self.side_admits(cs, def, keys, reserve, true)? {
                SideAdmission::Empty => continue,
                SideAdmission::Scan => return Ok(None),
                SideAdmission::Probe(side) => side,
            };
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::equality_probe_reader_taken();
            let mut reader = match side.reader_in(def.identity, window, &mut scratch.reader) {
                Ok(reader) => reader,
                Err(error) if is_refused(&error) => {
                    READS.count(&READS.refused, 1);
                    return Ok(None);
                }
                Err(error) => return Err(side_error(error)),
            };
            READS.count(&READS.probes, 1);
            let range = positions_of(&reader, keys).map_err(side_error)?;
            let count = range.1 - range.0;
            let rows = cs.volume.meta.row_count as u64;
            let refused = if count == 0 {
                READS.count(&READS.misses, 1);
                None
            } else if count * SIDE_SCAN_SHARE > rows.max(1) {
                READS.count(&READS.cost_scans, 1);
                Some(None)
            } else if count as usize > left {
                Some(Some(CappedEqual::OverCap))
            } else {
                None
            };
            if count == 0 || refused.is_some() {
                reader.release_into(&mut scratch.reader);
                match refused {
                    Some(answer) => return Ok(answer),
                    None => continue,
                }
            }
            READS.count(&READS.candidates, count);
            reader.walk(range);
            let row_ids = cs.volume.row_ids()?;
            let mut served = 0u64;
            while let Some(window) = reader.next_window().map_err(side_error)? {
                READS.count(&READS.windows, 1);
                for &position in window {
                    let Some(row_id) = row_ids.get(position as usize) else {
                        return Err(crate::core::Error::internal(
                            "side index names a position past the volume",
                        ));
                    };
                    out.push(row_id);
                }
                served += window.len() as u64;
            }
            READS.count(&READS.rows, served);
            if let Some(named) = scratch.side_ids.as_mut() {
                named.extend_from_slice(&out[out.len() - served as usize..]);
            }
            reader.release_into(&mut scratch.reader);
        }
        Ok(Some(CappedEqual::Copied))
    }

    /// Sorts the ids appended since `start` and drops the repeats
    fn dedup_from(out: &mut Vec<i64>, start: usize) {
        out[start..].sort_unstable();
        let mut kept = start;
        for at in start..out.len() {
            if kept == start || out[at] != out[kept - 1] {
                out[kept] = out[at];
                kept += 1;
            }
        }
        out.truncate(kept);
    }

    /// Whether binary search on a sorted column already narrowed `vol` to
    /// `start..end`, no more rows than one side file window reads, so the
    /// range is scanned and the side file is not asked
    fn range_beats_side(vol: &FrozenVolume, start: usize, end: usize) -> bool {
        (start > 0 || end < vol.meta.row_count) && end - start <= super::secondary::SIDE_WINDOW
    }

    fn prune_volume(
        vol: &FrozenVolume,
        mapping: &super::writer::ColumnMapping,
        comparisons: &[(&str, crate::core::Operator, &Value)],
        bloom_hashes: &[Option<u64>],
    ) -> Result<(bool, usize, usize)> {
        let mut start = 0usize;
        let mut end = vol.meta.row_count;

        // A filter column resolves through the mapping: the volume may
        // still hold a dropped column of that name
        for (comp_idx, &(col_name, op, value)) in comparisons.iter().enumerate() {
            if let Some(col_idx) = mapping.volume_column(vol, col_name) {
                let zm = &vol.meta.zone_maps[col_idx];
                let nans = vol.meta.nan_count(col_idx) != Some(0);
                let dominated = match op {
                    crate::core::Operator::Gt | crate::core::Operator::Gte => {
                        !zm.may_contain_gte(value, nans)
                    }
                    crate::core::Operator::Lt | crate::core::Operator::Lte => {
                        !zm.may_contain_lte(value, nans)
                    }
                    crate::core::Operator::Eq => {
                        !zm.may_contain_eq(value, nans)
                            || match bloom_hashes.get(comp_idx).and_then(|h| *h) {
                                Some(h) => !vol.blooms.might_contain_hash(col_idx, h)?,
                                None => false,
                            }
                    }
                    _ => false,
                };
                if dominated {
                    return Ok((true, 0, 0));
                }

                // Binary search on sorted columns.
                // V4 path: uses row-group zone maps to decompress only the target group.
                // Skip for cold volumes (no columns/compressed store available).
                // Zone maps already pruned; exact range narrowing runs after load.
                if vol.is_sorted(col_idx) && !vol.is_cold() {
                    let target = match value {
                        Value::Integer(i) => Some(*i),
                        Value::Timestamp(ts) => crate::core::value::timestamp_code(ts),
                        _ => None,
                    };
                    if let Some(target) = target {
                        // Use per-group binary search only when columns are
                        // deferred (not yet loaded). When eager,
                        // full columns are in OnceLock — use them directly.
                        let store = if vol.columns.should_use_group_cache() {
                            vol.columns.compressed_store()
                        } else {
                            None
                        };
                        match op {
                            crate::core::Operator::Gte => {
                                let idx = if let Some(st) = store {
                                    st.binary_search_ge(col_idx, target, &vol.meta.row_groups)?
                                } else {
                                    Some(vol.columns.get(col_idx)?.binary_search_ge(target))
                                };
                                if let Some(idx) = idx
                                    && idx > start
                                {
                                    start = idx;
                                }
                            }
                            crate::core::Operator::Gt => {
                                let idx = if let Some(st) = store {
                                    st.binary_search_gt(col_idx, target, &vol.meta.row_groups)?
                                } else {
                                    Some(vol.columns.get(col_idx)?.binary_search_gt(target))
                                };
                                if let Some(idx) = idx
                                    && idx > start
                                {
                                    start = idx;
                                }
                            }
                            crate::core::Operator::Lte => {
                                let idx = if let Some(st) = store {
                                    st.binary_search_gt(col_idx, target, &vol.meta.row_groups)?
                                } else {
                                    Some(vol.columns.get(col_idx)?.binary_search_gt(target))
                                };
                                if let Some(idx) = idx
                                    && idx < end
                                {
                                    end = idx;
                                }
                            }
                            crate::core::Operator::Lt => {
                                let idx = if let Some(st) = store {
                                    st.binary_search_ge(col_idx, target, &vol.meta.row_groups)?
                                } else {
                                    Some(vol.columns.get(col_idx)?.binary_search_ge(target))
                                };
                                if let Some(idx) = idx
                                    && idx < end
                                {
                                    end = idx;
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }

        Ok((start >= end, start, end))
    }

    /// `start..end` narrowed to the rows equal to each equality on a column
    /// `vol` holds sorted, found by binary search. Asked only once a unique
    /// index has passed the volume, since a search may decode a row group
    fn narrow_to_equalities(
        vol: &FrozenVolume,
        mapping: &super::writer::ColumnMapping,
        comparisons: &[(&str, crate::core::Operator, &Value)],
        mut start: usize,
        mut end: usize,
    ) -> Result<(usize, usize)> {
        if vol.is_cold() {
            return Ok((start, end));
        }
        let store = if vol.columns.should_use_group_cache() {
            vol.columns.compressed_store()
        } else {
            None
        };
        for &(col_name, op, value) in comparisons {
            if op != crate::core::Operator::Eq {
                continue;
            }
            let Some(col_idx) = mapping.volume_column(vol, col_name) else {
                continue;
            };
            // Only a value of the column's own type has its rows between
            // the two searches
            let target = match (value, vol.columns.data_type(col_idx)) {
                (Value::Integer(i), DataType::Integer) => *i,
                (Value::Timestamp(ts), DataType::Timestamp) => {
                    match crate::core::value::timestamp_code(ts) {
                        Some(code) => code,
                        None => continue,
                    }
                }
                _ => continue,
            };
            if !vol.is_sorted(col_idx) {
                continue;
            }
            let (first, past) = if let Some(st) = store {
                (
                    st.binary_search_ge(col_idx, target, &vol.meta.row_groups)?,
                    st.binary_search_gt(col_idx, target, &vol.meta.row_groups)?,
                )
            } else {
                let col = vol.columns.get(col_idx)?;
                (
                    Some(col.binary_search_ge(target)),
                    Some(col.binary_search_gt(target)),
                )
            };
            if let Some(idx) = first {
                start = start.max(idx);
            }
            if let Some(idx) = past {
                end = end.min(idx);
            }
        }
        Ok((start, end))
    }

    /// Create lazy segment scanners for a read query, applying zone map pruning
    /// and binary search on sorted columns for range predicates.
    ///
    /// Uses the per-row visibility bitmap on each ColdSegment for inter-volume
    /// dedup. The caller-provided `hot_skip` (hot row_ids and pending tombstones)
    /// is passed to every scanner unchanged — no per-volume accumulation needed.
    /// Committed tombstones are shared via Arc (no clone per volume).
    ///
    /// The `hot_skip` MUST be derived from actual hot scan results (not a
    /// separate B-tree read) to prevent the seal race.
    /// Cold scanners over the segments, then the hot rows
    fn scan_cold_and_hot(
        &self,
        column_indices: &[usize],
        needed: Option<&[bool]>,
        where_expr: Option<&dyn Expression>,
        access: ScanAccess<'_>,
        deadline: Deadline,
    ) -> Result<Box<dyn Scanner>> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("seg.scan_cold_and_hot");
        let unsealed = self
            .unsealed(|hot| hot.scan_access(access, column_indices, None, where_expr, deadline));
        if let Some(result) = unsealed {
            return result;
        }
        self.across_seals(|generation| {
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::test_failpoints::merged_read_began();

            // Collect hot rows FIRST to get a consistent snapshot of hot row_ids.
            // The skip set for cold scanners is derived from these actual results,
            // preventing the race where remove_moved_rows runs between building
            // the skip set and hot scanner execution (which would lose rows).
            let cut = self.read_cut();
            let hot_rows = self.hot_rows(where_expr, access, deadline)?;

            let mut skip: KeySet<i64> =
                KeySet::with_capacity_and_hasher(hot_rows.len(), Default::default());
            for &(id, _) in &hot_rows {
                skip.insert(id);
            }
            self.segment_mgr
                .insert_pending_tombstones_into(self.pending(), &mut skip);

            // Create lazy cold scanners with the skip set (no eager collection).
            // This avoids O(total_cold_rows) memory allocation that was making
            // ALL queries slow during checkpoint.
            let Some(cold_scanners) = self.create_segment_scanners_filtered(
                column_indices,
                needed,
                where_expr,
                skip,
                generation,
                cut,
                deadline,
            )?
            else {
                return Ok(None);
            };

            // Chain: cold scanners (lazy, streamed) + hot rows (already collected)
            let hot_scanner = Box::new(RowVecScanner::new(hot_rows)) as Box<dyn Scanner>;
            let mut sources: Vec<Box<dyn Scanner>> = cold_scanners;
            sources.push(hot_scanner);

            Ok(Some(
                Box::new(super::scanner::MergingScanner::new(sources)) as Box<dyn Scanner>
            ))
        })
    }

    /// What `comparisons` ask of every volume of this table
    fn reach_asks<'a>(
        &self,
        comparisons: &'a [(&'a str, crate::core::Operator, &'a Value)],
    ) -> Result<ReachAsks<'a>> {
        Ok(ReachAsks {
            comparisons,
            bloom_hashes: Self::precompute_bloom_hashes(comparisons),
            sides: self.side_asks(comparisons),
            unique_keys: self.unique_keys_for(comparisons)?,
        })
    }

    /// The rows of `cs`'s volume `asks` can match, None for none: zone maps
    /// and blooms first, then a built unique index, then an equality on a
    /// sorted column, then the side file, all before the volume's data is
    /// touched
    fn volume_reach(
        &self,
        cs: &super::manifest::ColdSegment,
        asks: &ReachAsks<'_>,
    ) -> Result<Option<VolumeReach>> {
        Ok(self.volume_reach_pruned(cs, asks, &|_| true)?.1)
    }

    /// `volume_reach`, with the range the zone maps, blooms and sorted
    /// columns leave before any index is asked, None when they rule the
    /// volume out; no index is asked for a range `holds` finds empty
    fn volume_reach_pruned(
        &self,
        cs: &super::manifest::ColdSegment,
        asks: &ReachAsks<'_>,
        holds: &dyn Fn((usize, usize)) -> bool,
    ) -> Result<PrunedReach> {
        let vol = &cs.volume;
        let comparisons = asks.comparisons;
        let (should_skip, start, end) =
            Self::prune_volume(vol, &cs.mapping, comparisons, &asks.bloom_hashes)?;
        if should_skip {
            return Ok((None, None));
        }
        let pruned = Some((start, end));
        if !holds((start, end)) {
            return Ok((pruned, None));
        }
        let reach = |walk, positions| VolumeReach {
            start,
            end,
            walk,
            positions,
        };
        let reach = match self.unique_decision(cs, &asks.unique_keys) {
            UniqueDecision::Empty => None,
            UniqueDecision::Positions(positions) => Some(reach(None, Some(positions))),
            UniqueDecision::Pass => {
                let (start, end) =
                    Self::narrow_to_equalities(vol, &cs.mapping, comparisons, start, end)?;
                if start >= end || !holds((start, end)) {
                    return Ok((pruned, None));
                }
                let narrowed = |walk| VolumeReach {
                    start,
                    end,
                    walk,
                    positions: None,
                };
                if Self::range_beats_side(vol, start, end) {
                    Some(narrowed(None))
                } else {
                    match self.side_decision(cs, &asks.sides)? {
                        SideDecision::Empty => None,
                        SideDecision::Walk(plan) => Some(narrowed(Some(plan))),
                        SideDecision::Scan => Some(narrowed(None)),
                    }
                }
            }
        };
        Ok((pruned, reach))
    }

    /// The rows of `vol`, `cs`'s volume as it is read, that `reach` reads
    /// when it names no positions, and a side walk whose reader is refused
    /// reads: a volume that was cold is pruned again once loaded, as its
    /// sorted columns can be searched now, unless the walk is `walking`
    /// already; None when nothing is left
    fn reach_range(
        cs: &super::manifest::ColdSegment,
        vol: &FrozenVolume,
        (reach, walking): (&VolumeReach, bool),
        asks: &ReachAsks<'_>,
    ) -> Result<Option<(usize, usize)>> {
        if !cs.volume.is_cold() {
            return Ok(Some((reach.start, reach.end)));
        }
        if reach.positions.is_some() || walking {
            return Ok(Some((0, vol.meta.row_count)));
        }
        let (_, s, e) = Self::prune_volume(vol, &cs.mapping, asks.comparisons, &asks.bloom_hashes)?;
        let (s, e) = Self::narrow_to_equalities(vol, &cs.mapping, asks.comparisons, s, e)?;
        // Narrowings that share no row leave nothing to read
        Ok((s < e).then_some((s, e)))
    }

    #[allow(clippy::too_many_arguments)]
    fn create_segment_scanners_filtered(
        &self,
        column_indices: &[usize],
        needed: Option<&[bool]>,
        where_expr: Option<&dyn Expression>,
        hot_skip: KeySet<i64>,
        generation: u64,
        cut: CommitCut,
        deadline: Deadline,
    ) -> Result<Option<Vec<Box<dyn Scanner>>>> {
        let comparisons = where_expr
            .map(|e| e.collect_comparisons())
            .unwrap_or_default();

        self.segment_mgr
            .check_schema_generation(self.schema_generation)?;
        // Capture once; load only volumes that survive metadata pruning.
        let view = self.born_snapshot(&cut);
        self.segment_mgr
            .check_schema_generation(self.schema_generation)?;
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::test_failpoints::merged_read_collected();
        if self.seal_moved(generation) {
            return Ok(None);
        }
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::test_failpoints::cold_volumes_taken();
        if view.seg_ids.is_empty() {
            return Ok(Some(Vec::new()));
        }

        // Committed tombstones are kept as a shared Arc (no clone).
        let tombstones_arc = &view.ts;

        // hot_skip is shared across all scanners via Arc — no clone per volume.
        let hot_skip_arc = Arc::new(hot_skip);

        let asks = self.reach_asks(&comparisons)?;
        let mut scanners_reverse: Vec<Box<dyn Scanner>> = Vec::with_capacity(view.seg_ids.len());

        for (seg_id, cs) in view.volumes() {
            let vol = &cs.volume;
            let Some(reach) = self.volume_reach(cs, &asks)? else {
                continue;
            };
            #[cfg(feature = "test-failpoints")]
            let positioned = reach.walk.is_some() || reach.positions.is_some();
            // Load cold volume on demand after zone-map/bloom pruning.
            let loaded;
            let vol = if vol.is_cold() {
                if reach.walk.is_some() {
                    super::secondary::READS.count(&super::secondary::READS.reloads, 1);
                }
                loaded = match self.load_volume_of_view(&view, seg_id)? {
                    Some(v) => v,
                    None => continue,
                };
                &loaded
            } else {
                vol
            };
            let Some((start, end)) = Self::reach_range(cs, vol, (&reach, false), &asks)? else {
                continue;
            };
            let VolumeReach {
                walk: plan,
                positions,
                ..
            } = reach;
            #[cfg(feature = "test-failpoints")]
            if !positioned {
                crate::test_failpoints::volume_range_pruned(end.saturating_sub(start));
            }

            // VolumeScanner constructor calls mark_accessed. A side walk's
            // range is the one a refused reader scans
            let mut scanner = if positions.is_none() && (start > 0 || end < vol.meta.row_count) {
                VolumeScanner::with_range(
                    Arc::clone(vol),
                    column_indices.to_vec(),
                    start,
                    end,
                    None,
                )
            } else {
                VolumeScanner::new(Arc::clone(vol), column_indices.to_vec(), None)
            }?;
            // Each scanner gets the same small hot_skip Arc (no clone of hot IDs).
            // Inter-volume dedup is handled by the per-volume visibility bitmap.
            scanner.set_skip_sets(Arc::clone(tombstones_arc), Arc::clone(&hot_skip_arc));
            scanner.set_visibility_bitmap(cs.visible.clone());
            scanner.view = self.view.clone();
            scanner.cut = cut.clone();
            scanner.deadline = deadline;
            let current_schema = self.hot.schema();
            // From the captured segment: a retired volume's mapping is no
            // longer in the live map, which answers with an identity one
            if !cs.mapping.is_identity || !cs.mapping.names.is_empty() {
                scanner.set_column_mapping(cs.mapping.clone());
            }
            if let Some(needed) = needed {
                scanner.set_needed_cols(needed);
            }
            // The walk's positions replace the range and the filter's
            // dictionary pre-scan, which is why it is set first; the filter
            // itself still runs on every row
            if let Some(plan) = plan {
                scanner.set_side_plan(*plan);
            }
            if let Some(positions) = positions {
                scanner.set_positions(positions);
            }

            if let Some(expr) = where_expr {
                let filter = expr.with_aliases(&Default::default());
                let mut prepared = filter;
                prepared.prepare_for_schema(current_schema);
                scanner.set_filter(prepared);
            }
            scanners_reverse.push(Box::new(scanner) as Box<dyn Scanner>);
        }

        // Reverse so oldest segments come first (consistent iteration order)
        scanners_reverse.reverse();
        Ok(Some(scanners_reverse))
    }

    /// Collect rows from segments into a RowVec, with zone map pruning
    /// and binary search on sorted columns.
    ///
    /// Uses the per-row visibility bitmap on each ColdSegment for inter-volume
    /// dedup. The caller-provided `hot_skip` (hot row_ids and pending tombstones)
    /// filters rows that are shadowed by the hot buffer.
    ///
    /// The `hot_skip` MUST be derived from actual hot scan results (not a separate
    /// B-tree read) to avoid races with concurrent `remove_moved_rows`.
    fn collect_cold_rows(
        &self,
        where_expr: Option<&dyn Expression>,
        hot_skip: KeySet<i64>,
        generation: u64,
        at: Option<&ReadPoint>,
        cut: &CommitCut,
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("seg.collect_cold_rows");
        self.segment_mgr
            .check_schema_generation(self.schema_generation)?;
        // A filter evaluates by column position and rejects every row until
        // it is prepared for the schema; callers hand it over as written
        let prepared = where_expr.map(|expr| {
            let mut prepared = expr.clone_box();
            prepared.prepare_for_schema(self.hot.schema());
            prepared
        });
        let where_expr = prepared.as_deref();
        let comparisons = where_expr
            .map(|e| e.collect_comparisons())
            .unwrap_or_default();

        // Capture once; load only volumes that survive metadata pruning.
        let view = self.born_snapshot(cut);
        self.segment_mgr
            .check_schema_generation(self.schema_generation)?;
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::test_failpoints::merged_read_collected();
        if self.seal_moved(generation) {
            return Ok(None);
        }
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::test_failpoints::cold_volumes_taken();

        let tombstones_arc = &view.ts;

        let total: usize = view.volumes().map(|(_, cs)| cs.volume.meta.row_count).sum();
        let mut rows = RowVec::with_capacity(total.min(64_000));

        // Pre-filter volumes using zone-map metadata BEFORE parallel dispatch.
        // This avoids rayon scheduling overhead for volumes that would be pruned.
        let bloom_hashes = Self::precompute_bloom_hashes(&comparisons);
        let mut pruned_volumes = Vec::with_capacity(view.seg_ids.len());
        for volume in view.volumes() {
            if comparisons.is_empty()
                || !Self::prune_volume(
                    &volume.1.volume,
                    &volume.1.mapping,
                    &comparisons,
                    &bloom_hashes,
                )?
                .0
            {
                pruned_volumes.push(volume);
            }
        }
        let hot_skip_ref = &hot_skip;
        let tombstones_ref = tombstones_arc;
        let fallible = where_expr.is_some_and(|expr| expr.can_fail());

        // Per-volume row collection closure. Returns Some(vol_rows) or None if pruned.
        let asks = self.reach_asks(&comparisons)?;
        let process_volume =
            |(seg_id, cs): &(u64, &super::manifest::ColdSegment)| -> Result<Option<RowVec>> {
                // The rows a read of the filter reads, decided before the
                // volume's data is touched
                let Some(reach) = self.volume_reach(cs, &asks)? else {
                    return Ok(None);
                };
                let mut walk = reach.walk.as_deref().map(start_walk).transpose()?.flatten();
                let positioned = walk.is_some() || reach.positions.is_some();
                // Load cold volume on demand after zone-map/bloom pruning.
                let loaded;
                let vol = if cs.volume.is_cold() {
                    if walk.is_some() {
                        super::secondary::READS.count(&super::secondary::READS.reloads, 1);
                    }
                    loaded = match self.load_volume_of_view(&view, *seg_id)? {
                        Some(v) => v,
                        None => return Ok(None),
                    };
                    &loaded
                } else {
                    cs.volume.mark_accessed();
                    &cs.volume
                };
                let walking = walk.is_some();
                let Some((start, end)) = Self::reach_range(cs, vol, (&reach, walking), &asks)?
                else {
                    return Ok(None);
                };
                let positions = reach.positions;
                #[cfg(feature = "test-failpoints")]
                if !positioned {
                    crate::test_failpoints::volume_range_pruned(end.saturating_sub(start));
                }

                let mut start = start;

                let store = vol.columns.compressed_store();
                // A side walk names the rows, so the dictionary is not searched
                let searched = if walk.is_some() {
                    &[][..]
                } else {
                    &comparisons[..]
                };
                // Through the mapping: the volume may hold a dropped or
                // renamed column under this name
                let dict_filters = super::scanner::dictionary_asks(
                    vol,
                    store,
                    searched,
                    (deadline, DeadlineSite::StorageRead),
                    |name| cs.mapping.volume_column(vol, name),
                )?
                .unwrap_or_else(|| {
                    start = end;
                    Vec::new()
                });

                if start >= end {
                    return Ok(None);
                }

                // From the captured segment, not the live map
                let mapping = &cs.mapping;

                // The rows that pass the dictionary filters, found in one pass
                // over the raw ids; None walks the whole range
                let mut candidates: Vec<usize> = Vec::new();
                // The walk or the positions name the rows; the dictionary
                // filters, which would load their columns whole, are left to
                // the row filter then
                let filters: smallvec::SmallVec<[super::column::DictFilter<'_>; 4]> = if positioned
                {
                    smallvec::SmallVec::new()
                } else {
                    dict_filters
                        .iter()
                        .map(|&(col_idx, expected)| {
                            vol.columns.get(col_idx).map(|col| (col, start, expected))
                        })
                        .collect::<std::io::Result<_>>()?
                };
                let prefiltered = !positioned
                    && !filters.is_empty()
                    && super::column::ColumnData::dict_matching_offsets(
                        &filters,
                        end - start,
                        &mut candidates,
                    )
                    .is_some();
                let indexed = walk.is_some();
                let mut reader = super::writer::RowReader::new(Arc::clone(vol));
                let mut next_row = {
                    let mut pos = 0usize;
                    let mut plain = start;
                    move || -> Result<Option<usize>> {
                        if let Some(walk) = walk.as_mut() {
                            walk.next_position().map_err(|error| {
                                crate::core::Error::internal(format!(
                                    "side index read failed: {error}"
                                ))
                            })
                        } else if let Some(positions) = positions.as_ref() {
                            let next = positions.get(pos).copied();
                            pos += 1;
                            Ok(next)
                        } else if prefiltered {
                            let Some(offset) = candidates.get(pos) else {
                                return Ok(None);
                            };
                            pos += 1;
                            Ok(Some(start + *offset))
                        } else if plain < end {
                            plain += 1;
                            Ok(Some(plain - 1))
                        } else {
                            Ok(None)
                        }
                    }
                };

                let row_ids = vol.row_ids()?;
                let mut vol_rows = RowVec::new();
                while let Some(i) = next_row()? {
                    deadline.charge(DeadlineSite::StorageRead, 1)?;
                    let row_id = row_ids.at(i);
                    let shown = match at {
                        // At a historical point a tombstone counts once the point sees it
                        Some(point) => {
                            cs.is_visible(i)
                                && !tombstones_ref
                                    .get(&row_id)
                                    .is_some_and(|&seq| point.sees(seq as i64))
                                && !hot_skip_ref.contains(&row_id)
                        }
                        None => {
                            self.shows_cold_row(cs, i, row_id, tombstones_ref, hot_skip_ref, cut)
                        }
                    };
                    if !shown {
                        continue;
                    }

                    if !prefiltered && !dict_filters.is_empty() {
                        let mut matches = true;
                        for &(col, _, expected_id) in &filters {
                            if col.is_null(i) || col.get_dict_id(i) != expected_id {
                                matches = false;
                                break;
                            }
                        }
                        if !matches {
                            continue;
                        }
                    }

                    let row = reader.row(i, mapping)?;
                    if let Some(expr) = where_expr
                        && !passes(expr, fallible, &row)?
                    {
                        continue;
                    }
                    vol_rows.push((row_id, row));
                }
                if indexed {
                    super::secondary::READS
                        .count(&super::secondary::READS.rows, vol_rows.len() as u64);
                }
                Ok(Some(vol_rows))
            };

        // Parallel or sequential volume processing.
        // Only use rayon when enough non-pruned volumes justify the scheduling overhead.
        let _total_cold_rows: usize = pruned_volumes
            .iter()
            .map(|(_, cs)| cs.volume.meta.row_count)
            .sum();
        #[cfg(feature = "parallel")]
        let per_volume_rows: Vec<Option<RowVec>> =
            if pruned_volumes.len() >= 4 && _total_cold_rows >= 100_000 {
                use rayon::prelude::*;
                pruned_volumes
                    .par_iter()
                    .map(&process_volume)
                    .collect::<Result<_>>()?
            } else {
                pruned_volumes
                    .iter()
                    .map(process_volume)
                    .collect::<Result<_>>()?
            };
        #[cfg(not(feature = "parallel"))]
        let per_volume_rows: Vec<Option<RowVec>> = pruned_volumes
            .iter()
            .map(process_volume)
            .collect::<Result<_>>()?;

        for vol_rows in per_volume_rows.into_iter().rev().flatten() {
            for entry in vol_rows {
                rows.push(entry);
            }
        }
        Ok(Some(rows))
    }

    /// Find a non-tombstoned, non-hot-shadowed row in the statement's segments.
    /// The snapshot is pre-verified warm (see segments_snapshot), so this
    /// statement-scoped lookup never reloads a volume after hot mutations.
    /// Compaction can remove live segments, but the snapshot pins their older
    /// volumes for the statement's original view. `deadline` is charged the
    /// versions a snapshot's hot ask passes.
    fn find_segment_row_in(
        &self,
        snap: &super::manifest::StatementSnapshot,
        cut: &CommitCut,
        row_id: i64,
        deadline: Deadline,
    ) -> Result<Option<(u64, super::manifest::ColdSegment, usize)>> {
        if self.hot_decides_row(row_id, deadline)? {
            return Ok(None);
        }
        // Tombstone view from the SAME snapshot; only the pending set is
        // read live because it is this transaction's own state.
        if self.is_row_tombstoned(&snap.tombstones, row_id, cut) {
            return Ok(None);
        }
        if self
            .segment_mgr
            .is_pending_tombstone(self.pending(), row_id)
        {
            return Ok(None);
        }
        for &seg_id in &snap.seg_ids_newest_first {
            let Some(cold) = snap.segs.get(&seg_id) else {
                continue;
            };
            if let Some(idx) = cold.locate_authoritative(row_id) {
                let mut located = cold.clone();
                located.volume = snap.volume(&self.segment_mgr, seg_id, cold)?;
                return Ok(Some((seg_id, located, idx)));
            }
        }
        Ok(None)
    }

    /// Prepares the sealed rows a DELETE takes away in `cold_rounds`: the
    /// rows `ids` names, or those `where_expr` selects. `hot_ids` keeps the
    /// ids named that no volume holds; the old rows are read here, so under
    /// the fence the DELETE reads nothing
    fn prepare_cold_deletes<'m>(
        &self,
        mgr: &'m super::manifest::SegmentManager,
        ids: Option<&[i64]>,
        where_expr: Option<&dyn Expression>,
        hot_ids: bool,
        deadline: Deadline,
    ) -> Result<PreparedDeletes<'m>> {
        if !mgr.has_segments() {
            let guard = mgr.acquire_seal_read();
            if !mgr.has_segments() {
                return Ok(PreparedDeletes {
                    _held: HeldRound {
                        guard: Some(guard),
                        snap: None,
                        whole: true,
                        mgr,
                    },
                    deletes: ColdDeleteRows::new(),
                    hot_ids: None,
                    seen: RoundSeen::default(),
                });
            }
            drop(guard);
        }
        let comparisons = where_expr
            .filter(|_| ids.is_none())
            .map(|e| e.collect_comparisons())
            .unwrap_or_default();
        let asks = self.reach_asks(&comparisons)?;
        let mut prep = ColdDeletes {
            hot_ids: hot_ids.then(Vec::new),
            ..ColdDeletes::default()
        };
        let held = self.cold_rounds(mgr, &mut |snap, cut, round, settled| {
            // Read before the round looks at the hot store; see claim_prepared.
            // A snapshot keeps a row whose hot version it does not see, one
            // published before this epoch: the claim asks each row
            prep.quiet = self
                .snapshot
                .is_none()
                .then(|| self.hot.publish_epoch_if_quiet())
                .flatten();
            if let Some(hot_ids) = &mut prep.hot_ids {
                hot_ids.clear();
            }
            if round > 0 {
                for d in prep.deletes.iter_mut() {
                    let row = (d.row_id, &d.old_row);
                    self.revalidate_row(snap, cut, row, &mut d.seg_id, deadline)?;
                }
                prep.prepared.extend(prep.deletes.iter().map(|d| d.row_id));
            }
            match ids {
                Some(ids) => self.prepare_cold_deletes_by_id(snap, cut, ids, &mut prep, deadline),
                None => {
                    self.prepare_cold_deletes_where(
                        snap, cut, where_expr, &asks, &mut prep, deadline,
                    )?;
                    // A volume registered at a settled generation is walked whole
                    prep.seen_segments.extend(settled);
                    Ok(())
                }
            }
        })?;
        let seen = RoundSeen {
            quiet: prep.quiet,
            tombstones: (!prep.deletes.is_empty())
                .then(|| self.unfiltered_tombstones(&held))
                .flatten(),
        };
        Ok(PreparedDeletes {
            _held: held,
            deletes: prep.deletes,
            hot_ids: Some(prep.hot_ids.unwrap_or_default()),
            seen,
        })
    }

    fn cold_reads_unsettled(mgr: &super::manifest::SegmentManager) -> crate::core::Error {
        let table = mgr.table_name();
        crate::core::Error::write_conflict(
            table.as_str(),
            None,
            None,
            format!(
                "the sealed volumes of table '{table}' kept changing while the statement read them"
            ),
        )
    }

    /// The row at `idx` of a located volume, read through its mapping by a
    /// reader kept across the rows of one volume, so its pins keep the
    /// groups decoded
    /// Reads a sealed row through `reader`, opened on the volume when it
    /// is not the reader's: the rows of one volume share its pinned
    /// groups, and the reader of a volume done with goes with them
    fn cold_row_of(
        reader: &mut Option<super::writer::RowReader>,
        cold: &super::manifest::ColdSegment,
        idx: usize,
    ) -> Result<Row> {
        let same = reader
            .as_ref()
            .is_some_and(|r| Arc::ptr_eq(r.volume(), &cold.volume));
        if !same {
            *reader = None;
        }
        reader
            .get_or_insert_with(|| super::writer::RowReader::new(Arc::clone(&cold.volume)))
            .row(idx, &cold.mapping)
            .map_err(crate::core::Error::from)
    }

    /// One round over the rows named that no round prepared yet; the rest
    /// go to `hot_ids`. The sealed rows are read volume by volume, so one
    /// volume's reader and pinned groups live at a time whatever order the
    /// ids visit the volumes
    fn prepare_cold_deletes_by_id(
        &self,
        snap: &super::manifest::StatementSnapshot,
        cut: &CommitCut,
        ids: &[i64],
        prep: &mut ColdDeletes,
        deadline: Deadline,
    ) -> Result<()> {
        // One id, the `pk = k` case, needs no ordering
        if let [row_id] = *ids {
            if prep.prepared.contains(&row_id) {
                return Ok(());
            }
            match self.find_segment_row_in(snap, cut, row_id, deadline)? {
                Some((seg_id, cold, idx)) => {
                    let old_row = Self::cold_row_of(&mut None, &cold, idx)?;
                    prep.deletes.push(ColdDelete {
                        row_id,
                        seg_id,
                        old_row,
                    });
                }
                None => {
                    if let Some(hot_ids) = &mut prep.hot_ids {
                        hot_ids.push(row_id);
                    }
                }
            }
            return Ok(());
        }
        let mut located: Vec<(u64, usize, i64)> = Vec::new();
        let mut segments: KeyMap<u64, super::manifest::ColdSegment> = KeyMap::default();
        for ids in ids.chunks(CHARGE_BEAT) {
            deadline.charge(DeadlineSite::StorageDelete, ids.len())?;
            for &row_id in ids {
                if prep.prepared.contains(&row_id) {
                    continue;
                }
                match self.find_segment_row_in(snap, cut, row_id, deadline)? {
                    Some((seg_id, cold, idx)) => {
                        segments.entry(seg_id).or_insert(cold);
                        located.push((seg_id, idx, row_id));
                    }
                    None => {
                        if let Some(hot_ids) = &mut prep.hot_ids {
                            hot_ids.push(row_id);
                        }
                    }
                }
            }
        }
        located.sort_by_key(|&(seg_id, idx, _)| (seg_id, idx));
        // An id named twice is one row
        located.dedup_by_key(|&mut (_, _, row_id)| row_id);
        let mut old_rows: Option<super::writer::RowReader> = None;
        for rows in located.chunks(CHARGE_BEAT) {
            deadline.charge(DeadlineSite::StorageDelete, rows.len())?;
            for &(seg_id, idx, row_id) in rows {
                let old_row = Self::cold_row_of(&mut old_rows, &segments[&seg_id], idx)?;
                prep.deletes.push(ColdDelete {
                    row_id,
                    seg_id,
                    old_row,
                });
            }
        }
        Ok(())
    }

    /// One round over the rows the filter selects, in the volumes not
    /// walked whole yet: the predicate reads only its own columns, and only
    /// a match reads the whole old row
    #[allow(clippy::too_many_arguments)]
    fn prepare_cold_deletes_where(
        &self,
        snap: &super::manifest::StatementSnapshot,
        cut: &CommitCut,
        where_expr: Option<&dyn Expression>,
        asks: &ReachAsks<'_>,
        prep: &mut ColdDeletes,
        deadline: Deadline,
    ) -> Result<()> {
        let volumes = snap.volumes_newest_first();
        let reaches = self.walk_reaches(snap, &volumes, &prep.seen_segments, asks, deadline)?;
        // Only the volumes ask it: without one, the hot store is not asked
        if reaches.is_empty() {
            return Ok(());
        }
        let mut left = reaches.iter().map(WalkVolume::candidates).sum();
        let mut decides = self.hot_decides(left, deadline)?;
        let schema = self.hot.schema();
        // The columns the predicate reads; every row matches without one,
        // and an expression whose columns are unknown reads them all
        let needed_cols: Option<Vec<bool>> = where_expr.and_then(|expr| {
            let mut cols = Vec::new();
            if expr.collect_column_indices(&mut cols) {
                // Volumes wider or narrower after schema evolution clamp the mask
                let mask_len = schema.columns.len();
                let mut mask = vec![false; mask_len];
                for &ci in &cols {
                    if ci < mask_len {
                        mask[ci] = true;
                    }
                }
                Some(mask)
            } else {
                None
            }
        });
        // Reused for every row: the buffer is allocated once
        let mut reusable_row = Row::with_capacity(schema.columns.len());
        let fallible = where_expr.is_some_and(|expr| expr.can_fail());
        let leading = before_any_failure(where_expr, asks.comparisons);
        let texts = leading.as_deref().unwrap_or(asks.comparisons);
        for reached in &reaches {
            let walk = self.open_walk(reached, &mut left, &mut decides)?;
            let WalkVolume {
                seg_id, cs, vol, ..
            } = reached;
            let mapping = &cs.mapping;
            let row_ids = vol.row_ids()?;
            let site = (deadline, DeadlineSite::StorageDelete);
            let shows = &mut |i| {
                self.shows_cold_row_by(cs, (i, row_ids.at(i)), &snap.tombstones, &decides, cut)
            };
            // Asked row by row, a hot version may leave while the walk runs
            let settled = matches!(decides, HotDecides::Gathered(_));
            reached.each_candidate(walk, texts, site, (shows, settled), &mut |i, reader| {
                let row_id = row_ids.at(i);
                if !self.shows_cold_row_by(cs, (i, row_id), &snap.tombstones, &decides, cut)?
                    || (!prep.prepared.is_empty() && prep.prepared.contains(&row_id))
                {
                    return Ok(());
                }
                #[cfg(feature = "test-failpoints")]
                crate::test_failpoints::cold_delete_row_walked();
                if let Some(expr) = where_expr {
                    reusable_row.clear();
                    match (&needed_cols, mapping.is_identity) {
                        (Some(mask), true) => {
                            for ci in 0..vol.columns.len() {
                                if ci < mask.len() && mask[ci] {
                                    reusable_row.push(reader.cell(ci, i, Some(row_id))?);
                                } else {
                                    reusable_row.push(Value::Null(vol.columns.data_type(ci)));
                                }
                            }
                        }
                        (Some(mask), false) => {
                            for (ci, src) in mapping.sources.iter().enumerate() {
                                if ci < mask.len() && mask[ci] {
                                    match src {
                                        super::writer::ColSource::Volume(vi) => {
                                            reusable_row.push(reader.cell(*vi, i, Some(row_id))?);
                                        }
                                        super::writer::ColSource::Default(val) => {
                                            reusable_row.push(val.clone());
                                        }
                                    }
                                } else {
                                    match src {
                                        super::writer::ColSource::Volume(vi) => {
                                            reusable_row
                                                .push(Value::Null(vol.columns.data_type(*vi)));
                                        }
                                        super::writer::ColSource::Default(val) => {
                                            reusable_row.push(Value::Null(val.data_type()));
                                        }
                                    }
                                }
                            }
                        }
                        (None, true) => {
                            for ci in 0..vol.columns.len() {
                                reusable_row.push(reader.cell(ci, i, Some(row_id))?);
                            }
                        }
                        (None, false) => {
                            for src in &mapping.sources {
                                match src {
                                    super::writer::ColSource::Volume(vi) => {
                                        reusable_row.push(reader.cell(*vi, i, Some(row_id))?);
                                    }
                                    super::writer::ColSource::Default(val) => {
                                        reusable_row.push(val.clone());
                                    }
                                }
                            }
                        }
                    };
                    if !passes(expr, fallible, &reusable_row)? {
                        return Ok(());
                    }
                }
                let old_row = reader.row_with_id(i, Some(row_id), mapping)?;
                prep.deletes.push(ColdDelete {
                    row_id,
                    seg_id: *seg_id,
                    old_row,
                });
                Ok(())
            })?;
        }
        Ok(())
    }

    /// Under the fence: claims the prepared rows, runs the hot half, then
    /// deletes the sealed rows from what the rounds read. A failure before
    /// the first sealed row is deleted lets go of the claims taken here.
    /// `hot_half` gets the prepared rows the transaction changed since
    fn apply_cold_deletes(
        &mut self,
        deletes: ColdDeleteRows,
        seen: RoundSeen,
        hot_half: impl FnOnce(&mut Box<dyn Table>, &[i64]) -> Result<i32>,
    ) -> Result<i32> {
        let count = self.apply_cold_deletes_unless_held(deletes, seen, |hot, own| {
            hot_half(hot, own).map(Some)
        })?;
        Ok(count.unwrap_or_default())
    }

    /// [`Self::apply_cold_deletes`], where a hot half answering None holds
    /// the whole delete back: no sealed row is deleted, the claims taken
    /// here go, and None is the answer
    fn apply_cold_deletes_unless_held(
        &mut self,
        mut deletes: ColdDeleteRows,
        seen: RoundSeen,
        hot_half: impl FnOnce(&mut Box<dyn Table>, &[i64]) -> Result<Option<i32>>,
    ) -> Result<Option<i32>> {
        Self::claim_prepared(
            self.hot.as_ref(),
            &self.segment_mgr,
            &deletes,
            |d| d.row_id,
            &seen,
        )?;
        // Changed through another handle since the round, a row is this
        // transaction's hot row now, deleted or not by the hot half
        let mut changed = if deletes.is_empty() {
            smallvec::SmallVec::new()
        } else {
            self.segment_mgr
                .pending_among(self.pending(), deletes.iter().map(|d| d.row_id))
        };
        if !changed.is_empty() {
            changed.sort_unstable();
            deletes.retain(|d| changed.binary_search(&d.row_id).is_err());
        }
        let hot_count = match hot_half(&mut self.hot, &changed) {
            Ok(Some(count)) => count,
            held => {
                for d in &deletes {
                    self.hot.release_claim(d.row_id);
                }
                return held;
            }
        };
        let txn_id = self.txn_id();
        let cold_count = deletes.len() as i32;
        for d in deletes {
            Self::delete_claimed_cold_row(&mut self.hot, &self.segment_mgr, txn_id, d)?;
        }
        Ok(Some(hot_count + cold_count))
    }

    /// Deletes a sealed row the statement prepared and claimed
    fn delete_claimed_cold_row(
        hot: &mut Box<dyn Table>,
        segment_mgr: &super::manifest::SegmentManager,
        txn_id: i64,
        cold: ColdDelete,
    ) -> Result<()> {
        let ColdDelete {
            row_id, old_row, ..
        } = cold;
        // A swallowed failure here tombstones the cold row while its hot
        // index entries survive, wedging a key value
        hot.delete_by_row_ids(&[row_id])?;
        // The volume's copy is what the delete takes away: an index that
        // keeps sealed rows drops its keys at commit and takes them back
        // if the commit fails
        hot.mark_sealed_original(row_id, old_row)?;
        // Track tombstone for commit. Pending tombstones are applied on commit
        // and discarded on rollback to prevent isolation violations.
        segment_mgr.add_pending_tombstone(txn_id, row_id);
        Ok(())
    }

    /// The sealed rows of `row_ids` that `filter` keeps, each read with the
    /// columns `needed` marks, added to `buffer`; the ids no volume holds go
    /// to `hot_ids`, `cached` keeps the reader of the last volume read. The
    /// hot check of each id charges `deadline`
    #[inline(always)]
    fn sealed_rows_into(
        &self,
        row_ids: &[i64],
        (filter, fallible, deadline, needed): (&dyn Expression, bool, Deadline, Option<&[bool]>),
        lookup: &SegmentLookup,
        buffer: &mut RowVec,
        (hot_ids, cached): (
            &mut Vec<i64>,
            &mut Option<(super::writer::RowReader, super::writer::ColumnMapping)>,
        ),
    ) -> Result<()> {
        for &row_id in row_ids {
            match self.find_segment_row_by(row_id, deadline, lookup)? {
                Some(found) => {
                    let idx = found.idx;
                    if !cached
                        .as_ref()
                        .is_some_and(|(reader, _)| Arc::ptr_eq(reader.volume(), &found.volume))
                    {
                        *cached = Some((
                            super::writer::RowReader::new(Arc::clone(&found.volume)),
                            found.mapping()?.clone(),
                        ));
                    }
                    let (reader, mapping) = cached
                        .as_mut()
                        .map(|(reader, mapping)| (reader, &*mapping))
                        .expect("reader just set");
                    let row = reader.row_needed(idx, None, mapping, needed)?;
                    if passes(filter, fallible, &row)? {
                        buffer.push((row_id, row));
                    }
                }
                _ => {
                    hot_ids.push(row_id);
                }
            }
        }
        Ok(())
    }

    /// One round of `fetch_rows_by_ids_into` across seals: the rows of
    /// `row_ids`, sealed then hot, that `read.0` keeps, a sealed one read
    /// with the columns `read.2` marks, added to `buffer`; `TIMED` charges
    /// `deadline` a run of ids at a time
    #[inline(always)]
    fn fetch_round<const TIMED: bool>(
        &self,
        row_ids: &[i64],
        read: (&dyn Expression, bool, Option<&[bool]>),
        buffer: &mut RowVec,
        deadline: Deadline,
    ) -> Result<()> {
        let mut hot_ids = Vec::new();
        let mut cached = None;
        let sealed = (read.0, read.1, deadline, read.2);
        let lookup = self.segment_lookup();
        if TIMED {
            for ids in row_ids.chunks(CHARGE_BEAT) {
                deadline.charge(DeadlineSite::StorageRead, ids.len())?;
                let held = (&mut hot_ids, &mut cached);
                self.sealed_rows_into(ids, sealed, &lookup, buffer, held)?;
            }
        } else {
            let held = (&mut hot_ids, &mut cached);
            self.sealed_rows_into(row_ids, sealed, &lookup, buffer, held)?;
        }
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::test_failpoints::row_ids_classified();

        if !hot_ids.is_empty() {
            self.hot
                .fetch_rows_by_ids_into(&hot_ids, read.0, buffer, deadline)?;
        }
        self.check_cold()
    }

    /// [`Self::fetch_round`] charged, compiled apart so the untimed loop
    /// holds no charge
    #[inline(never)]
    fn fetch_round_timed(
        &self,
        row_ids: &[i64],
        read: (&dyn Expression, bool, Option<&[bool]>),
        buffer: &mut RowVec,
        deadline: Deadline,
    ) -> Result<()> {
        self.fetch_round::<true>(row_ids, read, buffer, deadline)
    }

    /// `fetch_rows_by_ids_into`, a sealed row read with only the columns
    /// `needed` marks, the others typed NULLs; every column without a mask
    pub(crate) fn fetch_rows_needed_into(
        &self,
        row_ids: &[i64],
        (filter, needed): (&dyn Expression, Option<&[bool]>),
        buffer: &mut RowVec,
        deadline: Deadline,
    ) -> Result<()> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("seg.fetch_rows_by_ids_into");
        // Taken before the hot-only attempt, so a refused one's rows go too
        let start = buffer.len();
        if let Some(result) =
            self.unsealed(|hot| hot.fetch_rows_by_ids_into(row_ids, filter, buffer, deadline))
        {
            return result;
        }

        let read = (filter, filter.can_fail(), needed);
        // An id decided hot before a seal and read after it finds nothing,
        // so the read is settled: a seal landing across it starts it over
        self.settled_across_seals(|| {
            buffer.truncate(start);
            match deadline.is_none() {
                true => self.fetch_round::<false>(row_ids, read, buffer, deadline),
                false => self.fetch_round_timed(row_ids, read, buffer, deadline),
            }
        })
    }

    fn find_segment_row(&self, row_id: i64, deadline: Deadline) -> Result<Option<SegmentRow>> {
        self.find_segment_row_by(row_id, deadline, &self.segment_lookup())
    }

    /// The cut and the cold state a run of row lookups reads by, taken once
    /// so every id of the run answers for the same moment
    fn segment_lookup(&self) -> SegmentLookup {
        let cut = self.read_cut();
        (cut, self.segment_mgr.cold_snapshot())
    }

    /// `find_segment_row` by the cut and the volumes, newest first, and
    /// tombstones of `lookup`
    fn find_segment_row_by(
        &self,
        row_id: i64,
        deadline: Deadline,
        (cut, view): &SegmentLookup,
    ) -> Result<Option<SegmentRow>> {
        // A hot version this transaction sees decides the row; a newer one it
        // does not see leaves the sealed copy to the tombstones below
        if self.hot.has_visible_row(row_id, deadline)? {
            return Ok(None);
        }
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::segment_row_hot_checked();
        // Check committed tombstones (snapshot-aware: newer tombstones are invisible)
        if self.is_row_tombstoned(&view.ts, row_id, cut) {
            return Ok(None);
        }
        // Check pending tombstones for this transaction (no Vec clone)
        if self
            .segment_mgr
            .is_pending_tombstone(self.pending(), row_id)
        {
            return Ok(None);
        }

        // Metadata-only search: row_ids are in vol.meta (available even on cold volumes).
        // No ensure_columns needed — avoids reloading all cold segments for a point lookup.
        for &seg_id in &view.seg_ids {
            let Some(cold) = view.segs.get(&seg_id) else {
                continue;
            };
            if !self.shows_volume(cold, cut) {
                continue;
            }
            let Some(idx) = cold.locate_authoritative(row_id) else {
                continue;
            };
            let segs = Arc::clone(&view.segs);
            if cold.volume.is_cold() {
                // Through the file the lookup pinned, so a segment a
                // compaction dropped since is still the one read
                let loaded = match &cold.file {
                    Some(handle) => self.segment_mgr.ensure_pinned_volume(seg_id, handle)?,
                    None => self.segment_mgr.ensure_volume(seg_id)?,
                };
                if let Some(volume) = loaded {
                    return Ok(Some(SegmentRow {
                        segs,
                        seg_id,
                        volume,
                        idx,
                    }));
                }
                // ensure_volume returned None: compaction removed this
                // segment. Row now lives in a newer compacted volume.
                // Retry once with fresh manifest state; compaction takes no
                // born volume, so the row is one the cut sees in any map
                return self.find_segment_row_retry(row_id, cut);
            }
            cold.volume.mark_accessed();
            let volume = Arc::clone(&cold.volume);
            return Ok(Some(SegmentRow {
                segs,
                seg_id,
                volume,
                idx,
            }));
        }
        Ok(None)
    }

    /// Retry find_segment_row with a fresh consistent snapshot.
    /// Called when ensure_volume returns None (compaction removed the segment).
    fn find_segment_row_retry(&self, row_id: i64, cut: &CommitCut) -> Result<Option<SegmentRow>> {
        // ensure_columns before manifest lock to avoid deadlock
        // (ensure_columns may need manifest.write via reload_cold_volumes).
        let segs = self.segment_mgr.segments_snapshot()?;
        let seg_ids: Vec<u64> = {
            let manifest = self.segment_mgr.manifest();
            manifest
                .segments
                .iter()
                .rev()
                .map(|m| m.segment_id)
                .collect()
        };
        for &seg_id in &seg_ids {
            let Some(cold) = segs.get(&seg_id) else {
                continue;
            };
            if !self.shows_volume(cold, cut) {
                continue;
            }
            if let Some(idx) = cold.locate_authoritative(row_id) {
                // segments_snapshot fails closed, so vol is never cold here.
                cold.volume.mark_accessed();
                let volume = Arc::clone(&cold.volume);
                return Ok(Some(SegmentRow {
                    segs,
                    seg_id,
                    volume,
                    idx,
                }));
            }
        }
        Ok(None)
    }

    /// Generic fallback for min_column scan on non-numeric column types.
    /// Used for Dictionary, Boolean, and Bytes columns where typed direct
    /// comparison is not practical.
    #[allow(clippy::too_many_arguments)]
    fn min_column_scan_generic(
        &self,
        row_ids: &RowIds,
        shown: &ShownRows,
        col: &super::column::ColumnData,
        overall_min: &mut Option<Value>,
        deadline: Deadline,
    ) -> Result<()> {
        for rows in row_groups(0..row_ids.len()) {
            deadline.charge(DeadlineSite::StorageAggregate, rows.len())?;
            for i in rows {
                if col.is_null(i) || !shown.has(i) {
                    continue;
                }
                let val = col.get_value(i);
                match overall_min {
                    None => *overall_min = Some(val),
                    &mut Some(ref current) => {
                        if let Ok(std::cmp::Ordering::Less) = val.compare(current) {
                            *overall_min = Some(val);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Generic fallback for max_column scan on non-numeric column types.
    #[allow(clippy::too_many_arguments)]
    fn max_column_scan_generic(
        &self,
        row_ids: &RowIds,
        shown: &ShownRows,
        col: &super::column::ColumnData,
        overall_max: &mut Option<Value>,
        deadline: Deadline,
    ) -> Result<()> {
        for rows in row_groups(0..row_ids.len()) {
            deadline.charge(DeadlineSite::StorageAggregate, rows.len())?;
            for i in rows {
                if col.is_null(i) || !shown.has(i) {
                    continue;
                }
                let val = col.get_value(i);
                match overall_max {
                    None => *overall_max = Some(val),
                    &mut Some(ref current) => {
                        if let Ok(std::cmp::Ordering::Greater) = val.compare(current) {
                            *overall_max = Some(val);
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

impl Table for SegmentedTable {
    // =========================================================================
    // Metadata
    // =========================================================================

    fn name(&self) -> &str {
        self.hot.name()
    }

    fn schema(&self) -> &Schema {
        self.hot.schema()
    }

    fn layout_token(&self) -> LayoutToken {
        self.hot.layout_token()
    }

    fn schema_arc(&self) -> CompactArc<Schema> {
        self.hot.schema_arc()
    }

    fn txn_id(&self) -> i64 {
        self.hot.txn_id()
    }

    // =========================================================================
    // DDL — delegate to hot buffer
    // =========================================================================

    fn create_column(&mut self, name: &str, column_type: DataType, nullable: bool) -> Result<()> {
        self.segment_mgr.check_writable()?;
        self.hot.create_column(name, column_type, nullable)
    }

    fn drop_column(&mut self, name: &str) -> Result<()> {
        self.segment_mgr.check_writable()?;
        self.hot.drop_column(name)
    }

    // =========================================================================
    // DML — writes go to hot buffer, constraints checked against segments
    // =========================================================================

    fn insert_with_id(&mut self, row: Row) -> Result<(i64, Row)> {
        self.segment_mgr.check_writable()?;
        let _admitted = TxnGate::admit_for(&self.gate)?;
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::statement_admitted();
        let mut stored = Row::new();
        let row_id = self.insert_in_order(row, &mut |row| stored = row.clone())?;
        Ok((row_id, stored))
    }

    fn insert_discard(&mut self, row: Row) -> Result<i64> {
        self.segment_mgr.check_writable()?;
        let _admitted = TxnGate::admit_for(&self.gate)?;
        self.insert_in_order(row, &mut |_| ())
    }

    fn admit_loaded_row(&mut self, row: &mut Row) -> Result<i64> {
        self.hot.admit_loaded_row(row)
    }

    fn insert_batch(&mut self, rows: Vec<Row>) -> Result<()> {
        self.segment_mgr.check_writable()?;
        let _admitted = TxnGate::admit_for(&self.gate)?;
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::statement_admitted();
        self.check_insert_schema()?;
        // Row by row, as the hot store takes a batch
        #[cfg(feature = "test-failpoints")]
        let mut written = 0;
        for row in rows {
            self.insert_in_order(row, &mut |_| ())?;
            #[cfg(feature = "test-failpoints")]
            {
                written += 1;
                crate::test_failpoints::batch_rows_written(written);
            }
        }
        Ok(())
    }

    fn update(
        &mut self,
        access: ScanAccess<'_>,
        where_expr: Option<&dyn Expression>,
        setter: &mut dyn FnMut(i64, Row) -> Result<(Row, bool)>,
        deadline: Deadline,
    ) -> Result<i32> {
        self.update_holding(access, where_expr, &mut row_setter(setter), deadline)
    }

    fn update_holding(
        &mut self,
        access: ScanAccess<'_>,
        where_expr: Option<&dyn Expression>,
        setter: &mut RowSetter<'_>,
        deadline: Deadline,
    ) -> Result<i32> {
        self.segment_mgr.check_writable()?;
        let _admitted = TxnGate::admit_for(&self.gate)?;
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::statement_admitted();
        let keyed = matches!(access, ScanAccess::Index(IndexPlan::Key));
        // A bare `pk = k` names one row: resolve it by id instead of walking
        // every cold row and collecting every hot id
        if let Some(pk) = where_expr
            .filter(|_| keyed)
            .and_then(|e| crate::storage::mvcc::table::pk_equality_id(e, self.hot.schema()))
        {
            return self.update_admitted_by_row_ids(&[pk], setter, deadline);
        }
        let txn_id = self.txn_id();
        // A key, or a key IN list, ANDed with other conditions names the
        // cold rows they judge
        let named = self.named_keys(access, where_expr);
        // The cold rows the statement changes are read, filtered, set and
        // checked outside the fence; under it they are claimed, then the hot
        // rows are set, skipping every row the cold half ran the setter on
        let prepared = self.prepare_cold_updates(
            &self.segment_mgr,
            named.as_deref().map(Vec::as_slice),
            where_expr,
            setter,
            deadline,
        )?;
        let mut plan = PlannedUpdate {
            cold: prepared.changes,
            cold_same: prepared.same,
            deadline,
            ..PlannedUpdate::default()
        };
        let held = self.claim_planned(&plan, &prepared.held, deadline)?;
        let skip = (!prepared.visited.is_empty()).then_some(&prepared.visited);
        let planned = self
            .hot
            .plan_update(access, where_expr, setter, skip, &mut plan, deadline);
        let mgr = &self.segment_mgr;
        Self::publish_prepared(&mut self.hot, mgr, txn_id, (plan, held), planned)
    }

    fn update_by_row_ids(
        &mut self,
        row_ids: &[i64],
        setter: &mut dyn FnMut(i64, Row) -> Result<(Row, bool)>,
    ) -> Result<i32> {
        self.update_by_row_ids_with_deadline(row_ids, setter, Deadline::NONE)
    }

    fn update_by_row_ids_with_deadline(
        &mut self,
        row_ids: &[i64],
        setter: &mut dyn FnMut(i64, Row) -> Result<(Row, bool)>,
        deadline: Deadline,
    ) -> Result<i32> {
        self.update_holding_by_row_ids(row_ids, &mut row_setter(setter), deadline)
    }

    fn update_holding_by_row_ids(
        &mut self,
        row_ids: &[i64],
        setter: &mut RowSetter<'_>,
        deadline: Deadline,
    ) -> Result<i32> {
        self.segment_mgr.check_writable()?;
        let _admitted = TxnGate::admit_for(&self.gate)?;
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::statement_admitted();
        self.update_admitted_by_row_ids(row_ids, setter, deadline)
    }

    fn delete_by_row_ids(&mut self, row_ids: &[i64]) -> Result<i32> {
        self.segment_mgr.check_writable()?;
        let _admitted = TxnGate::admit_for(&self.gate)?;
        let mgr = Arc::clone(&self.segment_mgr);
        // The sealed rows the ids name are read outside the fence
        let prepared =
            self.prepare_cold_deletes(&mgr, Some(row_ids), None, true, Deadline::NONE)?;
        let hot_ids = prepared.hot_ids.as_deref().unwrap_or(row_ids);
        self.apply_cold_deletes(prepared.deletes, prepared.seen, |hot, changed| {
            if !changed.is_empty() {
                let ids: Vec<i64> = hot_ids.iter().chain(changed).copied().collect();
                hot.delete_by_row_ids(&ids)
            } else if hot_ids.is_empty() {
                Ok(0)
            } else {
                hot.delete_by_row_ids(hot_ids)
            }
        })
    }

    fn delete_found(
        &mut self,
        row_ids: &mut Vec<i64>,
        found: &FoundVersions,
        changed: &mut Vec<(i64, Row, VersionMark)>,
        deadline: Deadline,
    ) -> Result<i32> {
        self.segment_mgr.check_writable()?;
        let _admitted = TxnGate::admit_for(&self.gate)?;
        let mgr = Arc::clone(&self.segment_mgr);
        let handed = changed.len();
        // A sealed row the snapshot still holds is there to delete; a row
        // it does not is the hot store's, deleted if still visible
        let mut prepared = self.prepare_cold_deletes(&mgr, Some(row_ids), None, true, deadline)?;
        let Some(mut hot_ids) = prepared.hot_ids else {
            let count =
                self.apply_cold_deletes_unless_held(prepared.deletes, prepared.seen, |hot, _| {
                    let count = hot.delete_found(row_ids, found, changed, deadline)?;
                    Ok((changed.len() == handed).then_some(count))
                })?;
            return Ok(count.unwrap_or_default());
        };
        // A sealed row in a volume the table held when the rows were found,
        // or in one whose seal_seq the cut covers, which bounds the commits
        // of every row it holds, is the version found
        if !prepared.deletes.is_empty() {
            let manifest = mgr.manifest();
            for d in prepared.deletes.iter_mut() {
                let covered = || {
                    manifest
                        .segments
                        .iter()
                        .find(|meta| meta.segment_id == d.seg_id)
                        .is_some_and(|meta| found.cut.sees_through(meta.seal_seq as i64))
                };
                if !found.sealed(d.row_id, d.seg_id, covered) {
                    let row = std::mem::take(&mut d.old_row);
                    changed.push((d.row_id, row, VersionMark::Sealed(d.seg_id)));
                }
            }
            if changed.len() != handed {
                return Ok(0);
            }
        }
        let mut offered = None;
        let count =
            self.apply_cold_deletes_unless_held(prepared.deletes, prepared.seen, |hot, own| {
                hot_ids.extend_from_slice(own);
                if hot_ids.is_empty() {
                    return Ok(Some(0));
                }
                offered = Some(hot_ids.clone());
                let count = hot.delete_found(&mut hot_ids, found, changed, deadline)?;
                Ok((changed.len() == handed).then_some(count))
            })?;
        let Some(count) = count else {
            return Ok(0);
        };
        if let Some(offered) = offered.filter(|offered| hot_ids.len() != offered.len()) {
            let kept: I64Set = hot_ids.iter().copied().collect();
            let gone: I64Set = offered
                .iter()
                .copied()
                .filter(|id| !kept.contains(*id))
                .collect();
            row_ids.retain(|id| !gone.contains(*id));
        }
        Ok(count)
    }

    fn sealed_volume_ids(&self) -> Vec<u64> {
        self.segment_mgr.segments_raw().keys().copied().collect()
    }

    fn get_active_row_ids(&self, deadline: Deadline) -> Result<Vec<i64>> {
        if let Some(result) = self.unsealed(|hot| hot.get_active_row_ids(deadline)) {
            return result;
        }
        self.across_seals(|generation| match deadline.is_none() {
            true => self.active_ids_round::<false>(generation, deadline),
            false => self.active_ids_round_timed(generation, deadline),
        })
    }

    fn visible_row_ids_excluding(
        &self,
        exclude: &crate::common::I64Set,
        limit: usize,
        deadline: Deadline,
    ) -> Result<Vec<i64>> {
        // Without a volume the hot walk in key order stops at the limit
        if let Some(result) =
            self.unsealed(|hot| hot.visible_row_ids_excluding(exclude, limit, deadline))
        {
            return result;
        }
        crate::storage::traits::table::active_ids_excluding(self, exclude, limit, deadline)
    }

    fn delete(
        &mut self,
        access: ScanAccess<'_>,
        where_expr: Option<&dyn Expression>,
        deadline: Deadline,
    ) -> Result<i32> {
        self.segment_mgr.check_writable()?;
        let _admitted = TxnGate::admit_for(&self.gate)?;
        // A bare `pk = k`, or a bare key IN list, names its rows: the hot half
        // keeps the predicate and the cold half resolves the ids instead of
        // walking cold rows
        let bare = where_expr.is_some_and(|e| e.get_and_operands().is_none());
        if let Some(ids) = bare.then(|| self.named_keys(access, where_expr)).flatten() {
            let mgr = Arc::clone(&self.segment_mgr);
            let prepared = self.prepare_cold_deletes(&mgr, Some(&ids), None, false, deadline)?;
            return self.apply_cold_deletes(prepared.deletes, prepared.seen, |hot, _| {
                hot.delete(access, where_expr, deadline)
            });
        }
        // The sealed rows the filter selects are read and evaluated outside
        // the fence; under it they are claimed, then the hot rows deleted
        let mgr = Arc::clone(&self.segment_mgr);
        let prepared = self.prepare_cold_deletes(&mgr, None, where_expr, false, deadline)?;
        // A row changed since the round meets the filter again in the hot half
        self.apply_cold_deletes(prepared.deletes, prepared.seen, |hot, _| {
            hot.delete(access, where_expr, deadline)
        })
    }

    fn truncate(&mut self) -> Result<i32> {
        self.segment_mgr.check_writable()?;
        let _admitted = TxnGate::admit_for(&self.gate)?;
        let _seal_guard = self.segment_mgr.acquire_seal_read();
        // The hot rows leave after the segment set is cleared, and a reader
        // that starts in between must not be answered: mark the whole interval
        let _destruction = self.segment_mgr.begin_destruction();
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::truncate_marked();
        let seg_rows = self.segment_mgr.total_row_count() as i32;
        let (segment_mgr, txn_id) = (&self.segment_mgr, self.txn_id());
        // The volumes go only once no other transaction's claim refuses the
        // truncate, and before a claim can be taken again
        let hot_rows = self.hot.truncate_after_check(&mut || {
            segment_mgr.rollback_pending_tombstones(txn_id);
            segment_mgr.clear();
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::truncate_cold_cleared();
        })?;
        Ok(hot_rows + seg_rows)
    }

    // =========================================================================
    // Read operations — merge segments + hot buffer
    // =========================================================================

    fn scan(
        &self,
        column_indices: &[usize],
        where_expr: Option<&dyn Expression>,
        deadline: Deadline,
    ) -> Result<Box<dyn Scanner>> {
        self.scan_cold_and_hot(column_indices, None, where_expr, ScanAccess::Seq, deadline)
    }

    fn index_plan(&self, where_expr: &dyn Expression) -> Option<IndexPlan> {
        self.hot.index_plan(where_expr)
    }

    fn limited_index_plan(&self, where_expr: &dyn Expression) -> Option<IndexPlan> {
        self.hot.limited_index_plan(where_expr)
    }

    fn reads_store(&self, store: &std::sync::Weak<crate::storage::mvcc::VersionStore>) -> bool {
        self.hot.reads_store(store)
    }

    fn scan_access(
        &self,
        access: ScanAccess<'_>,
        column_indices: &[usize],
        needed: Option<&[bool]>,
        where_expr: Option<&dyn Expression>,
        deadline: Deadline,
    ) -> Result<Box<dyn Scanner>> {
        self.scan_cold_and_hot(column_indices, needed, where_expr, access, deadline)
    }

    fn scan_access_streamed(
        &self,
        access: ScanAccess<'_>,
        column_indices: &[usize],
        needed: Option<&[bool]>,
        where_expr: Option<&dyn Expression>,
        deadline: Deadline,
    ) -> Result<Box<dyn Scanner>> {
        // With volumes the merged read keeps its own path
        let unsealed = self.unsealed(|hot| {
            hot.scan_access_streamed(access, column_indices, None, where_expr, deadline)
        });
        match unsealed {
            Some(result) => result,
            None => self.scan_access(access, column_indices, needed, where_expr, deadline),
        }
    }

    fn narrows_scans(&self) -> bool {
        self.segment_mgr.has_segments()
    }

    fn scan_needed(
        &self,
        column_indices: &[usize],
        needed: &[bool],
        where_expr: Option<&dyn Expression>,
        deadline: Deadline,
    ) -> Result<Box<dyn Scanner>> {
        self.scan_cold_and_hot(
            column_indices,
            Some(needed),
            where_expr,
            ScanAccess::Seq,
            deadline,
        )
    }

    fn collect_all_rows(&self, where_expr: Option<&dyn Expression>) -> Result<RowVec> {
        self.collect_cold_and_hot(where_expr, ScanAccess::Seq, Deadline::NONE)
    }

    fn collect_access_rows(
        &self,
        access: ScanAccess<'_>,
        where_expr: Option<&dyn Expression>,
        deadline: Deadline,
    ) -> Result<RowVec> {
        self.collect_cold_and_hot(where_expr, access, deadline)
    }

    fn collect_rows_by_ids(&self, row_ids: &[i64]) -> Result<RowVec> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("seg.collect_rows_by_ids");
        if let Some(result) = self.unsealed(|hot| hot.collect_rows_by_ids(row_ids)) {
            return result;
        }

        // An id decided hot before a seal and read after it finds nothing,
        // so the read is settled: a seal landing across it starts it over
        self.settled_across_seals(|| {
            let mut result = RowVec::with_capacity(row_ids.len());
            let mut hot_ids = Vec::new();
            let mut cached: Option<(super::writer::RowReader, super::writer::ColumnMapping)> = None;
            let lookup = self.segment_lookup();

            for &row_id in row_ids {
                match self.find_segment_row_by(row_id, Deadline::NONE, &lookup)? {
                    Some(found) => {
                        let idx = found.idx;
                        if !cached
                            .as_ref()
                            .is_some_and(|(reader, _)| Arc::ptr_eq(reader.volume(), &found.volume))
                        {
                            cached = Some((
                                super::writer::RowReader::new(Arc::clone(&found.volume)),
                                found.mapping()?.clone(),
                            ));
                        }
                        let (reader, mapping) = cached
                            .as_mut()
                            .map(|(reader, mapping)| (reader, &*mapping))
                            .expect("reader just set");
                        let row = reader.row(idx, mapping)?;
                        result.push((row_id, row));
                    }
                    _ => {
                        hot_ids.push(row_id);
                    }
                }
            }
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::test_failpoints::row_ids_classified();

            if !hot_ids.is_empty() {
                let hot_result = self.hot.collect_rows_by_ids(&hot_ids)?;
                for (id, row) in hot_result {
                    result.push((id, row));
                }
            }
            self.check_cold()?;

            Ok(result)
        })
    }

    fn fetch_rows_by_ids(
        &self,
        row_ids: &[i64],
        filter: &dyn Expression,
        deadline: Deadline,
    ) -> Result<RowVec> {
        let mut results = RowVec::with_capacity(row_ids.len());
        self.fetch_rows_by_ids_into(row_ids, filter, &mut results, deadline)?;
        Ok(results)
    }

    fn fetch_rows_by_ids_into(
        &self,
        row_ids: &[i64],
        filter: &dyn Expression,
        buffer: &mut RowVec,
        deadline: Deadline,
    ) -> Result<()> {
        self.fetch_rows_needed_into(row_ids, (filter, None), buffer, deadline)
    }

    // =========================================================================
    // LIMIT pushdowns
    // =========================================================================

    fn collect_rows_with_limit(
        &self,
        where_expr: Option<&dyn Expression>,
        limit: usize,
        offset: usize,
    ) -> Result<RowVec> {
        self.collect_access_rows_with_limit(ScanAccess::Seq, where_expr, limit, offset)
    }

    fn collect_access_rows_with_limit(
        &self,
        access: ScanAccess<'_>,
        where_expr: Option<&dyn Expression>,
        limit: usize,
        offset: usize,
    ) -> Result<RowVec> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("seg.collect_rows_with_limit");
        if let Some(result) = self
            .unsealed(|hot| hot.collect_access_rows_with_limit(access, where_expr, limit, offset))
        {
            return result;
        }

        let target = limit + offset;
        let fallible = where_expr.is_some_and(|expr| expr.can_fail());

        // The cold view is taken before the hot rows are read, so a seal
        // landing between them would leave its rows in neither
        self.settled_across_seals(|| {
            // The volumes are read before the hot rows, so without a view a
            // commit publishing here in between could show a row in both;
            // such a read takes the path that reads the hot rows first
            let quiet = (!self.reads_back_in_time()).then(|| self.hot.publish_epoch_if_quiet());
            let none = Deadline::NONE;
            if quiet == Some(None) {
                return self
                    .limited_cold_and_hot_unordered(where_expr, limit, offset, access, none);
            }
            let cut = self.read_cut();
            // Lazy: no ensure_columns. Phase 1 uses metadata only; Phase 2
            // loads cold volumes on demand after pruning.
            self.segment_mgr
                .check_schema_generation(self.schema_generation)?;
            let view = self.born_snapshot(&cut);
            self.segment_mgr
                .check_schema_generation(self.schema_generation)?;
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::test_failpoints::cold_volumes_taken();
            if view.seg_ids.is_empty() {
                return self
                    .hot
                    .collect_access_rows_with_limit(access, where_expr, limit, offset);
            }

            // Phase 1: Build authority map (row_id → volume index).
            // Iterates cold row_ids newest-first so newer volumes win dedup.
            // Collect hot row_ids from actual hot scan results to prevent the
            // seal race (remove_moved_rows between check and hot scan).
            let tombstones_arc = &view.ts;
            let mut hot_skip: KeySet<i64> =
                KeySet::with_capacity_and_hasher(10_000, Default::default());
            self.hot.collect_hot_row_ids_into(&mut hot_skip);
            self.segment_mgr
                .insert_pending_tombstones_into(self.pending(), &mut hot_skip);

            let total_cold_rows: usize =
                view.volumes().map(|(_, cs)| cs.volume.meta.row_count).sum();
            let mut authority: KeyMap<i64, usize> = KeyMap::with_capacity_and_hasher(
                total_cold_rows.min(500_000) * 8 / 7 + 16,
                Default::default(),
            );
            for (nf_idx, seg_id) in view.seg_ids.iter().enumerate() {
                let Some(cs) = view.segs.get(seg_id) else {
                    continue;
                };
                for (pos, rid) in cs.volume.row_ids()?.iter().enumerate() {
                    if cs.is_dead(pos)
                        || hot_skip.contains(&rid)
                        || self.is_row_tombstoned(tombstones_arc, rid, &cut)
                    {
                        continue;
                    }
                    authority.entry(rid).or_insert(nf_idx);
                }
            }

            // Phase 2: Iterate oldest-first, materialize only authoritative
            // rows, stop as soon as we have `target` matches.
            let mut cold_rows = RowVec::with_capacity(target.min(1024));

            let comparisons = where_expr
                .map(|e| e.collect_comparisons())
                .unwrap_or_default();
            let asks = self.reach_asks(&comparisons)?;

            'done: for (nf_idx, seg_id) in view.seg_ids.iter().enumerate().rev() {
                let Some(cs) = view.segs.get(seg_id) else {
                    continue;
                };
                let vol = &cs.volume;
                // The rows a read of the filter reads, decided before the
                // volume's data is touched; the authority map keeps deciding
                // which copy of a row is read. The executor calls again with a
                // larger offset, so the walk's positions are sorted first: the
                // order is the scan's whatever the admission decides per call
                let Some(reach) = self.volume_reach(cs, &asks)? else {
                    continue;
                };
                let candidates: Option<(Vec<u32>, super::secondary::Reservation)> = match reach
                    .walk
                    .as_deref()
                {
                    None => None,
                    Some(plan) => match start_walk(plan)? {
                        // The positions are admitted beside the reader and
                        // charged as long as they live; refused, the scan
                        // reads the same order
                        Some(mut walk) => match super::secondary::INDEX_PAGES
                            .try_reserve(plan.candidates() as usize * std::mem::size_of::<u32>())
                        {
                            Some(held) => {
                                let mut positions = Vec::with_capacity(plan.candidates() as usize);
                                while let Some(i) = walk.next_position().map_err(|error| {
                                    crate::core::Error::internal(format!(
                                        "side index read failed: {error}"
                                    ))
                                })? {
                                    positions.push(i as u32);
                                }
                                positions.sort_unstable();
                                Some((positions, held))
                            }
                            None => {
                                super::secondary::READS.count(&super::secondary::READS.refused, 1);
                                None
                            }
                        },
                        None => None,
                    },
                };

                // Load cold volume on demand after pruning.
                let loaded;
                let vol: &Arc<FrozenVolume> = if vol.is_cold() {
                    if candidates.is_some() {
                        super::secondary::READS.count(&super::secondary::READS.reloads, 1);
                    }
                    loaded = match self.load_volume_of_view(&view, *seg_id)? {
                        Some(v) => v,
                        None => continue,
                    };
                    &loaded
                } else {
                    vol.mark_accessed();
                    vol
                };

                let indexed = candidates.is_some();
                let Some((start, end)) = Self::reach_range(cs, vol, (&reach, indexed), &asks)?
                else {
                    continue;
                };
                let unique = reach.positions;
                let mut reader = super::writer::RowReader::new(Arc::clone(vol));
                let row_ids = vol.row_ids()?;
                let mut served = 0u64;
                let mut at = 0usize;
                // A built unique index's positions, sorted already, or the
                // walk's; else every position of the range in turn
                let mut next_position = move || -> Option<usize> {
                    let position = match (unique.as_ref(), candidates.as_ref()) {
                        (Some(positions), _) => positions.get(at).copied(),
                        (None, Some((positions, _))) => positions.get(at).map(|&p| p as usize),
                        (None, None) => (start + at < end).then_some(start + at),
                    };
                    at += 1;
                    position
                };

                while let Some(i) = next_position() {
                    let rid = row_ids.at(i);
                    if authority.get(&rid) != Some(&nf_idx) {
                        continue;
                    }
                    let row = reader.row(i, &cs.mapping)?;
                    if let Some(expr) = where_expr
                        && !passes(expr, fallible, &row)?
                    {
                        continue;
                    }
                    if indexed {
                        served += 1;
                    }
                    cold_rows.push((rid, row));
                    if cold_rows.len() >= target {
                        super::secondary::READS.count(&super::secondary::READS.rows, served);
                        break 'done;
                    }
                }
                super::secondary::READS.count(&super::secondary::READS.rows, served);
            }

            // Phase 3: If cold didn't fill the target, materialize hot rows
            // for the remainder only.
            if cold_rows.len() < target {
                let remaining = target - cold_rows.len();
                let hot_rows = self
                    .hot
                    .collect_access_rows_with_limit(access, where_expr, remaining, 0)?;
                cold_rows.extend(hot_rows);
            }
            if quiet.is_some_and(|quiet| quiet != self.hot.publish_epoch_if_quiet()) {
                return self
                    .limited_cold_and_hot_unordered(where_expr, limit, offset, access, none);
            }

            Ok(cold_rows.into_iter().skip(offset).take(limit).collect())
        })
    }

    fn collect_rows_with_limit_unordered(
        &self,
        where_expr: Option<&dyn Expression>,
        limit: usize,
        offset: usize,
    ) -> Result<RowVec> {
        let none = Deadline::NONE;
        self.limited_cold_and_hot_unordered(where_expr, limit, offset, ScanAccess::Seq, none)
    }

    fn collect_access_rows_with_limit_unordered(
        &self,
        access: ScanAccess<'_>,
        where_expr: Option<&dyn Expression>,
        limit: usize,
        offset: usize,
        deadline: Deadline,
    ) -> Result<RowVec> {
        // With no volumes the hot store answers alone, a key by its own
        // single-row read
        let hot_rows = |hot: &dyn Table| {
            hot.collect_access_rows_with_limit_unordered(
                access, where_expr, limit, offset, deadline,
            )
        };
        if let Some(result) = self.unsealed(hot_rows) {
            return result;
        }
        // A bare `pk = k` names one row: fetched by its id, as a point read
        // is, instead of walking the cold rows until one matches (a foreign
        // key's check of its parent reads this way)
        if let Some((expr, pk)) = where_expr
            .filter(|_| matches!(access, ScanAccess::Index(IndexPlan::Key)))
            .and_then(|e| {
                crate::storage::mvcc::table::pk_equality_id(e, self.hot.schema()).map(|pk| (e, pk))
            })
        {
            let rows = self.fetch_rows_by_ids(&[pk], expr, deadline)?;
            return Ok(rows.into_iter().skip(offset).take(limit).collect());
        }
        self.limited_cold_and_hot_unordered(where_expr, limit, offset, access, deadline)
    }

    fn has_row_id(&self, row_id: i64) -> Result<bool> {
        if self.hot.has_row_id(row_id)? {
            return Ok(true);
        }
        if !self.segment_mgr.has_segments() {
            return Ok(false);
        }
        // The volumes, their births and the tombstones of one capture: a
        // snapshot still sees a row tombstoned after it began, and no read
        // sees a volume whose commit it does not
        let cut = self.read_cut();
        let (bounds, segs, ts) = self.segment_mgr.bounded_cold_snapshot();
        let tombstoned = if self.reads_back_in_time() {
            self.is_row_tombstoned(&ts, row_id, &cut)
        } else {
            ts.contains_key(&row_id)
        };
        Ok(!tombstoned
            && bounds.iter().any(|&(seg_id, min, max)| {
                (min..=max).contains(&row_id)
                    && segs.get(&seg_id).is_some_and(|cs| {
                        self.shows_volume(cs, &cut) && cs.locate_authoritative(row_id).is_some()
                    })
            }))
    }

    fn has_visible_row(&self, row_id: i64, deadline: Deadline) -> Result<bool> {
        if let Some(result) = self.unsealed(|hot| hot.has_visible_row(row_id, deadline)) {
            return result;
        }
        // A row no volume answers for is the hot store's, as in a fetch: an
        // update committed after the volume lookup's hot check lands there
        self.settled_across_seals(|| {
            if self.find_segment_row(row_id, deadline)?.is_some() {
                return Ok(true);
            }
            self.hot.has_visible_row(row_id, deadline)
        })
    }

    fn collect_hot_row_ids_into(&self, dest: &mut KeySet<i64>) {
        self.hot.collect_hot_row_ids_into(dest);
    }

    fn collect_committed_row_ids_into(&self, dest: &mut KeySet<i64>) {
        self.hot.collect_committed_row_ids_into(dest);
    }

    fn collect_seen_row_ids_into(
        &self,
        dest: &mut KeySet<i64>,
        deadline: Deadline,
    ) -> Result<bool> {
        self.hot.collect_seen_row_ids_into(dest, deadline)
    }

    // =========================================================================
    // Row count
    // =========================================================================

    fn row_count(&self, deadline: Deadline) -> Result<usize> {
        // Snapshot isolation: deduped_row_count and the fast path subtract ALL
        // tombstones, but a snapshot may not see newer ones. Use full scan.
        // A view that sees every commit takes the fast path
        if self.reads_back_in_time() {
            if let Some(count) = self.fast_row_count()? {
                return Ok(count);
            }
            return self.count_cold_and_hot(deadline);
        }
        // O(1) counts held to one seal generation and one commit epoch, else the scan counts
        let counted = self.across_seals(|generation| {
            for _ in 0..ROW_COUNT_TRIES {
                let Some(epoch) = self.hot.publish_epoch_if_quiet() else {
                    std::thread::yield_now();
                    continue;
                };
                if self.segment_mgr.seal_overlap() > 0 {
                    return Ok(Some(None));
                }
                let seg = self.segment_mgr.deduped_row_count()?;
                #[cfg(feature = "test-failpoints")]
                crate::test_failpoints::hot_and_cold_reads_split();
                let pending = self.segment_mgr.pending_tombstone_count(self.pending());
                let count = seg.saturating_sub(pending) + self.hot.row_count(deadline)?;
                if self.seal_moved(generation) {
                    return Ok(None);
                }
                if self.hot.publish_epoch_if_quiet() == Some(epoch) {
                    return Ok(Some(Some(count)));
                }
            }
            Ok(Some(None))
        })?;
        match counted {
            Some(count) => Ok(count),
            None => self.count_cold_and_hot(deadline),
        }
    }

    fn row_count_hint(&self) -> usize {
        let seg = self.segment_row_count_hint();
        let pending = self.segment_mgr.pending_tombstone_count(self.pending());
        let overlap = self.segment_mgr.seal_overlap();
        seg.saturating_sub(pending) + self.hot.row_count_hint().saturating_sub(overlap)
    }

    fn fast_row_count(&self) -> Result<Option<usize>> {
        // deduped_row_count subtracts ALL tombstones, newer ones a snapshot
        // or a view may not see among them
        self.newest_across_seals(|generation| {
            // A seal's overlap, rows in both stores, leaves the count to a scan
            if self.segment_mgr.seal_overlap() > 0 {
                return Ok(Some(None));
            }
            let Some(hot_count) = self.hot.fast_row_count()? else {
                return Ok(Some(None));
            };
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::hot_and_cold_reads_split();
            let seg = self.segment_mgr.deduped_row_count()?;
            let pending = self.segment_mgr.pending_tombstone_count(self.pending());
            let count = seg.saturating_sub(pending) + hot_count;
            Ok((!self.seal_moved(generation)).then_some(Some(count)))
        })
    }

    // =========================================================================
    // Aggregation pushdown
    // =========================================================================

    fn sum_column(&self, col_idx: usize, deadline: Deadline) -> Result<Option<SumAccumulator>> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("seg.sum_column");
        // The volume stats count rows a snapshot or a view may not see
        self.newest_across_seals(|generation| {
            let cut = self.read_cut();
            // Resolve column name for per-volume physical index lookup.
            let schema = self.hot.schema();
            // Column resolution uses mapping (handles renames/drops) not col_name.

            // SUM adds INTEGER and FLOAT values only, and a value reads as the
            // type its column declares; over volumes a column of any other
            // type is left to the rows, whose values the sum refuses
            let declared = schema.columns.get(col_idx).map(|c| c.data_type);
            let numbers = matches!(declared, Some(DataType::Integer) | Some(DataType::Float));
            if !numbers && self.segment_mgr.has_segments() {
                return Ok(Some(None));
            }
            let hot_result = self.hot.sum_column(col_idx, deadline)?;
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::hot_and_cold_reads_split();

            if !self.segment_mgr.has_segments() {
                return Ok((!self.seal_moved(generation)).then_some(hot_result));
            }

            // During seal, hot+cold overlap — can't reliably sum
            if self.segment_mgr.seal_overlap() > 0 {
                return Ok(Some(None));
            }

            let Some(mut total) = hot_result else {
                return Ok(Some(None));
            };

            // A seal that began after the first look
            if !numbers {
                return Ok(Some(None));
            }
            let as_float = declared == Some(DataType::Float);

            // The default stands for `rows` values in a schema-evolved volume
            // missing this column (added via ALTER TABLE ADD COLUMN)
            let default_val = self.column_default(col_idx);
            let add_default = |sum: &mut SumAccumulator, rows: u64| match &default_val {
                Value::Integer(v) => {
                    sum.add_parts(*v as i128 * rows as i128, 0.0, false, false, rows)
                }
                Value::Float(v) => {
                    let parts = (0, v * rows as f64, v.abs() * rows as f64);
                    sum.add_bounded_parts(parts, true, !v.is_finite(), rows)
                }
                _ => {}
            };

            // Stats fast path is only safe when there are no tombstones AND no
            // overlapping row_ids between volumes. After UPDATE + seal, tombstones
            // are cleared but overlap remains (two volumes share the same row_id).
            // Compare raw vs deduped count to detect this (cached, O(1)).
            let can_use_stats = self.segment_mgr.is_tombstone_set_empty()
                && !self.segment_mgr.has_dead_copies()
                && !self.segment_mgr.has_pending_tombstones(self.txn_id())
                && self.segment_mgr.total_row_count() == self.segment_mgr.deduped_row_count()?;

            if can_use_stats {
                // Fast path: use pre-computed volume stats, which keep the
                // exact integer part. Use segments_raw (metadata only, no
                // cold volume reload).
                let segs = self.segment_mgr.segments_raw();
                if self.seal_moved(generation) {
                    return Ok(None);
                }
                let mut cold = SumAccumulator::default();
                let mut stats_cover = true;
                for cs in segs.values() {
                    let mapping = &cs.mapping;
                    let phys = if col_idx < mapping.sources.len() {
                        match &mapping.sources[col_idx] {
                            super::writer::ColSource::Volume(vi) => Some(*vi),
                            super::writer::ColSource::Default(_) => None,
                        }
                    } else {
                        None
                    };
                    if let Some(pi) = phys {
                        if pi < cs.volume.meta.stats.columns.len() {
                            // The stats leave NaN out; SUM and AVG take it in
                            let Some(nans) = cs.volume.meta.nan_count(pi) else {
                                stats_cover = false;
                                break;
                            };
                            let stats = &cs.volume.meta.stats.columns[pi];
                            let (int_part, float_part) = stats.sum_parts();
                            let infinite =
                                |v: &Value| matches!(v, Value::Float(f) if f.is_infinite());
                            let non_finite = infinite(&stats.min) || infinite(&stats.max);
                            cold.add_bounded_parts(
                                (int_part, float_part, stats.magnitude_bound()),
                                as_float,
                                non_finite,
                                stats.numeric_count,
                            );
                            if nans > 0 {
                                cold.add_parts(0, f64::NAN, true, true, nans);
                            }
                        }
                    } else {
                        add_default(&mut cold, cs.volume.meta.row_count as u64);
                    }
                }
                if stats_cover {
                    total.merge(&cold);
                    self.check_cold()?;
                    return Ok(Some(Some(total)));
                }
            }

            // Tombstones exist: scan columnar data with dedup (avoids full Row materialization)
            let mut hot_skip: KeySet<i64> =
                KeySet::with_capacity_and_hasher(10_000, Default::default());
            let (tombstones_arc, volumes) = self.cold_view(&mut hot_skip, false)?;
            if self.seal_moved(generation) {
                return Ok(None);
            }

            for (_, cs) in volumes.iter() {
                let vol = &cs.volume;
                let shown =
                    ShownRows(self.shown_rows(cs, &tombstones_arc, &hot_skip, &cut, deadline)?);
                let mut start = None;
                for mut rows in row_groups(0..vol.meta.row_count) {
                    deadline.charge(DeadlineSite::StorageAggregate, rows.len())?;
                    start = rows.find(|&i| shown.has(i));
                    if start.is_some() {
                        break;
                    }
                }
                let Some(start) = start else {
                    continue;
                };
                let mapping = &cs.mapping;
                let phys = if col_idx < mapping.sources.len() {
                    match &mapping.sources[col_idx] {
                        super::writer::ColSource::Volume(vi) => Some(*vi),
                        super::writer::ColSource::Default(_) => None,
                    }
                } else {
                    None
                };
                let column = phys.map(|pi| vol.columns.get(pi)).transpose()?;
                // The rows add no magnitudes: the volume's bounds stand for them
                if let (true, Some(pi)) = (as_float, phys) {
                    let bound = (vol.meta.stats.columns.get(pi))
                        .map_or(f64::INFINITY, |stats| stats.magnitude_bound());
                    total.add_bounded_parts((0, 0.0, bound), false, false, 0);
                }
                for rows in row_groups(start..vol.meta.row_count) {
                    deadline.charge(DeadlineSite::StorageAggregate, rows.len())?;
                    for i in rows.clone() {
                        if !shown.has(i) {
                            continue;
                        }
                        if let Some(col) = column {
                            if col.is_null(i) {
                                continue;
                            }
                            match col {
                                crate::storage::volume::column::ColumnData::Int64 {
                                    values,
                                    ..
                                } if as_float => total.add_float_in_bounded_run(values[i] as f64),
                                crate::storage::volume::column::ColumnData::Int64 {
                                    values,
                                    ..
                                } => total.add_int(values[i]),
                                crate::storage::volume::column::ColumnData::Float64 {
                                    values,
                                    ..
                                } => total.add_float_in_bounded_run(values[i]),
                                _ => {}
                            }
                        } else {
                            add_default(&mut total, 1);
                        }
                    }
                    total.settle_run(|| match column {
                        Some(
                            col @ crate::storage::volume::column::ColumnData::Float64 {
                                values, ..
                            },
                        ) => rows
                            .clone()
                            .any(|i| shown.has(i) && !col.is_null(i) && !values[i].is_finite()),
                        _ => false,
                    });
                }
            }
            self.check_cold()?;
            Ok(Some(Some(total)))
        })
    }

    fn min_column(&self, col_idx: usize, deadline: Deadline) -> Result<Option<Option<Value>>> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("seg.min_column");
        self.newest_across_seals(|generation| {
            let cut = self.read_cut();
            let hot_result = self.hot.min_column(col_idx, deadline)?;
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::hot_and_cold_reads_split();

            if !self.segment_mgr.has_segments() {
                return Ok((!self.seal_moved(generation)).then_some(hot_result));
            }

            if self.segment_mgr.seal_overlap() > 0 || !self.bounds_order(Some(col_idx)) {
                return Ok(Some(None));
            }

            let Some(hot_min) = hot_result else {
                return Ok(Some(None));
            };

            // Column resolution uses mapping (handles renames/drops) not col_name.
            let default_val = self.column_default(col_idx);
            let has_non_null_default = !default_val.is_null();

            let can_use_stats = self.segment_mgr.is_tombstone_set_empty()
                && !self.segment_mgr.has_dead_copies()
                && !self.segment_mgr.has_pending_tombstones(self.txn_id())
                && self.segment_mgr.total_row_count() == self.segment_mgr.deduped_row_count()?;

            // A stats pass cut short leaves the minimum of the volumes it read
            let mut overall_min = hot_min;
            if can_use_stats {
                // Fast path: use pre-computed volume stats (zone map min)
                let segs = self.segment_mgr.segments_raw();
                if self.seal_moved(generation) {
                    return Ok(None);
                }
                let nan = Value::Float(f64::NAN);
                let mut stats_cover = true;
                for cs in segs.values() {
                    let vol = &cs.volume;
                    let mapping = &cs.mapping;
                    let phys = if col_idx < mapping.sources.len() {
                        match &mapping.sources[col_idx] {
                            super::writer::ColSource::Volume(vi) => Some(*vi),
                            super::writer::ColSource::Default(_) => None,
                        }
                    } else {
                        None
                    };
                    let vol_min = if let Some(pi) = phys {
                        if pi < vol.meta.stats.columns.len() {
                            let m = &vol.meta.stats.columns[pi].min;
                            // The stats leave NaN out; it is the minimum only alone
                            let Some(nans) = vol.meta.nan_count(pi) else {
                                stats_cover = false;
                                break;
                            };
                            if !m.is_null() {
                                Some(m)
                            } else if nans > 0 {
                                Some(&nan)
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else if has_non_null_default && vol.meta.row_count > 0 {
                        Some(&default_val)
                    } else {
                        None
                    };
                    if let Some(vm) = vol_min {
                        match &overall_min {
                            None => overall_min = Some(vm.clone()),
                            Some(current) => {
                                if let Ok(std::cmp::Ordering::Less) = vm.compare(current) {
                                    overall_min = Some(vm.clone());
                                }
                            }
                        }
                    }
                }
                if stats_cover {
                    self.check_cold()?;
                    return Ok(Some(Some(overall_min)));
                }
            }

            // Scan columnar data with dedup (typed direct access, no Value
            // alloc). Zone maps prune the volumes that cannot hold a better
            // candidate: the visible minimum is at least the zone minimum
            let mut hot_skip: KeySet<i64> =
                KeySet::with_capacity_and_hasher(10_000, Default::default());
            let (tombstones_arc, volumes) = self.cold_view(&mut hot_skip, false)?;
            if self.seal_moved(generation) {
                return Ok(None);
            }
            let tombstones_ref = &*tombstones_arc;

            for (_, cs) in volumes.iter() {
                let vol = &cs.volume;
                let mapping = &cs.mapping;
                let phys = if col_idx < mapping.sources.len() {
                    match &mapping.sources[col_idx] {
                        super::writer::ColSource::Volume(vi) => Some(*vi),
                        super::writer::ColSource::Default(_) => None,
                    }
                } else {
                    None
                };

                // Zone-map pruning: skip this volume if its min cannot beat current best
                if let Some(ref current_best) = overall_min
                    && let Some(pi) = phys
                    && pi < vol.meta.zone_maps.len()
                {
                    let zm = &vol.meta.zone_maps[pi];
                    if !zm.min.is_null()
                        && let Ok(std::cmp::Ordering::Greater | std::cmp::Ordering::Equal) =
                            zm.min.compare(current_best)
                    {
                        // Volume's min >= current best: no row in this volume
                        // can improve the result. If column is missing (phys=None)
                        // we still need to check default below.
                        continue;
                    }
                }

                let row_ids = vol.row_ids()?;
                let shown =
                    ShownRows(self.shown_rows(cs, tombstones_ref, &hot_skip, &cut, deadline)?);
                // Typed direct scan: compare on primitive types to avoid Value alloc
                if let Some(pi) = phys {
                    let col = vol.columns.get(pi)?;
                    match col {
                        crate::storage::volume::column::ColumnData::Int64 { values, nulls } => {
                            let mut best_i64 = match &overall_min {
                                Some(Value::Integer(v)) => Some(*v),
                                None => None,
                                _ => {
                                    // Type mismatch: fall through to generic path
                                    self.min_column_scan_generic(
                                        row_ids,
                                        &shown,
                                        col,
                                        &mut overall_min,
                                        deadline,
                                    )?;
                                    continue;
                                }
                            };
                            for rows in row_groups(0..vol.meta.row_count) {
                                deadline.charge(DeadlineSite::StorageAggregate, rows.len())?;
                                for i in rows {
                                    if nulls[i] || !shown.has(i) {
                                        continue;
                                    }
                                    let v = values[i];
                                    if best_i64.is_none() || v < best_i64.unwrap_or(i64::MAX) {
                                        best_i64 = Some(v);
                                    }
                                }
                            }
                            if let Some(v) = best_i64 {
                                overall_min = Some(Value::Integer(v));
                            }
                        }
                        crate::storage::volume::column::ColumnData::Float64 { values, nulls } => {
                            let mut best_f64 = match &overall_min {
                                Some(Value::Float(v)) => Some(*v),
                                None => None,
                                _ => {
                                    self.min_column_scan_generic(
                                        row_ids,
                                        &shown,
                                        col,
                                        &mut overall_min,
                                        deadline,
                                    )?;
                                    continue;
                                }
                            };
                            for rows in row_groups(0..vol.meta.row_count) {
                                deadline.charge(DeadlineSite::StorageAggregate, rows.len())?;
                                for i in rows {
                                    if nulls[i] || !shown.has(i) {
                                        continue;
                                    }
                                    let v = values[i];
                                    if best_f64.is_none_or(|b| compare_floats(v, b).is_lt()) {
                                        best_f64 = Some(v);
                                    }
                                }
                            }
                            if let Some(v) = best_f64 {
                                overall_min = Some(Value::Float(v));
                            }
                        }
                        crate::storage::volume::column::ColumnData::TimestampWords {
                            values,
                            nulls,
                        } => {
                            let mut best_nanos: Option<i64> = match &overall_min {
                                Some(Value::Timestamp(dt)) => {
                                    Some(crate::core::value::timestamp_code(dt).unwrap_or(i64::MAX))
                                }
                                None => None,
                                _ => {
                                    self.min_column_scan_generic(
                                        row_ids,
                                        &shown,
                                        col,
                                        &mut overall_min,
                                        deadline,
                                    )?;
                                    continue;
                                }
                            };
                            for rows in row_groups(0..vol.meta.row_count) {
                                deadline.charge(DeadlineSite::StorageAggregate, rows.len())?;
                                for i in rows {
                                    if nulls[i] || !shown.has(i) {
                                        continue;
                                    }
                                    let v = values[i];
                                    if best_nanos.is_none() || v < best_nanos.unwrap_or(i64::MAX) {
                                        best_nanos = Some(v);
                                    }
                                }
                            }
                            if let Some(code) = best_nanos {
                                overall_min = Some(super::writer::timestamp_value(code));
                            }
                        }
                        _ => {
                            // Dictionary, Boolean, Bytes: use generic get_value path
                            self.min_column_scan_generic(
                                row_ids,
                                &shown,
                                col,
                                &mut overall_min,
                                deadline,
                            )?;
                        }
                    }
                } else if has_non_null_default {
                    // Column missing from this volume (ALTER TABLE ADD COLUMN):
                    // every visible row has the default value
                    let has_visible =
                        self.shows_any_row(cs, row_ids, tombstones_ref, &hot_skip, &cut, deadline)?;
                    if has_visible {
                        match &overall_min {
                            None => overall_min = Some(default_val.clone()),
                            Some(current) => {
                                if let Ok(std::cmp::Ordering::Less) = default_val.compare(current) {
                                    overall_min = Some(default_val.clone());
                                }
                            }
                        }
                    }
                }
            }
            self.check_cold()?;
            Ok(Some(Some(overall_min)))
        })
    }

    fn max_column(&self, col_idx: usize, deadline: Deadline) -> Result<Option<Option<Value>>> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("seg.max_column");
        self.newest_across_seals(|generation| {
            let cut = self.read_cut();
            let hot_result = self.hot.max_column(col_idx, deadline)?;
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::hot_and_cold_reads_split();

            if !self.segment_mgr.has_segments() {
                return Ok((!self.seal_moved(generation)).then_some(hot_result));
            }

            if self.segment_mgr.seal_overlap() > 0 || !self.bounds_order(Some(col_idx)) {
                return Ok(Some(None));
            }

            let Some(hot_max) = hot_result else {
                return Ok(Some(None));
            };

            // Column resolution uses mapping (handles renames/drops) not col_name.
            let default_val = self.column_default(col_idx);
            let has_non_null_default = !default_val.is_null();

            let can_use_stats = self.segment_mgr.is_tombstone_set_empty()
                && !self.segment_mgr.has_dead_copies()
                && !self.segment_mgr.has_pending_tombstones(self.txn_id())
                && self.segment_mgr.total_row_count() == self.segment_mgr.deduped_row_count()?;

            // A stats pass cut short leaves the maximum of the volumes it read
            let mut overall_max = hot_max;
            if can_use_stats {
                // Fast path: use pre-computed volume stats (zone map max)
                // Use segments_raw (metadata only, no cold volume reload).
                let segs = self.segment_mgr.segments_raw();
                if self.seal_moved(generation) {
                    return Ok(None);
                }
                let nan = Value::Float(f64::NAN);
                let mut stats_cover = true;
                for cs in segs.values() {
                    let vol = &cs.volume;
                    let mapping = &cs.mapping;
                    let phys = if col_idx < mapping.sources.len() {
                        match &mapping.sources[col_idx] {
                            super::writer::ColSource::Volume(vi) => Some(*vi),
                            super::writer::ColSource::Default(_) => None,
                        }
                    } else {
                        None
                    };
                    let vol_max = if let Some(pi) = phys {
                        if pi < vol.meta.stats.columns.len() {
                            let m = &vol.meta.stats.columns[pi].max;
                            // The stats leave NaN out; any NaN is the maximum
                            let Some(nans) = vol.meta.nan_count(pi) else {
                                stats_cover = false;
                                break;
                            };
                            if nans > 0 {
                                Some(&nan)
                            } else if m.is_null() {
                                None
                            } else {
                                Some(m)
                            }
                        } else {
                            None
                        }
                    } else if has_non_null_default && vol.meta.row_count > 0 {
                        Some(&default_val)
                    } else {
                        None
                    };
                    if let Some(vm) = vol_max {
                        match &overall_max {
                            None => overall_max = Some(vm.clone()),
                            Some(current) => {
                                if let Ok(std::cmp::Ordering::Greater) = vm.compare(current) {
                                    overall_max = Some(vm.clone());
                                }
                            }
                        }
                    }
                }
                if stats_cover {
                    self.check_cold()?;
                    return Ok(Some(Some(overall_max)));
                }
            }

            // See min_column: same zone-map + typed scan strategy for MAX.
            let mut hot_skip: KeySet<i64> =
                KeySet::with_capacity_and_hasher(10_000, Default::default());
            let (tombstones_arc, volumes) = self.cold_view(&mut hot_skip, false)?;
            if self.seal_moved(generation) {
                return Ok(None);
            }
            let tombstones_ref = &*tombstones_arc;

            for (_, cs) in volumes.iter() {
                let vol = &cs.volume;
                let mapping = &cs.mapping;
                let phys = if col_idx < mapping.sources.len() {
                    match &mapping.sources[col_idx] {
                        super::writer::ColSource::Volume(vi) => Some(*vi),
                        super::writer::ColSource::Default(_) => None,
                    }
                } else {
                    None
                };

                // Zone-map pruning: skip this volume if its max cannot beat current best
                if let Some(ref current_best) = overall_max
                    && let Some(pi) = phys
                    && pi < vol.meta.zone_maps.len()
                {
                    let zm = &vol.meta.zone_maps[pi];
                    // The zone map leaves NaN out, and a NaN would beat it
                    if !zm.max.is_null()
                        && vol.meta.nan_count(pi) == Some(0)
                        && let Ok(std::cmp::Ordering::Less | std::cmp::Ordering::Equal) =
                            zm.max.compare(current_best)
                    {
                        // Volume's max <= current best: no row can improve result
                        continue;
                    }
                }

                let row_ids = vol.row_ids()?;
                let shown =
                    ShownRows(self.shown_rows(cs, tombstones_ref, &hot_skip, &cut, deadline)?);
                // Typed direct scan: compare on primitive types to avoid Value alloc
                if let Some(pi) = phys {
                    let col = vol.columns.get(pi)?;
                    match col {
                        crate::storage::volume::column::ColumnData::Int64 { values, nulls } => {
                            let mut best_i64 = match &overall_max {
                                Some(Value::Integer(v)) => Some(*v),
                                None => None,
                                _ => {
                                    self.max_column_scan_generic(
                                        row_ids,
                                        &shown,
                                        col,
                                        &mut overall_max,
                                        deadline,
                                    )?;
                                    continue;
                                }
                            };
                            for rows in row_groups(0..vol.meta.row_count) {
                                deadline.charge(DeadlineSite::StorageAggregate, rows.len())?;
                                for i in rows {
                                    if nulls[i] || !shown.has(i) {
                                        continue;
                                    }
                                    let v = values[i];
                                    if best_i64.is_none() || v > best_i64.unwrap_or(i64::MIN) {
                                        best_i64 = Some(v);
                                    }
                                }
                            }
                            if let Some(v) = best_i64 {
                                overall_max = Some(Value::Integer(v));
                            }
                        }
                        crate::storage::volume::column::ColumnData::Float64 { values, nulls } => {
                            let mut best_f64 = match &overall_max {
                                Some(Value::Float(v)) => Some(*v),
                                None => None,
                                _ => {
                                    self.max_column_scan_generic(
                                        row_ids,
                                        &shown,
                                        col,
                                        &mut overall_max,
                                        deadline,
                                    )?;
                                    continue;
                                }
                            };
                            for rows in row_groups(0..vol.meta.row_count) {
                                deadline.charge(DeadlineSite::StorageAggregate, rows.len())?;
                                for i in rows {
                                    if nulls[i] || !shown.has(i) {
                                        continue;
                                    }
                                    let v = values[i];
                                    if best_f64.is_none_or(|b| compare_floats(v, b).is_gt()) {
                                        best_f64 = Some(v);
                                    }
                                }
                            }
                            if let Some(v) = best_f64 {
                                overall_max = Some(Value::Float(v));
                            }
                        }
                        crate::storage::volume::column::ColumnData::TimestampWords {
                            values,
                            nulls,
                        } => {
                            let mut best_nanos: Option<i64> = match &overall_max {
                                Some(Value::Timestamp(dt)) => {
                                    Some(crate::core::value::timestamp_code(dt).unwrap_or(i64::MIN))
                                }
                                None => None,
                                _ => {
                                    self.max_column_scan_generic(
                                        row_ids,
                                        &shown,
                                        col,
                                        &mut overall_max,
                                        deadline,
                                    )?;
                                    continue;
                                }
                            };
                            for rows in row_groups(0..vol.meta.row_count) {
                                deadline.charge(DeadlineSite::StorageAggregate, rows.len())?;
                                for i in rows {
                                    if nulls[i] || !shown.has(i) {
                                        continue;
                                    }
                                    let v = values[i];
                                    if best_nanos.is_none() || v > best_nanos.unwrap_or(i64::MIN) {
                                        best_nanos = Some(v);
                                    }
                                }
                            }
                            if let Some(code) = best_nanos {
                                overall_max = Some(super::writer::timestamp_value(code));
                            }
                        }
                        _ => {
                            // Dictionary, Boolean, Bytes: use generic get_value path
                            self.max_column_scan_generic(
                                row_ids,
                                &shown,
                                col,
                                &mut overall_max,
                                deadline,
                            )?;
                        }
                    }
                } else if has_non_null_default {
                    let has_visible =
                        self.shows_any_row(cs, row_ids, tombstones_ref, &hot_skip, &cut, deadline)?;
                    if has_visible {
                        match &overall_max {
                            None => overall_max = Some(default_val.clone()),
                            Some(current) => {
                                if let Ok(std::cmp::Ordering::Greater) =
                                    default_val.compare(current)
                                {
                                    overall_max = Some(default_val.clone());
                                }
                            }
                        }
                    }
                }
            }
            self.check_cold()?;
            Ok(Some(Some(overall_max)))
        })
    }

    // =========================================================================
    // Partition and index-based pushdowns
    // =========================================================================

    fn get_partition_count(&self, column_name: &str, deadline: Deadline) -> Result<Option<usize>> {
        // A table with no volumes counts its hot index alone
        let hot = self.newest_across_seals(|generation| {
            if self.segment_mgr.has_segments() {
                return Ok(Some(None));
            }
            let hot = self.hot.get_partition_count(column_name, deadline)?;
            Ok((!self.seal_moved(generation)).then_some(Some(hot)))
        })?;
        if let Some(hot) = hot {
            return Ok(hot);
        }
        let schema = self.hot.schema();
        let Some(&col_idx) = schema.column_index_map().get(&column_name.to_lowercase()) else {
            return Ok(None);
        };
        Ok(self
            .distinct_column(col_idx, false, deadline)?
            .map(|distinct| distinct.len()))
    }

    fn get_partition_values(
        &self,
        column_name: &str,
        deadline: Deadline,
    ) -> Result<Option<Vec<Value>>> {
        if self.snapshot.is_some() {
            return Ok(None);
        }
        if let Some(result) = self.unsealed(|hot| hot.get_partition_values(column_name, deadline)) {
            return result;
        }
        let schema = self.hot.schema();
        let Some(&col_idx) = schema.column_index_map().get(&column_name.to_lowercase()) else {
            return Ok(None);
        };
        let distinct = self.distinct_column(col_idx, true, deadline)?;
        Ok(distinct.map(|distinct| distinct.into_iter().collect()))
    }

    fn collect_rows_grouped_by_partition(
        &self,
        column_name: &str,
        needed: Option<&[bool]>,
        deadline: Deadline,
    ) -> Result<Option<Vec<(Value, RowVec)>>> {
        self.newest_across_seals(|generation| {
            let cut = self.read_cut();
            if !self.segment_mgr.has_segments() {
                let hot =
                    self.hot
                        .collect_rows_grouped_by_partition(column_name, None, deadline)?;
                return Ok((!self.seal_moved(generation)).then_some(hot));
            }

            if self.segment_mgr.seal_overlap() > 0 {
                return Ok(Some(None));
            }

            let schema = self.hot.schema();
            let Some(&col_idx) = schema.column_index_map().get(&column_name.to_lowercase()) else {
                return Ok(Some(None));
            };

            // Start from hot grouped data; a hot side that cannot answer,
            // with local writes among others, leaves the whole to the scan
            let mut groups: ValueMap<RowVec> = ValueMap::default();
            let Some(hot_groups) =
                self.hot
                    .collect_rows_grouped_by_partition(column_name, None, deadline)?
            else {
                return Ok(Some(None));
            };
            for (val, rows) in hot_groups {
                groups.insert(val, rows);
            }

            // Build hot_skip: hot row_ids + tombstones + pending tombstones
            let mut hot_skip: KeySet<i64> =
                KeySet::with_capacity_and_hasher(10_000, Default::default());
            let (tombstones_arc, volumes) = self.cold_view(&mut hot_skip, false)?;
            if self.seal_moved(generation) {
                return Ok(None);
            }

            let default_val = self.column_default(col_idx);
            for (_seg_id, cs) in volumes.iter() {
                let vol = &cs.volume;
                let mapping = &cs.mapping;
                let row_ids = vol.row_ids()?;
                let Some(start) = (0..vol.meta.row_count).find(|&i| {
                    cs.is_visible(i)
                        && !self.is_row_tombstoned(&tombstones_arc, row_ids.at(i), &cut)
                        && !hot_skip.contains(&row_ids.at(i))
                }) else {
                    continue;
                };
                // Resolve partition column through mapping (handles DROP COLUMN ordinal shifts)
                let phys_col = if col_idx < mapping.sources.len() {
                    match &mapping.sources[col_idx] {
                        super::writer::ColSource::Volume(idx) => Some(*idx),
                        super::writer::ColSource::Default(_) => None,
                    }
                } else {
                    None
                };

                let column = phys_col.map(|pc| vol.columns.get(pc)).transpose()?;
                let mut reader = super::writer::RowReader::new(Arc::clone(vol));
                for (i, rid) in row_ids.iter().enumerate().skip(start) {
                    deadline.charge(DeadlineSite::StorageRead, 1)?;
                    if !cs.is_visible(i) {
                        continue;
                    }
                    if self.is_row_tombstoned(&tombstones_arc, rid, &cut) || hot_skip.contains(&rid)
                    {
                        continue;
                    }
                    let val = if let Some(col) = column {
                        col.get_value(i)
                    } else {
                        default_val.clone()
                    };
                    let row = reader.row_needed(i, None, mapping, needed)?;
                    groups.entry(val).or_default().push((rid, row));
                }
            }

            self.check_cold()?;
            Ok(Some(Some(groups.into_iter().collect())))
        })
    }

    fn get_rows_for_partition_value(
        &self,
        column_name: &str,
        partition_value: &Value,
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        let partition = (column_name, partition_value);
        self.newest_across_seals(|generation| match deadline.is_none() {
            true => self.partition_round::<false>(generation, partition, deadline),
            false => self.partition_round_timed(generation, partition, deadline),
        })
    }

    fn collect_rows_ordered_by_index(
        &self,
        column_name: &str,
        ascending: bool,
        nulls_first: bool,
        limit: usize,
        offset: usize,
        columns_read: Option<&[bool]>,
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        if let Some(result) = self.unsealed(|hot| {
            hot.collect_rows_ordered_by_index(
                column_name,
                ascending,
                nulls_first,
                limit,
                offset,
                None,
                deadline,
            )
        }) {
            return result;
        }

        // The merge path reads the newest committed state: a snapshot, or a
        // view that misses a commit, takes the full scan + sort path
        if self.snapshot.is_some() {
            return Ok(None);
        }

        // Only optimize when ORDER BY column is the INTEGER PRIMARY KEY.
        // For PK, row_id order == value order, so we can merge sorted sources.
        let schema = self.hot.schema().clone();
        let Some(pk_idx) = schema.pk_column_index() else {
            return Ok(None);
        };
        let pk_col = &schema.columns[pk_idx];
        if pk_col.name_lower != column_name.to_lowercase() {
            return Ok(None);
        }

        let needed = limit.saturating_add(offset);
        if needed == 0 {
            return Ok(Some(RowVec::new()));
        }

        self.newest_across_seals(|generation| {
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::test_failpoints::merged_read_began();
            let cut = self.read_cut();
            // 1. Collect hot rows in PK order. Only materialize `needed` rows
            //    (not all hot rows). The skip set uses row IDs only (no materialization).
            let hot_rows = match self.hot.collect_rows_ordered_by_index(
                column_name,
                ascending,
                nulls_first,
                needed,
                0,
                None,
                deadline,
            )? {
                Some(rows) => rows,
                None => {
                    // Local changes prevent ordered iteration — fall back to collect + sort.
                    let mut rows = self
                        .hot
                        .collect_access_rows(ScanAccess::Seq, None, deadline)?;
                    if ascending {
                        rows.sort_unstable_by_key(|&(id, _)| id);
                    } else {
                        rows.sort_unstable_by_key(|entry| std::cmp::Reverse(entry.0));
                    }
                    rows.truncate(needed);
                    rows
                }
            };

            // 2. Build skip set from ALL hot row IDs (no Row materialization).
            //    Hot rows shadow cold rows regardless of whether they're in the merge set.
            let mut skip: KeySet<i64> =
                KeySet::with_capacity_and_hasher(10_000, Default::default());
            self.hot.collect_hot_row_ids_into(&mut skip);
            self.segment_mgr
                .insert_pending_tombstones_into(self.pending(), &mut skip);
            let tombstones_arc = self.segment_mgr.tombstone_set_arc();

            // 3. Get volumes (oldest first — segment_id ascending order).
            //    We need column data for materialization, so use ensure_columns path.
            let volumes = self.newest_born(self.segment_mgr.get_volumes_newest_first()?);
            // volumes is oldest-first after the reverse inside get_volumes_newest_first.
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::test_failpoints::merged_read_collected();
            if self.seal_moved(generation) {
                return Ok(None);
            }

            // 4. K-way merge using per-source cursors.
            //    Sources: hot_rows (already sorted) + each volume's row_ids (sorted ascending).
            //    For DESC, we iterate each source from the end.

            // Pre-compute column mappings for each volume.
            struct VolSource<'a> {
                row_ids: &'a RowIds,
                /// Positions in id order when the ids themselves are not
                order: Option<&'a [u32]>,
                cursor: usize,
                /// The id at the cursor in merge order, None past the end
                head: Option<i64>,
                /// The ids of the positions next in merge order, 64 at a time
                /// once `heads` reached 16 and when the ids ascend
                ahead: GroupRowIds,
                heads: usize,
                mapping: super::writer::ColumnMapping,
                visible: Option<Arc<Vec<u64>>>,
                /// Holds the groups the merge reads from this volume
                reader: super::writer::RowReader,
            }

            impl VolSource<'_> {
                /// The physical position of the k-th row in id order
                fn position(&self, k: usize) -> usize {
                    self.order.map_or(k, |order| order[k] as usize)
                }

                /// The id at the cursor in merge order, None past the end
                #[inline(always)]
                fn read_head(&mut self, ascending: bool) -> Option<i64> {
                    let len = self.row_ids.len();
                    let k = if ascending {
                        (self.cursor < len).then_some(self.cursor)?
                    } else {
                        self.cursor.checked_sub(1)?
                    };
                    self.heads += 1;
                    if self.order.is_some() || self.heads < 16 {
                        return Some(self.row_ids.at(self.position(k)));
                    }
                    if !self.ahead.holds(k) {
                        let positions = match ascending {
                            true => k..(k + 64).min(len),
                            false => k.saturating_sub(63)..k + 1,
                        };
                        self.ahead.load(self.row_ids, positions);
                    }
                    Some(self.ahead.at(k))
                }
            }

            let mut vol_sources: Vec<VolSource> = Vec::with_capacity(volumes.len());
            for (_, cs) in volumes.iter() {
                // Filter out empty or fully-skipped volumes early via zone-map on row_id range.
                let vol = &cs.volume;
                if vol.meta.row_count == 0 {
                    continue;
                }
                let mapping = cs.mapping.clone();
                let mut source = VolSource {
                    row_ids: vol.row_ids()?,
                    order: vol.row_order(),
                    cursor: if ascending { 0 } else { vol.meta.row_count },
                    head: None,
                    ahead: GroupRowIds::default(),
                    heads: 0,
                    mapping,
                    visible: cs.visible.clone(),
                    reader: super::writer::RowReader::new(Arc::clone(&cs.volume)),
                };
                source.head = source.read_head(ascending);
                vol_sources.push(source);
            }

            let mut result = RowVec::with_capacity(needed.min(1024));
            let mut skipped = 0usize;
            let mut hot_cursor: usize = 0;

            loop {
                if result.len() >= limit {
                    break;
                }
                deadline.charge(DeadlineSite::StorageRead, 1)?;

                // Find the source with the next row_id to emit.
                // For ASC: smallest row_id. For DESC: largest row_id.
                let mut best_row_id: Option<i64> = None;
                // 0 = hot, 1..=num_vol = vol_sources[idx-1]
                let mut best_source: usize = usize::MAX;

                // Check hot source
                if hot_cursor < hot_rows.len() {
                    let (rid, _) = &hot_rows[hot_cursor];
                    best_row_id = Some(*rid);
                    best_source = 0;
                }

                // Check each volume source
                for (vi, vs) in vol_sources.iter().enumerate() {
                    let Some(rid) = vs.head else {
                        continue;
                    };

                    let dominated = match best_row_id {
                        None => false,
                        Some(best) => {
                            if ascending {
                                best <= rid
                            } else {
                                best >= rid
                            }
                        }
                    };
                    if !dominated {
                        best_row_id = Some(rid);
                        best_source = vi + 1;
                    }
                }

                // No more rows from any source.
                if best_source == usize::MAX {
                    break;
                }

                if best_source == 0 {
                    // Hot source — row is already materialized and visible.
                    let (rid, row) = hot_rows[hot_cursor].clone();
                    hot_cursor += 1;
                    // Hot rows don't need tombstone/skip checks — they ARE the authoritative version.
                    if skipped < offset {
                        skipped += 1;
                    } else {
                        result.push((rid, row));
                    }
                } else {
                    // Volume source
                    let vs = &mut vol_sources[best_source - 1];
                    let k = if ascending {
                        let i = vs.cursor;
                        vs.cursor += 1;
                        i
                    } else {
                        vs.cursor -= 1;
                        vs.cursor
                    };
                    let idx = vs.position(k);
                    let Some(rid) = vs.head else {
                        break;
                    };
                    vs.head = vs.read_head(ascending);

                    // Visibility check: inter-volume dedup bitmap
                    if let Some(ref bits) = vs.visible
                        && (bits[idx >> 6] >> (idx & 63)) & 1 == 0
                    {
                        continue;
                    }

                    // Skip if hot shadows this row or if tombstoned
                    if skip.contains(&rid) {
                        continue;
                    }
                    if self.is_row_tombstoned(&tombstones_arc, rid, &cut) {
                        continue;
                    }

                    // Materialize the row
                    let row = vs
                        .reader
                        .row_needed(idx, Some(rid), &vs.mapping, columns_read)?;

                    if skipped < offset {
                        skipped += 1;
                    } else {
                        result.push((rid, row));
                    }
                }
            }

            self.check_cold()?;
            Ok(Some(Some(result)))
        })
    }

    fn collect_rows_ordered_by_index_keys(
        &self,
        keys: &[(&str, bool)],
        ascending: bool,
        cut: (usize, usize),
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        if let Some(result) = self
            .unsealed(|hot| hot.collect_rows_ordered_by_index_keys(keys, ascending, cut, deadline))
        {
            return result;
        }
        Ok(None)
    }

    fn collect_rows_pk_keyset(
        &self,
        start_after: Option<i64>,
        start_from: Option<i64>,
        ascending: bool,
        limit: usize,
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        if let Some(result) = self.unsealed(|hot| {
            hot.collect_rows_pk_keyset(start_after, start_from, ascending, limit, deadline)
        }) {
            return result;
        }
        // Hot PK index doesn't cover cold data — can't use keyset pagination
        Ok(None)
    }

    // =========================================================================
    // Transaction operations — delegate to hot buffer
    // =========================================================================

    fn close(&mut self) -> Result<()> {
        self.hot.close()
    }

    fn commit(&mut self) -> Result<()> {
        // The pending tombstones stay with the transaction, as the hot writes do
        self.hot.commit()
    }

    fn rollback(&mut self) {
        // The transaction's end drops the pending tombstones, as the hot
        // store's rows and claims
        self.hot.rollback();
    }

    fn rollback_to_timestamp_with_pending(&self, timestamp: i64, retained: &[i64]) {
        let Ok(_admitted) = TxnGate::admit_for(&self.gate) else {
            return;
        };
        let txn_id = self.txn_id();
        self.segment_mgr
            .rollback_pending_tombstones_after(txn_id, timestamp);
        let mut pending = self.segment_mgr.get_pending_tombstones(txn_id);
        pending.extend_from_slice(retained);
        pending.sort_unstable();
        pending.dedup();
        self.hot
            .rollback_to_timestamp_with_pending(timestamp, &pending);
    }

    fn has_local_changes(&self) -> bool {
        self.hot.has_local_changes() || self.segment_mgr.has_pending_tombstones(self.txn_id())
    }

    fn local_column_values(
        &self,
        column: usize,
        out: &mut Vec<(Value, i64)>,
        written: &mut crate::common::I64Set,
    ) {
        self.hot.local_column_values(column, out, written);
    }

    fn index_view_epoch(&self) -> Option<u64> {
        if self.segment_mgr.has_pending_tombstones(self.txn_id()) {
            return None;
        }
        self.hot.index_view_epoch()
    }

    fn publish_epoch_if_quiet(&self) -> Option<u64> {
        self.hot.publish_epoch_if_quiet()
    }

    fn sees_newest(&self) -> bool {
        self.snapshot.is_none() && self.hot.sees_newest()
    }

    fn count_equal_candidates(
        &self,
        row_ids: &[i64],
        column: usize,
        key: &Value,
        limit: usize,
        epoch: Option<u64>,
    ) -> Result<usize> {
        // Without volumes every candidate is a hot row, counted as the hot store counts
        self.unsealed(|hot| hot.count_equal_candidates(row_ids, column, key, limit, epoch))
            .unwrap_or_else(|| {
                crate::storage::traits::table::count_equal_by_reading(
                    self, row_ids, column, key, limit,
                )
            })
    }

    fn get_pending_versions(&self) -> Vec<(i64, Row, bool, i64)> {
        self.hot.get_pending_versions()
    }

    // =========================================================================
    /// Top-k in the order of one NOT NULL column: the hot rows first, then the
    /// volumes and their row groups in the order of their zone-map bound on
    /// that column, stopping as soon as a bound can no longer beat the k rows
    /// held. Volumes past the bound are never opened, so the old ones stay
    /// warm.
    fn top_k_walk(&self, where_expr: &dyn Expression, column_name: &str) -> Option<IndexPlan> {
        self.hot.top_k_walk(where_expr, column_name)
    }

    fn scan_top_k(
        &self,
        walk: Option<&IndexPlan>,
        walked_only: bool,
        where_expr: Option<&dyn Expression>,
        column_name: &str,
        ascending: bool,
        nulls_first: bool,
        limit: usize,
        offset: usize,
        columns: Option<&[bool]>,
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("seg.scan_top_k");
        if self.snapshot.is_some() {
            return Ok(None);
        }
        // Without volumes the hot store answers alone, from its index or not
        // at all. No seal fence here, a query must not wait out a seal: a seal
        // registers its volume before it removes a hot row, so an answer taken
        // while the generation held saw every row hot; if a seal registered
        // meanwhile, the path below reads hot and volumes together.
        if !self.segment_mgr.has_segments() {
            let begun = self.segment_mgr.destructions_begun();
            let generation = self.segment_mgr.seal_generation();
            if !self.segment_mgr.is_destruction_in_progress() {
                let answer = self.hot.scan_top_k(
                    walk,
                    walked_only,
                    where_expr,
                    column_name,
                    ascending,
                    nulls_first,
                    limit,
                    offset,
                    columns,
                    deadline,
                )?;
                if self.segment_mgr.seal_generation() == generation
                    && !self.destruction_since(begun)
                    && !self.segment_mgr.has_segments()
                {
                    return Ok(answer);
                }
            }
        }
        let needed = limit.saturating_add(offset);
        if needed == 0 {
            return Ok(Some(RowVec::new()));
        }
        let schema = self.hot.schema();
        let col_lower = column_name.to_lowercase();
        let Some(col_idx) = schema
            .columns
            .iter()
            .position(|c| c.name_lower == col_lower)
        else {
            return Ok(None);
        };
        let null_free = !schema.columns[col_idx].nullable
            || where_expr.is_some_and(|w| index_plan::excludes_null(w, schema, column_name));
        let bounded = self.bounds_order(Some(col_idx));

        self.newest_across_seals(|generation| {
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::test_failpoints::merged_read_began();
            // The hot store answers from an index when it can; then only its
            // best rows are read, and a sealed copy of a hot row is recognised
            // per candidate instead of through a set of every matching hot row
            let cut = self.read_cut();
            let hot_top = self.hot.scan_top_k(
                walk,
                walked_only,
                where_expr,
                column_name,
                ascending,
                nulls_first,
                needed,
                0,
                columns,
                deadline,
            )?;
            let sealed_copies_checked = hot_top.is_some();
            let hot_rows = match hot_top {
                Some(rows) => rows,
                // Hot rows no walk reads would be read whole
                None if walked_only => match self.hot.fast_row_count()? {
                    Some(0) => RowVec::new(),
                    _ => return Ok(Some(None)),
                },
                None => self
                    .hot
                    .collect_access_rows(ScanAccess::Seq, where_expr, deadline)?,
            };
            let comparisons = where_expr
                .map(|e| e.collect_comparisons())
                .unwrap_or_default();
            // With no hot row left the volumes answer, but for a NULL bound,
            // which the WHERE's own read takes as before
            if walked_only
                && !sealed_copies_checked
                && comparisons.iter().any(|(_, _, v)| v.is_null())
            {
                return Ok(Some(None));
            }
            // A WHERE that keeps few rows has the walk pass most of the table
            // before it finds `needed` sealed rows, past which no row it
            // reads can be kept. When an equality reads another indexed
            // column and the WHERE cannot fail, the volumes' own read of the
            // WHERE answers once the walk costs more than it. Both are judged
            // over the sealed rows alone, the hot ones kept either way
            let switchable = !walked_only
                && where_expr.is_some_and(|w| !w.can_fail())
                && comparisons.iter().any(|&(column, op, value)| {
                    op == crate::core::Operator::Eq
                        && !value.is_null()
                        && !eq_names(column, column_name)
                        && self.hot.has_index_on_column(column)
                });
            // What the volumes' own read of the WHERE would read of each
            // volume in bound order, the range its zone maps, blooms and
            // sorted columns leave and its cost, taken a volume at a time
            // while the walk left costs more than the volumes priced
            let mut asks: Option<ReachAsks<'_>> = None;
            let mut priced: Vec<(usize, PrunedReach)> = Vec::new();
            let (mut walked, mut found) = (0usize, 0usize);
            // Judged at the budget and again each time the rows walked
            // double, so the judgments cost the walk a share of its rows
            let mut judged_at = TOP_K_WALK_BUDGET;
            let wanted = needed;
            let mut hot_skip: KeySet<i64> =
                KeySet::with_capacity_and_hasher(hot_rows.len(), Default::default());
            let mut keep = TopK::new(needed, col_idx, ascending, nulls_first);
            for (row_id, row) in hot_rows {
                hot_skip.insert(row_id);
                keep.offer(row_id, row);
            }
            // Cold rows this transaction deleted or updated are not in the volumes'
            // committed tombstones yet
            self.segment_mgr
                .insert_pending_tombstones_into(self.pending(), &mut hot_skip);

            // The tombstones before the volumes, since a compaction removes
            // those it applied only after it published
            let tombstones_arc = self.segment_mgr.tombstone_set_arc();
            let volumes = {
                let volumes =
                    self.born_volumes(self.segment_mgr.get_volumes_newest_first_lazy(), &cut);
                #[cfg(feature = "test-failpoints")]
                crate::test_failpoints::top_k_volumes_taken();
                volumes
            };
            // A NaN, which no zone map bounds, comes first descending
            let nan_first =
                |vol: &FrozenVolume, vcol: usize| !ascending && vol.meta.nan_count(vcol) != Some(0);
            // Every volume must carry the column: one sealed before it was
            // added reads its default, which no zone map bounds
            let mut ordered: Vec<(usize, usize, Option<&Value>)> =
                Vec::with_capacity(volumes.len());
            for (i, (_, cs)) in volumes.iter().enumerate() {
                let vol = &cs.volume;
                // Through the mapping, so a renamed column's bounds and stop
                // key come from the column the schema means
                let Some(vcol) = cs.mapping.volume_column(vol, &col_lower) else {
                    return Ok(Some(None));
                };
                let bound = match vol.meta.zone_maps.get(vcol) {
                    Some(zm) if bounded && !nan_first(vol, vcol) => keep.zone_bound(zm, null_free),
                    _ => ZoneBound::Unbounded,
                };
                match bound {
                    ZoneBound::Empty => {}
                    ZoneBound::Unbounded => ordered.push((i, vcol, None)),
                    ZoneBound::Key(key) => ordered.push((i, vcol, Some(key))),
                }
            }
            ordered.sort_by(|a, b| keep.bound_order(a.2, b.2));

            let bloom_hashes = Self::precompute_bloom_hashes(&comparisons);
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::test_failpoints::merged_read_collected();
            if self.seal_moved(generation) {
                return Ok(None);
            }
            let hot_skip_arc = Arc::new(hot_skip);
            let current_schema = self.hot.schema();
            let all_cols: Vec<usize> = (0..current_schema.columns.len()).collect();
            let prepared_filter = where_expr.map(|expr| {
                let mut filter = expr.with_aliases(&Default::default());
                filter.prepare_for_schema(current_schema);
                filter
            });
            // A sealed row is built from the key and the WHERE's columns, and
            // whole only once kept; whole from the start when the WHERE's
            // columns are not known
            let mut read_cols = vec![col_idx];
            let key_first = prepared_filter
                .as_ref()
                .is_none_or(|filter| filter.collect_column_indices(&mut read_cols));
            let needed: Option<Vec<bool>> = key_first.then(|| {
                let mut mask = vec![false; current_schema.columns.len()];
                for &ci in &read_cols {
                    if let Some(read) = mask.get_mut(ci) {
                        *read = true;
                    }
                }
                mask
            });
            let mut kept_from: Vec<(Arc<FrozenVolume>, super::writer::ColumnMapping)> = Vec::new();
            // A volume's best keys come from its side file first when the WHERE
            // reads the order column alone: other columns prune by row group.
            // A scan after the rounds passes the rows they kept, which only a
            // key-first read tells apart by volume
            let order_def = (needed.is_some() && read_cols.iter().all(|&c| c == col_idx))
                .then(|| self.order_side_def(col_idx))
                .flatten();
            let mut held_here: Vec<i64> = Vec::new();
            let open_scanner = |vol: &Arc<FrozenVolume>,
                                cs: &super::manifest::ColdSegment,
                                mapping: &super::writer::ColumnMapping,
                                (start, end): (usize, usize),
                                (walk, positions): (
                Option<super::secondary::SidePlan>,
                Option<Vec<usize>>,
            ),
                                ordered: Option<bool>|
             -> Result<VolumeScanner> {
                let mut scanner =
                    VolumeScanner::with_range(Arc::clone(vol), all_cols.clone(), start, end, None)?;
                scanner.deadline = deadline;
                scanner.set_skip_sets(Arc::clone(&tombstones_arc), Arc::clone(&hot_skip_arc));
                scanner.set_visibility_bitmap(cs.visible.clone());
                scanner.view = self.view.clone();
                scanner.cut = cut.clone();
                scanner.set_column_mapping(mapping.clone());
                if let Some(mask) = &needed {
                    scanner.set_needed_cols(mask);
                }
                if let Some(walk) = walk {
                    scanner.set_side_plan(walk);
                }
                if let Some(positions) = positions {
                    scanner.set_positions(positions);
                }
                if let Some(ascending) = ordered {
                    scanner.set_ordered_walk(ascending);
                }
                if let Some(filter) = &prepared_filter {
                    scanner.set_filter(filter.clone_box());
                }
                Ok(scanner)
            };
            // Offers the scanner's rows; `held` names the rows of its volume
            // already kept, which a scan after the volume's side rounds meets again
            let take_rows = |scanner: &mut VolumeScanner,
                             keep: &mut TopK,
                             (slot, vcol, sorted): (usize, usize, bool),
                             held: &[i64],
                             cut: &mut TieCut|
             -> Result<usize> {
                if let Some(worst) = keep.worst_key() {
                    if sorted {
                        scanner.set_stop_key(vcol, worst, ascending);
                    } else {
                        scanner.set_skip_key(vcol, worst, ascending);
                    }
                }
                let mut found = 0usize;
                while scanner.next() {
                    found += 1;
                    #[cfg(feature = "test-failpoints")]
                    crate::test_failpoints::top_k_cold_row_built();
                    // Taken only when kept, so a passed row leaves its buffer
                    let row_id = scanner.current_row_id();
                    let Some(key) = scanner.row().get(col_idx) else {
                        continue;
                    };
                    if let TieCut::Mark(at) = cut
                        && keep.worst_key() == Some(key)
                    {
                        // The run's read offers this row
                        *at = Some(scanner.position());
                        found -= 1;
                        break;
                    }
                    if !keep.admits(key, row_id) {
                        if matches!(cut, TieCut::Refused) {
                            break;
                        }
                        continue;
                    }
                    if sealed_copies_checked && self.hot.has_row_id(row_id)? {
                        continue;
                    }
                    if held.binary_search(&row_id).is_ok() {
                        continue;
                    }
                    if needed.is_some() {
                        let (key, position) = (key.clone(), scanner.position());
                        let (row_id, row) = scanner.take_row_with_id();
                        keep.keep(key, row_id, Held::Sealed(slot, position, row));
                    } else {
                        let (row_id, row) = scanner.take_row_with_id();
                        keep.offer(row_id, row);
                    }
                    if let Some(worst) = keep.worst_key() {
                        if sorted {
                            scanner.set_stop_key(vcol, worst, ascending);
                        } else {
                            scanner.set_skip_key(vcol, worst, ascending);
                        }
                    }
                }
                match scanner.err() {
                    Some(e) => Err(e.clone()),
                    None => Ok(found),
                }
            };

            // The rows of the groups a walk would open in volume `i`'s
            // `range` that `keep` could still use, less those the zone maps
            // rule out
            let rows_open = |keep: &TopK, i: usize, vcol: usize, range: (usize, usize)| {
                let cs = &volumes[i].1;
                let vol = &cs.volume;
                let column = |name: &str| cs.mapping.volume_column(vol, name);
                let group_bounds = bounded && !nan_first(vol, vcol);
                let shift = vol.meta.group_shift();
                keep.walk_groups(vol, vcol, (group_bounds, null_free), range)
                    .into_iter()
                    .take_while(|&(.., bound)| bound.is_none_or(|b| !keep.cannot_improve(b)))
                    .filter(|&(start, ..)| {
                        vol.meta.row_groups.get(start >> shift).is_none_or(|rg| {
                            !zone_rules_out(vol, &rg.zone_maps, &comparisons, column)
                        })
                    })
                    .map(|(start, end, _)| end - start)
                    .sum::<usize>()
            };
            // Whether the walk left for the volumes' own read of the WHERE
            let mut by_index = false;
            'walk: for (at, &(i, vcol, bound)) in ordered.iter().enumerate() {
                if bound.is_some_and(|bound| keep.cannot_improve(bound)) {
                    break;
                }
                let (seg_id, cs) = &volumes[i];
                let (should_skip, mut narrow_start, mut narrow_end) =
                    Self::prune_volume(&cs.volume, &cs.mapping, &comparisons, &bloom_hashes)?;
                if should_skip {
                    continue;
                }
                let loaded;
                let vol: &Arc<FrozenVolume> = if cs.volume.is_cold() {
                    // Through the file the list captured, so a compaction
                    // since leaves the volume readable
                    loaded = match self.load_captured(*seg_id, cs.file.as_ref())? {
                        Some(v) => v,
                        None => continue,
                    };
                    // Only a loaded volume can narrow the range through the sorted
                    // columns' binary search; a warm one already did above
                    (_, narrow_start, narrow_end) =
                        Self::prune_volume(&loaded, &cs.mapping, &comparisons, &bloom_hashes)?;
                    &loaded
                } else {
                    &cs.volume
                };
                let sorted = vol.is_sorted(vcol);
                let mapping = cs.mapping.clone();
                let slot = kept_from.len();
                if needed.is_some() {
                    kept_from.push((Arc::clone(vol), mapping.clone()));
                }
                held_here.clear();
                if let Some(def) = order_def.as_ref().filter(|_| !sorted) {
                    let nulls = !null_free
                        && vol
                            .meta
                            .zone_maps
                            .get(vcol)
                            .is_none_or(|zm| zm.null_count > 0);
                    // A NULL first comes before every key the side file holds
                    if !(nulls_first && nulls) {
                        let unkeyed = nulls || Self::may_hold_unkeyed_nan(cs, def);
                        let done = self.top_k_side_rounds(
                            cs,
                            def,
                            &comparisons,
                            unkeyed,
                            &mut keep,
                            &mut |keep, walk| {
                                #[cfg(feature = "test-failpoints")]
                                crate::test_failpoints::top_k_side_round();
                                let rows = (0, vol.meta.row_count);
                                let mut scanner = open_scanner(
                                    vol,
                                    cs,
                                    &mapping,
                                    rows,
                                    (Some(walk), None),
                                    None,
                                )?;
                                keep.held_from(slot, &mut held_here);
                                let cut = &mut TieCut::Off;
                                take_rows(
                                    &mut scanner,
                                    keep,
                                    (slot, vcol, sorted),
                                    &held_here,
                                    cut,
                                )?;
                                Ok(scanner.side_walked())
                            },
                        )?;
                        if done {
                            continue;
                        }
                        keep.held_from(slot, &mut held_here);
                    }
                }
                let group_bounds = bounded && !nan_first(vol, vcol);
                let groups = keep.walk_groups(
                    vol,
                    vcol,
                    (group_bounds, null_free),
                    (narrow_start, narrow_end),
                );

                for (g, &(start, end, group_bound)) in groups.iter().enumerate() {
                    if let Some(bound) = group_bound
                        && keep.cannot_improve(bound)
                    {
                        break;
                    }
                    // In a sorted volume the rows come in key order: walk from the
                    // best end and stop at the first key the heap cannot use
                    // Otherwise unusable rows pass unbuilt; DESC walks newest first
                    let walk_order = (sorted || !ascending).then_some(sorted && ascending);
                    #[cfg(feature = "test-failpoints")]
                    crate::test_failpoints::top_k_group_scanned();
                    let mut scanner =
                        open_scanner(vol, cs, &mapping, (start, end), (None, None), walk_order)?;
                    let mut cut = match (sorted, ascending) {
                        (true, false) => TieCut::Mark(None),
                        _ => TieCut::Off,
                    };
                    let mut passed = take_rows(
                        &mut scanner,
                        &mut keep,
                        (slot, vcol, sorted),
                        &held_here,
                        &mut cut,
                    )?;
                    // A reverse walk stopped at a row tying the worst key:
                    // the key's run up to it is read from its first row, or
                    // the rest of the group from its start when no search
                    // finds the run
                    let mut run_from = None;
                    if let TieCut::Mark(Some(at)) = cut {
                        let worst = keep.worst_key().cloned();
                        let found_run = match &worst {
                            Some(worst) => sorted_run_start(vol, vcol, worst, (start, at))?,
                            None => None,
                        };
                        let from = found_run.unwrap_or(start);
                        let mut run = open_scanner(
                            vol,
                            cs,
                            &mapping,
                            (from, at + 1),
                            (None, None),
                            Some(true),
                        )?;
                        let mut cut = match (found_run, vol.row_order()) {
                            (Some(_), None) => TieCut::Refused,
                            _ => TieCut::Off,
                        };
                        // Walked forward, a smaller key is passed, not a stop:
                        // the read from the group's start meets them first
                        passed += take_rows(
                            &mut run,
                            &mut keep,
                            (slot, vcol, false),
                            &held_here,
                            &mut cut,
                        )?;
                        run_from = Some(from);
                    }
                    if switchable && found < wanted {
                        found += passed;
                        // A walk its stop key ended passed the rows before
                        // it; a group the zone maps rule out, none
                        walked += match (run_from, scanner.stopped_at(), walk_order) {
                            (Some(from), ..) => end - from,
                            (None, Some(at), Some(false)) => end.saturating_sub(at + 1),
                            (None, Some(at), _) => at.saturating_sub(start),
                            (None, None, _) if scanner.skips_group_of(start) => 0,
                            (None, None, _) => end - start,
                        };
                        if found >= wanted || walked < judged_at {
                            continue;
                        }
                        judged_at = walked.saturating_mul(2);
                        #[cfg(feature = "test-failpoints")]
                        crate::test_failpoints::top_k_walk_judged();
                        let can_improve =
                            |bound: Option<&Value>| bound.is_none_or(|b| !keep.cannot_improve(b));
                        // The groups the walk would still open, by the
                        // metadata it holds: the current volume's ahead,
                        // then each volume ahead the heap's cut leaves
                        let mut left: usize = groups[g + 1..]
                            .iter()
                            .take_while(|group| can_improve(group.2))
                            .filter(|group| !scanner.skips_group_of(group.0))
                            .map(|group| group.1 - group.0)
                            .sum();
                        let rows_in = |i: usize, vcol: usize, range: (usize, usize)| {
                            rows_open(&keep, i, vcol, range)
                        };
                        // A volume's rows by its zone maps alone, an upper
                        // bound read from no file
                        let zone_rows = |i: usize, vcol: usize| {
                            let cs = &volumes[i].1;
                            let vol = &cs.volume;
                            let column = |name: &str| cs.mapping.volume_column(vol, name);
                            if zone_rules_out(vol, &vol.meta.zone_maps, &comparisons, column) {
                                0
                            } else {
                                rows_in(i, vcol, (0, vol.meta.row_count))
                            }
                        };
                        // A volume priced already counts the range its
                        // zone maps, blooms and sorted columns leave, as
                        // the walk's own read; one not priced yet, by its
                        // zone maps alone
                        let mut ahead: Vec<usize> = Vec::new();
                        for (pos, &(i, vcol, bound)) in ordered.iter().enumerate().skip(at + 1) {
                            if !can_improve(bound) {
                                break;
                            }
                            ahead.push(match priced.get(pos) {
                                Some(&(_, (range, _))) => {
                                    range.map_or(0, |range| rows_in(i, vcol, range))
                                }
                                None => zone_rows(i, vcol),
                            });
                        }
                        left += ahead.iter().sum::<usize>();
                        // A volume priced counts its read only while the
                        // heap's cut leaves a group of its range open
                        let mut read: usize = (priced.iter().zip(&ordered))
                            .take_while(|(_, volume)| can_improve(volume.2))
                            .filter(|&(&(_, (range, _)), &(i, vcol, _))| {
                                range.is_some_and(|range| rows_in(i, vcol, range) > 0)
                            })
                            .map(|(&(cost, _), _)| cost)
                            .sum();
                        // Each volume in bound order as the WHERE's own read
                        // would take it, while the walk left costs more than
                        // those priced: the rows a side file or a unique
                        // index finds, or the range it scans. A volume the
                        // heap's cut rules out is never read, as the walk
                        // never reads it
                        while walk_costs_more((found, wanted), (walked, left), read) {
                            let pos = priced.len();
                            let Some(&(i, vcol, _)) =
                                ordered.get(pos).filter(|volume| can_improve(volume.2))
                            else {
                                by_index = true;
                                break 'walk;
                            };
                            // A volume whose zone maps leave the walk no
                            // group, ahead of it or passed, holds no row the
                            // WHERE passes the heap could keep: neither
                            // priced nor read
                            let rows = match pos.checked_sub(at + 1) {
                                Some(n) => ahead.get(n).copied(),
                                None => Some(zone_rows(i, vcol)),
                            };
                            if rows == Some(0) {
                                priced.push((0, (None, None)));
                                continue;
                            }
                            let asks = match &mut asks {
                                Some(asks) => &*asks,
                                slot @ None => &*slot.insert(self.reach_asks(&comparisons)?),
                            };
                            // Before the volume's bloom and side file, which
                            // may be read from its file
                            deadline.check()?;
                            // A range the read narrows to no group the walk
                            // would open holds no row the heap could keep:
                            // no index is asked for it
                            let (range, reach) =
                                self.volume_reach_pruned(&volumes[i].1, asks, &|range| {
                                    rows_in(i, vcol, range) > 0
                                })?;
                            let narrowed = range.map_or(0, |range| rows_in(i, vcol, range));
                            let cost = reach.as_ref().map_or(0, |reach| {
                                match (&reach.positions, &reach.walk) {
                                    (Some(positions), _) => {
                                        TOP_K_WALK_ROWS_PER_READ * positions.len()
                                    }
                                    (None, Some(walk)) => {
                                        TOP_K_WALK_ROWS_PER_READ * walk.candidates() as usize
                                    }
                                    (None, None) => reach.end - reach.start,
                                }
                            });
                            read += cost;
                            if let Some(rows) =
                                pos.checked_sub(at + 1).and_then(|n| ahead.get_mut(n))
                            {
                                left = left - *rows + narrowed;
                                *rows = narrowed;
                            }
                            priced.push((cost, (range, reach)));
                            #[cfg(feature = "test-failpoints")]
                            crate::test_failpoints::top_k_volume_priced();
                        }
                    }
                }
            }
            // The volumes' rows the WHERE passes, read as the walk priced
            // them, beside the hot rows and the sealed ones already kept.
            // Rows are kept as the walk keeps them, built whole only once
            // past the offset
            if let Some(asks) = asks.filter(|_| by_index) {
                // Before the rows held are gathered
                deadline.check()?;
                #[cfg(feature = "test-failpoints")]
                crate::test_failpoints::top_k_index_read();
                let mut held: Vec<i64> = keep.row_ids().collect();
                held.sort_unstable();
                for ((_, (range, reach)), &(at, vcol, bound)) in priced.into_iter().zip(&ordered) {
                    if bound.is_some_and(|bound| keep.cannot_improve(bound)) {
                        break;
                    }
                    // A volume none of whose groups in its range the rows
                    // kept so far leave open is not read
                    let Some(reach) = reach.filter(|_| {
                        range.is_some_and(|range| rows_open(&keep, at, vcol, range) > 0)
                    }) else {
                        continue;
                    };
                    // Before the volume's file, side file or index window
                    deadline.check()?;
                    let (seg_id, cs) = &volumes[at];
                    let loaded;
                    let vol: &Arc<FrozenVolume> = if cs.volume.is_cold() {
                        loaded = match self.load_captured(*seg_id, cs.file.as_ref())? {
                            Some(v) => v,
                            None => continue,
                        };
                        &loaded
                    } else {
                        &cs.volume
                    };
                    let Some(range) = Self::reach_range(cs, vol, (&reach, false), &asks)? else {
                        continue;
                    };
                    // A cold volume, loaded, may narrow its range by its
                    // sorted columns to no group left open
                    if rows_open(&keep, at, vcol, range) == 0 {
                        continue;
                    }
                    let Some(vcol) = cs.mapping.volume_column(vol, &col_lower) else {
                        return Ok(Some(None));
                    };
                    #[cfg(feature = "test-failpoints")]
                    crate::test_failpoints::top_k_index_volume_opened();
                    let slot = kept_from.len();
                    if needed.is_some() {
                        kept_from.push((Arc::clone(vol), cs.mapping.clone()));
                    }
                    let VolumeReach {
                        walk, positions, ..
                    } = reach;
                    let mut scanner = open_scanner(
                        vol,
                        cs,
                        &cs.mapping,
                        range,
                        (walk.map(|walk| *walk), positions),
                        None,
                    )?;
                    take_rows(
                        &mut scanner,
                        &mut keep,
                        (slot, vcol, false),
                        &held,
                        &mut TieCut::Off,
                    )?;
                    #[cfg(feature = "test-failpoints")]
                    crate::test_failpoints::top_k_volume_index_read();
                }
            }
            self.check_cold()?;
            // A kept row reads the columns the statement reads that the scan
            // did not; the others stay as the scan left them, typed NULLs
            let as_scanned: Option<Vec<bool>> = needed.as_ref().map(|read| {
                read.iter()
                    .enumerate()
                    .map(|(ci, &read)| read || columns.is_some_and(|c| !c.get(ci).unwrap_or(&true)))
                    .collect()
            });
            let mut kept = KeptRows {
                volumes: &kept_from,
                known: as_scanned.as_deref().unwrap_or_default(),
                reader: None,
            };
            let rows = keep.into_rows(offset, |slot, position, row| {
                deadline.charge(DeadlineSite::StorageRead, 1)?;
                kept.fill(slot, position, row)
            })?;
            Ok(Some(Some(rows)))
        })
    }

    // Index operations
    // =========================================================================

    fn create_index(&self, name: &str, columns: &[&str], is_unique: bool) -> Result<()> {
        self.segment_mgr.check_writable()?;
        let _volumes = self.hold_volumes()?;
        self.create_judged(name, columns, is_unique, |judge| {
            (self.hot).create_index_judged(name, columns, is_unique, None, None, judge)
        })
    }

    fn create_index_with_type(
        &self,
        name: &str,
        columns: &[&str],
        is_unique: bool,
        index_type: Option<IndexType>,
    ) -> Result<()> {
        self.create_index_beside(name, columns, is_unique, index_type, None)
    }

    fn create_index_beside(
        &self,
        name: &str,
        columns: &[&str],
        is_unique: bool,
        index_type: Option<IndexType>,
        beside: Option<&str>,
    ) -> Result<()> {
        self.segment_mgr.check_writable()?;
        let _volumes = self.hold_volumes()?;
        // A unique HNSW index is judged as the sealed rows are added to it.
        // An HNSW request on more than one column builds a multi-column
        // index, which is judged here as any other
        let hnsw = index_type == Some(IndexType::Hnsw) && columns.len() == 1;
        let judged = is_unique && !hnsw;
        self.create_judged(name, columns, judged, |judge| {
            (self.hot).create_index_judged(name, columns, is_unique, index_type, beside, judge)
        })
    }

    fn create_hnsw_index(
        &self,
        name: &str,
        column: &str,
        is_unique: bool,
        m: usize,
        ef_construction: usize,
        ef_search: usize,
        metric: crate::storage::index::HnswDistanceMetric,
    ) -> Result<()> {
        self.segment_mgr.check_writable()?;
        let _volumes = self.hold_volumes()?;
        self.create_judged(name, &[column], false, |judge| {
            self.hot.create_hnsw_index_judged(
                name,
                column,
                is_unique,
                m,
                ef_construction,
                ef_search,
                metric,
                judge,
            )
        })
    }

    fn drop_index(&self, name: &str) -> Result<()> {
        self.segment_mgr.check_writable()?;
        self.hot.drop_index(name)
    }

    fn create_btree_index(
        &self,
        column_name: &str,
        is_unique: bool,
        custom_name: Option<&str>,
    ) -> Result<()> {
        self.segment_mgr.check_writable()?;
        let _volumes = self.hold_volumes()?;
        if !is_unique {
            return self
                .hot
                .create_btree_index(column_name, is_unique, custom_name);
        }
        let name = custom_name.unwrap_or(column_name);
        self.create_judged(name, &[column_name], true, |judge| {
            (self.hot).create_btree_index_judged(column_name, is_unique, custom_name, judge)
        })
    }

    fn has_index_on_column(&self, column_name: &str) -> bool {
        self.hot.has_index_on_column(column_name)
    }

    fn get_index_on_column(&self, column_name: &str) -> Option<Arc<dyn Index>> {
        self.hot.get_index_on_column(column_name)
    }

    /// The hot index holds ids for unsealed rows only, and the next seal
    /// can move rows out of it at any moment, so it is never probed directly.
    fn lookup_index_on_column(&self, _column_name: &str) -> Option<Arc<dyn Index>> {
        None
    }

    fn has_sealed_rows(&self) -> bool {
        self.segment_mgr.has_segments()
    }

    fn side_index_defs(&self) -> Vec<SideIndexDef> {
        self.hot.side_index_defs()
    }

    fn side_index_defs_into(&self, out: &mut Vec<SideIndexDef>) {
        self.hot.side_index_defs_into(out)
    }

    fn equality_candidates(
        &self,
        column: &str,
        key: &Value,
        max: usize,
        out: &mut Vec<i64>,
        scratch: &mut crate::storage::traits::ProbeScratch,
    ) -> Result<Option<crate::storage::traits::CappedEqual>> {
        self.equality_candidates_in(&[column], std::slice::from_ref(key), max, out, scratch)
    }

    /// The keys' ids from the volumes' side files and the hot index, under
    /// the checks of `walk_btree_groups` taken once for every key: a seal,
    /// a destructive publication or a commit landing anywhere across the
    /// probes drops all their ids. The cold view is taken before the hot
    /// index is read, so a seal between them moves the generation. A key of
    /// several columns reads the hot multi-column index over them and each
    /// volume's built unique index over them
    fn equality_candidates_in(
        &self,
        columns: &[&str],
        keys: &[Value],
        max: usize,
        out: &mut Vec<i64>,
        scratch: &mut crate::storage::traits::ProbeScratch,
    ) -> Result<Option<crate::storage::traits::CappedEqual>> {
        use crate::storage::traits::CappedEqual;
        if self.snapshot.is_some()
            || columns.is_empty()
            || !keys.len().is_multiple_of(columns.len())
        {
            return Ok(None);
        }
        let generation = self.segment_mgr.seal_generation();
        if self.segment_mgr.is_destruction_in_progress() {
            return Ok(None);
        }
        // Every caller reads the candidates through the view and checks
        // their keys again
        let Some(epoch) = self.hot.candidate_view_epoch() else {
            return Ok(None);
        };
        let start = out.len();
        let view = if self.segment_mgr.has_segments() {
            self.hot.side_index_defs_into(&mut scratch.defs);
            self.segment_mgr
                .check_schema_generation(self.schema_generation)?;
            let view = if self.segment_mgr.has_unborn() {
                self.born_snapshot(&self.read_cut())
            } else {
                self.segment_mgr.cold_snapshot()
            };
            self.segment_mgr
                .check_schema_generation(self.schema_generation)?;
            Some(view)
        } else {
            None
        };
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::test_failpoints::join_probe_admitted();
        if let [column] = columns {
            // A key the directories already refuse is found before any key's
            // pages are read
            if let Some(view) = view.as_ref().filter(|_| keys.len() > 1)
                && !self.cold_keys_admitted(view, column, keys, &scratch.defs, &mut scratch.key)?
            {
                return Ok(None);
            }
            for key in keys.iter().filter(|key| !key.is_null()) {
                if let Some(view) = &view {
                    let left = max.saturating_sub(out.len() - start);
                    match self.cold_equality_candidates(view, column, key, left, out, scratch)? {
                        Some(CappedEqual::Copied) => {}
                        other => {
                            out.truncate(start);
                            return Ok(other);
                        }
                    }
                }
                let left = max.saturating_sub(out.len() - start);
                match self
                    .hot
                    .equality_candidates(column, key, left, out, scratch)?
                {
                    Some(CappedEqual::Copied) => {}
                    other => {
                        out.truncate(start);
                        return Ok(other);
                    }
                }
                #[cfg(any(test, feature = "test-failpoints"))]
                crate::test_failpoints::equality_key_probed();
            }
        } else {
            if let Some(view) = &view {
                let Some(unique) = self.unique_over(columns)? else {
                    return Ok(None);
                };
                for key in keys.chunks(columns.len()) {
                    if key.iter().any(Value::is_null) {
                        continue;
                    }
                    let left = max.saturating_sub(out.len() - start);
                    match self.cold_tuple_candidates(view, &unique, key, left, out)? {
                        Some(CappedEqual::Copied) => {}
                        other => {
                            out.truncate(start);
                            return Ok(other);
                        }
                    }
                }
            }
            let left = max.saturating_sub(out.len() - start);
            match (self.hot).equality_candidates_in(columns, keys, left, out, scratch)? {
                Some(CappedEqual::Copied) => {}
                other => {
                    out.truncate(start);
                    return Ok(other);
                }
            }
        }
        if self.segment_mgr.is_destruction_in_progress()
            || self.segment_mgr.seal_generation() != generation
            || self.hot.candidate_view_epoch() != Some(epoch)
        {
            out.truncate(start);
            return Ok(None);
        }
        // An updated row keeps its old copy in a volume until compaction, so
        // its id can come from two places; the fetch reads the newest copy
        Self::dedup_from(out, start);
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::equality_candidates_answered();
        Ok(Some(CappedEqual::Copied))
    }

    fn walk_btree_groups(
        &self,
        column: &str,
        max_rows: usize,
        max_bytes: usize,
        f: &mut dyn FnMut(&Value, GroupIds<'_>) -> Result<bool>,
    ) -> Result<Option<()>> {
        if self.snapshot.is_some() {
            return Ok(None);
        }
        // Sampled before either check below. A publication that starts and
        // finishes between them would move the generation and leave the
        // counter at zero, so a capture read in that gap would be accepted
        // afterwards at the generation it took.
        let generation = self.segment_mgr.seal_generation();
        // A volume would hold rows the hot index does not, so the capture
        // stands only while the table holds none
        if self.segment_mgr.has_segments() {
            return Ok(None);
        }
        // A publication that takes rows away runs across more than one step,
        // and the generation only moves at one of them: a capture that starts
        // inside the interval may read the index against rows already gone
        if self.segment_mgr.is_destruction_in_progress() {
            return Ok(None);
        }
        let Some(epoch) = self.hot.index_view_epoch() else {
            return Ok(None);
        };
        let Some(index) = self.hot.get_index_on_column(column) else {
            return Ok(None);
        };
        // A primary-key index collects its overflow ids, and sorts them, before
        // its first callback, so the capture's bounds would not bound that work
        if index.index_type() != IndexType::BTree {
            return Ok(None);
        }

        // No seal fence: a seal registers its volume before it removes a hot
        // row, so a capture taken while the generation held saw every row hot,
        // and one taken while it moved is dropped at the check below.
        let Some(capture) = Self::capture_groups(&*index, max_rows, max_bytes)? else {
            return Ok(None);
        };

        // The index lock is released before the caller fetches a row, so the
        // walk waits on no seal and the seal waits on no walk
        let mut stopped = false;
        for (key, ids) in capture.groups() {
            if !f(key, GroupIds::Slice(ids))? {
                stopped = true;
                break;
            }
        }

        if self.segment_mgr.is_destruction_in_progress()
            || self.segment_mgr.seal_generation() != generation
            || self.segment_mgr.has_segments()
        {
            return Ok(None);
        }
        if self.hot.index_view_epoch() != Some(epoch) {
            return Ok(None);
        }
        // A capture that ran out of room before the end of the index holds a
        // prefix of it, which answers only if the caller stopped on its own
        if !stopped && !capture.is_complete() {
            return Ok(None);
        }
        Ok(Some(()))
    }

    fn get_index(&self, name: &str) -> Option<Arc<dyn Index>> {
        self.hot.get_index(name)
    }

    fn unique_generation(&self) -> Option<u64> {
        self.hot.unique_generation()
    }

    fn unseen_row_conflict(&self, row_id: i64) -> crate::core::Error {
        self.hot.unseen_row_conflict(row_id)
    }

    fn for_each_unique_non_pk_index(
        &self,
        f: &mut dyn FnMut(&dyn Index) -> Result<()>,
    ) -> Result<()> {
        self.hot.for_each_unique_non_pk_index(f)
    }

    fn find_unique_conflict_row_id(
        &self,
        _index_name: &str,
        column_name: &str,
        row_values: &[Value],
    ) -> Result<Option<i64>> {
        self.clear_of_destruction(|| {
            if !self.segment_mgr.has_segments() {
                return Ok(None);
            }

            let schema = self.hot.schema();
            let mut col_indices = Vec::new();
            let mut values = Vec::new();
            for col_name in column_name.split(", ") {
                let Some(&col_idx) = schema
                    .column_index_map()
                    .get(col_name.to_lowercase().as_str())
                else {
                    return Ok(None);
                };
                let Some(value) = row_values.get(col_idx) else {
                    return Ok(None);
                };
                if value.is_null() {
                    return Ok(None);
                }
                col_indices.push(col_idx);
                values.push(value);
            }

            self.find_segment_row_id_by_values(&col_indices, &values)
        })
    }

    fn has_unique_non_pk_indexes(&self) -> bool {
        self.hot.has_unique_non_pk_indexes()
    }

    fn acquire_upsert_lock(&self) -> Option<Box<dyn std::any::Any>> {
        self.hot.acquire_upsert_lock()
    }

    fn get_multi_column_index(
        &self,
        predicate_columns: &[&str],
    ) -> Option<(Arc<dyn Index>, usize)> {
        self.hot.get_multi_column_index(predicate_columns)
    }

    fn get_index_min_value(&self, column_name: &str) -> Option<Value> {
        let read = || -> Option<Value> {
            if let Some(result) = self.unsealed(|hot| hot.get_index_min_value(column_name)) {
                return result;
            }
            // Only a B-tree gives the hot rows' bound
            if !self.zone_maps_count_shown_rows()
                || !self.hot_btree_on(column_name)
                || !self.bounds_order_named(column_name)
            {
                return None;
            }
            let hot_min = self.hot.get_index_min_value(column_name);
            #[cfg(feature = "test-failpoints")]
            {
                crate::test_failpoints::index_bound_hot_read();
                crate::test_failpoints::hot_and_cold_reads_split();
            }
            let segments = self.segment_mgr.segments_raw();
            let mut vol_min: Option<Value> = None;
            for cs in segments.values() {
                let vol = &cs.volume;
                // Through the mapping; a column a volume does not hold carries a
                // default for every row of it, which this shortcut cannot see
                let pi = cs.mapping.volume_column(vol, column_name)?;
                if pi >= vol.meta.zone_maps.len() {
                    continue;
                }
                let zm_min = &vol.meta.zone_maps[pi].min;
                if !zm_min.is_null() {
                    match &vol_min {
                        None => vol_min = Some(zm_min.clone()),
                        Some(current) => {
                            if let Ok(std::cmp::Ordering::Less) = zm_min.compare(current) {
                                vol_min = Some(zm_min.clone());
                            }
                        }
                    }
                }
            }
            // Both bounds name the column as this handle's schema does, or the
            // regular path answers
            self.check_cold().ok()?;
            match (hot_min, vol_min) {
                (Some(h), Some(v)) => match v.compare(&h) {
                    Ok(std::cmp::Ordering::Less) => Some(v),
                    _ => Some(h),
                },
                (Some(h), None) => Some(h),
                (None, Some(v)) => Some(v),
                (None, None) => None,
            }
        };
        // A seal published between the hot and the volume reads repeats both
        self.settled_across_seals(|| Ok(read())).ok().flatten()
    }

    fn get_index_max_value(&self, column_name: &str) -> Option<Value> {
        let read = || -> Option<Value> {
            if let Some(result) = self.unsealed(|hot| hot.get_index_max_value(column_name)) {
                return result;
            }
            // Only a B-tree gives the hot rows' bound
            if !self.zone_maps_count_shown_rows()
                || !self.hot_btree_on(column_name)
                || !self.bounds_order_named(column_name)
            {
                return None;
            }
            let hot_max = self.hot.get_index_max_value(column_name);
            #[cfg(feature = "test-failpoints")]
            {
                crate::test_failpoints::index_bound_hot_read();
                crate::test_failpoints::hot_and_cold_reads_split();
            }
            let segments = self.segment_mgr.segments_raw();
            let mut vol_max: Option<Value> = None;
            for cs in segments.values() {
                let vol = &cs.volume;
                // Through the mapping; a column a volume does not hold carries a
                // default for every row of it, which this shortcut cannot see
                let pi = cs.mapping.volume_column(vol, column_name)?;
                if pi >= vol.meta.zone_maps.len() {
                    continue;
                }
                // The zone map leaves NaN out, and a NaN would beat it
                if vol.meta.nan_count(pi) != Some(0) {
                    return None;
                }
                let zm_max = &vol.meta.zone_maps[pi].max;
                if !zm_max.is_null() {
                    match &vol_max {
                        None => vol_max = Some(zm_max.clone()),
                        Some(current) => {
                            if let Ok(std::cmp::Ordering::Greater) = zm_max.compare(current) {
                                vol_max = Some(zm_max.clone());
                            }
                        }
                    }
                }
            }
            // Both bounds name the column as this handle's schema does, or the
            // regular path answers
            self.check_cold().ok()?;
            match (hot_max, vol_max) {
                (Some(h), Some(v)) => match v.compare(&h) {
                    Ok(std::cmp::Ordering::Greater) => Some(v),
                    _ => Some(h),
                },
                (Some(h), None) => Some(h),
                (None, Some(v)) => Some(v),
                (None, None) => None,
            }
        };
        // A seal published between the hot and the volume reads repeats both
        self.settled_across_seals(|| Ok(read())).ok().flatten()
    }

    // =========================================================================
    // Column operations — delegate to hot buffer
    // =========================================================================

    fn rename_column(&mut self, old_name: &str, new_name: &str) -> Result<()> {
        self.segment_mgr.check_writable()?;
        self.hot.rename_column(old_name, new_name)
    }

    // =========================================================================
    // Query operations
    // =========================================================================

    fn select(
        &self,
        columns: &[&str],
        expr: Option<&dyn Expression>,
    ) -> Result<Box<dyn QueryResult>> {
        if let Some(result) = self.unsealed(|hot| hot.select(columns, expr)) {
            return result;
        }
        let all_rows = self.collect_all_rows(expr)?;
        let col_names: Vec<String> = columns.iter().map(|c| c.to_string()).collect();
        Ok(Box::new(crate::executor::result::ExecutorResult::new(
            col_names, all_rows,
        )))
    }

    fn rows_at(
        &self,
        point: &ReadPoint,
        authority: Option<&mut KeySet<i64>>,
        deadline: Deadline,
    ) -> Result<RowVec> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("seg.rows_at");
        // A table without volumes answers from the hot store; a truncate
        // that refused this attempt is waited out, not taken for a volume
        let mut authority = authority;
        while !self.segment_mgr.has_segments() {
            if let Some(result) =
                self.unsealed(|hot| hot.rows_at(point, authority.as_deref_mut(), deadline))
            {
                return result;
            }
            self.wait_out_destruction();
        }
        // The hot chains and the cold view of one settled generation: the
        // hot rows decide every row they hold a version of at the point
        self.across_seals(|generation| {
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::test_failpoints::merged_read_began();
            // A volume whose commit is in flight is part of no point; one
            // that completed raised the history mark over the points before it
            let cut = self.hot.commit_cut();
            let mut decided = KeySet::default();
            let hot_rows = self.hot.rows_at(point, Some(&mut decided), deadline)?;
            if let Some(authority) = authority.as_deref_mut() {
                authority.extend(decided.iter().copied());
            }
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::as_of_hot_read();
            let Some(cold_rows) =
                self.collect_cold_rows(None, decided, generation, Some(point), &cut, deadline)?
            else {
                return Ok(None);
            };
            self.check_cold()?;
            // A compaction that ran during the read moves no seal generation;
            // it raised the mark before its rewrite was visible
            self.hot.check_history(point)?;
            // Newest volume first: a row id answers once
            let mut seen = KeySet::default();
            let mut rows = RowVec::with_capacity(hot_rows.len() + cold_rows.len());
            for (row_id, row) in cold_rows {
                if seen.insert(row_id) {
                    rows.push((row_id, row));
                }
            }
            for entry in hot_rows {
                rows.push(entry);
            }
            Ok(Some(rows))
        })
    }

    // =========================================================================
    // Zone maps — delegate to hot buffer
    // =========================================================================

    fn set_zone_maps(&self, zone_maps: crate::storage::mvcc::zonemap::TableZoneMap) {
        self.hot.set_zone_maps(zone_maps)
    }

    fn get_zone_maps(&self) -> Option<Arc<crate::storage::mvcc::zonemap::TableZoneMap>> {
        self.hot.get_zone_maps()
    }

    // =========================================================================
    // Deferred aggregation
    // =========================================================================

    fn compute_grouped_aggregates(
        &self,
        keys: &[GroupBy],
        aggregates: &[AggregateCall],
        filter: Option<&dyn Expression>,
        deadline: Deadline,
    ) -> Result<Option<GroupedAggregates>> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("seg.compute_grouped_aggregates");
        // Only a conjunction of comparisons, with a value or of two columns,
        // and of computed conditions runs on the raw arrays
        let (comparisons, column_pairs, conditions) = match filter {
            Some(filter) => match crate::storage::expression::conjunctive_parts(filter) {
                Some((comparisons, pairs, conditions))
                    if !(comparisons.is_empty() && pairs.is_empty() && conditions.is_empty()) =>
                {
                    (comparisons, pairs, conditions)
                }
                _ => return Ok(None),
            },
            None => (Vec::new(), Vec::new(), Vec::new()),
        };

        let schema = self.hot.schema().clone();
        // Each computed condition with the table places of the columns it reads
        let mut computed: Vec<(&ComputedConditionExpr, Vec<usize>)> =
            Vec::with_capacity(conditions.len());
        for condition in conditions {
            let places = (condition.names().iter())
                .map(|name| crate::storage::expression::find_column_index(&schema, name))
                .collect::<Option<Vec<usize>>>();
            match places {
                Some(places) => computed.push((condition, places)),
                None => return Ok(None),
            }
        }
        // Two columns compared are each a number or a timestamp
        let mut pairs: Vec<(usize, crate::core::Operator, usize)> =
            Vec::with_capacity(column_pairs.len());
        for (left, op, right) in column_pairs {
            let index = |name: &str| {
                let at = *schema.column_index_map().get(&name.to_lowercase())?;
                let typed = matches!(
                    schema.columns.get(at)?.data_type,
                    DataType::Integer | DataType::Float | DataType::Timestamp
                );
                typed.then_some(at)
            };
            match (index(left), index(right)) {
                (Some(left), Some(right)) => pairs.push((left, op, right)),
                _ => return Ok(None),
            }
        }

        // --- Type-resolve predicates -----------------------------------------
        // For each comparison, resolve to (schema_col_idx, operator, typed_target).
        // If any comparison cannot be resolved to a typed target, bail out.
        enum TypedTarget {
            Int64(i64),
            Float64(f64),
            DictEq(crate::common::SmartString), // text equality via dictionary lookup
        }
        struct ResolvedPred {
            schema_col_idx: usize,
            op: crate::core::Operator,
            target: TypedTarget,
            is_timestamp: bool,
        }

        let mut preds: Vec<ResolvedPred> = Vec::with_capacity(comparisons.len());
        for (col_name, op, value) in &comparisons {
            let Some(&col_idx) = schema.column_index_map().get(&col_name.to_lowercase()) else {
                return Ok(None);
            };
            let col_type = schema.columns[col_idx].data_type;
            let target = match (col_type, value) {
                (DataType::Integer, Value::Integer(i)) => TypedTarget::Int64(*i),
                // A float on an integer column, or an integer on a float
                // column, is typed only when the other type holds it exactly
                (DataType::Integer, Value::Float(f)) => {
                    match crate::core::value::cmp_i64_f64(*f as i64, *f) {
                        Some(std::cmp::Ordering::Equal) => TypedTarget::Int64(*f as i64),
                        _ => return Ok(None),
                    }
                }
                // A bound with no stored word is left to the general path
                (DataType::Timestamp, Value::Timestamp(t)) => {
                    match crate::core::value::timestamp_code(t) {
                        Some(code) => TypedTarget::Int64(code),
                        None => return Ok(None),
                    }
                }
                (DataType::Float, Value::Float(f)) => TypedTarget::Float64(*f),
                (DataType::Float, Value::Integer(i)) => {
                    match crate::core::value::lossless_f64_from_i64(*i) {
                        Some(f) => TypedTarget::Float64(f),
                        None => return Ok(None),
                    }
                }
                (DataType::Text, Value::Text(s)) if *op == crate::core::Operator::Eq => {
                    TypedTarget::DictEq(crate::common::SmartString::from(s.as_str()))
                }
                _ => return Ok(None), // unsupported type combination
            };
            preds.push(ResolvedPred {
                schema_col_idx: col_idx,
                op: *op,
                target,
                is_timestamp: col_type == DataType::Timestamp,
            });
        }

        // The volume stats count rows a snapshot or a view may not see
        self.newest_across_seals(|generation| {
            let cut = self.read_cut();
            if !self.segment_mgr.has_segments() {
                // The rows a WHERE passes in the hot store alone are the scan's to read
                if filter.is_some() {
                    return Ok(Some(None));
                }
                let hot = self.hot.compute_grouped_aggregates(
                    keys,
                    aggregates,
                    None,
                    deadline,
                )?;
                return Ok((!self.seal_moved(generation)).then_some(hot));
            }
            // Bail out: during seal, hot+cold overlap makes aggregation unreliable
            if self.segment_mgr.seal_overlap() > 0 {
                return Ok(Some(None));
            }
            if !typed_aggregates_answer(&schema, aggregates) {
                return Ok(Some(None));
            }
            // A text group column is read by its dictionary ids, an INTEGER
            // or TIMESTAMP one by its integers, a bucket of a TIMESTAMP one
            // by its integers' buckets, a key computed from one of these by
            // its value's, computed once per value; any other is the scan's
            let group_type = |at: usize| schema.columns.get(at).map(|c| c.data_type);
            let keyed = |key: &GroupBy| match key.bucket {
                Some(_) => group_type(key.column) == Some(DataType::Timestamp),
                None => matches!(
                    group_type(key.column),
                    Some(DataType::Text | DataType::Integer | DataType::Timestamp)
                ),
            };
            let group_column = match keys {
                [] => GroupColumn::None,
                [key] if !keyed(key) => return Ok(Some(None)),
                [key] if key.program.is_some() && key.bucket.is_none() => GroupColumn::Many,
                &[GroupBy {
                    column,
                    bucket: Some(bucket),
                    ..
                }] => GroupColumn::Bucket(column, bucket),
                [GroupBy { column, .. }] => match group_type(*column) {
                    Some(DataType::Text) => GroupColumn::Text(*column),
                    _ => GroupColumn::Integer(*column),
                },
                many => match many.iter().all(keyed) {
                    true => GroupColumn::Many,
                    false => return Ok(Some(None)),
                },
            };

            // --- Hot buffer rows -------------------------------------------------
            let mut groups = match group_column {
                GroupColumn::None => GroupedAggregates::global(
                    aggregates.iter().map(|(op, _)| op.template()).collect(),
                ),
                _ => grouped_aggregates(keys, aggregates),
            };
            // The hot rows a WHERE passes are read through the indexes the
            // access rule picks for it, as the statement's scan would
            let plan = filter.and_then(|filter| self.hot.index_plan(filter));
            let access = plan.as_ref().map_or(ScanAccess::Seq, ScanAccess::Index);
            // The statement's read raises the first error of the volumes,
            // oldest first, then of the hot rows: a computed condition's
            // error leaves the statement to that read
            let hot_rows = match self.hot.collect_access_rows(access, filter, deadline) {
                Err(_) if !computed.is_empty() => return Ok(Some(None)),
                hot_rows => hot_rows?,
            };
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::hot_and_cold_reads_split();
            let mut hot_skip: KeySet<i64> =
                KeySet::with_capacity_and_hasher(hot_rows.len().max(1024), Default::default());
            // Runs the hot rows into `groups`, up to the first whose
            // expression fails; false when a bucket rejects a row's value or
            // a key's program fails on it
            fn feed_hot<C: RowCalls + ?Sized>(
                groups: &mut GroupedAggregates,
                keys: &[GroupBy],
                aggregates: &mut C,
                hot_rows: &[(i64, Row)],
                hot_skip: &mut KeySet<i64>,
            ) -> bool {
                let plain = plain_columns(keys);
                // Allocated by the first bucketed or computed row only
                let mut bucketed = Vec::new();
                let mut run = ArgumentRun::default();
                for (row_id, row) in hot_rows {
                    hot_skip.insert(*row_id);
                    let row = row.as_slice();
                    match &plain {
                        Some(columns) => aggregate_row(groups, columns, aggregates, row),
                        None => {
                            let key = (&mut bucketed, &mut run);
                            if !aggregate_bucketed_row(groups, keys, aggregates, row, key) {
                                return false;
                            }
                        }
                    }
                    if aggregates.failed(groups) {
                        break;
                    }
                }
                aggregates.finish(groups);
                true
            }
            let fed = match column_calls(aggregates) {
                Some(mut calls) => match PlainCalls::of(&calls) {
                    Some(mut plain) => {
                        feed_hot(&mut groups, keys, &mut plain, &hot_rows, &mut hot_skip)
                    }
                    None => feed_hot(&mut groups, keys, &mut calls[..], &hot_rows, &mut hot_skip),
                },
                None => {
                    let mut calls = ExpressionCalls::new(aggregates);
                    feed_hot(&mut groups, keys, &mut calls, &hot_rows, &mut hot_skip)
                }
            };
            if !fed {
                return Ok(Some(None));
            }
            // A hot row's expression failed: the volumes are not read, and
            // with a computed condition one of theirs may fail first
            if groups.has_failed() {
                return Ok(Some(computed.is_empty().then_some(groups)));
            }

            // --- Cold volumes (THE FAST PATH) ------------------------------------
            let (tombstones_arc, volumes) = self.cold_volumes(false)?;

            // Physical-predicate and physical-aggregate structs used per volume.
            struct PhysPred {
                phys_col: usize,
                op: crate::core::Operator,
                target: TypedTarget,
                dict_id: Option<u32>, // resolved dict_id for DictEq (per-volume)
                is_timestamp: bool,
            }
            // Two columns of a volume compared, by their physical places
            struct PhysPair {
                left: usize,
                op: crate::core::Operator,
                right: usize,
            }
            // A computed condition with each of its cells: a volume column, or
            // the value a column the volume does not hold reads as
            enum Cell {
                Column(usize),
                Fixed(Value),
            }
            struct PhysComputed<'e> {
                condition: &'e ComputedConditionExpr,
                cells: Vec<Cell>,
            }
            // Whether row `i` passes every computed condition, its cells read
            // into `values`; a condition's error is kept in `part` and the
            // row does not pass. Only FALSE ends the AND, as the statement's
            // does: past an UNKNOWN the conditions after it still run
            #[inline(never)]
            fn computed_pass(
                vol: &FrozenVolume,
                computed: &[PhysComputed<'_>],
                i: usize,
                values: &mut Vec<Value>,
                part: &mut GroupedAggregates,
            ) -> std::io::Result<bool> {
                let mut unknown = false;
                for each in computed {
                    values.clear();
                    for cell in &each.cells {
                        values.push(match cell {
                            Cell::Column(phys) => vol.columns.get(*phys)?.get_value(i),
                            Cell::Fixed(value) => value.clone(),
                        });
                    }
                    match each.condition.answer_cells(values.iter()) {
                        Ok(Some(true)) => {}
                        Ok(Some(false)) => return Ok(false),
                        Ok(None) => unknown = true,
                        Err(error) => {
                            part.fail(error);
                            return Ok(false);
                        }
                    }
                }
                Ok(!unknown)
            }
            // Whether row `i` passes every comparison of two columns, as
            // `sql_compare_op` answers their values
            #[inline(never)]
            fn pairs_pass(vol: &FrozenVolume, pairs: &[PhysPair], i: usize) -> std::io::Result<bool> {
                for pair in pairs {
                    let left = vol.columns.get(pair.left)?.get_value(i);
                    let right = vol.columns.get(pair.right)?.get_value(i);
                    if crate::core::predicate::sql_compare_op(&left, pair.op, &right) != Some(true) {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            // Whether row `i` of `col` passes the predicate
            #[inline(always)]
            fn pred_passes(pp: &PhysPred, col: &super::column::ColumnData, i: usize) -> bool {
                !col.is_null(i)
                    && match &pp.target {
                        TypedTarget::Int64(target) => compare_i64(col.get_i64(i), *target, pp.op),
                        TypedTarget::Float64(target) => compare_f64(col.get_f64(i), *target, pp.op),
                        TypedTarget::DictEq(_) => {
                            col.get_dict_id(i) == pp.dict_id.unwrap_or(u32::MAX)
                        }
                    }
            }
            // Build a zone-map probe Value from a TypedTarget.
            // Timestamps stored as i64 nanos must become Value::Timestamp for correct comparison.
            #[inline]
            fn zm_probe_value(target: &TypedTarget, is_timestamp: bool) -> Value {
                match target {
                    TypedTarget::Int64(v) => {
                        if is_timestamp {
                            super::writer::timestamp_value(*v)
                        } else {
                            Value::Integer(*v)
                        }
                    }
                    TypedTarget::Float64(v) => Value::Float(*v),
                    TypedTarget::DictEq(s) => Value::Text(s.clone()),
                }
            }

            // Pre-filter volumes using zone-map metadata to reduce parallel dispatch.
            // Only safe when: (1) the volume has identity column mapping (no schema
            // evolution), and (2) no timestamp predicates (i64 nanos vs Value::Timestamp
            // mismatch in zone maps). Schema-evolved volumes and timestamp predicates
            // are pruned correctly inside the per-volume closure after normalization.
            let comparisons_for_prune: Vec<_> = comparisons
                .iter()
                .copied()
                .filter(|(col_name, _, _)| {
                    schema
                        .column_index_map()
                        .get(&col_name.to_lowercase())
                        .and_then(|&idx| schema.columns.get(idx))
                        .is_none_or(|col| col.data_type != DataType::Timestamp)
                })
                .collect();
            // Whether the volume's zone maps let a row pass every predicate
            fn zones_may_pass(
                vol: &FrozenVolume,
                mapping: &super::writer::ColumnMapping,
                preds: &[ResolvedPred],
            ) -> bool {
                preds.iter().all(|pred| {
                    let Some(super::writer::ColSource::Volume(phys)) =
                        mapping.sources.get(pred.schema_col_idx)
                    else {
                        return true;
                    };
                    let Some(zm) = vol.meta.zone_maps.get(*phys) else {
                        return true;
                    };
                    let probe = zm_probe_value(&pred.target, pred.is_timestamp);
                    let nans = vol.meta.nan_count(*phys) != Some(0);
                    match pred.op {
                        crate::core::Operator::Eq => zm.may_contain_eq(&probe, nans),
                        crate::core::Operator::Gt | crate::core::Operator::Gte => {
                            zm.may_contain_gte(&probe, nans)
                        }
                        crate::core::Operator::Lt | crate::core::Operator::Lte => {
                            zm.may_contain_lte(&probe, nans)
                        }
                        _ => true,
                    }
                })
            }
            let bloom_hashes = Self::precompute_bloom_hashes(&comparisons_for_prune);
            let mut pruned_volumes = Vec::with_capacity(volumes.len());
            for volume in volumes.iter() {
                if !zones_may_pass(&volume.1.volume, &volume.1.mapping, &preds) {
                    continue;
                }
                if comparisons_for_prune.is_empty()
                    || !volume.1.mapping.is_identity
                    || !Self::prune_volume(
                        &volume.1.volume,
                        &volume.1.mapping,
                        &comparisons_for_prune,
                        &bloom_hashes,
                    )?
                    .0
                {
                    pruned_volumes.push(volume);
                }
            }
            let volumes = pruned_volumes;
            // As the general read: the hot rows read above and the pending
            // tombstones hide sealed copies, the committed tombstones the rest
            if !volumes.is_empty() {
                self.segment_mgr
                    .insert_pending_tombstones_into(self.pending(), &mut hot_skip);
            }
            if self.seal_moved(generation) {
                return Ok(None);
            }

            // --- Per-volume accumulation closure -----------------------------------
            // Extracted so both sequential and parallel paths share one implementation.
            // Returns Some(volume's run) on success, None to skip (pruned / dict miss).
            // Sets `bail` to true on schema mismatch (caller must check after collect).
            let bail = std::sync::atomic::AtomicBool::new(false);
            // A volume's expression failed: the volumes not begun are not read
            let failed = std::sync::atomic::AtomicBool::new(false);
            let hot_skip_ref = &hot_skip;
            let tombstones_ref = &tombstones_arc;
            // A side file over a key the comparisons bound names the only rows
            // the calls must look at, each read from its row group
            let walk_asks = self.side_asks(&comparisons);
            // An expression in a call: its volumes take the inputs that compute it
            let expressions = aggregates.iter().any(|(_, input)| input.column().is_none());
            // A walk answers the one group of calls that each read one column
            let walk_answers = matches!(group_column, GroupColumn::None)
                && aggregates
                    .iter()
                    .all(|(op, input)| walk_column(*op, input).is_some());
            // Each volume's run starts from this empty one
            let empty = groups.empty_like();
            // Parallel or sequential volume processing.
            // Only use rayon when total cold rows justify the scheduling overhead.
            let _total_cold_rows: usize =
                volumes.iter().map(|(_, cs)| cs.volume.meta.row_count).sum();
            #[cfg(feature = "parallel")]
            let parallel = volumes.len() >= 4 && _total_cold_rows >= 100_000;
            #[cfg(not(feature = "parallel"))]
            let parallel = false;
            // Each volume's side-file decision other than a scan, made before
            // any volume is read; a decision may read the side file's pages
            let decide = |(id, cs): &(u64, super::manifest::ColdSegment)| {
                deadline.check()?;
                Ok(match self.side_decision(cs, &walk_asks)? {
                    SideDecision::Scan => None,
                    decision => Some((*id, decision)),
                })
            };
            let decided: KeyMap<u64, SideDecision> = match (preds.is_empty(), parallel) {
                (true, _) => KeyMap::default(),
                #[cfg(feature = "parallel")]
                (false, true) => {
                    use rayon::prelude::*;
                    let decided: Vec<_> =
                        volumes.par_iter().map(|v| decide(v)).collect::<Result<_>>()?;
                    decided.into_iter().flatten().collect()
                }
                (false, _) => volumes
                    .iter()
                    .map(|v| decide(v))
                    .collect::<Result<Vec<_>>>()?
                    .into_iter()
                    .flatten()
                    .collect(),
            };
            // A volume that would walk where the walk cannot answer sends the
            // statement to the scan before any volume's rows are read
            if !walk_answers
                && decided
                    .values()
                    .any(|decision| matches!(decision, SideDecision::Walk(_)))
            {
                return Ok(Some(None));
            }

            let process_volume =|(id, cs): &(u64, super::manifest::ColdSegment)| -> Result<
                Option<GroupedAggregates>,
            > {
                    if bail.load(std::sync::atomic::Ordering::Relaxed)
                        || failed.load(std::sync::atomic::Ordering::Relaxed)
                    {
                        return Ok(None);
                    }
                    let vol = &cs.volume;
                    let mapping = &cs.mapping;
                    let walk = match decided.get(id) {
                        None | Some(SideDecision::Scan) => None,
                        Some(SideDecision::Empty) => return Ok(None),
                        Some(SideDecision::Walk(plan)) => start_walk(plan)?,
                    };

                    // Resolve predicates to physical column indices via mapping.
                    // A walk compares a text by its value, its dictionary unsearched
                    let mut phys_preds: Vec<PhysPred> = Vec::with_capacity(preds.len());
                    let mut skip_volume = false;

                    for pred in &preds {
                        if pred.schema_col_idx >= mapping.sources.len() {
                            bail.store(true, std::sync::atomic::Ordering::Relaxed);
                            return Ok(None);
                        }
                        match &mapping.sources[pred.schema_col_idx] {
                            super::writer::ColSource::Volume(phys_idx) => {
                                let dict_id = if let (TypedTarget::DictEq(s), None) =
                                    (&pred.target, &walk)
                                {
                                    match vol.get_column_dictionary(*phys_idx)? {
                                        Some(dict) => {
                                            match dict
                                                .iter()
                                                .position(|entry| entry.as_str() == s.as_str())
                                            {
                                                Some(pos) => Some(pos as u32),
                                                None => {
                                                    skip_volume = true;
                                                    break;
                                                }
                                            }
                                        }
                                        None => {
                                            bail.store(true, std::sync::atomic::Ordering::Relaxed);
                                            return Ok(None);
                                        }
                                    }
                                } else {
                                    None
                                };
                                phys_preds.push(PhysPred {
                                    phys_col: *phys_idx,
                                    op: pred.op,
                                    target: match &pred.target {
                                        TypedTarget::Int64(v) => TypedTarget::Int64(*v),
                                        TypedTarget::Float64(v) => TypedTarget::Float64(*v),
                                        TypedTarget::DictEq(s) => TypedTarget::DictEq(s.clone()),
                                    },
                                    dict_id,
                                    is_timestamp: pred.is_timestamp,
                                });
                            }
                            super::writer::ColSource::Default(val) => {
                                let passes = match (&pred.target, val) {
                                    (TypedTarget::Int64(target), Value::Integer(def)) => {
                                        compare_i64(*def, *target, pred.op)
                                    }
                                    (TypedTarget::Int64(target), Value::Timestamp(t)) => {
                                        let def_nanos =
                                            crate::core::value::timestamp_code(t).unwrap_or(0);
                                        compare_i64(def_nanos, *target, pred.op)
                                    }
                                    (TypedTarget::Float64(target), Value::Float(def)) => {
                                        compare_f64(*def, *target, pred.op)
                                    }
                                    (TypedTarget::Float64(target), Value::Integer(def)) => {
                                        let ord =
                                            crate::core::value::total_cmp_i64_f64(*def, *target);
                                        compare_i64(ord as i64, 0, pred.op)
                                    }
                                    (TypedTarget::DictEq(s), Value::Text(def)) => {
                                        s.as_str() == def.as_str()
                                    }
                                    _ => false,
                                };
                                if !passes {
                                    skip_volume = true;
                                    break;
                                }
                            }
                        }
                    }
                    if skip_volume {
                        return Ok(None);
                    }
                    let mut phys_pairs: Vec<PhysPair> = Vec::with_capacity(pairs.len());
                    for &(left, op, right) in &pairs {
                        use super::writer::ColSource::Volume;
                        match (mapping.sources.get(left), mapping.sources.get(right)) {
                            (Some(Volume(left)), Some(Volume(right))) => {
                                phys_pairs.push(PhysPair {
                                    left: *left,
                                    op,
                                    right: *right,
                                })
                            }
                            // A column the volume does not hold is the scan's to read
                            _ => {
                                bail.store(true, std::sync::atomic::Ordering::Relaxed);
                                return Ok(None);
                            }
                        }
                    }
                    let mut phys_computed: Vec<PhysComputed<'_>> = Vec::with_capacity(computed.len());
                    for (condition, places) in &computed {
                        let mut cells = Vec::with_capacity(places.len());
                        for &place in places {
                            use super::writer::ColSource::{Default, Volume};
                            cells.push(match mapping.sources.get(place) {
                                Some(Volume(phys)) => Cell::Column(*phys),
                                Some(Default(value)) => Cell::Fixed(value.clone()),
                                None => {
                                    bail.store(true, std::sync::atomic::Ordering::Relaxed);
                                    return Ok(None);
                                }
                            });
                        }
                        phys_computed.push(PhysComputed { condition, cells });
                    }

                    // Row-group skip decisions
                    let row_group_skips: Vec<bool> = if !vol.meta.row_groups.is_empty() {
                        vol.meta
                            .row_groups
                            .iter()
                            .map(|rg| {
                                for pp in &phys_preds {
                                    if pp.phys_col >= rg.zone_maps.len() {
                                        continue;
                                    }
                                    let zm = &rg.zone_maps[pp.phys_col];
                                    let val_for_zm = zm_probe_value(&pp.target, pp.is_timestamp);
                                    let nans = vol.meta.nan_count(pp.phys_col) != Some(0);
                                    let dominated = match pp.op {
                                        crate::core::Operator::Eq => {
                                            !zm.may_contain_eq(&val_for_zm, nans)
                                        }
                                        crate::core::Operator::Gt | crate::core::Operator::Gte => {
                                            !zm.may_contain_gte(&val_for_zm, nans)
                                        }
                                        crate::core::Operator::Lt | crate::core::Operator::Lte => {
                                            !zm.may_contain_lte(&val_for_zm, nans)
                                        }
                                        _ => false,
                                    };
                                    if dominated {
                                        return true;
                                    }
                                }
                                false
                            })
                            .collect()
                    } else {
                        Vec::new()
                    };

                    // `scan` with the inputs the calls need: an expression
                    // takes inputs of its own, so the column calls' loop keeps
                    // the plain ones
                    #[allow(clippy::type_complexity)]
                    // What a volume's rows are tested by: its predicates, the
                    // row groups they skip and the rows shown
                    type VolumeRows<'r, 'e> = (
                        &'r [PhysPred],
                        &'r [PhysPair],
                        &'r [PhysComputed<'e>],
                        &'r [bool],
                        &'r ShownRows,
                        Deadline,
                    );
                    fn scan_as<'v, K: GroupOf>(
                        expressions: bool,
                        calls: (&'v FrozenVolume, &super::writer::ColumnMapping, &[AggregateCall]),
                        rows: VolumeRows<'_, '_>,
                        key: K,
                        part: &mut GroupedAggregates,
                    ) -> Result<bool> {
                        match expressions {
                            true => scan::<K, RichInputs<'v>>(calls, rows, key, part),
                            false => scan::<K, Vec<ColdInput<'v>>>(calls, rows, key, part),
                        }
                    }
                    // Feeds each shown row that passes to the calls of its
                    // group, built once per kind of key; false when the
                    // volume lacks a call's column and the statement reads the rows
                    fn scan<'v, K: GroupOf, In: VolumeInputs<'v>>(
                        (vol, mapping, aggregates): (
                            &'v FrozenVolume,
                            &super::writer::ColumnMapping,
                            &[AggregateCall],
                        ),
                        (preds, pairs, computed, skips, shown, deadline): VolumeRows<'_, '_>,
                        key: K,
                        part: &mut GroupedAggregates,
                    ) -> Result<bool> {
                        let row_count = vol.meta.row_count;
                        let rg_size = vol.meta.group_rows;
                        // The calls' inputs are resolved at the first row that passes
                        let mut state: (K, Option<In>) = (key, None);
                        let mut candidates: Vec<usize> = Vec::new();
                        for gi in 0..row_count.div_ceil(rg_size) {
                            if skips.get(gi) == Some(&true) {
                                continue;
                            }
                            let g_start = gi * rg_size;
                            let g_end = ((gi + 1) * rg_size).min(row_count);
                            deadline.charge(DeadlineSite::StorageAggregate, g_end - g_start)?;

                            // Dictionary equalities are answered for the whole group in
                            // one pass over the raw ids; the other predicates run per
                            // surviving row
                            let dict_preds: smallvec::SmallVec<[super::column::DictFilter<'_>; 4]> =
                                preds
                                    .iter()
                                    .filter(|pp| matches!(pp.target, TypedTarget::DictEq(_)))
                                    .map(|pp| {
                                        Ok((
                                            vol.columns.get(pp.phys_col)?,
                                            g_start,
                                            pp.dict_id.unwrap_or(u32::MAX),
                                        ))
                                    })
                                    .collect::<std::io::Result<_>>()?;
                            candidates.clear();
                            let prefiltered = !dict_preds.is_empty()
                                && super::column::ColumnData::dict_matching_offsets(
                                    &dict_preds,
                                    g_end - g_start,
                                    &mut candidates,
                                )
                                .is_some();
                            let calls = (vol, mapping, aggregates);
                            let rows = (preds, pairs, prefiltered, shown);
                            let fed = match prefiltered {
                                true => feed(
                                    candidates.iter().map(|&at| g_start + at),
                                    calls,
                                    (rows, computed),
                                    state,
                                    part,
                                )?,
                                false => feed(g_start..g_end, calls, (rows, computed), state, part)?,
                            };
                            let Some(mut fed) = fed else {
                                return Ok(false);
                            };
                            if fed.0.failed() {
                                return Ok(false);
                            }
                            // A row's expression failed: the statement fails with it
                            if let Some(error) = fed.1.as_mut().and_then(In::take_error) {
                                part.fail(error);
                                return Ok(true);
                            }
                            if part.has_failed() {
                                return Ok(true);
                            }
                            state = fed;
                        }
                        Ok(true)
                    }
                    // The rows of one row group, out of line and with the key
                    // and the inputs its own, so the loop keeps them in
                    // registers; they come back for the next row group
                    #[inline(never)]
                    #[allow(clippy::type_complexity)]
                    fn feed<'v, K: GroupOf, In: VolumeInputs<'v>>(
                        positions: impl Iterator<Item = usize>,
                        (vol, mapping, aggregates): (
                            &'v FrozenVolume,
                            &super::writer::ColumnMapping,
                            &[AggregateCall],
                        ),
                        ((preds, pairs, prefiltered, shown), computed): (
                            (&[PhysPred], &[PhysPair], bool, &ShownRows),
                            &[PhysComputed<'_>],
                        ),
                        (mut key, inputs): (K, Option<In>),
                        part: &mut GroupedAggregates,
                    ) -> Result<Option<(K, Option<In>)>> {
                        // Whether row `i` is shown and passes every predicate
                        #[inline(always)]
                        fn passes(
                            vol: &FrozenVolume,
                            (preds, pairs, prefiltered, shown): (&[PhysPred], &[PhysPair], bool, &ShownRows),
                            i: usize,
                        ) -> std::io::Result<bool> {
                            if !shown.has(i) {
                                return Ok(false);
                            }
                            for pp in preds {
                                if prefiltered && matches!(pp.target, TypedTarget::DictEq(_)) {
                                    continue;
                                }
                                if !pred_passes(pp, vol.columns.get(pp.phys_col)?, i) {
                                    return Ok(false);
                                }
                            }
                            Ok(pairs.is_empty() || pairs_pass(vol, pairs, i)?)
                        }
                        let rows = (preds, pairs, prefiltered, shown);
                        // The cells of the computed conditions at one row
                        let mut values = Vec::new();
                        let mut positions = positions;
                        let mut inputs = match inputs {
                            Some(inputs) => inputs,
                            None => loop {
                                let Some(i) = positions.next() else {
                                    return Ok(Some((key, None)));
                                };
                                if !passes(vol, rows, i)? {
                                    continue;
                                }
                                if !computed_pass(vol, computed, i, &mut values, part)? {
                                    if part.has_failed() {
                                        return Ok(Some((key, None)));
                                    }
                                    continue;
                                }
                                let Some(mut inputs) = In::resolve(vol, mapping, aggregates)? else {
                                    return Ok(None);
                                };
                                match key.group(part, i) {
                                    Some(group) => inputs.feed_in(part, group, i),
                                    None if key.failed() => {
                                        inputs.finish(part);
                                        return Ok(Some((key, Some(inputs))));
                                    }
                                    None => {}
                                }
                                break inputs;
                            },
                        };
                        // A new key past the group cap drops its row; a
                        // failed row ends the rows before another group is
                        // made, and a failed key the volume's rows
                        if preds.is_empty() && pairs.is_empty() && computed.is_empty() {
                            for i in positions.filter(|&i| shown.has(i)) {
                                if inputs.stopped() {
                                    break;
                                }
                                match key.group(part, i) {
                                    Some(group) => inputs.feed_in(part, group, i),
                                    None if key.failed() => break,
                                    None => {}
                                }
                            }
                        } else if computed.is_empty() {
                            for i in positions {
                                if inputs.stopped() {
                                    break;
                                }
                                if !passes(vol, rows, i)? {
                                    continue;
                                }
                                match key.group(part, i) {
                                    Some(group) => inputs.feed_in(part, group, i),
                                    None if key.failed() => break,
                                    None => {}
                                }
                            }
                        } else {
                            for i in positions {
                                if inputs.stopped() || part.has_failed() {
                                    break;
                                }
                                if !passes(vol, rows, i)?
                                    || !computed_pass(vol, computed, i, &mut values, part)?
                                {
                                    continue;
                                }
                                match key.group(part, i) {
                                    Some(group) => inputs.feed_in(part, group, i),
                                    None if key.failed() => break,
                                    None => {}
                                }
                            }
                        }
                        inputs.finish(part);
                        Ok(Some((key, Some(inputs))))
                    }
                    // The side file names the candidates; each passes every
                    // predicate, read from its row group, before the calls
                    // read it there. Out of line, so the scan below is built without it
                    #[inline(never)]
                    #[allow(clippy::too_many_arguments)]
                    fn walk_candidates<'v>(
                        table: &SegmentedTable,
                        cs: &'v super::manifest::ColdSegment,
                        (preds, pairs, computed): (&[PhysPred], &[PhysPair], &[PhysComputed<'_>]),
                        walk: &mut super::secondary::SideWalk,
                        (tombstones, hot_skip, cut, deadline): (
                            &KeyMap<i64, u64>,
                            &KeySet<i64>,
                            &CommitCut,
                            Deadline,
                        ),
                        (mapping, aggregates, bail): (
                            &super::writer::ColumnMapping,
                            &[AggregateCall],
                            &std::sync::atomic::AtomicBool,
                        ),
                        part: &mut GroupedAggregates,
                    ) -> Result<bool> {
                        type Held = Option<(usize, Arc<super::column::ColumnData>)>;
                        // Column `col` at row `i`: decoded whole, or its row group, kept in `held`
                        fn at<'h>(
                            vol: &'h FrozenVolume,
                            held: &'h mut Held,
                            col: usize,
                            i: usize,
                            shift: u32,
                        ) -> Result<(&'h super::column::ColumnData, usize)> {
                            if let Some(column) = vol.columns.resident(col) {
                                return Ok((column, i));
                            }
                            let group = i >> shift;
                            if held.as_ref().is_none_or(|(at, _)| *at != group) {
                                let store = vol.columns.compressed_store().ok_or_else(|| {
                                    crate::core::Error::internal("column data is not loaded")
                                })?;
                                *held = Some((group, store.group_column(col, group)?));
                            }
                            match held {
                                Some((_, column)) => Ok((column, i - (group << shift))),
                                None => Err(crate::core::Error::internal("no row group held")),
                            }
                        }
                        let vol: &'v FrozenVolume = &cs.volume;
                        let row_ids = vol.row_ids()?;
                        let shift = vol.meta.group_shift();
                        // A call fixed for every row, or the volume column it reads
                        enum Call<'v> {
                            Fixed(ColdInput<'v>),
                            Column(usize, Held),
                        }
                        let mut held: Vec<Held> = vec![None; preds.len()];
                        let mut pair_held: Vec<(Held, Held)> = vec![(None, None); pairs.len()];
                        let mut computed_held: Vec<Vec<Held>> =
                            computed.iter().map(|each| vec![None; each.cells.len()]).collect();
                        let mut values = Vec::new();
                        let mut calls: Option<(usize, Vec<Call<'v>>)> = None;
                        while let Some(i) = walk.next_position().map_err(side_error)? {
                            deadline.charge(DeadlineSite::StorageAggregate, 1)?;
                            if !table.shows_cold_row(cs, i, row_ids.at(i), tombstones, hot_skip, cut) {
                                continue;
                            }
                            let mut all_pass = true;
                            for (pp, held) in preds.iter().zip(held.iter_mut()) {
                                let (column, local) = at(vol, held, pp.phys_col, i, shift)?;
                                // A text left unsearched in the dictionary compares by value
                                let passes = match (&pp.target, pp.dict_id) {
                                    (TypedTarget::DictEq(text), None) => {
                                        !column.is_null(local)
                                            && column.get_str(local) == text.as_str()
                                    }
                                    _ => pred_passes(pp, column, local),
                                };
                                if !passes {
                                    all_pass = false;
                                    break;
                                }
                            }
                            // Two columns compared, each read from its row group
                            for (pair, (left_held, right_held)) in pairs.iter().zip(pair_held.iter_mut()) {
                                if !all_pass {
                                    break;
                                }
                                let (left, local) = at(vol, left_held, pair.left, i, shift)?;
                                let left = left.get_value(local);
                                let (right, local) = at(vol, right_held, pair.right, i, shift)?;
                                let right = right.get_value(local);
                                all_pass = crate::core::predicate::sql_compare_op(&left, pair.op, &right)
                                    == Some(true);
                            }
                            // A computed condition, its cells read from their row
                            // groups; past an UNKNOWN the conditions after it run
                            let mut unknown = false;
                            for (each, held) in computed.iter().zip(computed_held.iter_mut()) {
                                if !all_pass {
                                    break;
                                }
                                values.clear();
                                for (cell, held) in each.cells.iter().zip(held.iter_mut()) {
                                    values.push(match cell {
                                        Cell::Column(phys) => {
                                            let (column, local) = at(vol, held, *phys, i, shift)?;
                                            column.get_value(local)
                                        }
                                        Cell::Fixed(value) => value.clone(),
                                    });
                                }
                                match each.condition.answer_cells(values.iter()) {
                                    Ok(None) => unknown = true,
                                    Ok(answer) => all_pass = answer == Some(true),
                                    Err(error) => {
                                        part.fail(error);
                                        return Ok(true);
                                    }
                                }
                            }
                            if !all_pass || unknown {
                                continue;
                            }
                            if calls.is_none() {
                                let mut resolved = Vec::with_capacity(aggregates.len());
                                for (op, input) in aggregates {
                                    let op = *op;
                                    let Some(col_idx) = walk_column(op, input) else {
                                        bail.store(true, std::sync::atomic::Ordering::Relaxed);
                                        return Ok(false);
                                    };
                                    resolved.push(match (op, mapping.sources.get(col_idx)) {
                                        (AggregateOp::CountStar, _) => Call::Fixed(ColdInput::Star),
                                        (_, Some(super::writer::ColSource::Volume(phys))) => {
                                            Call::Column(*phys, None)
                                        }
                                        (_, Some(super::writer::ColSource::Default(value))) => {
                                            Call::Fixed(ColdInput::Default(value.clone()))
                                        }
                                        (_, None) => {
                                            bail.store(true, std::sync::atomic::Ordering::Relaxed);
                                            return Ok(false);
                                        }
                                    });
                                }
                                let Some(group) = part.group(&[] as &[Value]) else {
                                    return Ok(false);
                                };
                                calls = Some((group, resolved));
                            }
                            let Some((group, calls)) = calls.as_mut() else {
                                continue;
                            };
                            let runs = part.aggregates(*group);
                            for (k, call) in calls.iter_mut().enumerate() {
                                let run = &mut runs[k..=k];
                                match call {
                                    Call::Fixed(input) => {
                                        accumulate_columnar(run, std::slice::from_ref(input), 0)
                                    }
                                    Call::Column(column, held) => {
                                        let (data, local) = at(vol, held, *column, i, shift)?;
                                        let input = ColdInput::of(aggregates[k].0, data);
                                        accumulate_columnar(run, std::slice::from_ref(&input), local);
                                    }
                                }
                            }
                        }
                        Ok(true)
                    }
                    let mut part = empty.empty_like();
                    if let Some(mut walk) = walk {
                        let view = (&**tombstones_ref, hot_skip_ref, &cut, deadline);
                        let calls = (mapping, aggregates, &bail);
                        let walked = walk_candidates(
                            self,
                            cs,
                            (&phys_preds, &phys_pairs, &phys_computed),
                            &mut walk,
                            view,
                            calls,
                            &mut part,
                        )?;
                        if part.has_failed() {
                            failed.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                        return Ok(walked.then_some(part));
                    }

                    let shown = ShownRows(self.shown_rows(
                        cs,
                        tombstones_ref,
                        hot_skip_ref,
                        &cut,
                        deadline,
                    )?);
                    // A volume that shows no row is left with its columns
                    // unread, its rows still charged a row group at a time
                    let rows_shown = |bits: &[u64]| shown_count(bits, vol.meta.row_count);
                    if shown.0.as_deref().is_some_and(|bits| rows_shown(bits) == 0) {
                        for rows in row_groups(0..vol.meta.row_count) {
                            deadline.charge(DeadlineSite::StorageAggregate, rows.len())?;
                        }
                        return Ok(None);
                    }
                    let calls = (&**vol, mapping, aggregates);
                    let rows = (
                        &phys_preds[..],
                        &phys_pairs[..],
                        &phys_computed[..],
                        &row_group_skips[..],
                        &shown,
                        deadline,
                    );
                    // Each row's group: the one group, a value the volume holds
                    // for every row, or the volume's group column read whole
                    let answered = match group_column {
                        GroupColumn::None => scan_as(expressions, calls, rows, FixedGroup(None, None), &mut part)?,
                        GroupColumn::Text(at) | GroupColumn::Integer(at) => {
                            match mapping.sources.get(at) {
                                Some(super::writer::ColSource::Volume(phys)) => {
                                    match (group_column, vol.columns.get(*phys)?) {
                                        (
                                            GroupColumn::Text(_),
                                            super::column::ColumnData::Dictionary {
                                                ids,
                                                dictionary,
                                                nulls,
                                            },
                                        ) => {
                                            let key = TextGroups {
                                                ids,
                                                dictionary,
                                                nulls,
                                                known: vec![u32::MAX; dictionary.len() + 1],
                                            };
                                            scan_as(expressions, calls, rows, key, &mut part)?
                                        }
                                        (GroupColumn::Integer(_), column) => {
                                            let key = IntegerGroups {
                                                column,
                                                known: KeyMap::default(),
                                                null: None,
                                            };
                                            scan_as(expressions, calls, rows, key, &mut part)?
                                        }
                                        _ => false,
                                    }
                                }
                                Some(super::writer::ColSource::Default(value)) => {
                                    scan_as(expressions, calls, rows, FixedGroup(Some(value), None), &mut part)?
                                }
                                None => false,
                            }
                        }
                        GroupColumn::Bucket(at, bucket) => match mapping.sources.get(at) {
                            // A bucket is cut on nanoseconds, which a far word
                            // is not: each value is read as its time
                            Some(super::writer::ColSource::Volume(phys))
                                if !vol.meta.words_are_nanos(*phys) =>
                            {
                                match ManyGroups::of(vol, mapping, &schema, keys)? {
                                    Some(key) => scan_as(expressions, calls, rows, key, &mut part)?,
                                    None => false,
                                }
                            }
                            Some(super::writer::ColSource::Volume(phys)) => {
                                let key = BucketGroups::new(vol.columns.get(*phys)?, bucket);
                                scan_as(expressions, calls, rows, key, &mut part)?
                            }
                            Some(super::writer::ColSource::Default(value)) => {
                                match GroupBy::bucketed(bucket, value) {
                                    Some(value) => {
                                        let key = FixedGroup(Some(&value), None);
                                        scan_as(expressions, calls, rows, key, &mut part)?
                                    }
                                    None => false,
                                }
                            }
                            None => false,
                        },
                        GroupColumn::Many => {
                            match ManyGroups::of(vol, mapping, &schema, keys)? {
                                Some(key) => scan_as(expressions, calls, rows, key, &mut part)?,
                                None => false,
                            }
                        }
                    };
                    if !answered {
                        bail.store(true, std::sync::atomic::Ordering::Relaxed);
                        return Ok(None);
                    }
                    if part.has_failed() {
                        failed.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                    Ok(Some(part))
                };

            // The volumes' runs merge in volume order into the hot rows' run;
            // a FLOAT sum that could pass the range on the way reads the rows
            let merge_in = |groups: &mut GroupedAggregates, part| match part {
                Some(part) if !groups.merges_in_order(&part) => false,
                Some(part) => {
                    groups.merge(part);
                    true
                }
                None => true,
            };
            if parallel {
                #[cfg(feature = "parallel")]
                {
                    use rayon::prelude::*;
                    let parts: Vec<Option<GroupedAggregates>> = volumes
                        .par_iter()
                        .map(|v| process_volume(v))
                        .collect::<Result<_>>()?;
                    if bail.load(std::sync::atomic::Ordering::Relaxed) {
                        return Ok(Some(None));
                    }
                    for part in parts {
                        if !merge_in(&mut groups, part) {
                            return Ok(Some(None));
                        }
                    }
                }
            } else {
                // A serial read merges each volume's run as it is read
                for volume in volumes.iter() {
                    let part = process_volume(volume)?;
                    if bail.load(std::sync::atomic::Ordering::Relaxed)
                        || !merge_in(&mut groups, part)
                    {
                        return Ok(Some(None));
                    }
                }
            }
            // The volumes' first error need not be the oldest volume's
            if failed.load(std::sync::atomic::Ordering::Relaxed) && !computed.is_empty() {
                return Ok(Some(None));
            }
            self.check_cold()?;
            // A run whose last charge read no clock is checked once more
            deadline.check()?;
            Ok(Some(Some(groups)))
        })
    }
}

/// The group column of an aggregation the volumes answer, by its place in
/// the table: text read by its dictionary ids, INTEGER or TIMESTAMP by its
/// integers, a TIMESTAMP's bucket by its integers' buckets; none for the one
/// group of an aggregation without GROUP BY, `Many` for several keys, read
/// together as one
#[derive(Clone, Copy)]
enum GroupColumn {
    None,
    Text(usize),
    Integer(usize),
    Bucket(usize, crate::functions::scalar::TimeBucket),
    Many,
}

/// How one volume's rows find their group, each key's group cached once found
trait GroupOf {
    /// The group of row `i` in `part`; None for a new key past its group cap
    fn group(&mut self, part: &mut GroupedAggregates, i: usize) -> Option<usize>;

    /// Whether a computed key failed on a row, which the statement's own
    /// path reads to raise its error
    fn failed(&self) -> bool {
        false
    }
}

/// The one group, of no key or of a value the volume holds for every row
struct FixedGroup<'v>(Option<&'v Value>, Option<usize>);

impl GroupOf for FixedGroup<'_> {
    #[inline(always)]
    fn group(&mut self, part: &mut GroupedAggregates, _: usize) -> Option<usize> {
        if self.1.is_none() {
            self.1 = part.group(self.0.map_or(&[] as &[Value], std::slice::from_ref));
        }
        self.1
    }
}

/// A text group column, read by its dictionary ids
struct TextGroups<'v> {
    ids: &'v [u32],
    dictionary: &'v [crate::common::SmartString],
    nulls: &'v [bool],
    /// Each entry's group, NULL's last, `u32::MAX` while it has none
    known: Vec<u32>,
}

impl GroupOf for TextGroups<'_> {
    #[inline(always)]
    fn group(&mut self, part: &mut GroupedAggregates, i: usize) -> Option<usize> {
        let slot = match self.nulls[i] {
            true => self.dictionary.len(),
            false => self.ids[i] as usize,
        };
        if self.known[slot] == u32::MAX {
            let key = match self.dictionary.get(slot) {
                Some(text) => Value::Text(text.clone()),
                None => Value::Null(DataType::Text),
            };
            self.known[slot] = part.group(std::slice::from_ref(&key))? as u32;
        }
        Some(self.known[slot] as usize)
    }
}

/// An INTEGER or TIMESTAMP group column, read by its integers
struct IntegerGroups<'v> {
    column: &'v super::column::ColumnData,
    known: KeyMap<i64, u32>,
    null: Option<u32>,
}

impl GroupOf for IntegerGroups<'_> {
    #[inline(always)]
    fn group(&mut self, part: &mut GroupedAggregates, i: usize) -> Option<usize> {
        let is_null = self.column.is_null(i);
        let found = match is_null {
            true => self.null,
            false => self.known.get(&self.column.get_i64(i)).copied(),
        };
        if let Some(group) = found {
            return Some(group as usize);
        }
        let key = self.column.get_value(i);
        let group = part.group(std::slice::from_ref(&key))? as u32;
        match is_null {
            true => self.null = Some(group),
            false => {
                self.known.insert(self.column.get_i64(i), group);
            }
        }
        Some(group as usize)
    }
}

/// A TIMESTAMP column's buckets as runs of nanoseconds, each found once and
/// held with its id; the last run is checked first, and a row inside it
/// finds its id with no truncation
struct BucketSpans {
    bucket: crate::functions::scalar::TimeBucket,
    /// The last run's first and last nanosecond and its id; empty at first
    last: (i64, i64, u32),
    spans: KeyMap<chrono::DateTime<chrono::Utc>, (i64, i64, u32)>,
}

impl BucketSpans {
    fn new(bucket: crate::functions::scalar::TimeBucket) -> Self {
        Self {
            bucket,
            last: (1, 0, 0),
            spans: KeyMap::default(),
        }
    }

    /// The id of the bucket of `at`; a new bucket takes the id `new_id`
    /// gives its start and the count of buckets held, None for none
    #[inline(always)]
    fn id(
        &mut self,
        at: i64,
        new_id: impl FnOnce(chrono::DateTime<chrono::Utc>, usize) -> Option<u32>,
    ) -> Option<u32> {
        let (lo, hi, id) = self.last;
        match lo <= at && at <= hi {
            true => Some(id),
            false => self.find(at, new_id),
        }
    }

    /// `id` for a timestamp outside the last run
    #[cold]
    #[inline(never)]
    fn find(
        &mut self,
        at: i64,
        new_id: impl FnOnce(chrono::DateTime<chrono::Utc>, usize) -> Option<u32>,
    ) -> Option<u32> {
        let start = self.bucket.truncate_nanos(at);
        let span = match self.spans.get(&start) {
            Some(&span) => span,
            None => {
                let (lo, hi) = self.bucket.span_nanos(at);
                let span = (lo, hi, new_id(start, self.spans.len())?);
                self.spans.insert(start, span);
                span
            }
        };
        self.last = span;
        Some(span.2)
    }
}

/// A TIMESTAMP group column's buckets, each bucket's group held by its run
struct BucketGroups<'v> {
    column: &'v super::column::ColumnData,
    spans: BucketSpans,
    null: Option<u32>,
}

impl<'v> BucketGroups<'v> {
    fn new(
        column: &'v super::column::ColumnData,
        bucket: crate::functions::scalar::TimeBucket,
    ) -> Self {
        Self {
            column,
            spans: BucketSpans::new(bucket),
            null: None,
        }
    }
}

impl GroupOf for BucketGroups<'_> {
    #[inline(always)]
    fn group(&mut self, part: &mut GroupedAggregates, i: usize) -> Option<usize> {
        if self.column.is_null(i) {
            if self.null.is_none() {
                let key = Value::null_unknown();
                self.null = Some(part.group(std::slice::from_ref(&key))? as u32);
            }
            return self.null.map(|group| group as usize);
        }
        let group = self.spans.id(self.column.get_i64(i), |start, _| {
            let key = Value::Timestamp(start);
            part.group(std::slice::from_ref(&key))
                .map(|group| group as u32)
        })?;
        Some(group as usize)
    }
}

/// Mixed-radix keys up to this many are held in an array, larger ones in a map
const DENSE_KEYS: u64 = 1 << 16;

/// One of several group columns, each row read as a slot below its radix
enum KeySlots<'v> {
    /// Dictionary ids, NULL's slot last
    Text {
        ids: &'v [u32],
        dictionary: &'v [crate::common::SmartString],
        nulls: &'v [bool],
    },
    /// Integers, slots handed out as values first come, NULL's slot 0
    Integer {
        column: &'v super::column::ColumnData,
        slots: KeyMap<i64, u32>,
    },
    /// A TIMESTAMP column's buckets, slots handed out as buckets first come,
    /// NULL's slot 0
    Bucket {
        column: &'v super::column::ColumnData,
        spans: BucketSpans,
    },
    /// A value the volume holds for every row, bucketed when its key is
    Fixed(Value),
}

impl KeySlots<'_> {
    #[inline(always)]
    fn slot(&mut self, i: usize) -> u64 {
        match self {
            Self::Text {
                ids,
                dictionary,
                nulls,
            } => match nulls[i] {
                true => dictionary.len() as u64,
                false => ids[i] as u64,
            },
            Self::Integer { column, slots } => match column.is_null(i) {
                true => 0,
                false => {
                    let next = slots.len() as u32 + 1;
                    *slots.entry(column.get_i64(i)).or_insert(next) as u64
                }
            },
            Self::Bucket { column, spans } => match column.is_null(i) {
                true => 0,
                // A slot is always handed out, so the id is never None
                false => spans
                    .id(column.get_i64(i), |_, held| Some(held as u32 + 1))
                    .map_or(0, u64::from),
            },
            Self::Fixed(_) => 0,
        }
    }

    /// The value of row `i`, for its group's key
    fn value(&self, i: usize) -> Value {
        match self {
            Self::Text {
                ids,
                dictionary,
                nulls,
            } => match nulls[i] {
                true => Value::Null(DataType::Text),
                false => Value::Text(dictionary[ids[i] as usize].clone()),
            },
            Self::Integer { column, .. } => column.get_value(i),
            Self::Bucket { column, spans } => match column.is_null(i) {
                true => Value::null_unknown(),
                false => Value::Timestamp(spans.bucket.truncate_nanos(column.get_i64(i))),
            },
            Self::Fixed(value) => value.clone(),
        }
    }
}

/// Several group columns, each row's slots read as one mixed-radix key;
/// a key's group is held in an array for a small key space, else a map
struct ManyGroups<'v> {
    columns: smallvec::SmallVec<[(KeySlots<'v>, u64); 4]>,
    /// The computed keys, each by its place in `columns`, with the run of
    /// their programs, and whether one failed, which declines the volume
    computed: smallvec::SmallVec<[(usize, &'v GroupBy); 1]>,
    run: ArgumentRun,
    failed: bool,
    /// The groups made, whether each row's key is computed, not held, and
    /// then the last row's key and group
    made: usize,
    per_row: bool,
    last: Option<(smallvec::SmallVec<[Value; 4]>, usize)>,
    /// Each key's group, `u32::MAX` while it has none; empty when sparse
    dense: Vec<u32>,
    sparse: KeyMap<u64, u32>,
}

impl<'v> ManyGroups<'v> {
    /// The key of `group_by` in `vol`; None when a column is missing, a text
    /// one is not a dictionary, a bucket rejects a value the volume holds
    /// for every row, or the key space passes `u64`
    fn of(
        vol: &'v FrozenVolume,
        mapping: &'v super::writer::ColumnMapping,
        schema: &crate::core::Schema,
        group_by: &'v [GroupBy],
    ) -> std::io::Result<Option<Self>> {
        use super::writer::ColSource;
        // Each column's radix from the volume's metadata, before a column
        // is read: a key space past `u64` declines with nothing decoded
        let mut radices = smallvec::SmallVec::<[u64; 4]>::new();
        let mut keys: u64 = 1;
        for &GroupBy { column: at, .. } in group_by {
            let radix = match (mapping.sources.get(at), schema.columns[at].data_type) {
                (Some(ColSource::Default(_)), _) => 1,
                (Some(ColSource::Volume(phys)), DataType::Text) => {
                    match vol.columns.get_column_dictionary(*phys)? {
                        Some(dictionary) => dictionary.len() as u64 + 1,
                        None => return Ok(None),
                    }
                }
                (Some(ColSource::Volume(_)), _) => vol.meta.row_count as u64 + 1,
                (None, _) => return Ok(None),
            };
            let Some(more) = keys.checked_mul(radix) else {
                return Ok(None);
            };
            radices.push(radix);
            keys = more;
        }
        let mut columns = smallvec::SmallVec::new();
        let mut stride: u64 = 1;
        let mut computed = smallvec::SmallVec::new();
        for (key, radix) in group_by.iter().zip(radices) {
            let (at, bucket) = (key.column, key.bucket);
            // A bucket of words that are no nanoseconds is computed from the
            // time each value reads as, where the statement gave the bucket
            // the program a computed key has
            let far = |phys: &usize| bucket.is_some() && !vol.meta.words_are_nanos(*phys);
            let far = matches!(mapping.sources.get(at), Some(ColSource::Volume(phys)) if far(phys));
            match (&key.program, bucket) {
                (None, _) if far => return Ok(None),
                (Some(_), None) => computed.push((columns.len(), key)),
                (Some(_), Some(_)) if far => computed.push((columns.len(), key)),
                _ => {}
            }
            let slots = match (mapping.sources.get(at), bucket.filter(|_| !far)) {
                (Some(ColSource::Default(value)), None) => KeySlots::Fixed(value.clone()),
                (Some(ColSource::Default(value)), Some(bucket)) => {
                    match GroupBy::bucketed(bucket, value) {
                        Some(value) => KeySlots::Fixed(value),
                        None => return Ok(None),
                    }
                }
                (Some(ColSource::Volume(phys)), Some(bucket)) => KeySlots::Bucket {
                    column: vol.columns.get(*phys)?,
                    spans: BucketSpans::new(bucket),
                },
                (Some(ColSource::Volume(phys)), None) => {
                    match (schema.columns[at].data_type, vol.columns.get(*phys)?) {
                        (
                            DataType::Text,
                            super::column::ColumnData::Dictionary {
                                ids,
                                dictionary,
                                nulls,
                            },
                        ) => KeySlots::Text {
                            ids,
                            dictionary,
                            nulls,
                        },
                        (DataType::Text, _) => return Ok(None),
                        (_, column) => KeySlots::Integer {
                            column,
                            slots: KeyMap::default(),
                        },
                    }
                }
                (None, _) => return Ok(None),
            };
            columns.push((slots, stride));
            stride *= radix;
        }
        let dense = match keys <= DENSE_KEYS {
            true => vec![u32::MAX; keys as usize],
            false => Vec::new(),
        };
        Ok(Some(Self {
            columns,
            computed,
            run: ArgumentRun::default(),
            failed: false,
            made: 0,
            per_row: false,
            last: None,
            dense,
            sparse: KeyMap::default(),
        }))
    }

    /// `group` for a key not seen yet in this volume: a computed key's
    /// program runs here, once per value of its column, on a row that is
    /// shown and passes the WHERE
    #[cold]
    #[inline(never)]
    fn first(&mut self, part: &mut GroupedAggregates, i: usize, key: u64) -> Option<usize> {
        let group = self.keyed(part, i)?;
        match self.dense.get_mut(key as usize) {
            Some(held) => *held = group as u32,
            None => {
                self.sparse.insert(key, group as u32);
            }
        }
        // Values that each make no group of their own key each row once
        // so many are held that holding them costs more than computing
        self.made = self.made.max(group + 1);
        if !self.computed.is_empty() && self.sparse.len() >= HELD_VALUES {
            self.per_row = self.sparse.len() > 4 * self.made;
            if self.per_row {
                self.sparse = KeyMap::default();
            }
        }
        Some(group)
    }

    /// Row `i`'s key, its computed keys computed; None when one is not
    /// taken, as `GroupBy::computed` says
    fn key_values(&mut self, i: usize) -> Option<smallvec::SmallVec<[Value; 4]>> {
        let mut values: smallvec::SmallVec<[Value; 4]> = self
            .columns
            .iter()
            .map(|(slots, _)| slots.value(i))
            .collect();
        for &(at, key) in &self.computed {
            match key.key_of(&values[at], &mut self.run) {
                Some(value) => values[at] = value,
                None => {
                    self.failed = true;
                    return None;
                }
            }
        }
        Some(values)
    }

    /// The group of row `i`'s key
    fn keyed(&mut self, part: &mut GroupedAggregates, i: usize) -> Option<usize> {
        let values = self.key_values(i)?;
        part.group(values.as_slice())
    }

    /// `keyed` for a row whose key is not held: a row whose key is the
    /// last row's, as a run of rows' keys often are, takes its group
    fn keyed_row(&mut self, part: &mut GroupedAggregates, i: usize) -> Option<usize> {
        if let ([(slots, _)], &[(_, key)]) = (&self.columns[..], &self.computed[..]) {
            let Some(value) = key.key_of(&slots.value(i), &mut self.run) else {
                self.failed = true;
                return None;
            };
            if let Some((last, group)) = &self.last
                && last[0] == value
            {
                return Some(*group);
            }
            let group = part.group(std::slice::from_ref(&value))?;
            self.last = Some((smallvec::smallvec![value], group));
            return Some(group);
        }
        let values = self.key_values(i)?;
        if let Some((last, group)) = &self.last
            && *last == values
        {
            return Some(*group);
        }
        let group = part.group(values.as_slice())?;
        self.last = Some((values, group));
        Some(group)
    }
}

/// Values of a computed key's columns a volume holds the groups of before
/// it judges whether to key each row instead
const HELD_VALUES: usize = 1 << 16;

impl GroupOf for ManyGroups<'_> {
    #[inline(always)]
    fn group(&mut self, part: &mut GroupedAggregates, i: usize) -> Option<usize> {
        if self.per_row {
            return self.keyed_row(part, i);
        }
        let mut key = 0;
        for (slots, stride) in self.columns.iter_mut() {
            key += slots.slot(i) * *stride;
        }
        let held = match self.dense.is_empty() {
            false => Some(self.dense[key as usize]).filter(|&g| g != u32::MAX),
            true => self.sparse.get(&key).copied(),
        };
        match held {
            Some(group) => Some(group as usize),
            None => self.first(part, i, key),
        }
    }

    fn failed(&self) -> bool {
        self.failed
    }
}

/// How one aggregate call reads a volume's rows: COUNT reads only whether
/// the value is NULL, the others read the value
enum ColdInput<'a> {
    Star,
    Present(&'a super::column::ColumnData),
    Integer(&'a [i64], &'a [bool]),
    Float(&'a [f64], &'a [bool]),
    /// A column read as values, with the ORDER BY key's column of a FIRST
    /// or LAST
    Value(
        &'a super::column::ColumnData,
        Option<&'a super::column::ColumnData>,
    ),
    Default(Value),
}

/// What COUNT is fed for a row it counts
static COUNTED: Value = Value::Boolean(true);

impl<'a> ColdInput<'a> {
    /// How call `op` reads `col`, a volume's column or one of its row groups
    fn of(op: AggregateOp, col: &'a super::column::ColumnData) -> Self {
        use super::column::ColumnData;
        match (op, col) {
            (AggregateOp::CountStar, _) => ColdInput::Star,
            (AggregateOp::Count, _) => ColdInput::Present(col),
            (_, ColumnData::Int64 { values, nulls }) => ColdInput::Integer(values, nulls),
            (_, ColumnData::Float64 { values, nulls }) => ColdInput::Float(values, nulls),
            _ => ColdInput::Value(col, None),
        }
    }

    /// How call `op` of the column at `col_idx` reads `vol`; None when its
    /// layout lacks the column
    fn resolve(
        vol: &'a FrozenVolume,
        mapping: &super::writer::ColumnMapping,
        op: AggregateOp,
        col_idx: usize,
    ) -> Result<Option<ColdInput<'a>>> {
        if op == AggregateOp::CountStar {
            return Ok(Some(ColdInput::Star));
        }
        let Some(source) = mapping.sources.get(col_idx) else {
            return Ok(None);
        };
        // A key or value the volume does not hold is the scan's to read
        if let Some(key) = op.order_key() {
            use super::writer::ColSource::Volume;
            return match (source, mapping.sources.get(key)) {
                (Volume(value), Some(Volume(key))) => Ok(Some(ColdInput::Value(
                    vol.columns.get(*value)?,
                    Some(vol.columns.get(*key)?),
                ))),
                _ => Ok(None),
            };
        }
        Ok(Some(match source {
            super::writer::ColSource::Volume(phys_idx) => {
                ColdInput::of(op, vol.columns.get(*phys_idx)?)
            }
            super::writer::ColSource::Default(val) => ColdInput::Default(val.clone()),
        }))
    }
}

/// The inputs of one volume's calls, and how a row of it feeds them: plain
/// columns, or with expressions beside them, which only a statement holding
/// one builds, so the column calls' loop keeps its shape
trait VolumeInputs<'v>: Sized {
    /// The inputs of `aggregates` in `vol`; None when its layout lacks one
    fn resolve(
        vol: &'v FrozenVolume,
        mapping: &super::writer::ColumnMapping,
        aggregates: &[AggregateCall],
    ) -> Result<Option<Self>>;

    /// Feeds row `i` to the calls of `group` in `part`, or holds it for
    /// them, keeping the first error a row raises
    fn feed_in(&mut self, part: &mut GroupedAggregates, group: usize, i: usize);

    /// Feeds the rows still held, once a run of rows ends
    fn finish(&mut self, part: &mut GroupedAggregates);

    /// The first error a row raised, taken
    fn take_error(&mut self) -> Option<crate::core::Error>;

    /// Whether a row raised an error, which ends the rows
    fn stopped(&self) -> bool;
}

impl<'v> VolumeInputs<'v> for Vec<ColdInput<'v>> {
    fn resolve(
        vol: &'v FrozenVolume,
        mapping: &super::writer::ColumnMapping,
        aggregates: &[AggregateCall],
    ) -> Result<Option<Self>> {
        let mut inputs = Vec::with_capacity(aggregates.len());
        for (op, input) in aggregates {
            let Some(col_idx) = input.column() else {
                return Ok(None);
            };
            match ColdInput::resolve(vol, mapping, *op, col_idx)? {
                Some(input) => inputs.push(input),
                None => return Ok(None),
            }
        }
        Ok(Some(inputs))
    }

    #[inline(always)]
    fn feed_in(&mut self, part: &mut GroupedAggregates, group: usize, i: usize) {
        accumulate_columnar(part.aggregates(group), self, i);
    }

    #[inline(always)]
    fn finish(&mut self, _: &mut GroupedAggregates) {}

    #[inline(always)]
    fn take_error(&mut self) -> Option<crate::core::Error> {
        None
    }

    #[inline(always)]
    fn stopped(&self) -> bool {
        false
    }
}

/// The inputs of a volume's calls when one of them reads an expression, the
/// first error a row's expression raised, and the run expressions take
struct RichInputs<'a> {
    /// The column calls, each with its place among the calls
    plain: Vec<(usize, ColdInput<'a>)>,
    /// Each expression's cells, in the order the batch holds them
    cells: Vec<Vec<ProgramCell<'a>>>,
    batch: ExpressionBatch,
    failed: Option<crate::core::Error>,
}

/// A column an expression reads in a volume, or the value the volume holds
/// for every row
enum ProgramCell<'a> {
    Column(&'a super::column::ColumnData),
    Fixed(Value),
}

impl ProgramCell<'_> {
    /// The cells of the rows at `positions`, onto `leaf`
    fn gather(&self, positions: &[usize], leaf: &mut Vec<Value>) {
        use super::column::ColumnData;
        match self {
            ProgramCell::Column(ColumnData::Int64 { values, nulls }) => {
                leaf.extend(positions.iter().map(|&i| match nulls[i] {
                    true => Value::Null(DataType::Integer),
                    false => Value::Integer(values[i]),
                }))
            }
            ProgramCell::Column(ColumnData::Float64 { values, nulls }) => {
                leaf.extend(positions.iter().map(|&i| match nulls[i] {
                    true => Value::Null(DataType::Float),
                    false => Value::Float(values[i]),
                }))
            }
            ProgramCell::Column(data) => leaf.extend(positions.iter().map(|&i| data.get_value(i))),
            ProgramCell::Fixed(value) => leaf.extend(positions.iter().map(|_| value.clone())),
        }
    }
}

impl RichInputs<'_> {
    /// Feeds the held rows, keeping the first error
    fn flush(&mut self, part: &mut GroupedAggregates) {
        let cells = &self.cells;
        let gather = |a: usize, k: usize, positions: &[usize], leaf: &mut Vec<Value>| {
            cells[a][k].gather(positions, leaf)
        };
        if let Err(error) = self.batch.flush(part, gather) {
            self.failed.get_or_insert(error);
        }
    }
}

impl<'v> VolumeInputs<'v> for RichInputs<'v> {
    fn resolve(
        vol: &'v FrozenVolume,
        mapping: &super::writer::ColumnMapping,
        aggregates: &[AggregateCall],
    ) -> Result<Option<Self>> {
        let mut plain = Vec::with_capacity(aggregates.len());
        let mut cells = Vec::new();
        let mut programs = Vec::new();
        for (at, (op, input)) in aggregates.iter().enumerate() {
            match input {
                AggregateInput::Column(col_idx) => {
                    match ColdInput::resolve(vol, mapping, *op, *col_idx)? {
                        Some(input) => plain.push((at, input)),
                        None => return Ok(None),
                    }
                }
                AggregateInput::Program(program) => match program_cells(vol, mapping, program)? {
                    Some(held) => {
                        cells.push(held);
                        programs.push((at, Arc::clone(program)));
                    }
                    None => return Ok(None),
                },
            }
        }
        Ok(Some(RichInputs {
            plain,
            cells,
            batch: ExpressionBatch::new(programs.into_iter()),
            failed: None,
        }))
    }

    #[inline(always)]
    fn feed_in(&mut self, part: &mut GroupedAggregates, group: usize, i: usize) {
        let runs = part.aggregates(group);
        for (at, input) in &self.plain {
            accumulate_columnar(
                std::slice::from_mut(&mut runs[*at]),
                std::slice::from_ref(input),
                i,
            );
        }
        if self.batch.hold_position(group, i) {
            self.flush(part);
        }
    }

    fn finish(&mut self, part: &mut GroupedAggregates) {
        self.flush(part);
    }

    fn take_error(&mut self) -> Option<crate::core::Error> {
        self.failed.take()
    }

    #[inline(always)]
    fn stopped(&self) -> bool {
        self.failed.is_some()
    }
}

/// The cells of `program`'s columns in `vol`; None when its layout lacks
/// one of them
fn program_cells<'v>(
    vol: &'v FrozenVolume,
    mapping: &super::writer::ColumnMapping,
    program: &ArgumentProgram,
) -> Result<Option<Vec<ProgramCell<'v>>>> {
    let mut cells = Vec::with_capacity(program.columns.len());
    for &column in &program.columns {
        cells.push(match mapping.sources.get(column) {
            Some(super::writer::ColSource::Volume(phys)) => {
                ProgramCell::Column(vol.columns.get(*phys)?)
            }
            Some(super::writer::ColSource::Default(value)) => ProgramCell::Fixed(value.clone()),
            None => return Ok(None),
        });
    }
    Ok(Some(cells))
}

/// `rows` cut into runs of at most a row group each
fn row_groups(rows: std::ops::Range<usize>) -> impl Iterator<Item = std::ops::Range<usize>> {
    let end = rows.end;
    rows.step_by(super::column::ROW_GROUP_SIZE)
        .map(move |from| from..(from + super::column::ROW_GROUP_SIZE).min(end))
}

/// The positions of a volume a read shows, from `shown_rows`; every one
/// when None
struct ShownRows(Option<Vec<u64>>);

impl ShownRows {
    #[inline(always)]
    fn has(&self, pos: usize) -> bool {
        self.0
            .as_ref()
            .is_none_or(|bits| (bits[pos >> 6] >> (pos & 63)) & 1 == 1)
    }
}

/// Feeds row `i` of `value` and `key` to a FIRST or LAST run, out of line
/// so the other calls' loop keeps its shape
#[cold]
#[inline(never)]
fn accumulate_ordered(
    run: &mut CompiledAggregate,
    value: &super::column::ColumnData,
    key: &super::column::ColumnData,
    i: usize,
) {
    if !value.is_null(i) {
        run.accumulate_ordered(&value.get_value(i), &key.get_value(i));
    }
}

/// Feeds row `i` of a volume to the runs of every call
#[inline(always)]
fn accumulate_columnar(runs: &mut [CompiledAggregate], inputs: &[ColdInput<'_>], i: usize) {
    for (run, input) in runs.iter_mut().zip(inputs) {
        match input {
            ColdInput::Star => run.accumulate(&COUNTED),
            ColdInput::Present(col) => {
                if !col.is_null(i) {
                    run.accumulate(&COUNTED);
                }
            }
            ColdInput::Integer(values, nulls) => {
                if !nulls[i] {
                    run.accumulate(&Value::Integer(values[i]));
                }
            }
            ColdInput::Float(values, nulls) => {
                if !nulls[i] {
                    run.accumulate(&Value::Float(values[i]));
                }
            }
            ColdInput::Value(col, None) => run.accumulate(&col.get_value(i)),
            ColdInput::Value(col, Some(key)) => accumulate_ordered(run, col, key, i),
            ColdInput::Default(value) => run.accumulate(value),
        }
    }
}

/// Whether the filtered and grouped storage aggregates take every call:
/// SUM and AVG over numbers, MIN and MAX over numbers and timestamps, FIRST
/// and LAST of a number, timestamp or boolean by one of those, read from a
/// volume's column without a text value per row; any other call leaves the
/// query to the general path
fn typed_aggregates_answer(schema: &Schema, aggregates: &[AggregateCall]) -> bool {
    aggregates.iter().all(|(op, input)| {
        let col_idx = match input {
            AggregateInput::Column(column) => *column,
            // An expression's value feeds its call as the statement's own
            // path feeds it, whatever its type
            AggregateInput::Program(_) => return op.order_key().is_none(),
        };
        let op = *op;
        let data_type = schema.columns.get(col_idx).map(|c| c.data_type);
        match op {
            AggregateOp::CountStar | AggregateOp::Count => true,
            AggregateOp::Sum | AggregateOp::Avg => matches!(
                data_type,
                Some(DataType::Integer | DataType::Float | DataType::Boolean)
            ),
            AggregateOp::Min | AggregateOp::Max => matches!(
                data_type,
                Some(DataType::Integer | DataType::Float | DataType::Timestamp)
            ),
            AggregateOp::First { key, .. } | AggregateOp::Last { key, .. } => {
                matches!(
                    data_type,
                    Some(
                        DataType::Integer
                            | DataType::Float
                            | DataType::Timestamp
                            | DataType::Boolean
                    )
                ) && matches!(
                    schema.columns.get(key).map(|c| c.data_type),
                    Some(DataType::Integer | DataType::Float | DataType::Timestamp)
                )
            }
        }
    })
}

fn compare_i64(lhs: i64, rhs: i64, op: crate::core::Operator) -> bool {
    match op {
        crate::core::Operator::Eq => lhs == rhs,
        crate::core::Operator::Ne => lhs != rhs,
        crate::core::Operator::Gt => lhs > rhs,
        crate::core::Operator::Gte => lhs >= rhs,
        crate::core::Operator::Lt => lhs < rhs,
        crate::core::Operator::Lte => lhs <= rhs,
        _ => false,
    }
}

/// Compare two f64 values using the given operator.
#[inline(always)]
fn compare_f64(lhs: f64, rhs: f64, op: crate::core::Operator) -> bool {
    use crate::core::value::{f64_eq, f64_ge, f64_gt, f64_le, f64_lt, f64_ne};
    match op {
        crate::core::Operator::Eq => f64_eq(lhs, rhs),
        crate::core::Operator::Ne => f64_ne(lhs, rhs),
        crate::core::Operator::Gt => f64_gt(lhs, rhs),
        crate::core::Operator::Gte => f64_ge(lhs, rhs),
        crate::core::Operator::Lt => f64_lt(lhs, rhs),
        crate::core::Operator::Lte => f64_le(lhs, rhs),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::super::writer::VolumeBuilder;
    use super::*;
    use crate::core::SchemaBuilder;
    use std::path::PathBuf;

    use super::super::manifest::SegmentMeta;

    /// A top-k over `(key, row id)` offers, on column 0
    fn top_k(k: usize, ascending: bool, offers: &[(i64, i64)]) -> TopK {
        let mut keep = TopK::new(k, 0, ascending, !ascending);
        for &(key, row_id) in offers {
            keep.offer(row_id, Row::from_values(vec![Value::Integer(key)]));
        }
        keep
    }

    /// The row ids `keep` gives past `offset`, every row of it built
    fn built(keep: TopK, offset: usize) -> Vec<i64> {
        let rows = keep.into_rows(offset, |_, _, _| panic!("no sealed row is held"));
        rows.unwrap().into_iter().map(|(id, _)| id).collect()
    }

    #[test]
    fn kept_rows_let_a_volume_go_when_the_next_one_begins() {
        use super::super::writer::{ColSource, ColumnMapping};
        let schema = test_schema();
        let volume = |ids: [i64; 2]| {
            let mut builder = VolumeBuilder::with_capacity(&schema, 2);
            for id in ids {
                let row = Row::from_values(vec![Value::Integer(id), Value::Float(id as f64)]);
                builder.add_row(id, &row);
            }
            Arc::new(builder.finish().unwrap())
        };
        let identity = ColumnMapping {
            sources: vec![ColSource::Volume(0), ColSource::Volume(1)],
            names: Vec::new(),
            is_identity: true,
        };
        let volumes = vec![
            (volume([1, 2]), identity.clone()),
            (volume([10, 11]), identity),
        ];
        let mut kept = KeptRows {
            volumes: &volumes,
            known: &[true, false],
            reader: None,
        };
        let mut row = Row::from_values(vec![Value::Integer(2), Value::Null(DataType::Float)]);
        kept.fill(0, 1, &mut row).unwrap();
        assert_eq!(row.get(1), Some(&Value::Float(2.0)));
        assert_eq!(Arc::strong_count(&volumes[0].0), 2, "the reader holds it");
        let mut row = Row::from_values(vec![Value::Integer(10), Value::Null(DataType::Float)]);
        kept.fill(1, 0, &mut row).unwrap();
        assert_eq!(row.get(1), Some(&Value::Float(10.0)));
        assert_eq!(
            Arc::strong_count(&volumes[0].0),
            1,
            "the first volume's reader went with its groups"
        );
    }

    /// The offers' row ids as the full sort orders them: key, then the
    /// oldest row id, in either order
    fn best_first(ascending: bool, offers: &[(i64, i64)]) -> Vec<(i64, i64)> {
        let mut sorted = offers.to_vec();
        sorted.sort_unstable_by(|a, b| match ascending {
            true => a.0.cmp(&b.0).then(a.1.cmp(&b.1)),
            false => b.0.cmp(&a.0).then(a.1.cmp(&b.1)),
        });
        sorted
    }

    #[test]
    fn a_top_k_fed_best_first_builds_no_heap() {
        for ascending in [true, false] {
            let offers: Vec<(i64, i64)> = (0..20).map(|i| (i / 3, i)).collect();
            let offers = best_first(ascending, &offers);
            let keep = top_k(5, ascending, &offers);
            assert!(keep.heap.is_empty(), "ascending {ascending}");
            let want: Vec<i64> = offers[..5].iter().map(|&(_, id)| id).collect();
            let got: Vec<i64> = built(keep, 0);
            assert_eq!(got, want, "ascending {ascending}");
        }
    }

    #[test]
    fn a_better_row_after_k_builds_the_heap_once_and_replaces_the_worst() {
        let mut keep = top_k(3, true, &[(10, 1), (20, 2), (30, 3), (40, 4)]);
        assert!(keep.heap.is_empty());
        assert_eq!(keep.worst_key(), Some(&Value::Integer(30)));
        keep.offer(5, Row::from_values(vec![Value::Integer(15)]));
        assert_eq!(keep.heap.len(), 3);
        assert!(keep.filling.is_empty());
        assert_eq!(keep.worst_key(), Some(&Value::Integer(20)));
        let got: Vec<i64> = built(keep, 0);
        assert_eq!(got, [1, 5, 2]);
    }

    #[test]
    fn a_top_k_answers_as_the_full_sort_whatever_the_arrival_order() {
        let mut seed = 11u64;
        for case in 0..400 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let n = (seed >> 58) as usize;
            let k = 1 + (seed >> 40) as usize % 12;
            let ascending = seed & 1 == 0;
            // Few distinct keys, so equal keys tie on the row id
            let offers: Vec<(i64, i64)> = (0..n)
                .map(|i| {
                    let mix = seed.rotate_left(i as u32 * 7) ^ (i as u64).wrapping_mul(0x9e37);
                    ((mix % 5) as i64, i as i64)
                })
                .collect();
            let mut keep = TopK::new(k, 0, ascending, !ascending);
            for (seen, &(key, row_id)) in offers.iter().enumerate() {
                keep.offer(row_id, Row::from_values(vec![Value::Integer(key)]));
                let held = best_first(ascending, &offers[..=seen]);
                let worst = (held.len() >= k).then(|| Value::Integer(held[k - 1].0));
                assert_eq!(keep.worst_key(), worst.as_ref(), "case {case} after {seen}");
                for bound in -1..6 {
                    let bound = Value::Integer(bound);
                    let want = worst.as_ref().is_some_and(|worst| {
                        let order = bound.cmp(worst);
                        if ascending {
                            order == std::cmp::Ordering::Greater
                        } else {
                            order == std::cmp::Ordering::Less
                        }
                    });
                    assert_eq!(keep.cannot_improve(&bound), want, "case {case}");
                }
            }
            let offset = (seed >> 20) as usize % (k + 1);
            let want: Vec<i64> = best_first(ascending, &offers)
                .into_iter()
                .take(k)
                .skip(offset)
                .map(|(_, id)| id)
                .collect();
            let got: Vec<i64> = built(keep, offset);
            assert_eq!(got, want, "case {case}: k {k}, ascending {ascending}");
        }
    }

    /// Helper: create a SegmentManager with one segment from given rows.
    fn make_segment_mgr(schema: &Schema, rows: &[(i64, Row)]) -> Arc<SegmentManager> {
        let mut builder = VolumeBuilder::with_capacity(schema, rows.len());
        for (id, row) in rows {
            builder.add_row(*id, row);
        }
        let vol = Arc::new(builder.finish().unwrap());
        let min_id = rows.first().map(|(id, _)| *id).unwrap_or(0);
        let max_id = rows.last().map(|(id, _)| *id).unwrap_or(0);

        let mgr = Arc::new(SegmentManager::new("test", None));
        mgr.register_segment(
            1,
            vol,
            SegmentMeta {
                segment_id: 1,
                file_path: PathBuf::from("test.vol"),
                row_count: rows.len(),
                min_row_id: min_id,
                max_row_id: max_id,
                schema_version: 0,
                creation_lsn: 0,
                seal_seq: 0,
            },
            None,
        )
        .unwrap();
        mgr
    }

    /// Minimal test table for the hot buffer
    struct MockHotTable {
        schema: Schema,
        rows: Vec<(i64, Row)>,
        /// Ids with a hot version no reader sees
        unseen: Vec<i64>,
        hint: usize,
    }

    impl MockHotTable {
        fn new(schema: Schema, rows: Vec<(i64, Row)>) -> Self {
            Self {
                schema,
                rows,
                unseen: Vec::new(),
                hint: usize::MAX,
            }
        }
    }

    impl Table for MockHotTable {
        fn name(&self) -> &str {
            "test"
        }
        // Quiet at one epoch: the commit that left `unseen` published
        // before any read of the mock
        fn publish_epoch_if_quiet(&self) -> Option<u64> {
            Some(0)
        }
        fn validate_row(&self, _: &mut Row) -> Result<()> {
            Ok(())
        }
        fn plan_update(
            &mut self,
            _: ScanAccess<'_>,
            _: Option<&dyn Expression>,
            _: &mut RowSetter<'_>,
            _: Option<&KeyMap<i64, u64>>,
            _: &mut PlannedUpdate,
            _: Deadline,
        ) -> Result<()> {
            Ok(())
        }
        fn has_row_id(&self, row_id: i64) -> Result<bool> {
            Ok(self.unseen.contains(&row_id))
        }
        fn schema(&self) -> &Schema {
            &self.schema
        }
        fn for_each_unique_non_pk_index(
            &self,
            _: &mut dyn FnMut(&dyn Index) -> Result<()>,
        ) -> Result<()> {
            Ok(())
        }
        fn txn_id(&self) -> i64 {
            1
        }
        fn layout_token(&self) -> LayoutToken {
            unreachable!("the mock hot table is read directly")
        }
        fn schema_arc(&self) -> CompactArc<Schema> {
            unreachable!("the mock hot table is read directly")
        }
        fn create_column(&mut self, _: &str, _: DataType, _: bool) -> Result<()> {
            Ok(())
        }
        fn drop_column(&mut self, _: &str) -> Result<()> {
            Ok(())
        }
        fn insert_with_id(&mut self, row: Row) -> Result<(i64, Row)> {
            let id = self.rows.len() as i64 + 1000;
            self.rows.push((id, row.clone()));
            Ok((id, row))
        }
        fn insert_batch(&mut self, rows: Vec<Row>) -> Result<()> {
            for row in rows {
                self.insert(row)?;
            }
            Ok(())
        }
        fn update(
            &mut self,
            _: ScanAccess<'_>,
            _: Option<&dyn Expression>,
            _: &mut dyn FnMut(i64, Row) -> Result<(Row, bool)>,
            _: Deadline,
        ) -> Result<i32> {
            Ok(0)
        }
        fn update_by_row_ids(
            &mut self,
            _: &[i64],
            _: &mut dyn FnMut(i64, Row) -> Result<(Row, bool)>,
        ) -> Result<i32> {
            Ok(0)
        }
        fn delete_by_row_ids(&mut self, _: &[i64]) -> Result<i32> {
            Ok(0)
        }
        fn delete_found(
            &mut self,
            _: &mut Vec<i64>,
            _: &FoundVersions,
            _: &mut Vec<(i64, Row, VersionMark)>,
            _: Deadline,
        ) -> Result<i32> {
            Ok(0)
        }
        fn get_active_row_ids(&self, _: Deadline) -> Result<Vec<i64>> {
            Ok(self.rows.iter().map(|(id, _)| *id).collect())
        }
        fn collect_hot_row_ids_into(&self, dest: &mut crate::common::KeySet<i64>) {
            for (id, _) in &self.rows {
                dest.insert(*id);
            }
            dest.extend(self.unseen.iter().copied());
        }
        fn row_count_hint(&self) -> usize {
            self.hint
        }
        fn has_visible_row(&self, row_id: i64, _: Deadline) -> Result<bool> {
            Ok(self.rows.iter().any(|(id, _)| *id == row_id))
        }
        fn delete(
            &mut self,
            _: ScanAccess<'_>,
            _: Option<&dyn Expression>,
            _: Deadline,
        ) -> Result<i32> {
            Ok(0)
        }
        fn scan(
            &self,
            _: &[usize],
            _: Option<&dyn Expression>,
            _: Deadline,
        ) -> Result<Box<dyn Scanner>> {
            Ok(Box::new(crate::storage::mvcc::MVCCScanner::from_rows(
                self.rows.iter().cloned().collect(),
                CompactArc::new(self.schema.clone()),
                Vec::new(),
            )))
        }
        fn collect_all_rows(&self, _: Option<&dyn Expression>) -> Result<RowVec> {
            let mut rv = RowVec::with_capacity(self.rows.len());
            for (id, row) in &self.rows {
                rv.push((*id, row.clone()));
            }
            Ok(rv)
        }
        fn close(&mut self) -> Result<()> {
            Ok(())
        }
        fn commit(&mut self) -> Result<()> {
            Ok(())
        }
        fn rollback(&mut self) {}
        fn rollback_to_timestamp_with_pending(&self, _: i64, _: &[i64]) {}
        fn has_local_changes(&self) -> bool {
            false
        }
        fn create_index(&self, _: &str, _: &[&str], _: bool) -> Result<()> {
            Ok(())
        }
        fn drop_index(&self, _: &str) -> Result<()> {
            Ok(())
        }
        fn create_btree_index(&self, _: &str, _: bool, _: Option<&str>) -> Result<()> {
            Ok(())
        }
        fn rename_column(&mut self, _: &str, _: &str) -> Result<()> {
            Ok(())
        }
        fn select(&self, _: &[&str], _: Option<&dyn Expression>) -> Result<Box<dyn QueryResult>> {
            Err(crate::core::Error::internal("not implemented"))
        }
        fn row_count(&self, _: Deadline) -> Result<usize> {
            Ok(self.rows.len())
        }
        fn fast_row_count(&self) -> Result<Option<usize>> {
            Ok(Some(self.rows.len()))
        }
        fn max_column(&self, col_idx: usize, _: Deadline) -> Result<Option<Option<Value>>> {
            let mut max: Option<Value> = None;
            for (_, row) in &self.rows {
                if let Some(val) = row.get(col_idx)
                    && !val.is_null()
                {
                    match &max {
                        None => max = Some(val.clone()),
                        Some(current) => {
                            if let Ok(std::cmp::Ordering::Greater) = val.compare(current) {
                                max = Some(val.clone());
                            }
                        }
                    }
                }
            }
            Ok(Some(max))
        }
        fn sum_column(&self, col_idx: usize, _: Deadline) -> Result<Option<SumAccumulator>> {
            let mut sum = SumAccumulator::default();
            for (_, row) in &self.rows {
                if let Some(value) = row.get(col_idx) {
                    sum.add(value);
                }
            }
            Ok(Some(sum))
        }
    }

    fn test_schema() -> Schema {
        SchemaBuilder::new("test")
            .column("id", DataType::Integer, false, true)
            .column("value", DataType::Float, false, false)
            .build()
    }

    #[test]
    fn test_hot_only() {
        let schema = test_schema();
        let hot = MockHotTable::new(
            schema.clone(),
            vec![
                (
                    1,
                    Row::from_values(vec![Value::Integer(1), Value::Float(10.0)]),
                ),
                (
                    2,
                    Row::from_values(vec![Value::Integer(2), Value::Float(20.0)]),
                ),
            ],
        );
        let table = SegmentedTable::hot_only(Box::new(hot));

        assert_eq!(table.row_count(Deadline::NONE).unwrap(), 2);
        assert_eq!(table.segment_count(), 0);
    }

    /// A hot table that makes indexes by `create_index` alone makes them
    /// as before with no sealed rows, and is refused a unique one over
    /// sealed rows it cannot judge its own rows against
    #[test]
    fn a_hot_table_with_no_judged_build_makes_its_indexes_as_before() {
        let schema = test_schema();
        let table = SegmentedTable::hot_only(Box::new(MockHotTable::new(schema.clone(), vec![])));
        table.create_index("ix", &["value"], true).unwrap();
        table.create_btree_index("value", true, None).unwrap();
        let sealed = vec![(
            1,
            Row::from_values(vec![Value::Integer(1), Value::Float(10.0)]),
        )];
        let mgr = make_segment_mgr(&schema, &sealed);
        let table = SegmentedTable::new(Box::new(MockHotTable::new(schema, vec![])), mgr);
        table.create_index("ix", &["value"], false).unwrap();
        for made in [
            table.create_index("ux", &["value"], true),
            table.create_btree_index("value", true, None),
        ] {
            assert!(
                matches!(made, Err(crate::core::Error::NotSupported(_))),
                "{made:?}"
            );
        }
    }

    #[test]
    fn test_row_count_merges() {
        let schema = test_schema();

        let hot = MockHotTable::new(
            schema.clone(),
            vec![
                (
                    100,
                    Row::from_values(vec![Value::Integer(100), Value::Float(500.0)]),
                ),
                (
                    101,
                    Row::from_values(vec![Value::Integer(101), Value::Float(600.0)]),
                ),
            ],
        );

        let seg_rows: Vec<(i64, Row)> = vec![
            (
                1,
                Row::from_values(vec![Value::Integer(1), Value::Float(10.0)]),
            ),
            (
                2,
                Row::from_values(vec![Value::Integer(2), Value::Float(20.0)]),
            ),
            (
                3,
                Row::from_values(vec![Value::Integer(3), Value::Float(30.0)]),
            ),
        ];
        let mgr = make_segment_mgr(&schema, &seg_rows);

        let table = SegmentedTable::new(Box::new(hot), mgr);

        assert_eq!(table.row_count(Deadline::NONE).unwrap(), 5); // 3 segment + 2 hot
        assert_eq!(table.fast_row_count().unwrap(), Some(5));
    }

    #[test]
    fn test_collect_all_rows_merges() {
        let schema = test_schema();

        let hot = MockHotTable::new(
            schema.clone(),
            vec![(
                100,
                Row::from_values(vec![Value::Integer(100), Value::Float(500.0)]),
            )],
        );

        let seg_rows: Vec<(i64, Row)> = vec![
            (
                1,
                Row::from_values(vec![Value::Integer(1), Value::Float(10.0)]),
            ),
            (
                2,
                Row::from_values(vec![Value::Integer(2), Value::Float(20.0)]),
            ),
        ];
        let mgr = make_segment_mgr(&schema, &seg_rows);

        let table = SegmentedTable::new(Box::new(hot), mgr);

        let rows = table.collect_all_rows(None).unwrap();
        assert_eq!(rows.len(), 3); // 2 segment + 1 hot
    }

    #[test]
    fn test_max_column_merges() {
        let schema = test_schema();

        let hot = MockHotTable::new(
            schema.clone(),
            vec![(
                100,
                Row::from_values(vec![Value::Integer(100), Value::Float(500.0)]),
            )],
        );

        let seg_rows: Vec<(i64, Row)> = vec![
            (
                1,
                Row::from_values(vec![Value::Integer(1), Value::Float(10.0)]),
            ),
            (
                2,
                Row::from_values(vec![Value::Integer(2), Value::Float(30.0)]),
            ),
        ];
        let mgr = make_segment_mgr(&schema, &seg_rows);

        let table = SegmentedTable::new(Box::new(hot), mgr);

        let max = table.max_column(1, Deadline::NONE).unwrap();
        assert_eq!(max, Some(Some(Value::Float(500.0))));
    }

    #[test]
    fn test_sum_column_merges() {
        let schema = test_schema();

        let hot = MockHotTable::new(
            schema.clone(),
            vec![(
                100,
                Row::from_values(vec![Value::Integer(100), Value::Float(500.0)]),
            )],
        );

        let seg_rows: Vec<(i64, Row)> = vec![
            (
                1,
                Row::from_values(vec![Value::Integer(1), Value::Float(10.0)]),
            ),
            (
                2,
                Row::from_values(vec![Value::Integer(2), Value::Float(20.0)]),
            ),
        ];
        let mgr = make_segment_mgr(&schema, &seg_rows);

        let table = SegmentedTable::new(Box::new(hot), mgr);

        let sum = table.sum_column(1, Deadline::NONE).unwrap().unwrap();
        assert_eq!(sum.sum().unwrap(), Value::Float(530.0));
        assert_eq!(sum.count(), 3);
    }

    #[test]
    fn test_scan_merges_via_merging_scanner() {
        let schema = test_schema();

        let hot = MockHotTable::new(
            schema.clone(),
            vec![(
                100,
                Row::from_values(vec![Value::Integer(100), Value::Float(500.0)]),
            )],
        );

        let seg_rows: Vec<(i64, Row)> = vec![
            (
                1,
                Row::from_values(vec![Value::Integer(1), Value::Float(10.0)]),
            ),
            (
                2,
                Row::from_values(vec![Value::Integer(2), Value::Float(20.0)]),
            ),
        ];
        let mgr = make_segment_mgr(&schema, &seg_rows);

        let table = SegmentedTable::new(Box::new(hot), mgr);

        let all_col_indices: Vec<usize> = (0..schema.columns.len()).collect();
        let mut scanner = table.scan(&all_col_indices, None, Deadline::NONE).unwrap();

        let mut count = 0;
        let mut ids = Vec::new();
        while scanner.next() {
            if let Some(Value::Integer(id)) = scanner.row().get(0) {
                ids.push(*id);
            }
            count += 1;
        }
        assert_eq!(count, 3);
        assert_eq!(ids, vec![1, 2, 100]);
    }

    #[test]
    fn test_insert_goes_to_hot_buffer() {
        let schema = test_schema();
        let hot = MockHotTable::new(schema.clone(), vec![]);

        let mut table = SegmentedTable::hot_only(Box::new(hot));
        assert_eq!(table.row_count(Deadline::NONE).unwrap(), 0);

        table
            .insert(Row::from_values(vec![
                Value::Integer(1),
                Value::Float(10.0),
            ]))
            .unwrap();
        assert_eq!(table.row_count(Deadline::NONE).unwrap(), 1);
    }

    #[test]
    fn a_hot_table_without_its_own_checked_insert_judges_sealed_keys() {
        let schema = test_schema();
        let hot = MockHotTable::new(schema.clone(), vec![]);
        let sealed = vec![(
            2,
            Row::from_values(vec![Value::Integer(2), Value::Float(20.0)]),
        )];
        let mgr = make_segment_mgr(&schema, &sealed);
        let mut table = SegmentedTable::new(Box::new(hot), mgr);

        let repeated = table.insert(Row::from_values(vec![Value::Integer(2), Value::Float(1.0)]));
        assert!(
            matches!(
                repeated,
                Err(crate::core::Error::PrimaryKeyConstraint { row_id: 2 })
            ),
            "{repeated:?}"
        );
        table
            .insert(Row::from_values(vec![Value::Integer(3), Value::Float(1.0)]))
            .unwrap();
        assert_eq!(table.row_count(Deadline::NONE).unwrap(), 2);
    }

    #[test]
    fn test_delete_tombstones_cold_row() {
        let schema = test_schema();
        let hot = MockHotTable::new(schema.clone(), vec![]);

        let seg_rows: Vec<(i64, Row)> = vec![
            (
                1,
                Row::from_values(vec![Value::Integer(1), Value::Float(10.0)]),
            ),
            (
                2,
                Row::from_values(vec![Value::Integer(2), Value::Float(20.0)]),
            ),
            (
                3,
                Row::from_values(vec![Value::Integer(3), Value::Float(30.0)]),
            ),
        ];
        let mgr = make_segment_mgr(&schema, &seg_rows);

        let mut table = SegmentedTable::new(Box::new(hot), Arc::clone(&mgr));

        // Delete row 2 via delete_by_row_ids
        let deleted = table.delete_by_row_ids(&[2]).unwrap();
        assert_eq!(deleted, 1);

        // Tombstones are deferred until commit. Before commit, the shared
        // segment manager still sees the row as live.
        assert_eq!(mgr.total_row_count(), 3);
        assert!(!mgr.is_tombstoned(2));

        // Published as a transaction's commit publishes them
        mgr.commit_pending_tombstones(table.txn_id(), 0);
        assert_eq!(mgr.total_row_count(), 2);
        assert!(mgr.is_tombstoned(2));
        assert!(mgr.row_exists(1).unwrap());
        assert!(mgr.row_exists(3).unwrap());
        assert!(!mgr.row_exists(2).unwrap());
    }

    /// A hot store that cannot gather the ids a snapshot sees leaves each
    /// sealed row asked by `has_visible_row`, even where a walk would
    /// gather: a hot version the snapshot does not see keeps the sealed
    /// row a candidate, and the claim refuses it as a write conflict
    #[test]
    fn a_snapshot_write_over_a_hot_store_without_seen_ids_asks_each_row() {
        use crate::core::Operator;
        use crate::storage::expression::ComparisonExpr;
        let schema = test_schema();
        let seg_rows: Vec<(i64, Row)> = (1..=3)
            .map(|id| {
                let row = vec![Value::Integer(id), Value::Float(id as f64 * 10.0)];
                (id, Row::from_values(row))
            })
            .collect();
        let mgr = make_segment_mgr(&schema, &seg_rows);
        let mut hot = MockHotTable::new(schema.clone(), vec![]);
        hot.unseen = vec![2];
        hot.hint = 1;
        let mut table =
            SegmentedTable::with_snapshot(Box::new(hot), Arc::clone(&mgr), CommitCut::every());
        let mut filter = ComparisonExpr::new("value", Operator::Eq, Value::Float(20.0));
        filter.prepare_for_schema(table.schema());
        let conflict = |result: Result<i32>| {
            matches!(
                result,
                Err(crate::core::Error::WriteConflict {
                    row_id: Some(2),
                    ..
                })
            )
        };
        let mut setter = |id: i64, _: Row| {
            let row = vec![Value::Integer(id), Value::Float(99.0)];
            Ok((Row::from_values(row), true))
        };
        let updated = table.update(ScanAccess::Seq, Some(&filter), &mut setter, Deadline::NONE);
        assert!(conflict(updated.clone()), "update: {updated:?}");
        // The hot store quiet at the same epoch all along says nothing of
        // what the snapshot sees: the claim still asks the row
        let deleted = table.delete(ScanAccess::Seq, Some(&filter), Deadline::NONE);
        assert!(conflict(deleted.clone()), "delete: {deleted:?}");
        assert!(!mgr.is_pending_tombstone(table.pending(), 2));
        assert!(mgr.row_exists(2).unwrap());
        assert!(!mgr.is_tombstoned(2));
        assert!(matches!(
            table.hot_decides(3, Deadline::NONE).unwrap(),
            HotDecides::ByRow(_)
        ));
    }

    /// A volume whose producer ordered the rows itself is looked up by row
    /// id all the same
    #[test]
    fn cold_rows_added_in_any_order_are_found_by_id() {
        let schema = test_schema();
        let mut builder = VolumeBuilder::with_capacity(&schema, 3);
        builder.allow_any_row_order();
        for (id, v) in [(3, 30.0), (1, 10.0), (2, 20.0)] {
            builder.add_row(
                id,
                &Row::from_values(vec![Value::Integer(id), Value::Float(v)]),
            );
        }
        let vol = Arc::new(builder.finish().unwrap());
        let mgr = Arc::new(SegmentManager::new("test", None));
        mgr.register_segment(
            1,
            vol,
            SegmentMeta {
                segment_id: 1,
                file_path: PathBuf::from("test.vol"),
                row_count: 3,
                min_row_id: 1,
                max_row_id: 3,
                schema_version: 0,
                creation_lsn: 0,
                seal_seq: 0,
            },
            None,
        )
        .unwrap();
        let hot = MockHotTable::new(schema.clone(), vec![]);
        let mut table = SegmentedTable::new(Box::new(hot), Arc::clone(&mgr));

        for id in 1..=3 {
            assert!(mgr.row_exists(id).unwrap(), "row {id} not found");
            let found = table.find_segment_row(id, Deadline::NONE).unwrap().unwrap();
            let row = found.volume.get_row(found.idx).unwrap();
            assert_eq!(
                row.get(0),
                Some(&Value::Integer(id)),
                "row {id} carries {row:?}"
            );
        }
        assert!(!mgr.row_exists(4).unwrap());

        // An ordered scan of the primary key walks the volume in id order,
        // not in the order the rows were added
        let first = |ascending: bool| -> Vec<i64> {
            table
                .collect_rows_ordered_by_index(
                    "id",
                    ascending,
                    !ascending,
                    3,
                    0,
                    None,
                    Deadline::NONE,
                )
                .unwrap()
                .expect("the merge path answers a primary key order")
                .iter()
                .map(|(id, _)| *id)
                .collect()
        };
        assert_eq!(first(true), vec![1, 2, 3]);
        assert_eq!(first(false), vec![3, 2, 1]);

        assert_eq!(table.delete_by_row_ids(&[2]).unwrap(), 1);
        mgr.commit_pending_tombstones(table.txn_id(), 0);
        assert!(!mgr.row_exists(2).unwrap());
        assert!(mgr.row_exists(1).unwrap());
        assert!(mgr.row_exists(3).unwrap());
    }

    #[test]
    fn sealed_view_does_not_wait_behind_a_queued_seal() {
        let mgr = Arc::new(SegmentManager::new("test", None));
        let held = mgr.acquire_seal_read();
        let writer = {
            let mgr = Arc::clone(&mgr);
            std::thread::spawn(move || drop(mgr.acquire_seal_write()))
        };
        while mgr.try_settled_seal_generation().is_some() {
            std::thread::yield_now();
        }
        let (sent, view) = std::sync::mpsc::channel();
        let estimate = {
            let mgr = Arc::clone(&mgr);
            std::thread::spawn(move || sent.send(sealed_view(mgr).is_some()).unwrap())
        };
        let answer = view.recv_timeout(std::time::Duration::from_secs(2));
        drop(held);
        writer.join().unwrap();
        estimate.join().unwrap();
        assert_eq!(
            answer,
            Ok(false),
            "a seal queued behind a held read leaves the estimate no view"
        );
    }

    #[test]
    fn group_columns_past_the_key_space_decline_before_a_column_is_read() {
        use super::super::writer::{ColSource, ColumnMapping};
        let schema = (0..6)
            .fold(SchemaBuilder::new("t"), |schema, at| {
                schema.column(format!("c{at}"), DataType::Integer, true, at == 0)
            })
            .build();
        let mut builder = VolumeBuilder::with_capacity(&schema, 2000);
        for id in 0..2000 {
            builder.add_row(id, &Row::from_values(vec![Value::Integer(id); 6]));
        }
        let dir = tempfile::tempdir().unwrap();
        let written =
            super::super::io::write_volume_to_disk(dir.path(), "t", 1, &builder.finish().unwrap())
                .unwrap();
        let vol = super::super::io::read_volume_from_disk(&written).unwrap();
        let mapping = ColumnMapping {
            sources: (0..6).map(ColSource::Volume).collect(),
            names: Vec::new(),
            is_identity: true,
        };
        let keys = (0..6).map(GroupBy::column).collect::<Vec<_>>();
        let declined = ManyGroups::of(&vol, &mapping, &schema, &keys).unwrap();
        assert!(declined.is_none(), "2001^6 keys pass u64");
        assert!(
            (0..6).all(|at| vol.columns.resident(at).is_none()),
            "no column is decoded for a declined key"
        );
        assert!(ManyGroups::of(&vol, &mapping, &schema, &keys[1..3])
            .unwrap()
            .is_some());
        assert!(
            vol.columns.resident(1).is_some(),
            "a key that fits reads its columns"
        );
    }
}
