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

use super::*;
/// What a volume's side file decided for a read: the volume goes through
/// the scan, has no candidate at all, or is read at the walk's positions
pub(super) enum SideDecision {
    Scan,
    Empty,
    Walk(Box<super::secondary::SidePlan>),
}

/// Whether a volume's side file is asked for a key range at all, decided
/// from the directory before any page is read
pub(super) enum SideAdmission {
    Empty,
    Scan,
    Probe(Arc<super::secondary::IndexFile>),
}

/// What a read asks of the volumes' side files, worked out once per read:
/// the index the comparisons bound and its key range
pub(super) struct SideAsk {
    pub(super) def: SideIndexDef,
    pub(super) keys: AskKeys,
}

/// Every index a read's comparisons bound, the one asked when no side file
/// counts first
pub(super) type SideAsks = smallvec::SmallVec<[SideAsk; 2]>;

/// What a filter's comparisons ask of every volume, prepared once per read
pub(super) struct ReachAsks<'a> {
    pub(super) comparisons: &'a [(&'a str, crate::core::Operator, &'a Value)],
    bloom_hashes: Vec<Option<u64>>,
    sides: SideAsks,
    unique_keys: Vec<UniqueKey<'a>>,
}

/// The rows of one volume a filter can match, decided before its data is
/// read: a built unique index's positions, else the range zone maps and an
/// equality on a sorted column leave, walked through the side file when it
/// counts fewer rows
pub(super) struct VolumeReach {
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) walk: Option<Box<super::secondary::SidePlan>>,
    pub(super) positions: Option<Vec<usize>>,
}

/// A volume's reach with the range its zone maps, blooms and sorted columns
/// leave before any index is asked, None when they rule the volume out
pub(super) type PrunedReach = (Option<(usize, usize)>, Option<VolumeReach>);

impl VolumeReach {
    /// Calls `each` with every position the reach names: its positions, its
    /// opened `walk`'s, or those of `range` when it has neither
    pub(super) fn each_position(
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
pub(super) enum HotDecides {
    Gathered(KeySet<i64>),
    ByRow(Deadline),
}

/// A walk naming fewer sealed rows than the hot rows over this asks each
/// row of the hot store instead of gathering every hot id
const HOT_BY_ROW_SHARE: usize = 8;

/// A volume a walk reaches, loaded, with the range its reach reads once loaded
pub(super) struct WalkVolume<'v> {
    pub(super) seg_id: u64,
    pub(super) cs: &'v super::manifest::ColdSegment,
    pub(super) vol: Arc<FrozenVolume>,
    pub(super) reach: VolumeReach,
    pub(super) range: (usize, usize),
}

impl WalkVolume<'_> {
    /// The rows the reach names, its loaded range's when it names no positions
    pub(super) fn candidates(&self) -> usize {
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
    pub(super) fn each_candidate(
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
                    crate::storage::failpoints::volume::write_group_visibility_probed();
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
                crate::storage::failpoints::volume::write_group_narrowed(candidates.len());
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

#[cold]
pub(super) fn side_read_failed(error: std::io::Error) -> crate::core::Error {
    crate::core::Error::internal(format!("side index read failed: {error}"))
}

/// A visit of each side index definition a table holds
pub(super) type SideDefs<'a> = &'a dyn Fn(&mut dyn FnMut(SideIndexDef));

thread_local! {
    /// Each ask's estimated positions in the volume being decided, with its
    /// place among the asks: one buffer a thread keeps for every volume it
    /// decides, so the ordering allocates nothing per volume
    static COUNTED_ASKS: std::cell::Cell<Vec<(u64, usize)>> = const {
        std::cell::Cell::new(Vec::new())
    };
}

pub(super) enum AskKeys {
    /// An ordered i64 entry's keys in `[low, high]`, empty when low is above
    I64(i64, i64),
    /// An ordered-bytes entry's keys in a byte range
    Bytes(ByteRange, Capability),
}

impl AskKeys {
    pub(super) fn range(&self) -> KeyRange<'_> {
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
pub(super) fn positions_of(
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
pub(super) enum KeyRange<'a> {
    I64(i64, i64),
    Bytes {
        lower: &'a [u8],
        upper: Option<&'a [u8]>,
        capability: Capability,
    },
}

impl KeyRange<'_> {
    pub(super) fn capability(&self) -> Capability {
        match self {
            KeyRange::I64(low, high) if low == high => Capability::Equality,
            KeyRange::I64(..) => Capability::Range,
            KeyRange::Bytes { capability, .. } => *capability,
        }
    }
}

/// The index serves a volume when the candidates are at most this share
/// of its rows: one in twenty to start, to be measured
pub(super) const SIDE_SCAN_SHARE: u64 = super::secondary::SCAN_SHARE;

/// A side file read that failed is the statement's error
pub(super) fn side_error(error: std::io::Error) -> crate::core::Error {
    crate::core::Error::internal(format!("side index read failed: {error}"))
}

/// Starts a decided walk for a loop that reads the volume now; refused,
/// the volume goes through the scan, counted
pub(super) fn start_walk(
    plan: &super::secondary::SidePlan,
) -> Result<Option<super::secondary::SideWalk>> {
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

impl SegmentedTable {
    /// The volumes of `volumes` a walk has not walked whole yet that `asks`
    /// reach, each loaded with the rows its reach names, a cold one through
    /// `snap`'s captured owner; `deadline` is checked before each volume
    pub(super) fn walk_reaches<'v>(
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
    pub(super) fn open_walk(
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
    pub(super) fn hot_decides(&self, candidates: usize, deadline: Deadline) -> Result<HotDecides> {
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
        crate::storage::failpoints::volume::hot_ids_gathered_for_write();
        self.segment_mgr
            .insert_pending_tombstones_into(self.pending(), &mut hot_skip);
        Ok(HotDecides::Gathered(hot_skip))
    }

    /// Pre-compute bloom filter hashes for equality comparisons.
    /// Call once before the volume loop to avoid redundant hashing per volume.
    pub(super) fn precompute_bloom_hashes(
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
    pub(super) fn side_decision(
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
                crate::storage::failpoints::volume::side_scan_decided();
            }
            return scanned(&READS.cost_scans);
        }
        READS.count(&READS.candidates, count);
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::side_walk_decided(count);
        drop(reader);
        Ok(SideDecision::Walk(Box::new(SidePlan::new(
            Arc::clone(&side),
            def.identity,
            range,
        ))))
    }

    /// The single-column ordered index on schema column `column`, the one of
    /// smaller identity among several
    pub(super) fn order_side_def(&self, column: usize) -> Option<SideIndexDef> {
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
    pub(super) fn side_positions(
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
    pub(super) fn unique_decision(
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
                    crate::storage::failpoints::volume::unique_read_candidates(positions.len());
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
    pub(super) fn side_bounds<'d>(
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
    pub(super) fn i64_bounds(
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
    pub(super) fn may_hold_unkeyed_nan(
        cs: &super::manifest::ColdSegment,
        def: &SideIndexDef,
    ) -> bool {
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
    pub(super) fn range_misses_nan(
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
    pub(super) fn side_admits(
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
                crate::storage::failpoints::volume::side_scan_decided();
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
    pub(super) fn side_asks(
        &self,
        comparisons: &[(&str, crate::core::Operator, &Value)],
    ) -> SideAsks {
        let defs = |each: &mut dyn FnMut(SideIndexDef)| self.hot.for_each_side_index_def(each);
        Self::side_asks_of(self.hot.schema(), &defs, comparisons)
    }

    /// `side_asks` over the side index definitions `defs` visits, the
    /// columns of `schema`
    pub(super) fn side_asks_of(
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
    pub(super) fn text_probe_def<'d>(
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

    /// Whether binary search on a sorted column already narrowed `vol` to
    /// `start..end`, no more rows than one side file window reads, so the
    /// range is scanned and the side file is not asked
    fn range_beats_side(vol: &FrozenVolume, start: usize, end: usize) -> bool {
        (start > 0 || end < vol.meta.row_count) && end - start <= super::secondary::SIDE_WINDOW
    }

    /// Whether no row of `vol` can pass `comparisons`, and the rows that may.
    /// A caller that `drops_proved` comparisons reads no cell of one, so its
    /// sorted column is not searched; the others test it on each row anyway
    pub(super) fn prune_volume(
        vol: &FrozenVolume,
        mapping: &super::writer::ColumnMapping,
        comparisons: &[(&str, crate::core::Operator, &Value)],
        bloom_hashes: &[Option<u64>],
        drops_proved: bool,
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
                if vol.is_sorted(col_idx)
                    && !vol.is_cold()
                    && !(drops_proved
                        && op != crate::core::Operator::Eq
                        && vol.meta.all_pass(col_idx, op, value))
                {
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

    /// What `comparisons` ask of every volume of this table
    pub(super) fn reach_asks<'a>(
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
    pub(super) fn volume_reach(
        &self,
        cs: &super::manifest::ColdSegment,
        asks: &ReachAsks<'_>,
    ) -> Result<Option<VolumeReach>> {
        Ok(self.volume_reach_pruned(cs, asks, &|_| true)?.1)
    }

    /// `volume_reach`, with the range the zone maps, blooms and sorted
    /// columns leave before any index is asked, None when they rule the
    /// volume out; no index is asked for a range `holds` finds empty
    pub(super) fn volume_reach_pruned(
        &self,
        cs: &super::manifest::ColdSegment,
        asks: &ReachAsks<'_>,
        holds: &dyn Fn((usize, usize)) -> bool,
    ) -> Result<PrunedReach> {
        let vol = &cs.volume;
        let comparisons = asks.comparisons;
        let (should_skip, start, end) =
            Self::prune_volume(vol, &cs.mapping, comparisons, &asks.bloom_hashes, false)?;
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
    pub(super) fn reach_range(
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
        let (_, s, e) = Self::prune_volume(
            vol,
            &cs.mapping,
            asks.comparisons,
            &asks.bloom_hashes,
            false,
        )?;
        let (s, e) = Self::narrow_to_equalities(vol, &cs.mapping, asks.comparisons, s, e)?;
        // Narrowings that share no row leave nothing to read
        Ok((s < e).then_some((s, e)))
    }
}
