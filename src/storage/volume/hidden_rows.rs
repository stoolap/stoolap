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

//! The rows one read of a table passes over in its volumes, by row id. A
//! read that asks for enough of them marks every such id in bits once, and
//! its volumes then read a bit in place of a hash lookup per row

use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering::Relaxed};
use std::sync::OnceLock;

use super::manifest::TombstoneSet;
use super::row_ids::{RowIds, LOOKUP_COST};
use crate::common::deadline::{Deadline, DeadlineSite};
use crate::common::KeySet;
use crate::core::Result;

/// What marking one id costs, in the unit of `LOOKUP_COST`
const MARK_COST: usize = 1;
/// Rows a scan asks for one by one before it may mark, over the marks' own
/// cost: a short read then never allocates the bits
const SHORT_READ: usize = 1024;
/// Rows a scan asks for at once when the first it asked for did not end it
const THEN_ASKED: usize = 8;
/// Bits the marks may take for each row the read may ask for
const BITS_PER_ROW: u64 = 64;
/// Bits the marks may take however far the ids lie apart, 1 MiB, or these for
/// each tombstone when that is more. Ids that need more share a bit with the
/// ones next to them, and a row whose bit is set is looked up
const MOST_BITS: u64 = 1 << 23;
const BITS_PER_TOMBSTONE: u64 = 8;

/// The ids one read of a table passes over in its volumes, shared by all of
/// them: one view's, so a statement that reads the table twice has two
pub struct HiddenRows {
    /// Of these, the ones whose commit the read sees
    pub tombstones: TombstoneSet,
    /// Ids with a hot version, and the transaction's own deletes
    pub others: KeySet<i64>,
    /// The smallest and the largest id of the volumes to read
    low: AtomicI64,
    high: AtomicI64,
    /// Rows of those volumes, and how many of them were begun
    rows: AtomicUsize,
    begun: AtomicUsize,
    /// Rows asked for one by one so far
    asked: AtomicUsize,
    marks: OnceLock<Result<Marks>>,
}

/// How a volume's hidden rows are found for the least work
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Way {
    /// Each hidden id is searched for in the volume
    Locate,
    /// Each row's id is read from the marks
    Marks,
    /// Each row's id is looked up
    Ask,
}

impl HiddenRows {
    pub fn new(tombstones: TombstoneSet, others: KeySet<i64>) -> Self {
        Self {
            tombstones,
            others,
            low: AtomicI64::new(i64::MAX),
            high: AtomicI64::new(i64::MIN),
            rows: AtomicUsize::new(0),
            begun: AtomicUsize::new(0),
            asked: AtomicUsize::new(0),
            marks: OnceLock::new(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tombstones.is_empty() && self.others.is_empty()
    }

    fn len(&self) -> usize {
        self.tombstones.len() + self.others.len()
    }

    /// Adds `rows` rows of a volume with these ids to what the read may ask
    /// for. Every volume is added before the first is read
    pub(super) fn will_read(&self, ids: &RowIds, rows: usize) {
        if self.is_empty() {
            return;
        }
        if let Some((low, high)) = ids.bounds() {
            self.low.fetch_min(low, Relaxed);
            self.high.fetch_max(high, Relaxed);
        }
        self.rows.fetch_add(rows, Relaxed);
    }

    /// Begins `rows` rows, read or passed over whole, and gives how many are
    /// left after them
    pub(super) fn begin(&self, rows: usize) -> usize {
        let begun = self.begun.fetch_add(rows, Relaxed);
        (self.rows.load(Relaxed)).saturating_sub(begun.saturating_add(rows))
    }

    /// How many bits the smallest to the largest id take, and the shift that
    /// turns an id's distance from the smallest into its bit; None when the
    /// rows are too few for them
    fn extent(&self) -> Option<(usize, u32)> {
        let (low, high) = (self.low.load(Relaxed), self.high.load(Relaxed));
        let last = u64::try_from(high.checked_sub(low)?).ok()?;
        let for_rows = (self.rows.load(Relaxed) as u64).saturating_mul(BITS_PER_ROW);
        let most = MOST_BITS.max(self.tombstones.len() as u64 * BITS_PER_TOMBSTONE);
        // Whole words, so the last one stays within the bytes too
        let most = most & !63;
        let shift = u64::BITS - (last / most).leading_zeros();
        (last < for_rows).then_some(((last >> shift) as usize + 1, shift))
    }

    /// How many of the rows are looked up although the marks are read, when
    /// the hidden ids lie evenly: those hidden, and those whose bit another
    /// id set. None when that is most of the rows
    fn asked_again(&self) -> Option<u64> {
        let (bits, shift) = self.extent()?;
        if shift == 0 {
            return Some(0);
        }
        let (rows, hidden) = (self.rows.load(Relaxed) as u64, self.len() as u64);
        let again = hidden.saturating_add(rows.saturating_mul(hidden) / bits as u64);
        (again <= rows / 2).then_some(again)
    }

    /// What marking still costs a volume with these ids; None when it reads
    /// no marks: they lie too far apart, or the volume was not added
    fn marking_cost(&self, ids: &RowIds) -> Option<usize> {
        let (low, high) = ids.bounds()?;
        if self.low.load(Relaxed) > low || self.high.load(Relaxed) < high {
            return None;
        }
        self.asked_again()?;
        Some(match self.marks.get() {
            Some(_) => 0,
            None => self.len().saturating_mul(MARK_COST),
        })
    }

    /// How to find the hidden rows of a volume whose `rows` rows are all read
    pub(super) fn way_for(&self, ids: &RowIds, rows: usize) -> Way {
        let left = (self.begin(rows) + rows).max(1);
        let locate = self.len().saturating_mul(ids.search_cost());
        let ask = rows.saturating_mul(LOOKUP_COST);
        let marks = self.marking_cost(ids).map_or(usize::MAX, |cost| {
            let unpaid = cost.saturating_sub(self.asked.load(Relaxed) * LOOKUP_COST);
            // The volumes to come share the marks
            let share = (unpaid as u64).saturating_mul(rows as u64) / left as u64;
            let all = self.rows.load(Relaxed).max(1) as u64;
            let again = self
                .asked_again()
                .unwrap_or(all)
                .saturating_mul(rows as u64)
                / all;
            share as usize + rows * ids.marks_cost() + rows / 128 + again as usize * LOOKUP_COST
        });
        if locate <= marks.min(ask) {
            Way::Locate
        } else if marks <= ask {
            Way::Marks
        } else {
            self.asked.fetch_add(rows, Relaxed);
            Way::Ask
        }
    }

    /// How many of the next `rows` rows a scan asks for one by one before it
    /// reads the marks, `usize::MAX` for all of them. A scan may stop at any
    /// row, so it marks only once it has asked for what that costs, and only
    /// for as many rows more
    // Asked once for a row group: inlined, it costs the scan's loop registers
    #[inline(never)]
    pub(super) fn asks_before_marks(
        &self,
        ids: &RowIds,
        rows: usize,
        asked_before: usize,
    ) -> usize {
        let later = self.begin(rows);
        let asked = self.record_scan_asks(asked_before);
        let cost = match self.marking_cost(ids) {
            None => return usize::MAX,
            Some(0) => return 0,
            Some(cost) => cost / LOOKUP_COST + SHORT_READ,
        };
        let before = cost.saturating_sub(asked);
        match before < rows && rows - before + later >= cost {
            true => before,
            false => usize::MAX,
        }
    }

    pub(super) fn record_scan_asks(&self, rows: usize) -> usize {
        if rows == 0 {
            self.asked.load(Relaxed)
        } else {
            self.asked.fetch_add(rows, Relaxed) + rows
        }
    }

    /// Whether the row id is hidden from a read that sees the commits `sees`
    /// does
    #[inline]
    pub(super) fn hides(&self, id: i64, sees: impl Fn(u64) -> bool) -> bool {
        self.tombstones.get(&id).is_some_and(sees) || self.others.contains(&id)
    }

    /// [`Self::hides`] of the ids at `positions`, 64 of them at most: bit 0
    /// for the first
    pub(super) fn ask(
        &self,
        ids: &RowIds,
        positions: std::ops::Range<usize>,
        sees: impl Fn(u64) -> bool,
    ) -> u64 {
        if self.is_empty() {
            return 0;
        }
        if positions.len() == 1 {
            return u64::from(self.hides(ids.at(positions.start), sees));
        }
        let mut room = [0; 64];
        let ids = ids_at(ids, positions, &mut room);
        let mut gone = self.tombstones.among(ids, sees);
        if !self.others.is_empty() {
            for (at, id) in ids.iter().enumerate() {
                gone |= u64::from(self.others.contains(id)) << at;
            }
        }
        gone
    }

    /// The marks of every id hidden from a read that sees the commits `sees`
    /// does, made by the first to ask
    pub(super) fn marks(&self, sees: impl Fn(u64) -> bool, deadline: Deadline) -> Result<&Marks> {
        let marks = self.marks.get_or_init(|| self.mark(sees, deadline));
        marks.as_ref().map_err(Clone::clone)
    }

    #[cold]
    #[inline(never)]
    fn mark(&self, sees: impl Fn(u64) -> bool, deadline: Deadline) -> Result<Marks> {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::hidden_rows_marked();
        let (bits, shift) = self.extent().unwrap_or((0, 0));
        let words = match shift {
            0 => self.words(bits, |far| far, sees, deadline)?,
            _ => self.words(bits, |far| far >> shift, sees, deadline)?,
        };
        let low = self.low.load(Relaxed);
        Ok(Marks { low, shift, words })
    }

    /// `bits` bits, set where `place` puts a hidden id by its distance from
    /// the smallest
    #[inline(always)]
    fn words(
        &self,
        bits: usize,
        place: impl Fn(u64) -> u64,
        sees: impl Fn(u64) -> bool,
        deadline: Deadline,
    ) -> Result<Box<[u64]>> {
        let low = self.low.load(Relaxed);
        let mut words = vec![0u64; bits.div_ceil(64)].into_boxed_slice();
        let mut mark = |id: i64| {
            // Compared at 64 bits: a 32-bit `usize` would fold a far id onto a near one
            let at = place(id.wrapping_sub(low) as u64);
            if at < bits as u64 {
                words[(at >> 6) as usize] |= 1 << (at & 63);
            }
        };
        for run in self.tombstones.chunks() {
            deadline.charge(DeadlineSite::StorageRead, run.len())?;
            for (id, seq) in run {
                if sees(seq) {
                    mark(id);
                }
            }
        }
        let mut unpaid = 0;
        for &id in &self.others {
            deadline.charge_one(DeadlineSite::StorageRead, &mut unpaid)?;
            mark(id);
        }
        Ok(words)
    }

    /// Which of the ids at `positions`, 64 of them at most, are hidden from a
    /// read that sees the commits `sees` does: bit 0 for the first. `marks`
    /// are the read's own; where ids share a bit, those set are looked up
    #[inline(always)]
    pub(super) fn marked(
        &self,
        marks: &Marks,
        ids: &RowIds,
        positions: std::ops::Range<usize>,
        sees: impl Fn(u64) -> bool,
    ) -> u64 {
        match marks.shift {
            0 => marks.hidden(ids, positions),
            _ => self.marked_or_asked(marks, ids, positions, sees),
        }
    }

    #[inline(never)]
    fn marked_or_asked(
        &self,
        marks: &Marks,
        ids: &RowIds,
        positions: std::ops::Range<usize>,
        sees: impl Fn(u64) -> bool,
    ) -> u64 {
        let mut room = [0; 64];
        let ids = ids_at(ids, positions, &mut room);
        let mut maybe = marks.near(ids);
        let mut gone = 0;
        while maybe != 0 {
            let at = maybe.trailing_zeros();
            maybe &= maybe - 1;
            gone |= u64::from(self.hides(ids[at as usize], &sees)) << at;
        }
        gone
    }
}

/// The lowest `count` bits, 64 at most
#[inline(always)]
fn first_bits(count: usize) -> u64 {
    u64::MAX.checked_shr(64 - count as u32).unwrap_or(0)
}

/// The ids at `positions`, 64 of them at most, unpacked into `room`
#[inline(always)]
fn ids_at<'a>(
    ids: &RowIds,
    positions: std::ops::Range<usize>,
    room: &'a mut [i64; 64],
) -> &'a [i64] {
    let out = &mut room[..positions.len()];
    ids.copy_to(positions, out);
    out
}

/// The rows a scan shows among 64 of them at most
#[derive(Default)]
pub(super) struct ShownWindow {
    start: usize,
    end: usize,
    bits: u64,
}

impl ShownWindow {
    /// The rows at `positions` as the marks tell
    pub(super) fn read(
        &mut self,
        (hidden, marks, sees): (&HiddenRows, &Marks, impl Fn(u64) -> bool),
        ids: &RowIds,
        positions: std::ops::Range<usize>,
    ) {
        (self.start, self.end) = (positions.start, positions.end);
        let shown = first_bits(positions.len());
        self.bits = shown & !hidden.marked(marks, ids, positions, sees);
    }

    /// The rows at `positions`, the id of each looked up
    pub(super) fn ask(
        &mut self,
        (hidden, sees): (&HiddenRows, impl Fn(u64) -> bool),
        ids: &RowIds,
        positions: std::ops::Range<usize>,
    ) {
        (self.start, self.end) = (positions.start, positions.end);
        let shown = first_bits(positions.len());
        self.bits = shown & !hidden.ask(ids, positions, sees);
    }

    /// How many rows to ask for next: one at first, for a scan may stop at
    /// it, then more each time
    pub(super) fn ahead(&self) -> usize {
        match self.end - self.start {
            0 => 1,
            asked => (asked * 2).clamp(THEN_ASKED, 64),
        }
    }

    /// The first run of rows shown from `at` on and below `end`, past which
    /// `at` then stands; `load` loads the rows it is given into the window:
    /// the `wanted` the read has yet to take, and few past them
    pub(super) fn next_run(
        &mut self,
        at: &mut usize,
        end: usize,
        wanted: usize,
        mut load: impl FnMut(&mut Self, std::ops::Range<usize>) -> Result<()>,
    ) -> Result<Option<std::ops::Range<usize>>> {
        while *at < end {
            match self.next_from(*at) {
                Some(shown) => {
                    let ahead = self.bits >> (shown - self.start);
                    *at = shown + ahead.trailing_ones() as usize;
                    return Ok(Some(shown..*at));
                }
                None if *at < self.end => *at = self.end,
                None => {
                    let most = wanted.clamp(2 * THEN_ASKED, 64);
                    let rows = self.ahead().clamp(wanted.min(64), most);
                    load(self, *at..end.min(*at + rows))?;
                }
            }
        }
        Ok(None)
    }

    #[inline(always)]
    pub(super) fn end(&self) -> usize {
        self.end
    }

    /// The first row shown from position `at` of the window on
    #[inline(always)]
    pub(super) fn next_from(&self, at: usize) -> Option<usize> {
        let ahead = self.bits.checked_shr((at - self.start) as u32)?;
        (ahead != 0).then(|| at + ahead.trailing_zeros() as usize)
    }
}

/// A bit for each `1 << shift` ids from `low` on, set when one is hidden
pub(super) struct Marks {
    low: i64,
    shift: u32,
    words: Box<[u64]>,
}

impl Marks {
    /// Which of `ids`, 64 at most, have their bit set: bit 0 for the first
    #[inline(always)]
    fn near(&self, ids: &[i64]) -> u64 {
        ids.iter().rfold(0, |bits, id| {
            let at = id.wrapping_sub(self.low) as u64 >> self.shift;
            bits << 1 | self.word((at >> 6) as usize) >> (at & 63) & 1
        })
    }

    #[inline(always)]
    fn word(&self, at: usize) -> u64 {
        self.words.get(at).copied().unwrap_or(0)
    }

    /// Which of the ids at `positions`, 64 of them at most, are hidden: bit
    /// 0 for the first
    #[inline]
    pub(super) fn hidden(&self, ids: &RowIds, positions: std::ops::Range<usize>) -> u64 {
        if let Some((start, _)) = ids.as_range() {
            let first = (start + positions.start as i64).wrapping_sub(self.low) as usize;
            let (at, shift) = (first >> 6, first & 63);
            let bits = self.word(at) >> shift | self.word(at + 1) << 1 << (63 - shift);
            return bits & first_bits(positions.len());
        }
        let hidden = |id: &i64| {
            let at = id.wrapping_sub(self.low) as usize;
            self.word(at >> 6) >> (at & 63) & 1
        };
        let mut room = [0; 64];
        let ids = ids_at(ids, positions, &mut room);
        ids.iter().rfold(0, |bits, id| bits << 1 | hidden(id))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::volume::manifest::SegmentManager;

    /// The tombstones of `ids`, each with sequence 1
    fn tombstones(ids: &[i64]) -> TombstoneSet {
        let mgr = SegmentManager::new("t", None);
        mgr.add_tombstones(ids, 1);
        mgr.tombstone_set()
    }

    fn hidden(ids: &[i64], others: &[i64], volumes: &[&RowIds]) -> HiddenRows {
        let hidden = HiddenRows::new(tombstones(ids), others.iter().copied().collect());
        for ids in volumes {
            hidden.will_read(ids, ids.len());
        }
        hidden
    }

    /// The positions of `ids` the marks hide, read in windows of 64
    fn hidden_positions(marks: &Marks, ids: &RowIds) -> Vec<usize> {
        let mut found = Vec::new();
        for from in (0..ids.len()).step_by(64) {
            let positions = from..(from + 64).min(ids.len());
            let bits = marks.hidden(ids, positions);
            found.extend((0..64).filter(|k| bits >> k & 1 == 1).map(|k| from + k));
        }
        found
    }

    #[test]
    fn every_form_of_ids_reads_its_hidden_rows_from_one_marking() {
        let range = RowIds::range(1_000, 130);
        let packed = RowIds::from((0..200).map(|i| 1_130 + i * 3).collect::<Vec<_>>());
        let unordered = RowIds::from(vec![2_000, 1_900, 1_950]);
        // 999 and 2,001 are no volume's; 1,131 is between two packed ids
        let hidden = hidden(
            &[999, 1_000, 1_063, 1_064, 1_129, 1_130, 1_131, 1_322, 2_001],
            &[1_100, 1_727, 1_950],
            &[&range, &packed, &unordered],
        );
        let marks = hidden.marks(|_| true, Deadline::NONE).unwrap();
        assert_eq!(hidden_positions(marks, &range), [0, 63, 64, 100, 129]);
        assert_eq!(hidden_positions(marks, &packed), [0, 64, 199]);
        assert_eq!(hidden_positions(marks, &unordered), [2]);
    }

    #[test]
    fn ids_that_share_a_bit_are_told_apart_by_a_lookup() {
        let near: Vec<i64> = (0..64).collect();
        let ids = RowIds::from([near.as_slice(), &[1 << 26]].concat());
        let hidden = HiddenRows::new(tombstones(&[1, 3, 40]), [5].into_iter().collect());
        hidden.will_read(&ids, 1 << 21);
        let marks = hidden.marks(|_| true, Deadline::NONE).unwrap();
        // 16 ids for a bit: 0..16 and 32..48 have theirs set
        assert_eq!(marks.near(&near), 0xffff_0000_ffff);
        let gone = |sees| hidden.marked(marks, &ids, 0..64, |_| sees);
        assert_eq!(gone(true), 1 << 1 | 1 << 3 | 1 << 5 | 1 << 40);
        assert_eq!(gone(false), 1 << 5);
        assert_eq!(hidden.marked(marks, &ids, 64..65, |_| true), 0);
    }

    #[test]
    fn marks_take_a_mebibyte_or_a_byte_for_each_tombstone_at_most() {
        let words = |tombstones: &TombstoneSet, last: i64| {
            let hidden = HiddenRows::new(tombstones.clone(), KeySet::default());
            hidden.will_read(&RowIds::range(0, 1), 1 << 30);
            hidden.will_read(&RowIds::range(last, 1), 1);
            let marks = hidden.marks(|_| true, Deadline::NONE).unwrap();
            (marks.words.len(), marks.shift)
        };
        let few = tombstones(&[7]);
        assert_eq!(words(&few, (1 << 23) - 1), (1 << 17, 0));
        assert_eq!(words(&few, 1 << 23), ((1 << 16) + 1, 1));
        assert_eq!(words(&few, (1 << 36) - 1), (1 << 17, 13));
        let many = tombstones(&(0..1_100_000).collect::<Vec<_>>());
        assert_eq!(words(&many, 8_799_999), (137_500, 0));
        assert_eq!(words(&many, 8_800_000), (68_751, 1));
        // 1_100_001 bytes hold no word more
        let one_more = tombstones(&(0..1_100_001).collect::<Vec<_>>());
        assert_eq!(words(&one_more, 8_799_999), (137_500, 0));
        assert_eq!(words(&one_more, 8_800_007), (68_751, 1));
    }

    #[test]
    fn a_tombstone_the_read_does_not_see_is_not_marked() {
        let ids = RowIds::range(0, 100);
        let hidden = hidden(&[3, 4], &[5], &[&ids]);
        let marks = hidden.marks(|_| false, Deadline::NONE).unwrap();
        assert_eq!(hidden_positions(marks, &ids), [5]);
    }

    #[test]
    fn threads_that_read_together_mark_once() {
        let ids = RowIds::range(0, 100_000);
        let gone: Vec<i64> = (0..50_000).collect();
        let hidden = hidden(&gone, &[], &[&ids]);
        let marked = AtomicUsize::new(0);
        let sees = |_| marked.fetch_add(1, Relaxed) < usize::MAX;
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    let marks = hidden.marks(sees, Deadline::NONE).unwrap();
                    assert_eq!(hidden_positions(marks, &ids).len(), 50_000);
                });
            }
        });
        assert_eq!(marked.into_inner(), 50_000);
    }

    #[test]
    fn a_marking_stops_at_the_deadline() {
        let ids = RowIds::range(0, 100_000);
        let gone: Vec<i64> = (0..50_000).collect();
        let hidden = hidden(&gone, &[], &[&ids]);
        let marked = AtomicUsize::new(0);
        let sees = |_| marked.fetch_add(1, Relaxed) < usize::MAX;
        let past = Deadline::at(Some(crate::common::time_compat::Instant::now()));
        for _ in 0..2 {
            let stopped = hidden.marks(sees, past).map(|_| ());
            assert_eq!(stopped, Err(crate::core::Error::QueryCancelled));
        }
        assert!(marked.into_inner() < 5_000);
    }

    #[test]
    fn a_volume_reads_marks_only_where_they_cover_its_ids() {
        let near = RowIds::range(0, 10_000);
        let gone: Vec<i64> = (0..5_000).collect();
        let far = RowIds::range(1 << 40, 10_000);
        let apart = hidden(&gone, &[], &[&near, &far]);
        assert_eq!(apart.way_for(&near, 10_000), Way::Locate);
        assert_eq!(apart.asks_before_marks(&far, 10_000, 0), usize::MAX);
        let alone = hidden(&gone, &[], &[&near]);
        assert_eq!(alone.asks_before_marks(&near, 5_000, 0), 2_274);
        assert_eq!(
            alone.asks_before_marks(&far, 5_000, 0),
            usize::MAX,
            "not added"
        );
    }

    #[test]
    fn an_aggregate_takes_the_way_that_costs_least() {
        let range = RowIds::range(0, 10_000);
        let packed = RowIds::from((0..10_000).map(|i| i * 3).collect::<Vec<_>>());
        let few: Vec<i64> = (0..10).collect();
        let many: Vec<i64> = (0..9_000).collect();
        assert_eq!(
            hidden(&few, &[], &[&range]).way_for(&range, 10_000),
            Way::Locate
        );
        assert_eq!(
            hidden(&few, &[], &[&packed]).way_for(&packed, 10_000),
            Way::Locate
        );
        assert_eq!(
            hidden(&many, &[], &[&packed]).way_for(&packed, 10_000),
            Way::Marks
        );
        // Two volumes share the marks, where each would search for every id
        let next = RowIds::range(10_000, 10_000);
        let both = hidden(&many, &[], &[&range, &next]);
        assert_eq!(both.way_for(&range, 10_000), Way::Marks);
    }
}
