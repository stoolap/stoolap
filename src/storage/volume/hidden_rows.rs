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
/// Bits the marks may take for each row the read may ask for
const BITS_PER_ROW: u64 = 64;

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

    /// Bits from the smallest to the largest id, None when the rows are too
    /// few for them
    fn span(&self) -> Option<usize> {
        let (low, high) = (self.low.load(Relaxed), self.high.load(Relaxed));
        let span = u64::try_from(high.checked_sub(low)?).ok()?.checked_add(1)?;
        let most = (self.rows.load(Relaxed) as u64).saturating_mul(BITS_PER_ROW);
        usize::try_from(span).ok().filter(|_| span <= most)
    }

    /// What marking still costs, less what was spent asking since; None when
    /// the ids are too far apart to be marked
    fn marking_cost(&self) -> Option<usize> {
        if self.marks.get().is_some() {
            return Some(0);
        }
        self.span()?;
        Some(self.len().saturating_mul(MARK_COST))
    }

    /// How to find the hidden rows of a volume whose `rows` rows are all read
    pub(super) fn way_for(&self, ids: &RowIds, rows: usize) -> Way {
        let left = (self.begin(rows) + rows).max(1);
        let locate = self.len().saturating_mul(ids.search_cost());
        let ask = rows.saturating_mul(LOOKUP_COST);
        let marks = self.marking_cost().map_or(usize::MAX, |cost| {
            let unpaid = cost.saturating_sub(self.asked.load(Relaxed) * LOOKUP_COST);
            // The volumes to come share the marks
            let share = (unpaid as u64).saturating_mul(rows as u64) / left as u64;
            share as usize + rows * ids.marks_cost() + rows / 128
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
        let low = self.low.load(Relaxed);
        let span = self.span().unwrap_or(0);
        let mut words = vec![0u64; span.div_ceil(64)].into_boxed_slice();
        let mut mark = |id: i64| {
            let at = id.wrapping_sub(low) as usize;
            if at < span {
                words[at >> 6] |= 1 << (at & 63);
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
        Ok(Marks { low, words })
    }
}

/// A bit for each id from `low` on, set for a hidden one
pub(super) struct Marks {
    low: i64,
    words: Box<[u64]>,
}

impl Marks {
    #[inline(always)]
    fn word(&self, at: usize) -> u64 {
        self.words.get(at).copied().unwrap_or(0)
    }

    /// Which of the ids at `positions`, 64 of them at most, are hidden: bit
    /// 0 for the first. `scratch` takes the ids that must be unpacked
    #[inline]
    pub(super) fn hidden(
        &self,
        ids: &RowIds,
        positions: std::ops::Range<usize>,
        scratch: &mut Vec<i64>,
    ) -> u64 {
        if let Some((start, _)) = ids.as_range() {
            let first = (start + positions.start as i64).wrapping_sub(self.low) as usize;
            let (at, shift) = (first >> 6, first & 63);
            return self.word(at) >> shift | self.word(at + 1) << 1 << (63 - shift);
        }
        ids.copy_into(positions, scratch);
        let hidden = |id: &i64| {
            let at = id.wrapping_sub(self.low) as usize;
            self.word(at >> 6) >> (at & 63) & 1
        };
        scratch.iter().rfold(0, |bits, id| bits << 1 | hidden(id))
    }
}
