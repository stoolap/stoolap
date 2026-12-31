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
use crate::storage::volume::hidden_rows::Way;

/// The tombstones and the volumes an aggregate reads, taken together
pub(super) type ColdView = (TombstoneSet, Arc<Vec<(u64, super::manifest::ColdSegment)>>);

/// How many positions below `rows` have their bit set
pub(super) fn shown_count(bits: &[u64], rows: usize) -> u64 {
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
pub(super) struct ShownPositions<'a> {
    pub(super) bits: Option<&'a [u64]>,
    pub(super) rows: usize,
    /// The next word to read, the first position of the word in hand, and
    /// its bits not yet handed out
    pub(super) at: usize,
    pub(super) base: usize,
    pub(super) word: u64,
}

impl<'a> ShownPositions<'a> {
    /// Those of `positions` whose bit is set
    pub(super) fn within(bits: &'a [u64], positions: std::ops::Range<usize>) -> Self {
        let first = positions.start / 64;
        let word = bits.get(first).unwrap_or(&0);
        Self {
            bits: Some(bits),
            rows: positions.end,
            at: first + 1,
            base: first * 64,
            word: word & u64::MAX << (positions.start % 64),
        }
    }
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
pub(super) struct ChargedPositions<'a> {
    pub(super) positions: ShownPositions<'a>,
    pub(super) deadline: Deadline,
    pub(super) unpaid: usize,
    pub(super) stopped: &'a mut Option<crate::core::Error>,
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

impl SegmentedTable {
    /// Whether the hot store's index on `column`, the one its bounds read,
    /// is a B-tree
    pub(super) fn hot_btree_on(&self, column: &str) -> bool {
        self.hot
            .get_index_on_column(column)
            .is_some_and(|index| index.index_type() == IndexType::BTree)
    }

    /// Whether the volumes' bounds of a column (zone maps, statistics) order
    /// its values by the sort order; a JSON or VECTOR column's bounds do not
    pub(super) fn bounds_order(&self, col_idx: Option<usize>) -> bool {
        let schema = self.hot.schema();
        col_idx
            .and_then(|idx| schema.columns.get(idx))
            .is_some_and(|c| c.data_type.is_orderable())
    }

    /// `bounds_order` for a column named as the index shortcuts name it
    pub(super) fn bounds_order_named(&self, column: &str) -> bool {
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
    pub(super) fn zone_maps_count_shown_rows(&self) -> bool {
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
    pub(super) fn newest_across_seals<T>(
        &self,
        read: impl FnMut(u64) -> Result<Option<Option<T>>>,
    ) -> Result<Option<T>> {
        self.read_newest(|| self.across_seals(read))
    }

    /// Runs `f` on the hot table while no rows are sealed. The seal fence is
    /// held across the check and the call, so the first seal cannot remove
    /// hot rows in between. None once segments exist. Readers that merge hot
    /// and cold values hold the fence for their whole body instead.
    pub(super) fn unsealed<T>(&self, f: impl FnOnce(&dyn Table) -> T) -> Option<T> {
        let _seal_guard = self.segment_mgr.acquire_seal_read();
        let begun = self.segment_mgr.destructions_begun();
        if self.segment_mgr.is_destruction_in_progress() || self.segment_mgr.has_segments() {
            return None;
        }
        let out = f(&*self.hot);
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::unsealed_read();
        // A truncate that took volumes away under this call leaves it None
        (!self.destruction_since(begun)).then_some(out)
    }

    /// Whether a truncate is taking rows away now or began one since `begun`
    /// was read
    pub(super) fn destruction_since(&self, begun: u64) -> bool {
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
    pub(super) fn wait_out_destruction(&self) {
        let mut noted = false;
        while self.segment_mgr.is_destruction_in_progress() {
            if !noted {
                #[cfg(feature = "test-failpoints")]
                crate::storage::failpoints::volume::destruction_waited();
                noted = true;
            }
            std::thread::yield_now();
        }
    }

    /// Runs `read`, which takes the hot and the sealed rows in steps, until
    /// no truncate took rows away between its first step and its last
    pub(super) fn clear_of_destruction<T>(&self, mut read: impl FnMut() -> Result<T>) -> Result<T> {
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
    pub(super) fn settled_across_seals<T>(
        &self,
        mut collect: impl FnMut() -> Result<T>,
    ) -> Result<T> {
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
    pub(super) fn across_seals<T>(
        &self,
        mut read: impl FnMut(u64) -> Result<Option<T>>,
    ) -> Result<T> {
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
                None => crate::storage::failpoints::volume::seal_retried(),
                #[cfg(not(feature = "test-failpoints"))]
                None => {}
            }
            self.wait_out_destruction();
        }
    }

    /// Whether a seal published a volume since `generation` was read
    pub(super) fn seal_moved(&self, generation: u64) -> bool {
        self.segment_mgr.seal_generation() != generation
    }

    /// The sealed state an aggregate reads: the tombstones before the
    /// volumes, since a compaction removes those it applied only after it
    /// published, then into `hot_skip` the hot ids that hide sealed copies.
    /// `lazy` leaves cold volumes unloaded. The caller checks the seal
    /// generation after it
    pub(super) fn cold_view(&self, hot_skip: &mut KeySet<i64>, lazy: bool) -> Result<ColdView> {
        let view = self.cold_volumes(lazy)?;
        self.hide_hot_copies(hot_skip);
        Ok(view)
    }

    /// The tombstones, then the volumes, of `cold_view`, with no hot ids
    pub(super) fn cold_volumes(&self, lazy: bool) -> Result<ColdView> {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::cold_view_asked();
        let tombstones = self.segment_mgr.tombstone_set();
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::cold_view_begun();
        let volumes = if lazy {
            self.segment_mgr.get_volumes_newest_first_lazy()
        } else {
            self.segment_mgr.get_volumes_newest_first()?
        };
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::cold_view_taken();
        Ok((tombstones, self.newest_born(volumes)))
    }

    /// What an aggregate over `volumes` passes over in them
    pub(super) fn hidden_in<'a>(
        tombstones: TombstoneSet,
        hot_skip: KeySet<i64>,
        volumes: impl IntoIterator<Item = &'a super::manifest::ColdSegment>,
    ) -> HiddenRows {
        let hidden = HiddenRows::new(tombstones, hot_skip);
        for cs in volumes {
            hidden.will_read(&cs.volume.meta.row_ids, cs.volume.meta.row_count);
        }
        hidden
    }

    /// Adds to `hot_skip` the hot ids and pending tombstones that hide
    /// sealed copies, read after the volumes they hide rows of
    fn hide_hot_copies(&self, hot_skip: &mut KeySet<i64>) {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::note_read("seg.hide_hot_copies");
        self.hot.collect_hot_row_ids_into(hot_skip);
        self.segment_mgr
            .insert_pending_tombstones_into(self.pending(), hot_skip);
    }

    /// Cold rows read through this handle's mappings are in its schema
    /// when the schema generation is still the handle's and settled
    pub(super) fn check_cold(&self) -> Result<()> {
        self.segment_mgr
            .check_schema_generation(self.schema_generation)
    }

    /// The positions of `cs` the statement sees, as bits; None when it sees
    /// every row. Each hidden id is located in the volume, or each row's is
    /// read from the marks or looked up, whichever costs least
    pub(super) fn shown_rows(
        &self,
        cs: &super::manifest::ColdSegment,
        hidden: &HiddenRows,
        cut: &CommitCut,
        deadline: Deadline,
    ) -> Result<Option<Vec<u64>>> {
        let vol = &cs.volume;
        let rows = vol.meta.row_count;
        let (tombstones, hot_skip) = (&hidden.tombstones, &hidden.others);
        if cs.visible.is_none() && hidden.is_empty() {
            return Ok(None);
        }
        let row_ids = vol.row_ids()?;
        let mut bits = match &cs.visible {
            Some(bits) => bits.to_vec(),
            None => vec![u64::MAX; rows.div_ceil(64)],
        };
        let mut cleared = false;
        let sees = cut.shows_each(self.view.as_ref());
        match hidden.way_for(row_ids, rows) {
            Way::Locate => {
                let mut hide = |i: usize| {
                    bits[i >> 6] &= !(1u64 << (i & 63));
                    cleared = true;
                };
                let mut unpaid = 0;
                for (id, seq) in tombstones.iter() {
                    deadline.charge_one(DeadlineSite::StorageRead, &mut unpaid)?;
                    if let Some(i) = vol.locate(id).filter(|_| sees(seq)) {
                        hide(i);
                    }
                }
                for &id in hot_skip.iter() {
                    deadline.charge_one(DeadlineSite::StorageRead, &mut unpaid)?;
                    if let Some(i) = vol.locate(id) {
                        hide(i);
                    }
                }
            }
            Way::Marks => {
                let marks = hidden.marks(sees, deadline)?;
                for (beat, words) in bits.chunks_mut(CHARGE_BEAT / 64).enumerate() {
                    let start = beat * CHARGE_BEAT;
                    let charged = CHARGE_BEAT.min(rows - start);
                    deadline.charge(DeadlineSite::StorageRead, charged)?;
                    for (at, word) in words.iter_mut().enumerate() {
                        let from = start + at * 64;
                        let gone = hidden.marked(marks, row_ids, from..rows.min(from + 64), sees);
                        *word &= !gone;
                        cleared |= gone != 0;
                    }
                }
            }
            Way::Ask => {
                for (at, word) in bits.iter_mut().enumerate() {
                    let from = at * 64;
                    if from % CHARGE_BEAT == 0 {
                        let beat = CHARGE_BEAT.min(rows - from);
                        deadline.charge(DeadlineSite::StorageRead, beat)?;
                    }
                    let gone = hidden.ask(row_ids, from..rows.min(from + 64), sees);
                    *word &= !gone;
                    cleared |= gone != 0;
                }
            }
        }
        Ok((cs.visible.is_some() || cleared).then_some(bits))
    }

    /// Get the transaction ID for per-txn tombstone tracking.
    pub(super) fn txn_id(&self) -> i64 {
        self.hot.txn_id()
    }

    /// The commits a read's tombstones count by, taken before it reads the
    /// hot store: a commit completing in between shows its rows hot, so the
    /// read sees the row in one layer. A snapshot counts the commits its hot
    /// versions are read by, those complete as it began; a view decides alone
    pub(super) fn read_cut(&self) -> CommitCut {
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
        cut.shows(commit_seq, self.view.as_ref())
    }

    /// Whether this handle's reads at `cut` see the rows of `cs`: none of a
    /// volume whose publishing commit they do not see
    #[inline]
    pub(super) fn shows_volume(&self, cs: &super::manifest::ColdSegment, cut: &CommitCut) -> bool {
        cs.born.is_none_or(|seq| self.sees_commit(seq, cut))
    }

    /// `volumes` without those this handle's reads at `cut` do not see
    pub(super) fn born_volumes(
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
    pub(super) fn newest_born(
        &self,
        volumes: Arc<Vec<(u64, super::manifest::ColdSegment)>>,
    ) -> Arc<Vec<(u64, super::manifest::ColdSegment)>> {
        if !self.segment_mgr.has_unborn() {
            return volumes;
        }
        self.born_volumes(volumes, &self.read_cut())
    }

    /// The cold snapshot of the volumes this handle's reads at `cut` see
    pub(super) fn born_snapshot(&self, cut: &CommitCut) -> super::manifest::ColdSnapshot {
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
    pub(super) fn is_row_tombstoned(
        &self,
        tombstones: &TombstoneSet,
        row_id: i64,
        cut: &CommitCut,
    ) -> bool {
        tombstones
            .get(&row_id)
            .is_some_and(|seq| self.is_tombstone_visible(seq, cut))
    }

    /// Whether this handle shows the sealed row at position `i` of `cs`,
    /// row `row_id`: live in its volume, not tombstoned for its reads at
    /// `cut`, and not left to a hot copy or a pending delete in `hot_skip`
    #[inline(always)]
    pub(super) fn shows_cold_row(
        &self,
        cs: &super::manifest::ColdSegment,
        i: usize,
        row_id: i64,
        tombstones: &TombstoneSet,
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
        tombstones: &TombstoneSet,
        cut: &CommitCut,
    ) -> bool {
        cs.is_visible(i) && !self.is_row_tombstoned(tombstones, row_id, cut)
    }

    /// [`Self::shows_cold_row`] with the hot store's part asked as `decides`
    /// answers it
    pub(super) fn shows_cold_row_by(
        &self,
        cs: &super::manifest::ColdSegment,
        (i, row_id): (usize, i64),
        tombstones: &TombstoneSet,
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
    pub(super) fn hot_decides_row(&self, row_id: i64, deadline: Deadline) -> Result<bool> {
        if self.snapshot.is_some() {
            return self.hot.has_visible_row(row_id, deadline);
        }
        self.hot.has_decided_row(row_id)
    }

    /// Whether `cs` shows any of its rows, read a row group at a time
    pub(super) fn shows_any_row(
        &self,
        cs: &super::manifest::ColdSegment,
        row_ids: &RowIds,
        hidden: &HiddenRows,
        cut: &CommitCut,
        deadline: Deadline,
    ) -> Result<bool> {
        let (tombstones, hot_skip) = (&hidden.tombstones, &hidden.others);
        for mut rows in row_groups(0..cs.volume.meta.row_count) {
            deadline.charge(DeadlineSite::StorageAggregate, rows.len())?;
            if rows.any(|i| self.shows_cold_row(cs, i, row_ids.at(i), tombstones, hot_skip, cut)) {
                return Ok(true);
            }
        }
        Ok(false)
    }
}
