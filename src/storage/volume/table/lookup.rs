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
/// A sealed row found by its id, with the segment map it was found in, so
/// the row reads through the mapping of the segment that holds it
pub(super) struct SegmentRow {
    segs: Arc<crate::common::KeyMap<u64, super::manifest::ColdSegment>>,
    seg_id: u64,
    pub(super) volume: Arc<FrozenVolume>,
    pub(super) idx: usize,
}

impl SegmentRow {
    pub(super) fn mapping(&self) -> Result<&super::writer::ColumnMapping> {
        self.segs
            .get(&self.seg_id)
            .map(|cs| &cs.mapping)
            .ok_or_else(|| crate::core::Error::internal("a found row's segment left its map"))
    }
}

/// The cut and the cold snapshot a run of row lookups answers by
pub(super) type SegmentLookup = (CommitCut, super::manifest::ColdSnapshot);

impl SegmentedTable {
    /// Reload through the captured file owner even after segment retirement.
    pub(super) fn load_volume_of_view(
        &self,
        view: &super::manifest::ColdSnapshot,
        seg_id: u64,
    ) -> Result<Option<Arc<super::writer::FrozenVolume>>> {
        self.load_captured(seg_id, view.file(seg_id))
    }

    /// Loads a captured segment's volume through the file it captured, so a
    /// segment the map has since dropped still loads
    pub(super) fn load_captured(
        &self,
        seg_id: u64,
        file: Option<&Arc<super::writer::VolumeFile>>,
    ) -> Result<Option<Arc<super::writer::FrozenVolume>>> {
        match file {
            Some(handle) => self.segment_mgr.ensure_pinned_volume(seg_id, handle),
            None => self.segment_mgr.ensure_volume(seg_id),
        }
    }

    /// Find the first visible cold row matching a set of equality predicates.
    ///
    /// This is used by both unique constraint checks and ON CONFLICT probing so
    /// volume-backed upserts can find the conflicting cold row_id directly.
    /// Delegates to SegmentManager which handles tombstone filtering internally.
    pub(super) fn find_segment_row_id_by_values(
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
    pub(super) fn find_segment_row_id_by_values_with_snapshot(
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

    /// Find a non-tombstoned, non-hot-shadowed row in the statement's segments.
    /// The snapshot is pre-verified warm (see segments_snapshot), so this
    /// statement-scoped lookup never reloads a volume after hot mutations.
    /// Compaction can remove live segments, but the snapshot pins their older
    /// volumes for the statement's original view. `deadline` is charged the
    /// versions a snapshot's hot ask passes.
    pub(super) fn find_segment_row_in(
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
        crate::storage::failpoints::volume::row_ids_classified();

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
        crate::storage::failpoints::volume::note_read("seg.fetch_rows_by_ids_into");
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

    pub(super) fn find_segment_row(
        &self,
        row_id: i64,
        deadline: Deadline,
    ) -> Result<Option<SegmentRow>> {
        self.find_segment_row_by(row_id, deadline, &self.segment_lookup())
    }

    /// The cut and the cold state a run of row lookups reads by, taken once
    /// so every id of the run answers for the same moment
    pub(super) fn segment_lookup(&self) -> SegmentLookup {
        let cut = self.read_cut();
        (cut, self.segment_mgr.cold_snapshot())
    }

    /// `find_segment_row` by the cut and the volumes, newest first, and
    /// tombstones of `lookup`
    pub(super) fn find_segment_row_by(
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
        crate::storage::failpoints::volume::segment_row_hot_checked();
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
}
