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
pub(super) struct RoundSeen<'r> {
    /// The hot store's publish epoch before the round's hot checks
    quiet: Option<u64>,
    /// The committed tombstones the round read with no snapshot filter
    tombstones: Option<&'r TombstoneSet>,
    /// The volumes the round read
    segments: Option<&'r Arc<KeyMap<u64, super::manifest::ColdSegment>>>,
    /// The volumes the claims look in, for the held round to let go
    looked: &'r super::manifest::LookedMaps,
}

/// What the cold half of an UPDATE prepared, held with the seal fence
pub(super) struct PreparedCold<'m> {
    pub(super) held: HeldRound<'m>,
    pub(super) changes: Vec<ColdChange>,
    /// The rows the setter matched and left as they are, with their copy
    pub(super) same: Vec<(i64, Row)>,
    /// The ids named by the statement that no cold volume holds
    hot_ids: Vec<i64>,
    /// Every row the setter ran on, changed or not
    pub(super) visited: KeyMap<i64, u64>,
}

/// A sealed row a DELETE takes away, with the volume it was read from and
/// that volume's copy
pub(super) struct ColdDelete {
    pub(super) row_id: i64,
    pub(super) seg_id: u64,
    pub(super) old_row: Row,
}

/// The sealed rows of one DELETE: one row, the `pk = k` case, stays inline
pub(super) type ColdDeleteRows = smallvec::SmallVec<[ColdDelete; 1]>;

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
pub(super) struct PreparedDeletes<'m> {
    pub(super) held: HeldRound<'m>,
    pub(super) deletes: ColdDeleteRows,
    /// None when the table has no volume: every id named is the hot store's
    pub(super) hot_ids: Option<Vec<i64>>,
    /// The hot store's publish epoch before the round's hot checks
    pub(super) quiet: Option<u64>,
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
/// are published and the snapshot let go after the fence. The volumes the
/// claims look in go to the statement's `looked`, which outlives the fence
pub(super) struct HeldRound<'m> {
    guard: Option<super::manifest::SealRead<'m>>,
    snap: Option<super::manifest::StatementSnapshot>,
    whole: bool,
    mgr: &'m super::manifest::SegmentManager,
    looked: &'m super::manifest::LookedMaps,
}

impl Drop for HeldRound<'_> {
    fn drop(&mut self) {
        self.guard = None;
        if let Some(snap) = self.snap.take() {
            self.mgr.publish_loaded(snap.take_loaded());
        }
    }
}

impl SegmentedTable {
    /// Check PK and UNIQUE constraints against segment data before INSERT.
    ///
    /// Uses zone maps, bloom filters, dictionary pre-filters, and binary search
    /// on sorted columns for fast rejection. No index population needed.
    /// Check cold unique constraints for UPDATE, excluding the row being updated.
    /// See [`super::manifest::SegmentManager::settled_seal_generation`]
    pub(super) fn settled_generation(mgr: &super::manifest::SegmentManager) -> u64 {
        mgr.settled_seal_generation()
    }

    /// The generation and the volumes of a settled state, read together
    /// under the fence, which is let go while room for the volumes is made
    fn settled_state(mgr: &super::manifest::SegmentManager) -> (u64, smallvec::SmallVec<[u64; 4]>) {
        let mut volumes = smallvec::SmallVec::new();
        loop {
            let fence = mgr.acquire_seal_read();
            #[cfg(feature = "test-failpoints")]
            let section = crate::storage::failpoints::volume::RecheckFenceSection::enter();
            // The ids alone: a volume held here could be let go under the fence
            let listed = mgr.list_segment_ids(&mut volumes);
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::storage::failpoints::volume::settled_volumes_read();
            let generation = mgr.seal_generation();
            #[cfg(feature = "test-failpoints")]
            drop(section);
            drop(fence);
            match listed {
                Ok(()) => return (generation, volumes),
                Err(registered) => volumes.reserve_exact(registered),
            }
        }
    }

    /// Refuses an insert through a handle whose schema the volumes moved past,
    /// before any row of it is judged
    pub(super) fn check_insert_schema(&self) -> Result<()> {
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
    pub(super) fn insert_in_order(&mut self, row: Row, kept: &mut dyn FnMut(&Row)) -> Result<i64> {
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
                crate::storage::failpoints::volume::insert_row_classified();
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
            crate::storage::failpoints::volume::insert_cold_snapshot_taken();
            let loads = super::manifest::ColdLoads::default();
            let checked = check(&snapshot, &loads, generation);
            mgr.publish_loaded(loads.take());
            let guard = mgr.acquire_seal_read();
            #[cfg(feature = "test-failpoints")]
            let section = crate::storage::failpoints::volume::RecheckFenceSection::enter();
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
    pub(super) fn write_conflict(mgr: &SegmentManager, row_id: i64) -> crate::core::Error {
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
    pub(super) fn named_keys(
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
    pub(super) fn prepare_cold_updates<'m>(
        &self,
        mgr: &'m super::manifest::SegmentManager,
        ids: Option<&[i64]>,
        where_expr: Option<&dyn Expression>,
        setter: &mut RowSetter<'_>,
        deadline: Deadline,
        looked: &'m super::manifest::LookedMaps,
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
                        looked,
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
        let held = self.cold_rounds(mgr, looked, &mut |snap, cut, round, settled| {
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
        looked: &'m super::manifest::LookedMaps,
        round: &mut ColdRound<'_>,
    ) -> Result<HeldRound<'m>> {
        // The cold volumes read so far, carried from round to round
        let mut carried = Vec::new();
        for number in 0..COLD_READ_RETRIES {
            let (generation, settled) = Self::settled_state(mgr);
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::storage::failpoints::volume::cold_round_snapshot_starting();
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
            crate::storage::failpoints::volume::cold_round_prepared();
            // Under the fence only memory is read; a column change comes
            // first, so a seal landing with it is never taken for the cause
            let guard = mgr.acquire_seal_read();
            #[cfg(feature = "test-failpoints")]
            let section = crate::storage::failpoints::volume::RecheckFenceSection::enter();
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
                crate::storage::failpoints::volume::cold_round_settled();
                return Ok(HeldRound {
                    guard: Some(guard),
                    snap: Some(snap),
                    whole: cut.whole(),
                    mgr,
                    looked,
                });
            }
            #[cfg(feature = "test-failpoints")]
            drop(section);
            drop(guard);
            carried = snap.take_loaded();
        }
        Err(Self::cold_reads_unsettled(mgr))
    }

    /// What a round that stood read: its volumes, and the committed
    /// tombstones when this handle reads them with no snapshot filter and
    /// its cut counted every one
    pub(super) fn round_seen<'h>(
        &self,
        held: &'h HeldRound<'_>,
        quiet: Option<u64>,
    ) -> RoundSeen<'h> {
        let snap = held.snap.as_ref();
        let unfiltered = self.snapshot.is_none() && held.whole;
        RoundSeen {
            quiet,
            tombstones: snap.filter(|_| unfiltered).map(|snap| &snap.tombstones),
            segments: snap.map(|snap| &snap.segs),
            looked: held.looked,
        }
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
        let tombstones = &snap.tombstones;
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
            let shows =
                &mut |i| self.shows_cold_row_by(cs, (i, row_ids.at(i)), tombstones, &decides, cut);
            // Asked row by row, a hot version may leave while the walk runs
            let settled = matches!(decides, HotDecides::Gathered(_));
            reached.each_candidate(walk, texts, site, (shows, settled), &mut |i, reader| {
                let row_id = row_ids.at(i);
                if !self.shows_cold_row_by(cs, (i, row_id), tombstones, &decides, cut)?
                    || prep.visited.contains_key(&row_id)
                {
                    return Ok(());
                }
                let row = reader.row(i, &mapping)?;
                #[cfg(feature = "test-failpoints")]
                crate::storage::failpoints::volume::cold_update_row_walked();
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
        seen: &RoundSeen<'_>,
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
    pub(super) fn claim_planned(
        &self,
        plan: &PlannedUpdate,
        held: &HeldRound<'_>,
        deadline: Deadline,
    ) -> Result<Vec<i64>> {
        if plan.cold.is_empty() && plan.cold_same.is_empty() {
            return Ok(Vec::new());
        }
        let seen = self.round_seen(held, None);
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
        seen: &RoundSeen<'_>,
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

    /// Claims, with `claim`, and checks the rows in order. A row deleted since
    /// the round has a hot version, else a tombstone, else, once compaction
    /// dropped it, no volume
    fn claim_each<T>(
        hot: &dyn Table,
        mgr: &super::manifest::SegmentManager,
        rows: &[T],
        row_id: &impl Fn(&T) -> i64,
        seen: &RoundSeen<'_>,
        claim: &mut impl FnMut(i64) -> Result<()>,
    ) -> Result<()> {
        let quiet = seen.quiet;
        for row in rows {
            let id = row_id(row);
            claim(id)?;
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::storage::failpoints::volume::cold_claim_taken();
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
        // The same set a round read unfiltered skipped every row it holds
        let committed = match seen.tombstones {
            Some(read) => match mgr.tombstones_since(read) {
                Some(committed) => committed,
                None => return Ok(()),
            },
            None => mgr.tombstone_set(),
        };
        Self::check_none_deleted(mgr, rows, row_id, seen, committed)
    }

    /// Checks the claimed rows against the tombstones committed by now, then
    /// the volumes. Out of line: a claim whose tombstones did not change
    /// bears none of it
    #[inline(never)]
    fn check_none_deleted<T>(
        mgr: &super::manifest::SegmentManager,
        rows: &[T],
        row_id: &impl Fn(&T) -> i64,
        seen: &RoundSeen<'_>,
        committed: TombstoneSet,
    ) -> Result<()> {
        let deleted = |id: &i64| committed.contains_key(id);
        if let Some(id) = rows.iter().map(row_id).find(deleted) {
            return Err(Self::write_conflict(mgr, id));
        }
        // Asked after the tombstones: they go only once new volumes stand
        if seen.segments.is_some_and(|read| mgr.segments_are(read)) {
            return Ok(());
        }
        match mgr.first_in_no_volume(rows.iter().map(row_id), seen.looked)? {
            Some(id) => Err(Self::write_conflict(mgr, id)),
            None => Ok(()),
        }
    }

    /// Updates the rows named for a statement already admitted
    pub(super) fn update_admitted_by_row_ids(
        &mut self,
        row_ids: &[i64],
        setter: &mut RowSetter<'_>,
        deadline: Deadline,
    ) -> Result<i32> {
        let txn_id = self.txn_id();
        // The cold rows named are read, set and checked outside the fence;
        // the ids no cold volume holds are the hot store's
        let looked = LookedMaps::charged(deadline, DeadlineSite::StorageUpdate);
        let mgr = &self.segment_mgr;
        let prepared =
            self.prepare_cold_updates(mgr, Some(row_ids), None, setter, deadline, &looked)?;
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
        Self::publish_prepared(&mut self.hot, mgr, txn_id, (plan, held), planned)
    }

    /// Writes a plan whose sealed rows are claimed through the hot store,
    /// each sealed row under its own id, and `held`, the holds the
    /// statement took of its rows left as they are. A plan that failed, or
    /// a refused publish, lets go of the claims and holds it took
    pub(super) fn publish_prepared(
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
        crate::storage::failpoints::volume::hot_published();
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

    /// Prepares the sealed rows a DELETE takes away in `cold_rounds`: the
    /// rows `ids` names, or those `where_expr` selects. `hot_ids` keeps the
    /// ids named that no volume holds; the old rows are read here, so under
    /// the fence the DELETE reads nothing
    pub(super) fn prepare_cold_deletes<'m>(
        &self,
        mgr: &'m super::manifest::SegmentManager,
        ids: Option<&[i64]>,
        where_expr: Option<&dyn Expression>,
        hot_ids: bool,
        deadline: Deadline,
        looked: &'m super::manifest::LookedMaps,
    ) -> Result<PreparedDeletes<'m>> {
        if !mgr.has_segments() {
            let guard = mgr.acquire_seal_read();
            if !mgr.has_segments() {
                return Ok(PreparedDeletes {
                    held: HeldRound {
                        guard: Some(guard),
                        snap: None,
                        whole: true,
                        mgr,
                        looked,
                    },
                    deletes: ColdDeleteRows::new(),
                    hot_ids: None,
                    quiet: None,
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
        let held = self.cold_rounds(mgr, looked, &mut |snap, cut, round, settled| {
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
        Ok(PreparedDeletes {
            held,
            deletes: prep.deletes,
            hot_ids: Some(prep.hot_ids.unwrap_or_default()),
            quiet: prep.quiet,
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
                crate::storage::failpoints::volume::cold_delete_row_walked();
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
    pub(super) fn apply_cold_deletes(
        &mut self,
        deletes: ColdDeleteRows,
        seen: RoundSeen<'_>,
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
    pub(super) fn apply_cold_deletes_unless_held(
        &mut self,
        mut deletes: ColdDeleteRows,
        seen: RoundSeen<'_>,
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
}
