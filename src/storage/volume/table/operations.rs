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
        crate::storage::failpoints::volume::statement_admitted();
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
        crate::storage::failpoints::volume::statement_admitted();
        self.check_insert_schema()?;
        // Row by row, as the hot store takes a batch
        #[cfg(feature = "test-failpoints")]
        let mut written = 0;
        for row in rows {
            self.insert_in_order(row, &mut |_| ())?;
            #[cfg(feature = "test-failpoints")]
            {
                written += 1;
                crate::storage::failpoints::volume::batch_rows_written(written);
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
        crate::storage::failpoints::volume::statement_admitted();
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
        crate::storage::failpoints::volume::statement_admitted();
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
        crate::storage::failpoints::volume::truncate_marked();
        let seg_rows = self.segment_mgr.total_row_count() as i32;
        let (segment_mgr, txn_id) = (&self.segment_mgr, self.txn_id());
        // The volumes go only once no other transaction's claim refuses the
        // truncate, and before a claim can be taken again
        let hot_rows = self.hot.truncate_after_check(&mut || {
            segment_mgr.rollback_pending_tombstones(txn_id);
            segment_mgr.clear();
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::volume::truncate_cold_cleared();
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
        crate::storage::failpoints::volume::note_read("seg.collect_rows_by_ids");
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
            crate::storage::failpoints::volume::row_ids_classified();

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
        crate::storage::failpoints::volume::note_read("seg.collect_rows_with_limit");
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
            crate::storage::failpoints::volume::cold_volumes_taken();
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
                crate::storage::failpoints::volume::hot_and_cold_reads_split();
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
            crate::storage::failpoints::volume::hot_and_cold_reads_split();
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
        crate::storage::failpoints::volume::note_read("seg.sum_column");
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
            crate::storage::failpoints::volume::hot_and_cold_reads_split();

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
        crate::storage::failpoints::volume::note_read("seg.min_column");
        self.newest_across_seals(|generation| {
            let cut = self.read_cut();
            let hot_result = self.hot.min_column(col_idx, deadline)?;
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::volume::hot_and_cold_reads_split();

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
        crate::storage::failpoints::volume::note_read("seg.max_column");
        self.newest_across_seals(|generation| {
            let cut = self.read_cut();
            let hot_result = self.hot.max_column(col_idx, deadline)?;
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::volume::hot_and_cold_reads_split();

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
            crate::storage::failpoints::volume::merged_read_began();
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
            crate::storage::failpoints::volume::merged_read_collected();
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
        crate::storage::failpoints::volume::note_read("seg.scan_top_k");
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
            crate::storage::failpoints::volume::merged_read_began();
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
                crate::storage::failpoints::volume::top_k_volumes_taken();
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
            crate::storage::failpoints::volume::merged_read_collected();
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
                    crate::storage::failpoints::volume::top_k_cold_row_built();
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
                                crate::storage::failpoints::volume::top_k_side_round();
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
                    crate::storage::failpoints::volume::top_k_group_scanned();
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
                        crate::storage::failpoints::volume::top_k_walk_judged();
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
                            crate::storage::failpoints::volume::top_k_volume_priced();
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
                crate::storage::failpoints::volume::top_k_index_read();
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
                    crate::storage::failpoints::volume::top_k_index_volume_opened();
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
                    crate::storage::failpoints::volume::top_k_volume_index_read();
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
        crate::storage::failpoints::volume::join_probe_admitted();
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
                crate::storage::failpoints::volume::equality_key_probed();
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
        crate::storage::failpoints::volume::equality_candidates_answered();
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
                crate::storage::failpoints::volume::index_bound_hot_read();
                crate::storage::failpoints::volume::hot_and_cold_reads_split();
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
                crate::storage::failpoints::volume::index_bound_hot_read();
                crate::storage::failpoints::volume::hot_and_cold_reads_split();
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
        Ok(Box::new(
            crate::storage::traits::result::ExecutorResult::new(col_names, all_rows),
        ))
    }

    fn rows_at(
        &self,
        point: &ReadPoint,
        authority: Option<&mut KeySet<i64>>,
        deadline: Deadline,
    ) -> Result<RowVec> {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::note_read("seg.rows_at");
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
            crate::storage::failpoints::volume::merged_read_began();
            // A volume whose commit is in flight is part of no point; one
            // that completed raised the history mark over the points before it
            let cut = self.hot.commit_cut();
            let mut decided = KeySet::default();
            let hot_rows = self.hot.rows_at(point, Some(&mut decided), deadline)?;
            if let Some(authority) = authority.as_deref_mut() {
                authority.extend(decided.iter().copied());
            }
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::volume::as_of_hot_read();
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
        crate::storage::failpoints::volume::note_read("seg.compute_grouped_aggregates");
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
            crate::storage::failpoints::volume::hot_and_cold_reads_split();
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
