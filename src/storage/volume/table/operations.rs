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
        let _admitted = self.admit_write()?;
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::statement_admitted();
        let mut stored = Row::new();
        let row_id = self.insert_in_order(row, &mut |row| stored = row.clone())?;
        Ok((row_id, stored))
    }

    fn insert_discard(&mut self, row: Row) -> Result<i64> {
        self.segment_mgr.check_writable()?;
        let _admitted = self.admit_write()?;
        self.insert_in_order(row, &mut |_| ())
    }

    fn admit_loaded_row(&mut self, row: &mut Row) -> Result<i64> {
        self.hot.admit_loaded_row(row)
    }

    fn insert_batch(&mut self, rows: Vec<Row>) -> Result<()> {
        self.segment_mgr.check_writable()?;
        let _admitted = self.admit_write()?;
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
        let _admitted = self.admit_write()?;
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
        let looked = LookedMaps::charged(deadline, DeadlineSite::StorageUpdate);
        let prepared = self.prepare_cold_updates(
            &self.segment_mgr,
            named.as_deref().map(Vec::as_slice),
            where_expr,
            setter,
            deadline,
            &looked,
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
        let _admitted = self.admit_write()?;
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::statement_admitted();
        self.update_admitted_by_row_ids(row_ids, setter, deadline)
    }

    fn delete_by_row_ids(&mut self, row_ids: &[i64]) -> Result<i32> {
        self.segment_mgr.check_writable()?;
        let _admitted = self.admit_write()?;
        let mgr = Arc::clone(&self.segment_mgr);
        // The sealed rows the ids name are read outside the fence
        let looked = LookedMaps::charged(Deadline::NONE, DeadlineSite::StorageDelete);
        let ids = Some(row_ids);
        let prepared = self.prepare_cold_deletes(&mgr, ids, None, true, Deadline::NONE, &looked)?;
        let hot_ids = prepared.hot_ids.as_deref().unwrap_or(row_ids);
        let seen = self.round_seen(&prepared.held, prepared.quiet);
        self.apply_cold_deletes(prepared.deletes, seen, |hot, changed| {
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
        let _admitted = self.admit_write()?;
        let mgr = Arc::clone(&self.segment_mgr);
        let handed = changed.len();
        // A sealed row the snapshot still holds is there to delete; a row
        // it does not is the hot store's, deleted if still visible
        let looked = LookedMaps::charged(deadline, DeadlineSite::StorageDelete);
        let mut prepared =
            self.prepare_cold_deletes(&mgr, Some(row_ids), None, true, deadline, &looked)?;
        let seen = self.round_seen(&prepared.held, prepared.quiet);
        let Some(mut hot_ids) = prepared.hot_ids else {
            let count = self.apply_cold_deletes_unless_held(prepared.deletes, seen, |hot, _| {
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
        let count = self.apply_cold_deletes_unless_held(prepared.deletes, seen, |hot, own| {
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
        let _admitted = self.admit_write()?;
        // A bare `pk = k`, or a bare key IN list, names its rows: the hot half
        // keeps the predicate and the cold half resolves the ids instead of
        // walking cold rows
        let bare = where_expr.is_some_and(|e| e.get_and_operands().is_none());
        if let Some(ids) = bare.then(|| self.named_keys(access, where_expr)).flatten() {
            let mgr = Arc::clone(&self.segment_mgr);
            let looked = LookedMaps::charged(deadline, DeadlineSite::StorageDelete);
            let prepared =
                self.prepare_cold_deletes(&mgr, Some(&ids), None, false, deadline, &looked)?;
            let seen = self.round_seen(&prepared.held, prepared.quiet);
            return self.apply_cold_deletes(prepared.deletes, seen, |hot, _| {
                hot.delete(access, where_expr, deadline)
            });
        }
        // The sealed rows the filter selects are read and evaluated outside
        // the fence; under it they are claimed, then the hot rows deleted
        let mgr = Arc::clone(&self.segment_mgr);
        let looked = LookedMaps::charged(deadline, DeadlineSite::StorageDelete);
        let prepared =
            self.prepare_cold_deletes(&mgr, None, where_expr, false, deadline, &looked)?;
        let seen = self.round_seen(&prepared.held, prepared.quiet);
        // A row changed since the round meets the filter again in the hot half
        self.apply_cold_deletes(prepared.deletes, seen, |hot, _| {
            hot.delete(access, where_expr, deadline)
        })
    }

    fn truncate(&mut self) -> Result<i32> {
        self.segment_mgr.check_writable()?;
        // Before the seal fence: a seal takes the guard first too
        let volumes = Arc::clone(&self.segment_mgr);
        let _volumes = self.hold_volumes_of(&volumes)?;
        let _admitted = self.admit_write()?;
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

    fn first_row_past(
        &self,
        asks: &KeyPast,
        needed: Option<&[bool]>,
        deadline: Deadline,
    ) -> Result<Option<(i64, Row)>> {
        self.first_row_past_impl(asks, needed, deadline)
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
        self.collect_access_rows_with_limit_impl(access, where_expr, limit, offset)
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
        self.sum_column_impl(col_idx, deadline)
    }

    fn min_column(&self, col_idx: usize, deadline: Deadline) -> Result<Option<Option<Value>>> {
        self.min_column_impl(col_idx, deadline)
    }

    fn max_column(&self, col_idx: usize, deadline: Deadline) -> Result<Option<Option<Value>>> {
        self.max_column_impl(col_idx, deadline)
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
        self.collect_rows_ordered_by_index_impl(
            column_name,
            ascending,
            nulls_first,
            limit,
            offset,
            columns_read,
            deadline,
        )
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
        self.scan_top_k_impl(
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
        )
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
        self.compute_grouped_aggregates_impl(keys, aggregates, filter, deadline)
    }
}
