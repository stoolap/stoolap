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

use super::index::{first_equals, write_access, WriteAccess};
use super::*;

impl Table for MVCCTable {
    fn name(&self) -> &str {
        self.version_store.table_name()
    }

    fn schema(&self) -> &Schema {
        &self.cached_schema
    }

    fn txn_id(&self) -> i64 {
        self.txn_id
    }

    fn cold_row_holds(
        &self,
        row_id: i64,
        columns: &[usize],
        values: &[&Value],
        deleted: &dyn Fn() -> bool,
    ) -> bool {
        match &self.txn_versions {
            Some(store) => store
                .read()
                .cold_row_holds(row_id, columns, values, deleted),
            None => !deleted(),
        }
    }

    fn committing_at(&self, commit_seq: u64) -> Option<i64> {
        self.version_store.committing_at(commit_seq)
    }

    fn layout_token(&self) -> LayoutToken {
        self.version_store.token_for(self.layout)
    }

    fn schema_arc(&self) -> CompactArc<Schema> {
        self.cached_schema.clone()
    }

    /// Fetch rows by their IDs, applying filter
    ///
    /// Fetch rows into a reusable RowVec buffer.
    /// Optimized to use batch fetch for global store rows,
    /// reducing lock contention from O(n) to O(1).
    fn fetch_rows_by_ids_into(
        &self,
        row_ids: &[i64],
        filter: &dyn Expression,
        rows: &mut RowVec,
        deadline: Deadline,
    ) -> Result<()> {
        self.fetch_rows_charged(row_ids, filter, rows, deadline)
    }

    fn create_column(&mut self, name: &str, column_type: DataType, nullable: bool) -> Result<()> {
        self.create_column_with_default_value(name, column_type, nullable, None, None)
    }

    fn drop_column(&mut self, name: &str) -> Result<()> {
        self.refuse_history("DROP COLUMN")?;
        let store = Arc::clone(&self.version_store);
        let _ddl = store.hold_unversioned("DROP COLUMN")?;
        store.drop_column_at_once(name)?;
        self.take_schema();
        Ok(())
    }

    fn insert_with_id(&mut self, mut row: Row) -> Result<(i64, Row)> {
        let _admitted = self.admit_write()?;
        let row_id = self.prepare_insert(&mut row)?;
        let inserted_row = row.clone();
        self.put_inserted(row_id, row)?;
        Ok((row_id, inserted_row))
    }

    fn insert_discard(&mut self, row: Row) -> Result<i64> {
        let _admitted = self.admit_write()?;
        self.insert_admitted(row)
    }

    fn insert_batch(&mut self, rows: Vec<Row>) -> Result<()> {
        let _admitted = self.admit_write()?;
        // Each row goes in as insert_discard puts it, under the one admission
        #[cfg(feature = "test-failpoints")]
        let mut written = 0;
        for row in rows {
            self.insert_admitted(row)?;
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
        let _admitted = self.admit_write()?;
        let mut plan = PlannedUpdate::default();
        self.plan_rows(access, where_expr, setter, None, &mut plan, deadline)?;
        self.publish(&mut plan)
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
        let _admitted = self.admit_write()?;
        let mut plan = PlannedUpdate::default();
        self.plan_rows_by_id(row_ids, setter, &mut plan, deadline)?;
        self.publish(&mut plan)
    }

    fn plan_update(
        &mut self,
        access: ScanAccess<'_>,
        where_expr: Option<&dyn Expression>,
        setter: &mut RowSetter<'_>,
        skip: Option<&KeyMap<i64, u64>>,
        plan: &mut PlannedUpdate,
        deadline: Deadline,
    ) -> Result<()> {
        let _admitted = self.admit_write()?;
        self.plan_rows(access, where_expr, setter, skip, plan, deadline)
    }

    fn plan_update_by_row_ids(
        &mut self,
        row_ids: &[i64],
        setter: &mut RowSetter<'_>,
        plan: &mut PlannedUpdate,
    ) -> Result<()> {
        self.plan_update_by_row_ids_with_deadline(row_ids, setter, plan, Deadline::NONE)
    }

    fn plan_update_by_row_ids_with_deadline(
        &mut self,
        row_ids: &[i64],
        setter: &mut RowSetter<'_>,
        plan: &mut PlannedUpdate,
        deadline: Deadline,
    ) -> Result<()> {
        let _admitted = self.admit_write()?;
        self.plan_rows_by_id(row_ids, setter, plan, deadline)
    }

    fn validate_row(&self, row: &mut Row) -> Result<()> {
        self.validate_and_coerce_row(row)
    }

    fn admit_loaded_row(&mut self, row: &mut Row) -> Result<i64> {
        let _admitted = self.admit_write()?;
        self.admit_row(row)
    }

    fn insert_checked(&mut self, mut row: Row, checked: &mut InsertCheck<'_>) -> Result<i64> {
        let _admitted = self.admit_write()?;
        let row_id = self.admit_row(&mut row)?;
        let new_key = |id: i64| self.version_store.check_new_keys(&[id], self.txn_id);
        checked.check_keys(&*self, &row, &new_key)?;
        self.check_new_row_keys(&row, row_id)?;
        checked.keep(&row);
        self.put_inserted(row_id, row)?;
        Ok(row_id)
    }

    fn publish_update(&mut self, plan: &mut PlannedUpdate) -> Result<i32> {
        let _admitted = self.admit_write()?;
        self.publish(plan)
    }

    fn delete_by_row_ids(&mut self, row_ids: &[i64]) -> Result<i32> {
        let _admitted = self.admit_write()?;
        self.delete_rows_by_id(row_ids, None)
    }

    fn delete_found(
        &mut self,
        row_ids: &mut Vec<i64>,
        found: &FoundVersions,
        changed: &mut Vec<(i64, Row, VersionMark)>,
        _deadline: Deadline,
    ) -> Result<i32> {
        let _admitted = self.admit_write()?;
        let mut deleted = None;
        let count = self.delete_rows_by_id(row_ids, Some((&mut deleted, found, changed)))?;
        if let Some(deleted) = deleted {
            row_ids.retain(|id| deleted.contains(*id));
        }
        Ok(count)
    }

    fn get_active_row_ids(&self, deadline: Deadline) -> Result<Vec<i64>> {
        // Only the keys this transaction sees: a committed delete stays in
        // the version tree until it is collected, but it is not a row
        let mut ids = self.version_store.visible_row_ids_excluding(
            self.reader(),
            &crate::common::I64Set::new(),
            usize::MAX,
            deadline,
        )?;
        // The transaction's own inserts and deletes are part of what it sees
        let txn_versions = self.local();
        if txn_versions.has_local_changes() {
            match deadline.is_none() {
                true => Self::merge_local_ids::<false>(&txn_versions, &mut ids, deadline)?,
                false => Self::merge_local_ids_timed(&txn_versions, &mut ids, deadline)?,
            }
        }
        Ok(ids)
    }

    fn visible_row_ids_excluding(
        &self,
        exclude: &crate::common::I64Set,
        limit: usize,
        deadline: Deadline,
    ) -> Result<Vec<i64>> {
        // A transaction with writes of its own reads the whole key list
        if self.local().has_local_changes() {
            let excluding = crate::storage::traits::table::active_ids_excluding;
            return excluding(self, exclude, limit, deadline);
        }
        self.version_store
            .visible_row_ids_excluding(self.reader(), exclude, limit, deadline)
    }

    fn collect_hot_row_ids_into(&self, dest: &mut crate::common::KeySet<i64>) {
        // Only a hot version the reader sees hides a sealed copy: one a
        // commit still publishes leaves the copy it replaces shown
        if self.view.is_some() {
            self.version_store
                .collect_seen_row_ids_into(self.reader(), dest);
        } else {
            self.version_store
                .collect_decided_row_ids_into(self.reader(), dest);
        }
    }

    fn collect_committed_row_ids_into(&self, dest: &mut crate::common::KeySet<i64>) {
        (self.version_store).collect_seen_row_ids_into(NEWEST_COMMITTED, dest);
    }

    fn collect_seen_row_ids_into(
        &self,
        dest: &mut crate::common::KeySet<i64>,
        deadline: Deadline,
    ) -> Result<bool> {
        let store = &self.version_store;
        store.insert_seen_row_ids(self.reader(), dest, deadline)?;
        Ok(true)
    }

    fn has_row_id(&self, row_id: i64) -> Result<bool> {
        Ok(self.version_store.has_committed_row(row_id))
    }

    fn has_decided_row(&self, row_id: i64) -> Result<bool> {
        // As `collect_hot_row_ids_into` decides: under a view, by what it sees
        Ok(self
            .version_store
            .has_decided_row(|| self.reader(), row_id, self.view.is_some()))
    }

    fn has_visible_row(&self, row_id: i64, deadline: Deadline) -> Result<bool> {
        let txn_versions = self.local();
        if txn_versions.get_local_version(row_id).is_some() {
            return Ok(true);
        }
        drop(txn_versions);
        // A row with no committed version here, the case of every sealed row
        // no one changed, has nothing visible: one lookup instead of the walk
        if !self.version_store.has_committed_row(row_id) {
            return Ok(false);
        }
        let store = &self.version_store;
        Ok(store
            .has_any_visible_version(&[row_id], self.reader(), deadline)?
            .is_some())
    }

    fn try_claim_row(&self, row_id: i64) -> Result<()> {
        let _admitted = self.admit_write()?;
        // The claim and its write set entry change together, so a failed
        // statement's release cannot fall between them
        let mut writes = self.writes()?;
        self.version_store.try_claim_row(row_id, self.txn_id)?;
        // Track this claim in TransactionVersionStore's write_set so that
        // commit/rollback releases it. Without this, claims made directly
        // on VersionStore (for cold row UPDATE/DELETE) are never released
        // because TransactionVersionStore::commit() only drains write_set.
        writes.track_external_claim(row_id);
        Ok(())
    }

    fn release_claim(&self, row_id: i64) {
        // A closed transaction's finish releases every claim
        let Ok(_admitted) = TxnGate::admit_for(&self.gate) else {
            return;
        };
        // A read handle holds no claim
        if let Ok(mut writes) = self.writes() {
            writes.release_external_claim(row_id);
        }
    }

    fn hold_claim_row(&self, row_id: i64) -> Result<bool> {
        let _admitted = self.admit_write()?;
        self.writes()?.hold_claim(row_id, true)
    }

    fn release_held_claim(&self, row_id: i64) {
        let Ok(_admitted) = TxnGate::admit_for(&self.gate) else {
            return;
        };
        if let Ok(mut writes) = self.writes() {
            writes.release_held(row_id);
        }
    }

    fn delete(
        &mut self,
        access: ScanAccess<'_>,
        where_expr: Option<&dyn Expression>,
        deadline: Deadline,
    ) -> Result<i32> {
        let _admitted = self.admit_write()?;
        // OPTIMIZATION: Borrow schema instead of cloning - saves allocation per delete
        let schema = &self.cached_schema;
        let fallible = where_expr.is_some_and(|expr| expr.can_fail());
        let verify_version =
            where_expr.is_some() && !self.version_store.needs_snapshot_isolation(self.txn_id);

        if let Some(expr) = where_expr {
            let access = write_access(schema, access, Some(expr));
            if matches!(access, WriteAccess::Key(_) | WriteAccess::KeyRange(..)) {
                read_by(true);
            }
            if let WriteAccess::Key(pk_id) = access {
                return match deadline.is_none() {
                    true => self.delete_key::<false>(pk_id, expr, fallible, deadline),
                    false => self.delete_key_timed(pk_id, expr, fallible, deadline),
                };
            }

            // Every key of the range: PK IS the row_id
            if let WriteAccess::KeyRange(low, high) = access {
                let keys = usize::try_from(high.saturating_sub(low).saturating_add(1)).unwrap_or(0);
                // OPTIMIZATION: Track original versions to avoid redundant lookups
                let mut local_rows = RowVec::with_capacity(keys / 4);
                let mut rows_with_originals: Vec<(i64, Row, crate::storage::mvcc::RowVersion)> =
                    Vec::with_capacity(keys);

                // Step 1: Check local versions first (single lock acquisition)
                // Use get_local_version to distinguish "no local version" from "locally deleted"
                let mut remaining_row_ids: Vec<i64> = Vec::with_capacity(keys);
                {
                    let txn_versions = self.local();
                    for row_id in low..=high {
                        deadline.charge(DeadlineSite::StorageDelete, 1)?;
                        if let Some(local) = txn_versions.get_local_version(row_id) {
                            if !local.is_deleted() {
                                local_rows.push((row_id, local.data.clone()));
                            }
                            // Already locally deleted — skip, don't fall through
                        } else {
                            remaining_row_ids.push(row_id);
                        }
                    }
                }

                // Step 2: Batch fetch remaining from version store (1 lock for N rows)
                if !remaining_row_ids.is_empty() {
                    let batch_rows = self.version_store.get_visible_versions_for_update(
                        &remaining_row_ids,
                        self.txn_id,
                        deadline,
                    )?;
                    for (row_id, row, version) in batch_rows {
                        deadline.charge(DeadlineSite::StorageDelete, 1)?;
                        rows_with_originals.push((row_id, row, version));
                    }
                }
                self.check_read()?;

                let delete_count = (local_rows.len() + rows_with_originals.len()) as i32;
                if !local_rows.is_empty() || !rows_with_originals.is_empty() {
                    let mut txn_versions = self.writes()?;
                    if !local_rows.is_empty() {
                        txn_versions.put_batch_deleted(local_rows)?;
                    }
                    if !rows_with_originals.is_empty() {
                        txn_versions.put_batch_deleted_with_originals(rows_with_originals)?;
                    }
                }
                return Ok(delete_count);
            }

            // The rows the indexes give, unless they cannot answer for the read
            let indexed = match &access {
                WriteAccess::Index(index) => {
                    self.read_indexes(index, expr).map(|ids| (ids, *index))
                }
                _ => None,
            };
            if let Some((mut filtered_row_ids, index)) = indexed {
                read_by(true);
                filtered_row_ids.extend(self.local_ids_missing_from(
                    index,
                    expr,
                    &filtered_row_ids,
                ));
                let mut rows_to_delete = RowVec::with_capacity(filtered_row_ids.len());

                // Step 1: Check local versions first (single lock acquisition)
                // Use get_local_version to distinguish "no local version" from "locally deleted"
                let mut remaining_row_ids: Vec<i64> = Vec::with_capacity(filtered_row_ids.len());
                {
                    let txn_versions = self.local();
                    for ids in filtered_row_ids.chunks(CHARGE_BEAT) {
                        deadline.charge(DeadlineSite::StorageDelete, ids.len())?;
                        for &row_id in ids {
                            if let Some(local) = txn_versions.get_local_version(row_id) {
                                if !local.is_deleted() {
                                    rows_to_delete.push((row_id, local.data.clone()));
                                }
                                // Already locally deleted — skip, don't fall through
                            } else {
                                remaining_row_ids.push(row_id);
                            }
                        }
                    }
                }
                // Re-apply filter (index may be partial match)
                let kept = keep_passing(
                    rows_to_delete.as_mut_slice(),
                    0,
                    |(_, row)| row,
                    expr,
                    fallible,
                    deadline,
                    DeadlineSite::StorageDelete,
                )?;
                rows_to_delete.truncate(kept);

                // Append hot rows after the local prefix and reuse candidate cells for writers.
                let hot_start = rows_to_delete.len();
                if !remaining_row_ids.is_empty() {
                    let store = &self.version_store;
                    match deadline.is_none() {
                        true => store.read_delete_batch::<false>(
                            &mut remaining_row_ids,
                            self.reader(),
                            &mut rows_to_delete,
                            deadline,
                        )?,
                        false => store.read_delete_batch::<true>(
                            &mut remaining_row_ids,
                            self.reader(),
                            &mut rows_to_delete,
                            deadline,
                        )?,
                    }
                    let hot_rows = &mut rows_to_delete.as_mut_slice()[hot_start..];
                    let mut kept = 0;
                    for from in (0..hot_rows.len()).step_by(CHARGE_BEAT) {
                        let to = (from + CHARGE_BEAT).min(hot_rows.len());
                        deadline.charge(DeadlineSite::StorageDelete, to - from)?;
                        for i in from..to {
                            if passes(expr, fallible, &hot_rows[i].1)? {
                                remaining_row_ids[kept] = remaining_row_ids[i];
                                hot_rows.swap(kept, i);
                                kept += 1;
                            }
                        }
                    }
                    rows_to_delete.truncate(hot_start + kept);
                    remaining_row_ids.truncate(kept);
                }
                self.check_read()?;

                let delete_count = rows_to_delete.len() as i32;
                if !rows_to_delete.is_empty() {
                    #[cfg(feature = "test-failpoints")]
                    if hot_start < rows_to_delete.len() {
                        crate::storage::failpoints::mvcc::delete_rows_passed();
                    }
                    #[cfg(feature = "test-failpoints")]
                    for (&(row_id, _), writer) in rows_to_delete.as_slice()[hot_start..]
                        .iter()
                        .zip(remaining_row_ids.iter_mut())
                    {
                        *writer =
                            crate::storage::failpoints::mvcc::delete_writer_read(row_id, *writer);
                    }
                    let mut writes = self.writes()?;
                    let payloads = rows_to_delete
                        .as_mut_slice()
                        .iter_mut()
                        .map(|(id, row)| (*id, std::mem::take(row)));
                    // Each hot row is checked against the writer read for it
                    // before it is written
                    let read = verify_version.then_some((
                        hot_start,
                        remaining_row_ids.as_slice(),
                        deadline,
                    ));
                    writes.put_batch_deleted_iter(payloads, read)?;
                }
                return Ok(delete_count);
            }
        }

        read_by(false);
        // Fall back to full scan
        let mut delete_count = 0;

        // Get all visible rows
        let row_ids = self.version_store.get_all_row_ids();
        // One count of passed versions across every row the walk reads
        let mut unpaid = 0usize;

        for row_id in row_ids {
            deadline.charge(DeadlineSite::StorageDelete, 1)?;
            // OPTIMIZATION: Check filter BEFORE cloning to avoid wasted allocations
            // For DELETE with selective WHERE, this can save 90%+ of clones

            // First, check local versions
            // Use get_local_version to distinguish "no local version" from "locally deleted"
            let local_version = {
                let txn_versions = self.local();
                txn_versions
                    .get_local_version(row_id)
                    .map(|v| (v.is_deleted(), v.data.clone()))
            };

            if let Some((is_deleted, row)) = local_version {
                if is_deleted {
                    continue; // Already locally deleted — skip
                }
                // Apply filter on local row
                if let Some(expr) = where_expr
                    && !passes(expr, fallible, &row)?
                {
                    continue;
                }
                // Mark as deleted
                self.writes()?.put(row_id, row, true)?;
                delete_count += 1;
            } else if let Some(version) = match deadline.is_none() {
                true => self
                    .version_store
                    .get_visible_version(row_id, self.reader()),
                false => self.version_store.get_visible_version_charged(
                    row_id,
                    self.reader(),
                    (deadline, &mut unpaid),
                )?,
            } {
                if version.is_deleted() {
                    continue;
                }

                // Apply filter BEFORE cloning - evaluate on reference
                if let Some(expr) = where_expr
                    && !passes(expr, fallible, &version.data)?
                {
                    continue; // Skip clone entirely!
                }

                #[cfg(feature = "test-failpoints")]
                crate::storage::failpoints::mvcc::delete_rows_passed();
                #[cfg(feature = "test-failpoints")]
                let version = crate::storage::mvcc::RowVersion {
                    txn_id: crate::storage::failpoints::mvcc::delete_writer_read(
                        row_id,
                        version.txn_id,
                    ),
                    ..version
                };
                let mut writes = self.writes()?;
                match verify_version {
                    true => {
                        writes.put_deleted_read(row_id, version.data, version.txn_id, deadline)?
                    }
                    false => writes.put(row_id, version.data, true)?,
                }
                delete_count += 1;
            }
        }
        self.check_read()?;

        // Also check local inserts that might not be in global store
        let local_ids: Vec<i64> = {
            let txn_versions = self.local();
            txn_versions.iter_local().map(|(id, _)| id).collect()
        };
        for row_id in local_ids {
            deadline.charge(DeadlineSite::StorageDelete, 1)?;
            // Skip if already processed
            if self.version_store.quick_check_row_existence(row_id) {
                continue;
            }

            let row = {
                let txn_versions = self.local();
                txn_versions.get(row_id)
            };
            if let Some(row) = row {
                // Apply filter
                if let Some(expr) = where_expr
                    && !passes(expr, fallible, &row)?
                {
                    continue;
                }

                // Row is already owned from txn_versions.get(), no extra clone needed
                self.writes()?.put(row_id, row, true)?;
                delete_count += 1;
            }
        }

        Ok(delete_count)
    }

    fn truncate(&mut self) -> Result<i32> {
        // Fast path: drop all storage directly, bypassing per-row MVCC versioning.
        // This is O(1) instead of O(N) for delete-all.
        // Fails if other transactions have uncommitted writes on this table.
        self.truncate_after_check(&mut || {})
    }

    fn truncate_after_check(&mut self, after_check: &mut dyn FnMut()) -> Result<i32> {
        self.refuse_history("TRUNCATE")?;
        let _ddl = self.version_store.hold_unversioned("TRUNCATE")?;
        let _admitted = self.admit_write()?;
        self.version_store.truncate_all_then(after_check)
    }

    fn scan(
        &self,
        column_indices: &[usize],
        where_expr: Option<&dyn Expression>,
        deadline: Deadline,
    ) -> Result<Box<dyn Scanner>> {
        // CompactArc clone - O(1) reference count increment instead of full Schema clone
        let schema = self.cached_schema.clone();
        self.scan_every(schema, column_indices, where_expr, deadline)
    }

    fn index_plan(&self, where_expr: &dyn Expression) -> Option<IndexPlan> {
        index_plan::decide(&self.version_store, &self.cached_schema, where_expr, false)
    }

    fn limited_index_plan(&self, where_expr: &dyn Expression) -> Option<IndexPlan> {
        index_plan::decide(&self.version_store, &self.cached_schema, where_expr, true)
    }

    fn reads_store(&self, store: &std::sync::Weak<VersionStore>) -> bool {
        std::ptr::eq(Arc::as_ptr(&self.version_store), store.as_ptr())
    }

    fn scan_access(
        &self,
        access: ScanAccess<'_>,
        column_indices: &[usize],
        _needed: Option<&[bool]>,
        where_expr: Option<&dyn Expression>,
        deadline: Deadline,
    ) -> Result<Box<dyn Scanner>> {
        let schema = self.cached_schema.clone();
        if let Some(rows) = self.access_rows(access, where_expr, deadline)? {
            let scanner = MVCCScanner::from_rows(rows, schema, column_indices.to_vec());
            return Ok(Box::new(scanner));
        }
        read_by(false);
        self.scan_every(schema, column_indices, where_expr, deadline)
    }

    fn scan_access_streamed(
        &self,
        access: ScanAccess<'_>,
        column_indices: &[usize],
        needed: Option<&[bool]>,
        where_expr: Option<&dyn Expression>,
        deadline: Deadline,
    ) -> Result<Box<dyn Scanner>> {
        // Through a statement view the rows of an index's ids are read
        // from the root taken now, as the reader asks for them; a filter
        // that can fail is asked of every row first, as `scan_access` does
        let lazy = match (access, where_expr, self.view.as_ref()) {
            (ScanAccess::Index(plan), Some(filter), Some(view))
                if !matches!(plan, IndexPlan::Key)
                    && !filter.can_fail()
                    && !self.local().has_local_changes() =>
            {
                Some((plan, filter, view))
            }
            _ => None,
        };
        let Some((plan, filter, view)) = lazy else {
            return self.scan_access(access, column_indices, needed, where_expr, deadline);
        };
        let schema = self.cached_schema.clone();
        let Some(row_ids) = self.read_indexes(plan, filter) else {
            read_by(false);
            return self.scan_every(schema, column_indices, where_expr, deadline);
        };
        crate::storage::scan_path::ScanPath::IndexStreamed.taken();
        let Some(ids) = self.version_store.hot_ids(row_ids) else {
            return Ok(Box::new(MVCCScanner::empty(column_indices.to_vec())));
        };
        self.check_read()?;
        Ok(Box::new(HotScanner::of_ids(
            ids,
            self.reader(),
            view.clone(),
            filter,
            schema,
            column_indices,
            deadline,
        )))
    }

    fn collect_access_rows(
        &self,
        access: ScanAccess<'_>,
        where_expr: Option<&dyn Expression>,
        deadline: Deadline,
    ) -> Result<RowVec> {
        let rows = match self.access_rows(access, where_expr, deadline)? {
            Some(rows) => rows,
            None => {
                read_by(false);
                let rows = self.collect_visible_rows(where_expr, deadline)?;
                self.check_read()?;
                rows
            }
        };
        // An unfiltered read takes the hot rows at once, under the store's guards
        deadline.charge(DeadlineSite::StorageRead, rows.len())?;
        Ok(rows)
    }

    /// A binary search over the ids the key's index names, which are in
    /// order; every row of the key is read when the index does not answer
    fn first_row_past(
        &self,
        asks: &KeyPast,
        _needed: Option<&[bool]>,
        deadline: Deadline,
    ) -> Result<Option<(i64, Row)>> {
        let schema = &self.cached_schema;
        let filter = asks.key_filter(schema);
        let ids = match self.local().has_local_changes() {
            true => None,
            false => (self.index_plan(&filter)).and_then(|plan| self.read_indexes(&plan, &filter)),
        };
        let Some(mut ids) = ids else {
            read_by(false);
            let rows = self.collect_visible_rows(Some(&filter), deadline)?;
            self.check_read()?;
            return asks.first_of(rows, deadline);
        };
        read_by(true);
        if !ids.is_sorted() {
            ids.sort_unstable();
        }
        let (mut low, mut high) = (0, ids.len());
        let mut found = None;
        while low < high {
            // The first row at or after the middle that this read sees
            let mid = low + (high - low) / 2;
            let mut seen = None;
            for (at, &id) in ids.iter().enumerate().take(high).skip(mid) {
                deadline.charge(DeadlineSite::StorageRead, 1)?;
                #[cfg(any(test, feature = "test-failpoints"))]
                crate::storage::failpoints::volume::key_version_asked();
                let version = self.version_store.get_visible_version(id, self.reader());
                if let Some(version) = version.filter(|version| !version.is_deleted()) {
                    let row = self.normalize_row_to_schema(version.data, schema);
                    if asks.has_key(&row) {
                        seen = Some((at, id, row));
                        break;
                    }
                }
            }
            match seen {
                Some((at, _, row)) if !asks.is_past(&row) => low = at + 1,
                Some((_, id, row)) => {
                    found = Some((id, row));
                    high = mid;
                }
                None => high = mid,
            }
        }
        self.check_read()?;
        Ok(found)
    }

    /// Answered by walking a multi-column index whose leading columns the
    /// WHERE pins with equalities and whose next column is the order column:
    /// the rows come out in key order and the walk stops at the limit
    fn top_k_walk(&self, where_expr: &dyn Expression, column_name: &str) -> Option<IndexPlan> {
        index_plan::top_k_walk(
            &self.version_store,
            &self.cached_schema,
            where_expr,
            column_name,
        )
    }

    fn scan_top_k(
        &self,
        walk: Option<&IndexPlan>,
        _walked_only: bool,
        where_expr: Option<&dyn Expression>,
        column_name: &str,
        ascending: bool,
        nulls_first: bool,
        limit: usize,
        offset: usize,
        _columns: Option<&[bool]>,
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        let needed = limit.saturating_add(offset);
        if needed == 0 {
            return Ok(Some(RowVec::new()));
        }
        // Rows this transaction wrote are not in the shared indexes yet
        if self.local().has_local_changes() {
            return Ok(None);
        }
        let (Some(walk), Some(expr)) = (walk, where_expr) else {
            return Ok(None);
        };
        let Some(plan) = self.walk_keys(walk, expr) else {
            return Ok(None);
        };
        if !eq_names(&plan.index.column_names()[plan.prefix.len()], column_name) {
            return Ok(None);
        }
        let schema = &self.cached_schema;
        let column_lower = column_name.to_lowercase();
        let Some(col_idx) = schema
            .columns
            .iter()
            .position(|c| c.name_lower == column_lower)
        else {
            return Ok(None);
        };
        let column = &schema.columns[col_idx];
        // NaN sorts by rules the key order does not follow
        if column.data_type == DataType::Float {
            return Ok(None);
        }
        // The index orders the NULL keys first: a column that may hold one
        // here is walked in two parts, the NULL keys where the query puts them
        let nulls = column.nullable && !index_plan::excludes_null(expr, schema, column_name);
        let null = Value::null_unknown();
        let keys = (
            plan.lower
                .as_ref()
                .map(|(value, inclusive)| (value, *inclusive))
                .or(nulls.then_some((&null, false))),
            plan.upper
                .as_ref()
                .map(|(value, inclusive)| (value, *inclusive)),
        );
        let null_keys = (Some((&null, true)), Some((&null, true)));
        let parts = match (nulls, nulls_first) {
            (false, _) => [Some(keys), None],
            (true, true) => [Some(null_keys), Some(keys)],
            (true, false) => [Some(keys), Some(null_keys)],
        };

        // A commit updates the indexes before its versions are visible, and
        // a key moved by it may sit anywhere in the walk: the walk stands
        // down while one changes an entry, or if one did meanwhile. A
        // snapshot, or a view that misses such a commit, may see older
        // versions than the keys the index holds
        let Some(epoch) = self.committed_index_epoch() else {
            return Ok(None);
        };
        let mut rows = RowVec::with_capacity(needed.min(1024));
        // A row whose visible order value differs from its key was changed
        // between the index and the version this transaction sees: the walk
        // order does not hold for it, and the full scan answers instead
        let mut stale = false;
        let fallible = expr.can_fail();
        let mut failed = None;
        let mut walked = true;
        let timed = !deadline.is_none();
        let mut unpaid = 0;
        for (lower, upper) in parts.into_iter().flatten() {
            if !walked || stale || failed.is_some() || rows.len() >= needed {
                break;
            }
            walked = plan.index.walk_prefix_ordered(
                &plan.prefix,
                lower,
                upper,
                ascending,
                &mut |row_id, key_value| {
                    #[cfg(feature = "test-failpoints")]
                    crate::storage::failpoints::mvcc::hot_top_k_visited();
                    if timed {
                        unpaid += 1;
                        if unpaid == CHARGE_BEAT {
                            unpaid = 0;
                            let charged = deadline.charge(DeadlineSite::StorageRead, CHARGE_BEAT);
                            if let Err(e) = charged {
                                failed = Some(e);
                                return false;
                            }
                        }
                    }
                    // A version comes back only when it is visible and its
                    // deletion, if any, is not: the raw deleted flag may belong
                    // to an aborted or unfinished transaction
                    if let Some(version) = self
                        .version_store
                        .get_visible_version(row_id, self.reader())
                    {
                        let row = self.normalize_row_to_schema(version.data, schema);
                        if row.get(col_idx) != Some(key_value) {
                            stale = true;
                            return false;
                        }
                        // The index may be ahead of this transaction's view of
                        // the row, so the whole WHERE is checked on the row
                        match passes(expr, fallible, &row) {
                            Ok(true) => rows.push((row_id, row)),
                            Ok(false) => {}
                            Err(e) => {
                                failed = Some(e);
                                return false;
                            }
                        }
                    }
                    rows.len() < needed
                },
            );
        }
        if let Some(e) = failed {
            return Err(e);
        }
        deadline.charge(DeadlineSite::StorageRead, unpaid)?;
        if !walked || stale || self.committed_index_epoch() != Some(epoch) {
            return Ok(None);
        }
        self.check_read()?;
        Ok(Some(rows.into_iter().skip(offset).take(limit).collect()))
    }

    fn collect_all_rows(&self, where_expr: Option<&dyn Expression>) -> Result<RowVec> {
        // Return cached row vector directly - caller iterates (i64, Row) tuples
        let rows = self.collect_visible_rows(where_expr, Deadline::NONE)?;
        self.check_read()?;
        Ok(rows)
    }

    fn collect_rows_by_ids(&self, row_ids: &[i64]) -> Result<RowVec> {
        let mut rows = RowVec::with_capacity(row_ids.len());
        for &row_id in row_ids {
            if let Some(version) = self
                .version_store
                .get_visible_version(row_id, self.reader())
                && !version.is_deleted()
            {
                rows.push((row_id, version.data.clone()));
            }
        }
        self.check_read()?;
        Ok(rows)
    }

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
        let rows = self.collect_visible_rows_with_limit(access, where_expr, limit, offset)?;
        self.check_read()?;
        Ok(rows)
    }

    fn collect_rows_with_limit_unordered(
        &self,
        where_expr: Option<&dyn Expression>,
        limit: usize,
        offset: usize,
    ) -> Result<RowVec> {
        let none = Deadline::NONE;
        self.collect_access_rows_with_limit_unordered(
            ScanAccess::Seq,
            where_expr,
            limit,
            offset,
            none,
        )
    }

    fn collect_access_rows_with_limit_unordered(
        &self,
        access: ScanAccess<'_>,
        where_expr: Option<&dyn Expression>,
        limit: usize,
        offset: usize,
        deadline: Deadline,
    ) -> Result<RowVec> {
        let rows = self.collect_visible_rows_with_limit_unordered(
            access, where_expr, limit, offset, deadline,
        )?;
        self.check_read()?;
        Ok(rows)
    }

    fn close(&mut self) -> Result<()> {
        // The transaction's end lets its rows and their claims go
        Ok(())
    }

    fn commit(&mut self) -> Result<()> {
        MVCCTable::commit(self)
    }

    fn rollback(&mut self) {
        // The transaction's end lets its rows and their claims go: a
        // transaction left open keeps every row it wrote or held claimed
    }

    fn rollback_to_timestamp_with_pending(&self, timestamp: i64, pending: &[i64]) {
        let Ok(_admitted) = TxnGate::admit_for(&self.gate) else {
            return;
        };
        if let Some(store) = &self.txn_versions {
            store
                .write_store()
                .rollback_to_timestamp_with_pending(timestamp, pending);
        }
    }

    fn has_local_changes(&self) -> bool {
        self.local().has_local_changes()
    }

    fn index_view_epoch(&self) -> Option<u64> {
        let epoch = self.committed_index_epoch()?;
        if self.local().has_local_changes() {
            return None;
        }
        Some(epoch)
    }

    fn committed_index_epoch(&self) -> Option<u64> {
        if self.version_store.needs_snapshot_isolation(self.txn_id) {
            return None;
        }
        // Under a view only the commits that changed an entry matter: the
        // rows the indexes name are read through the view
        match self.view.as_ref() {
            Some(view) => self.version_store.index_token(view),
            None => self.version_store.publish_epoch_if_quiet(),
        }
    }

    fn candidate_view_epoch(&self) -> Option<u64> {
        let epoch = self.committed_candidate_epoch()?;
        (!self.has_local_changes()).then_some(epoch)
    }

    fn committed_candidate_epoch(&self) -> Option<u64> {
        if self.version_store.needs_snapshot_isolation(self.txn_id) {
            return None;
        }
        match self.view.as_ref() {
            Some(view) => self.version_store.candidate_token(view),
            None => self.version_store.publish_epoch_if_quiet(),
        }
    }

    fn add_removed_equal(&self, index: &dyn Index, key: &Value, out: &mut Vec<i64>) -> bool {
        let Some(view) = self.view.as_ref() else {
            return true;
        };
        let history = HistoryProbe::new(&self.version_store, view);
        let before = out.len();
        history.add_to(index, &|stored| first_equals(stored, key), &mut |row_id| {
            out.push(row_id)
        });
        if out.len() > before {
            out.sort_unstable();
            out.dedup();
        }
        !history.declined()
    }

    fn publish_epoch_if_quiet(&self) -> Option<u64> {
        self.version_store.publish_epoch_if_quiet()
    }

    #[inline]
    fn sees_newest(&self) -> bool {
        !self.version_store.needs_snapshot_isolation(self.txn_id)
            && self
                .view
                .as_ref()
                .is_none_or(|view| self.version_store.view_sees_newest(view))
    }

    fn commit_cut(&self) -> CommitCut {
        self.version_store.commit_cut()
    }

    fn walk_btree_groups(
        &self,
        column: &str,
        _max_rows: usize,
        _max_bytes: usize,
        f: &mut dyn FnMut(&Value, GroupIds<'_>) -> Result<bool>,
    ) -> Result<Option<()>> {
        let Some(epoch) = self.index_view_epoch() else {
            return Ok(None);
        };
        let Some(index) = self.get_index_on_column(column) else {
            return Ok(None);
        };
        if index.index_type() != IndexType::BTree && index.index_type() != IndexType::PrimaryKey {
            return Ok(None);
        }
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::note_read("tbl.walk_btree_groups");
        // No volume can ever move a row out of this table's index, so the walk
        // reads it directly and the callback runs under the index lock
        match index.for_each_group(f) {
            Some(Ok(())) => {}
            Some(Err(e)) => return Err(e),
            None => return Ok(None),
        }
        // A commit publishes its index update before its versions become
        // visible, so one that ran during the walk may have moved a key
        if self.index_view_epoch() != Some(epoch) {
            return Ok(None);
        }
        Ok(Some(()))
    }

    fn local_column_values(
        &self,
        column: usize,
        out: &mut Vec<(Value, i64)>,
        written: &mut crate::common::I64Set,
    ) {
        self.local().values(column, out, written);
    }

    fn get_pending_versions(&self) -> Vec<(i64, Row, bool, i64)> {
        let txn_versions = self.local();
        txn_versions
            .iter_local()
            .map(|(row_id, version)| {
                (
                    row_id,
                    version.data.clone(),
                    version.is_deleted(),
                    version.txn_id,
                )
            })
            .collect()
    }

    fn create_index(&self, name: &str, columns: &[&str], is_unique: bool) -> Result<()> {
        // Delegate to create_index_with_type with auto-selection
        self.create_index_with_type(name, columns, is_unique, None)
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
        self.create_index_judged(
            name,
            columns,
            is_unique,
            index_type,
            beside,
            &mut IndexJudge::new(&mut |_| Ok(()), false),
        )
    }

    fn create_index_judged(
        &self,
        name: &str,
        columns: &[&str],
        is_unique: bool,
        index_type: Option<IndexType>,
        beside: Option<&str>,
        judge: &mut IndexJudge<'_>,
    ) -> Result<()> {
        if columns.is_empty() {
            return Err(Error::internal("index must have at least one column"));
        }
        let _hold = self.hold_commits_for_index()?;

        let schema = self.version_store.schema();

        // Collect column info
        let mut column_names = Vec::with_capacity(columns.len());
        let mut column_ids = Vec::with_capacity(columns.len());
        let mut data_types = Vec::with_capacity(columns.len());
        let mut col_indices = Vec::with_capacity(columns.len());

        for col_name in columns {
            let (col_idx, col) = schema
                .find_column(col_name)
                .ok_or(Error::ColumnNotFound(col_name.to_string()))?;
            col.refuse_hidden("CREATE INDEX")?;
            column_names.push(col.name.clone());
            column_ids.push(col.id as i32);
            data_types.push(col.data_type);
            col_indices.push(col_idx);
        }

        // Determine index type: use explicit type or auto-select based on column types
        let chosen_type = Self::index_type_for(&data_types, index_type);
        super::engine::check_index_name(name, chosen_type)?;

        // Check if index with same name already exists
        if self.version_store.index_exists(name) {
            return Err(Error::IndexAlreadyExists(name.to_string()));
        }

        // Check if an index already exists on the same column(s)
        // For single-column indexes, use get_index_by_column
        // For multi-column indexes, check all existing indexes
        if columns.len() == 1 {
            if let Some(existing_idx) = self
                .version_store
                .get_index_by_column(columns[0])
                .filter(|existing| Some(existing.name()) != beside)
            {
                // If the existing index is a PkIndex, silently skip -
                // the PK column is already covered
                if existing_idx.index_type() == IndexType::PrimaryKey {
                    return Ok(());
                }
                if is_unique && !existing_idx.is_unique() {
                    return Err(Error::internal(format!(
                        "cannot create unique index on column '{}': a non-unique index already exists",
                        columns[0]
                    )));
                } else if !is_unique && existing_idx.is_unique() {
                    return Err(Error::internal(format!(
                        "cannot create non-unique index on column '{}': a unique index already exists",
                        columns[0]
                    )));
                }
                // Same type of index on same column - also reject
                return Err(Error::internal(format!(
                    "an index already exists on column '{}'",
                    columns[0]
                )));
            }
        } else {
            // For multi-column indexes, check if any existing index has the exact same columns
            for existing_idx in self.version_store.get_all_indexes() {
                let existing_cols = existing_idx.column_names();
                if existing_cols.len() == columns.len() {
                    let same_cols = existing_cols
                        .iter()
                        .zip(columns.iter())
                        .all(|(a, b)| a == *b);
                    if same_cols {
                        if is_unique && !existing_idx.is_unique() {
                            return Err(Error::internal(format!(
                                "cannot create unique index on columns {:?}: a non-unique index already exists",
                                columns
                            )));
                        } else if !is_unique && existing_idx.is_unique() {
                            return Err(Error::internal(format!(
                                "cannot create non-unique index on columns {:?}: a unique index already exists",
                                columns
                            )));
                        }
                        return Err(Error::internal(format!(
                            "an index already exists on columns {:?}",
                            columns
                        )));
                    }
                }
            }
        }

        // Get row count for capacity hint
        let expected_rows = self.version_store.row_count();

        // Create the appropriate index type with capacity hint
        let index: Arc<dyn Index> = match chosen_type {
            IndexType::Hash => Arc::new(HashIndex::new(
                name.to_string(),
                self.name().to_string(),
                column_names,
                column_ids,
                data_types,
                is_unique,
                expected_rows,
            )),
            IndexType::Bitmap => Arc::new(BitmapIndex::new(
                name.to_string(),
                self.name().to_string(),
                column_names,
                column_ids,
                data_types,
                is_unique,
            )),
            IndexType::BTree => {
                // For single-column BTree, use BTreeIndex
                // For multi-column, use MultiColumnIndex
                if columns.len() == 1 {
                    Arc::new(BTreeIndex::new(
                        name.to_string(),
                        self.name().to_string(),
                        column_ids[0],
                        column_names[0].clone(),
                        data_types[0],
                        is_unique,
                    ))
                } else {
                    Arc::new(MultiColumnIndex::new(
                        name.to_string(),
                        self.name().to_string(),
                        column_names,
                        column_ids,
                        data_types,
                        is_unique,
                        expected_rows,
                    ))
                }
            }
            IndexType::MultiColumn => {
                // MultiColumn always uses MultiColumnIndex
                Arc::new(MultiColumnIndex::new(
                    name.to_string(),
                    self.name().to_string(),
                    column_names,
                    column_ids,
                    data_types,
                    is_unique,
                    expected_rows,
                ))
            }
            IndexType::PrimaryKey => {
                // PrimaryKey indexes are auto-created, users cannot CREATE INDEX with this type
                return Err(Error::internal(
                    "cannot explicitly create a primary key index; use PRIMARY KEY constraint instead".to_string(),
                ));
            }
            IndexType::Hnsw => {
                // HNSW only supports single-column vector indexes
                if columns.len() != 1 {
                    return Err(Error::internal(
                        "HNSW index must be on a single vector column".to_string(),
                    ));
                }
                if data_types[0] != DataType::Vector {
                    return Err(Error::internal(format!(
                        "HNSW index requires a VECTOR column, got {:?}",
                        data_types[0]
                    )));
                }
                // Get vector dimensions from schema column
                let (_, col) = schema
                    .find_column(columns[0])
                    .ok_or(Error::ColumnNotFound(columns[0].to_string()))?;
                let dims = col.vector_dimensions as usize;
                if dims == 0 {
                    return Err(Error::internal(
                        "HNSW index requires a VECTOR column with specified dimensions".to_string(),
                    ));
                }
                let default_m = crate::storage::index::default_m_for_dims(dims);
                let mut hnsw = HnswIndex::new(
                    name.to_string(),
                    self.name().to_string(),
                    column_names[0].clone(),
                    column_ids[0],
                    dims,
                    default_m,
                    crate::storage::index::default_ef_construction(default_m),
                    crate::storage::index::default_ef_search(default_m),
                    crate::storage::index::HnswDistanceMetric::L2,
                );
                hnsw.set_unique(is_unique);
                Arc::new(hnsw)
            }
        };

        // Populate the index with existing data using batch_slice for better performance
        // Collect all entries first, then add in a single batch operation
        let mut entries: Vec<(i64, Vec<Value>)> = Vec::new();

        for row_id in self.version_store.get_all_visible_row_ids(NEWEST_COMMITTED) {
            if let Some(version) = self
                .version_store
                .get_visible_version(row_id, NEWEST_COMMITTED)
                && !version.is_deleted()
            {
                let values: Vec<Value> = col_indices
                    .iter()
                    .map(|&idx| {
                        version
                            .data
                            .get(idx)
                            .cloned()
                            .unwrap_or(Value::Null(DataType::Null))
                    })
                    .collect();
                entries.push((row_id, values));
            }
        }

        // Add all entries in a single batch operation
        if !entries.is_empty() {
            let entry_refs: Vec<(i64, &[Value])> = entries
                .iter()
                .map(|(row_id, values)| (*row_id, values.as_slice()))
                .collect();
            index.add_batch_slice(&entry_refs)?;
        }
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::index_filled();
        judge.fill(&*index)?;
        self.check_local_unique(&*index, &col_indices)?;
        judge.judge(&entries)?;

        // Add to version store
        self.version_store.add_index(name.to_string(), index);

        Ok(())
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
        self.create_hnsw_index_judged(
            name,
            column,
            is_unique,
            m,
            ef_construction,
            ef_search,
            metric,
            &mut IndexJudge::new(&mut |_| Ok(()), false),
        )
    }

    fn create_hnsw_index_judged(
        &self,
        name: &str,
        column: &str,
        is_unique: bool,
        m: usize,
        ef_construction: usize,
        ef_search: usize,
        metric: crate::storage::index::HnswDistanceMetric,
        judge: &mut IndexJudge<'_>,
    ) -> Result<()> {
        super::engine::check_index_name(name, IndexType::Hnsw)?;
        let _hold = self.hold_commits_for_index()?;
        let schema = self.version_store.schema();
        let (col_idx, col) = schema
            .find_column(column)
            .ok_or(Error::ColumnNotFound(column.to_string()))?;

        if col.data_type != DataType::Vector {
            return Err(Error::internal(format!(
                "HNSW index requires a VECTOR column, got {:?}",
                col.data_type
            )));
        }
        let dims = col.vector_dimensions as usize;
        if dims == 0 {
            return Err(Error::internal(
                "HNSW index requires a VECTOR column with specified dimensions".to_string(),
            ));
        }

        // Check for duplicate
        if self.version_store.index_exists(name) {
            return Err(Error::IndexAlreadyExists(name.to_string()));
        }
        if let Some(existing_idx) = self.version_store.get_index_by_column(column) {
            if existing_idx.index_type() == IndexType::PrimaryKey {
                return Ok(());
            }
            return Err(Error::internal(format!(
                "an index already exists on column '{}'",
                column
            )));
        }

        let mut hnsw = HnswIndex::new(
            name.to_string(),
            self.name().to_string(),
            col.name.clone(),
            col.id as i32,
            dims,
            m,
            ef_construction,
            ef_search,
            metric,
        );
        hnsw.set_unique(is_unique);
        let index: Arc<dyn Index> = Arc::new(hnsw);

        // Populate with existing data
        let mut entries: Vec<(i64, Vec<Value>)> = Vec::new();
        for row_id in self.version_store.get_all_visible_row_ids(NEWEST_COMMITTED) {
            if let Some(version) = self
                .version_store
                .get_visible_version(row_id, NEWEST_COMMITTED)
                && !version.is_deleted()
            {
                let val = version
                    .data
                    .get(col_idx)
                    .cloned()
                    .unwrap_or(Value::Null(DataType::Null));
                entries.push((row_id, vec![val]));
            }
        }
        if !entries.is_empty() {
            let entry_refs: Vec<(i64, &[Value])> = entries
                .iter()
                .map(|(row_id, values)| (*row_id, values.as_slice()))
                .collect();
            index.add_batch_slice(&entry_refs)?;
        }
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::index_filled();
        judge.fill(&*index)?;
        self.check_local_unique(&*index, &[col_idx])?;

        self.version_store.add_index(name.to_string(), index);
        Ok(())
    }

    fn check_local_rows_unique(&self, name: &str) -> Result<()> {
        let Some(index) = self.version_store.get_index(name) else {
            return Ok(());
        };
        let schema = self.version_store.schema();
        let col_indices = index
            .column_names()
            .iter()
            .map(|c| schema.find_column(c).map(|(i, _)| i))
            .collect::<Option<Vec<usize>>>()
            .ok_or_else(|| Error::internal(format!("index '{name}' names a missing column")))?;
        self.check_local_unique(&*index, &col_indices)
    }

    fn drop_index(&self, name: &str) -> Result<()> {
        self.refuse_history("DROP INDEX")?;
        // Check if index exists
        if !self.version_store.index_exists(name) {
            return Err(Error::IndexNotFound(name.to_string()));
        }

        // Remove from version store
        self.version_store.remove_index(name);
        Ok(())
    }

    fn has_index_on_column(&self, column_name: &str) -> bool {
        self.version_store
            .get_index_by_column(column_name)
            .is_some()
    }

    fn get_index_on_column(&self, column_name: &str) -> Option<std::sync::Arc<dyn Index>> {
        self.version_store.get_index_by_column(column_name)
    }

    fn equality_candidates(
        &self,
        column: &str,
        key: &Value,
        max: usize,
        out: &mut Vec<i64>,
        _scratch: &mut crate::storage::traits::ProbeScratch,
    ) -> Result<Option<crate::storage::traits::CappedEqual>> {
        use crate::storage::traits::CappedEqual;
        let Some(index) = self.version_store.get_index_by_column(column) else {
            return Ok(None);
        };
        let start = out.len();
        let found = index_equality_candidates(&*index, &self.cached_schema, column, key, max, out)?;
        let (Some(view), Some(CappedEqual::Copied)) = (self.view.as_ref(), found) else {
            return Ok(found);
        };
        // A lossless conversion of the key is equal to it as the indexes order values
        let history = HistoryProbe::new(&self.version_store, view);
        let mut removed: Vec<i64> = Vec::new();
        history.add_to(
            &*index,
            &|stored| first_equals(stored, key),
            &mut |row_id| removed.push(row_id),
        );
        if history.declined() {
            out.truncate(start);
            return Ok(None);
        }
        if removed.is_empty() {
            return Ok(found);
        }
        removed.extend_from_slice(&out[start..]);
        removed.sort_unstable();
        removed.dedup();
        out.truncate(start);
        if removed.len() > max {
            return Ok(Some(CappedEqual::OverCap));
        }
        out.extend_from_slice(&removed);
        Ok(found)
    }

    /// A key of several columns read from the multi-column index over
    /// exactly them; one column is asked key by key, through
    /// `equality_candidates`
    fn equality_candidates_in(
        &self,
        columns: &[&str],
        keys: &[Value],
        max: usize,
        out: &mut Vec<i64>,
        _scratch: &mut crate::storage::traits::ProbeScratch,
    ) -> Result<Option<crate::storage::traits::CappedEqual>> {
        use crate::storage::traits::CappedEqual;
        let [_, _, ..] = columns else {
            return Ok(None);
        };
        if !keys.len().is_multiple_of(columns.len()) {
            return Ok(None);
        }
        let Some(tuple) = self.tuple_index(columns) else {
            return Ok(None);
        };
        // The indexes name every row the view sees under a key only while
        // this epoch holds
        let Some(epoch) = self.candidate_view_epoch() else {
            return Ok(None);
        };
        let start = out.len();
        for key in keys.chunks(columns.len()) {
            if key.iter().any(Value::is_null) {
                continue;
            }
            let left = max.saturating_sub(out.len() - start);
            match self.tuple_equality_candidates(&tuple, key, left, out)? {
                Some(CappedEqual::Copied) => {}
                other => {
                    out.truncate(start);
                    return Ok(other);
                }
            }
        }
        if self.candidate_view_epoch() != Some(epoch) {
            out.truncate(start);
            return Ok(None);
        }
        out[start..].sort_unstable();
        let mut kept = start;
        for at in start..out.len() {
            if at == start || out[at] != out[kept - 1] {
                out[kept] = out[at];
                kept += 1;
            }
        }
        out.truncate(kept);
        Ok(Some(CappedEqual::Copied))
    }

    fn count_equal_candidates(
        &self,
        row_ids: &[i64],
        column: usize,
        key: &Value,
        limit: usize,
        epoch: Option<u64>,
    ) -> Result<usize> {
        if epoch.is_none() {
            return crate::storage::traits::table::count_equal_by_reading(
                self, row_ids, column, key, limit,
            );
        }
        // An id the whole-truth indexes give for the key is a row holding
        // it, so only its visibility is read
        let chunk = if limit < row_ids.len() {
            16
        } else {
            row_ids.len().max(1)
        };
        let mut count = 0;
        for ids in row_ids.chunks(chunk) {
            count += self
                .version_store
                .count_visible_versions_batch(ids, self.reader());
            if count >= limit {
                break;
            }
        }
        // The ids bind this handle's column positions only in its layout
        self.check_read()?;
        Ok(count.min(limit))
    }

    fn side_index_defs(&self) -> Vec<crate::storage::volume::side_index::SideIndexDef> {
        self.version_store.side_index_defs()
    }

    fn for_each_side_index_def(
        &self,
        each: &mut dyn FnMut(crate::storage::volume::side_index::SideIndexDef),
    ) {
        self.version_store.for_each_side_index_def(each)
    }

    fn side_index_defs_into(
        &self,
        out: &mut Vec<crate::storage::volume::side_index::SideIndexDef>,
    ) {
        self.version_store.side_index_defs_into(out)
    }

    fn mark_sealed_original(&mut self, row_id: i64, old_row: Row) -> Result<()> {
        let _admitted = self.admit_write()?;
        self.writes()?.mark_sealed_original(row_id, old_row)
    }

    fn get_index(&self, name: &str) -> Option<std::sync::Arc<dyn Index>> {
        self.version_store.get_index(name)
    }

    fn unseen_row_conflict(&self, row_id: i64) -> Error {
        (self.txn_versions.as_ref())
            .and_then(|store| store.read().open_holder(row_id, None))
            .unwrap_or_else(|| {
                crate::storage::traits::table::row_changed_unseen(
                    &self.version_store.name_now(),
                    row_id,
                )
            })
    }

    fn for_each_unique_non_pk_index(
        &self,
        f: &mut dyn FnMut(&dyn Index) -> Result<()>,
    ) -> Result<()> {
        let key = self.cached_schema.pk_column_index();
        let unique: smallvec::SmallVec<[Arc<dyn Index>; 4]> = (self.version_store.indexes_read())
            .values()
            .filter(|entry| unique_beside_key(&*entry.index, key))
            .map(|entry| Arc::clone(&entry.index))
            .collect();
        for idx in unique {
            f(&*idx)?;
        }
        Ok(())
    }

    fn has_unique_non_pk_indexes(&self) -> bool {
        let key = self.cached_schema.pk_column_index();
        (self.version_store.indexes_read())
            .values()
            .any(|entry| unique_beside_key(&*entry.index, key))
    }

    fn unique_generation(&self) -> Option<u64> {
        Some(self.version_store.unique_generation())
    }

    fn acquire_upsert_lock(&self) -> Option<Box<dyn std::any::Any>> {
        Some(Box::new(self.version_store.acquire_upsert_lock()))
    }

    fn create_btree_index(
        &self,
        column_name: &str,
        is_unique: bool,
        custom_name: Option<&str>,
    ) -> Result<()> {
        let mut accept = |_: &[(i64, Vec<Value>)]| Ok(());
        let judge = &mut IndexJudge::new(&mut accept, false);
        self.create_btree_index_judged(column_name, is_unique, custom_name, judge)
    }

    fn create_btree_index_judged(
        &self,
        column_name: &str,
        is_unique: bool,
        custom_name: Option<&str>,
        judge: &mut IndexJudge<'_>,
    ) -> Result<()> {
        let _hold = self.hold_commits_for_index()?;
        // Find the column
        let schema = self.version_store.schema();
        let (col_idx, col) = schema
            .find_column(column_name)
            .ok_or_else(|| Error::ColumnNotFound(column_name.to_string()))?;
        col.refuse_hidden("CREATE INDEX")?;

        // Generate index name
        let index_name = custom_name
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("idx_{}_{}_btree", self.name(), column_name));
        super::engine::check_index_name(&index_name, IndexType::BTree)?;

        // Check if index with same name already exists
        if self.version_store.index_exists(&index_name) {
            return Err(Error::internal(format!(
                "index already exists: {}",
                index_name
            )));
        }

        // Check if an index already exists on this column
        if let Some(existing_index) = self.version_store.get_index_by_column(column_name) {
            let existing_is_unique = existing_index.is_unique();
            if existing_is_unique && !is_unique {
                return Err(Error::internal(format!(
                    "cannot create non-unique index on column '{}': a unique index already exists",
                    column_name
                )));
            } else if !existing_is_unique && is_unique {
                return Err(Error::internal(format!(
                    "cannot create unique index on column '{}': a non-unique index already exists",
                    column_name
                )));
            } else {
                return Err(Error::internal(format!(
                    "an index already exists on column '{}'",
                    column_name
                )));
            }
        }

        let index = BTreeIndex::new(
            index_name.clone(),
            self.name().to_string(),
            col.id as i32,
            column_name.to_string(),
            col.data_type,
            is_unique,
        );

        // Populate the index with existing data using batch_slice
        let mut entries: Vec<(i64, Vec<Value>)> = Vec::new();

        // Scan all visible rows
        for row_id in self.version_store.get_all_visible_row_ids(NEWEST_COMMITTED) {
            if let Some(version) = self
                .version_store
                .get_visible_version(row_id, NEWEST_COMMITTED)
                && !version.is_deleted()
                && let Some(value) = version.data.get(col_idx)
            {
                entries.push((row_id, vec![value.clone()]));
            }
        }

        // Add all entries in a single batch operation
        if !entries.is_empty() {
            let entry_refs: Vec<(i64, &[Value])> = entries
                .iter()
                .map(|(row_id, values)| (*row_id, values.as_slice()))
                .collect();
            index.add_batch_slice(&entry_refs)?;
        }
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::index_filled();
        self.check_local_unique(&index, &[col_idx])?;
        judge.judge(&entries)?;

        // Add to version store
        self.version_store.add_index(index_name, Arc::new(index));

        Ok(())
    }

    fn get_multi_column_index(
        &self,
        predicate_columns: &[&str],
    ) -> Option<(std::sync::Arc<dyn Index>, usize)> {
        self.version_store.get_multi_column_index(predicate_columns)
    }

    fn get_index_min_value(&self, column_name: &str) -> Option<Value> {
        // Try to find an index on this column and get its minimum value
        if let Some(index) = self.version_store.get_index_by_column(column_name) {
            return index.get_min_value();
        }
        None
    }

    fn get_index_max_value(&self, column_name: &str) -> Option<Value> {
        // Try to find an index on this column and get its maximum value
        if let Some(index) = self.version_store.get_index_by_column(column_name) {
            return index.get_max_value();
        }
        None
    }

    fn row_count(&self, deadline: Deadline) -> Result<usize> {
        // Try O(1) fast path first
        if let Some(count) = MVCCTable::fast_row_count(self) {
            return Ok(count);
        }
        // Fall back to optimized single-pass counting
        MVCCTable::row_count(self, deadline)
    }

    fn row_count_hint(&self) -> usize {
        // O(1) - just return the committed row count without any lock checks
        self.version_store.committed_row_count()
    }

    fn fast_row_count(&self) -> Result<Option<usize>> {
        Ok(MVCCTable::fast_row_count(self))
    }

    fn collect_rows_ordered_by_index(
        &self,
        column_name: &str,
        ascending: bool,
        nulls_first: bool,
        limit: usize,
        offset: usize,
        _needed: Option<&[bool]>,
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        // If transaction has local changes (inserts/updates/deletes), fall back to
        // the regular path which correctly merges local changes via collect_visible_rows.
        // This optimization only reads from the global version store and indexes.
        {
            let txn_versions = self.local();
            if txn_versions.has_local_changes() {
                return Ok(None);
            }
        }
        // The walks below check the limit after taking a row
        if limit == 0 {
            return Ok(Some(RowVec::new()));
        }

        // OPTIMIZATION: Handle PRIMARY KEY column specially
        // For INTEGER PRIMARY KEY, the row_id IS the value, so we can iterate
        // directly in order without any sorting using skip/take semantics.
        if let Some(pk_idx) = self.cached_schema.pk_column_index() {
            let pk_col = &self.cached_schema.columns[pk_idx];
            if pk_col.name_lower == column_name.to_lowercase() {
                let store = &self.version_store;
                let rows = match deadline.is_none() {
                    true => store.collect_rows_pk_ordered(self.reader(), ascending, limit, offset),
                    false => {
                        let bounds = (limit, offset);
                        let reader = self.reader();
                        let rows = store
                            .collect_rows_pk_ordered_charged(reader, ascending, bounds, deadline)?;
                        // A read whose last charge read no clock is checked once more
                        deadline.check()?;
                        rows
                    }
                };
                self.check_read()?;
                return Ok(rows);
            }
        }

        // The index order holds for the rows only while the index holds what
        // this statement sees
        let Some(epoch) = self.index_view_epoch() else {
            return Ok(None);
        };

        // Check if column has an index
        let Some(index) = self.version_store.get_index_by_column(column_name) else {
            return Ok(None);
        };

        // Try using the efficient ordered iteration method (available in B-tree indexes)
        // We request more row IDs than needed to account for invisible rows
        // Request extra to handle filtered rows. Saturating: an unbounded
        // LIMIT arrives as usize::MAX and would overflow (a debug panic,
        // a silent wrap in release)
        let batch_size = limit
            .saturating_add(offset)
            .saturating_mul(2)
            .saturating_add(100);

        if let Some(ordered_row_ids) =
            index.get_row_ids_ordered(ascending, nulls_first, batch_size, 0)
        {
            // Fast path: B-tree index supports ordered iteration
            let mut rows = RowVec::with_capacity(limit.min(100));
            let mut skipped = 0;

            for row_id in ordered_row_ids {
                deadline.charge(DeadlineSite::StorageRead, 1)?;
                // Check visibility and get row
                if let Some(version) = self
                    .version_store
                    .get_visible_version(row_id, self.reader())
                {
                    if version.is_deleted() {
                        continue;
                    }

                    // Handle offset
                    if skipped < offset {
                        skipped += 1;
                        continue;
                    }

                    rows.push((row_id, version.data.clone()));

                    // Check if we've reached the limit
                    if rows.len() >= limit {
                        break;
                    }
                }
            }

            // If we got all needed rows, return them
            // If not, we may need to fetch more (rare case with many invisible rows)
            if !rows.is_empty() {
                if self.index_view_epoch() != Some(epoch) {
                    return Ok(None);
                }
                self.check_read()?;
                return Ok(Some(rows));
            }
        }

        // Copying and sorting every distinct value costs more than the scan
        // the caller falls back to once they pass a sixth of the rows
        if let Some(distinct) = index.distinct_keys_hint()
            && distinct.saturating_mul(6) > self.version_store.committed_row_count()
        {
            return Ok(None);
        }

        // Fallback path: Get all values and sort (for non-B-tree indexes)
        let Some(all_values) = index.get_all_values(deadline)? else {
            return Ok(None);
        };
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::ordered_values_sorted(all_values.len());

        // No value leaves ORDER BY + LIMIT to the regular query execution path
        if all_values.is_empty() {
            return Ok(None);
        }

        // Sort values in the total order of Value, which the column's values,
        // all of one type, share with SQL; NULL goes where the query puts it
        let mut sorted_values = all_values;
        sorted_values.sort_by(|a, b| match (a.is_null(), b.is_null()) {
            (true, true) => std::cmp::Ordering::Equal,
            (true, false) if nulls_first => std::cmp::Ordering::Less,
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) if nulls_first => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            (false, false) if ascending => a.cmp(b),
            (false, false) => b.cmp(a),
        });

        // Collect rows by iterating through sorted values
        let mut rows = RowVec::with_capacity(limit.min(100));
        let mut skipped = 0;
        let mut row_ids = Vec::new();

        for value in sorted_values {
            // Get all row IDs for this value - reuse buffer to avoid allocation per iteration
            row_ids.clear();
            index.get_row_ids_equal_into(&[value], &mut row_ids);

            for row_id in &row_ids {
                deadline.charge(DeadlineSite::StorageRead, 1)?;
                let row_id = *row_id;
                // Check visibility and get row
                if let Some(version) = self
                    .version_store
                    .get_visible_version(row_id, self.reader())
                {
                    if version.is_deleted() {
                        continue;
                    }

                    // Handle offset
                    if skipped < offset {
                        skipped += 1;
                        continue;
                    }

                    rows.push((row_id, version.data.clone()));

                    // Check if we've reached the limit
                    if rows.len() >= limit {
                        break;
                    }
                }
            }
            if rows.len() >= limit {
                break;
            }
        }

        if self.index_view_epoch() != Some(epoch) {
            return Ok(None);
        }
        self.check_read()?;
        Ok(Some(rows))
    }

    fn collect_rows_ordered_by_index_keys(
        &self,
        keys: &[(&str, bool)],
        ascending: bool,
        (limit, offset): (usize, usize),
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        let needed = limit.saturating_add(offset);
        if needed == 0 {
            return Ok(Some(RowVec::new()));
        }
        // Each row walked costs about twice a row sorted: past a quarter of
        // the rows the sort answers sooner
        if needed.saturating_mul(4) > self.version_store.committed_row_count() {
            return Ok(None);
        }
        // The index order holds for the rows only while the index holds what
        // this statement sees
        let Some(epoch) = self.index_view_epoch() else {
            return Ok(None);
        };
        let schema = &self.cached_schema;
        let mut columns: SmallVec<[usize; 4]> = SmallVec::with_capacity(keys.len());
        let mut names: SmallVec<[&str; 4]> = SmallVec::with_capacity(keys.len());
        for &(name, _) in keys {
            let Some(at) = schema.columns.iter().position(|c| eq_names(&c.name, name)) else {
                return Ok(None);
            };
            // NaN sorts by rules the key order does not follow
            if schema.columns[at].data_type == DataType::Float {
                return Ok(None);
            }
            columns.push(at);
            names.push(name);
        }
        let Some(index) = index_plan::keys_order_index(&self.version_store, &names) else {
            return Ok(None);
        };
        let nulls_first: SmallVec<[bool; 4]> = keys.iter().map(|&(_, first)| first).collect();
        let mut rows = RowVec::with_capacity(needed.min(1024));
        // A row whose visible values differ from its key was changed between
        // the index and the version this statement sees: the full sort answers
        let mut stale = false;
        // A cancel is seen every hundred rows, and raised once the walk has
        // let the index go
        let (mut visits, mut cancel) = (0usize, false);
        // Rows tied across the index's further columns are gathered before
        // the first is read: past a quarter of the rows, the sort too
        let tied_most = self.version_store.committed_row_count() / 4;
        let walked =
            index.walk_keys_ordered(ascending, &nulls_first, tied_most, &mut |row_id, key| {
                #[cfg(feature = "test-failpoints")]
                crate::storage::failpoints::mvcc::hot_top_k_visited();
                visits += 1;
                if visits % 100 == 0 && deadline.charge(DeadlineSite::IndexWalk, 100).is_err() {
                    cancel = true;
                    return false;
                }
                if let Some(version) = self
                    .version_store
                    .get_visible_version(row_id, self.reader())
                    .filter(|version| !version.is_deleted())
                {
                    let row = self.normalize_row_to_schema(version.data, schema);
                    if columns
                        .iter()
                        .zip(key)
                        .any(|(&at, key)| row.get(at) != Some(key))
                    {
                        stale = true;
                        return false;
                    }
                    rows.push((row_id, row));
                }
                rows.len() < needed
            });
        if cancel {
            return Err(Error::QueryCancelled);
        }
        if !walked || stale || self.index_view_epoch() != Some(epoch) {
            return Ok(None);
        }
        self.check_read()?;
        Ok(Some(rows.into_iter().skip(offset).take(limit).collect()))
    }

    fn collect_rows_pk_keyset(
        &self,
        start_after: Option<i64>,
        start_from: Option<i64>,
        ascending: bool,
        limit: usize,
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        // Only works if table has a single-column INTEGER PRIMARY KEY
        if self.cached_schema.pk_column_index().is_none() {
            return Ok(None);
        }

        // If transaction has local changes, fall back to regular path
        {
            let txn_versions = self.local();
            if txn_versions.has_local_changes() {
                return Ok(None);
            }
        }

        // Use the efficient keyset iteration from version store
        // Returns RowVec with (row_id, Row) tuples
        let rows = self.version_store.collect_rows_keyset(
            self.reader(),
            start_after,
            start_from,
            ascending,
            limit,
            deadline,
        )?;
        // Rows of another layout: the regular path reports the change
        if self.check_read().is_err() {
            return Ok(None);
        }
        Ok(Some(rows))
    }

    fn collect_rows_grouped_by_partition(
        &self,
        column_name: &str,
        _needed: Option<&[bool]>,
        deadline: Deadline,
    ) -> Result<Option<Vec<(Value, RowVec)>>> {
        // The index keys group the rows only while it holds what this
        // statement sees
        let Some(epoch) = self.index_view_epoch() else {
            return Ok(None);
        };

        // Check if column has an index
        let Some(index) = self.version_store.get_index_by_column(column_name) else {
            return Ok(None);
        };

        // Get all unique values from the index (partition keys)
        let Some(all_values) = index.get_all_values(deadline)? else {
            return Ok(None);
        };
        if all_values.is_empty() {
            return Ok(Some(Vec::new()));
        }

        // Collect rows grouped by partition value
        let mut result: Vec<(Value, RowVec)> = Vec::with_capacity(all_values.len());
        let mut row_ids = Vec::new();

        for partition_value in all_values {
            // Get all row IDs for this partition value - reuse buffer to avoid allocation per iteration
            row_ids.clear();
            index.get_row_ids_equal_into(std::slice::from_ref(&partition_value), &mut row_ids);

            // Collect visible rows for this partition
            let mut partition_rows = RowVec::with_capacity(row_ids.len());
            for &row_id in &row_ids {
                deadline.charge(DeadlineSite::StorageRead, 1)?;
                if let Some(version) = self
                    .version_store
                    .get_visible_version(row_id, self.reader())
                    && !version.is_deleted()
                {
                    partition_rows.push((row_id, version.data.clone()));
                }
            }

            if !partition_rows.is_empty() {
                result.push((partition_value, partition_rows));
            }
        }

        if self.index_view_epoch() != Some(epoch) {
            return Ok(None);
        }
        self.check_read()?;
        Ok(Some(result))
    }

    fn get_partition_values(
        &self,
        column_name: &str,
        deadline: Deadline,
    ) -> Result<Option<Vec<Value>>> {
        // The index keys are the values only while it holds what this
        // statement sees; a commit that moved it during the read reads again
        loop {
            let Some(epoch) = self.index_view_epoch() else {
                return Ok(None);
            };
            let Some(index) = self.version_store.get_index_by_column(column_name) else {
                return Ok(None);
            };
            let values = index.get_all_values(deadline)?;
            if self.index_view_epoch() == Some(epoch) {
                return Ok(values);
            }
        }
    }

    fn get_partition_count(&self, column_name: &str, _deadline: Deadline) -> Result<Option<usize>> {
        // The index keys are the values only while it holds what this
        // statement sees
        let Some(epoch) = self.index_view_epoch() else {
            return Ok(None);
        };

        // Get index for the column
        let Some(index) = self.version_store.get_index_by_column(column_name) else {
            return Ok(None);
        };
        // Return count of distinct non-null values without cloning
        let count = index.get_distinct_count_excluding_null();
        Ok(count.filter(|_| self.index_view_epoch() == Some(epoch)))
    }

    fn get_rows_for_partition_value(
        &self,
        column_name: &str,
        partition_value: &Value,
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        // The index names the partition's rows only while it holds what this
        // statement sees
        let Some(epoch) = self.index_view_epoch() else {
            return Ok(None);
        };

        // Get index for the column
        let index = match self.version_store.get_index_by_column(column_name) {
            Some(idx) => idx,
            None => return Ok(None),
        };

        // Get row IDs for this partition value
        let row_ids = index.get_row_ids_equal(std::slice::from_ref(partition_value));

        // Collect visible rows for this partition
        let mut rows = RowVec::with_capacity(row_ids.len());
        if deadline.is_none() {
            self.visible_rows_of(&row_ids, &mut rows);
        } else {
            self.visible_rows_timed(&row_ids, &mut rows, deadline)?;
        }

        if self.index_view_epoch() != Some(epoch) {
            return Ok(None);
        }
        self.check_read()?;
        Ok(Some(rows))
    }

    fn rename_column(&mut self, old_name: &str, new_name: &str) -> Result<()> {
        self.refuse_history("RENAME COLUMN")?;
        let store = Arc::clone(&self.version_store);
        let _ddl = store.hold_unversioned("RENAME COLUMN")?;
        crate::core::check_column_name(new_name)?;
        // The version store's schema is the truth; the cached copy follows
        // it whole, since another statement may have changed it meanwhile
        {
            let mut schema_guard = self.version_store.schema_mut();
            CompactArc::make_mut(&mut *schema_guard).rename_column(old_name, new_name)?;
        }
        self.take_schema();
        Ok(())
    }

    fn select(
        &self,
        columns: &[&str],
        expr: Option<&dyn Expression>,
    ) -> Result<Box<dyn QueryResult>> {
        // Convert column names to indices
        let column_indices: Vec<usize> = columns
            .iter()
            .filter_map(|name| self.cached_schema.find_column(name).map(|(idx, _)| idx))
            .collect();

        // Scan and collect results
        let plan = expr.and_then(|expr| self.index_plan(expr));
        let access = plan.as_ref().map_or(ScanAccess::Seq, ScanAccess::Index);
        let mut scanner = self.scan_access(access, &column_indices, None, expr, Deadline::NONE)?;
        let mut rows = Vec::new();

        while scanner.next() {
            rows.push(scanner.take_row());
        }

        scanner.close()?;

        // Create result
        let result_columns: Vec<String> = columns.iter().map(|s| s.to_string()).collect();
        let result = MemoryResult::with_rows(result_columns, rows);

        Ok(Box::new(result))
    }

    fn rows_at(
        &self,
        point: &ReadPoint,
        authority: Option<&mut KeySet<i64>>,
        deadline: Deadline,
    ) -> Result<RowVec> {
        let mut rows = self.version_store.rows_at(point, authority, deadline)?;
        self.check_read()?;
        // The handle's schema: a column change since raised the mark the read
        // checked, so every row read predates it
        for (_, row) in rows.iter_mut() {
            *row = normalize_row_to_schema(std::mem::take(row), &self.cached_schema);
        }
        Ok(rows)
    }

    fn check_history(&self, point: &ReadPoint) -> Result<()> {
        self.version_store.check_history(point)
    }

    fn set_zone_maps(&self, zone_maps: crate::storage::mvcc::zonemap::TableZoneMap) {
        self.version_store.set_zone_maps(zone_maps, self.layout);
    }

    fn get_zone_maps(&self) -> Option<std::sync::Arc<crate::storage::mvcc::zonemap::TableZoneMap>> {
        self.version_store.get_zone_maps()
    }

    fn sum_column(
        &self,
        col_idx: usize,
        deadline: Deadline,
    ) -> Result<Option<crate::core::SumAccumulator>> {
        // Only use deferred aggregation if no uncommitted local changes
        // (local changes are in txn_versions, not the main version_store)
        let txn_versions = self.local();
        if txn_versions.has_local_changes() {
            return Ok(None);
        }
        drop(txn_versions);

        let sum = self
            .version_store
            .sum_column(self.reader(), col_idx, deadline)?;
        self.check_read()?;
        Ok(Some(sum))
    }

    fn min_column(&self, col_idx: usize, deadline: Deadline) -> Result<Option<Option<Value>>> {
        // Only use deferred aggregation if no uncommitted local changes
        let txn_versions = self.local();
        if txn_versions.has_local_changes() {
            return Ok(None);
        }
        drop(txn_versions);

        let min = self
            .version_store
            .min_column(self.reader(), col_idx, deadline)?;
        self.check_read()?;
        Ok(Some(min))
    }

    fn max_column(&self, col_idx: usize, deadline: Deadline) -> Result<Option<Option<Value>>> {
        // Only use deferred aggregation if no uncommitted local changes
        let txn_versions = self.local();
        if txn_versions.has_local_changes() {
            return Ok(None);
        }
        drop(txn_versions);

        let max = self
            .version_store
            .max_column(self.reader(), col_idx, deadline)?;
        self.check_read()?;
        Ok(Some(max))
    }

    fn compute_grouped_aggregates(
        &self,
        keys: &[crate::storage::mvcc::version_store::GroupBy],
        aggregates: &[crate::storage::mvcc::version_store::AggregateCall],
        filter: Option<&dyn Expression>,
        deadline: Deadline,
    ) -> Result<Option<crate::functions::aggregate::GroupedAggregates>> {
        // The rows a WHERE passes are the scan's to read
        if filter.is_some() {
            return Ok(None);
        }
        // Only use storage-level aggregation if no uncommitted local changes
        let txn_versions = self.local();
        if txn_versions.has_local_changes() {
            return Ok(None);
        }
        drop(txn_versions);

        let groups = self.version_store.compute_grouped_aggregates(
            self.reader(),
            keys,
            aggregates,
            deadline,
        )?;
        self.check_read()?;
        // A pass whose last charge read no clock is checked once more
        deadline.check()?;
        Ok(groups)
    }
}
