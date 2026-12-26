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

use super::index::{column_bounds, within};
use super::*;

/// The ids of the transaction's own rows, deletes among them: each hides
/// the committed copy of its row
struct LocalIds {
    ids: I64Set,
    min: bool,
}

impl LocalIds {
    fn hides(&self, row_id: i64) -> bool {
        if row_id == i64::MIN {
            self.min
        } else {
            self.ids.contains(row_id)
        }
    }
}

impl MVCCTable {
    /// Fast path for index-based row fetching when there are no local transaction changes.
    /// Returns Some(rows) if we can serve from index, None if we should fall through to full path.
    /// Takes RowIdVec for efficient pooled memory reuse; `deadline` is
    /// charged a run of ids at a time.
    #[inline]
    fn try_fetch_from_index(
        &self,
        row_ids: RowIdVec,
        expr: &dyn Expression,
        schema: &Schema,
        limit: usize,
        offset: usize,
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        if limit == 0 {
            return Ok(Some(RowVec::new()));
        }

        if self.local().has_local_changes() {
            return Ok(None); // Fall through to full path
        }

        // No local changes - use for_each_visible for single lock acquisition + early termination
        let mut result = RowVec::with_capacity(limit.min(row_ids.len()));
        let mut skipped = 0usize;
        let fallible = expr.can_fail();
        let mut failed = None;

        self.version_store.for_each_visible(
            &row_ids,
            self.reader(),
            deadline,
            |row_id, row_data| {
                // Re-apply filter (index may return superset for complex expressions)
                let row = self.normalize_row_to_schema(row_data, schema);
                match passes(expr, fallible, &row) {
                    Ok(true) => {
                        if skipped < offset {
                            skipped += 1;
                        } else {
                            result.push((row_id, row));
                            if result.len() >= limit {
                                return false; // Stop: LIMIT reached
                            }
                        }
                    }
                    Ok(false) => {}
                    Err(e) => {
                        failed = Some(e);
                        return false;
                    }
                }
                true // Continue
            },
        )?;
        match failed {
            Some(e) => Err(e),
            None => Ok(Some(result)),
        }
    }

    /// Up to `limit` rows past `offset` that the OR `expr` keeps, read as an
    /// `IndexPlan::Mixed` of `reads` says: the rows its indexed operands
    /// name, then a scan asking the other operands of the rows left; both
    /// charge `deadline` as they read
    fn mixed_rows_with_limit(
        &self,
        reads: &[Option<IndexPlan>],
        expr: &dyn Expression,
        limit: usize,
        offset: usize,
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        if limit == 0 {
            return Ok(Some(RowVec::new()));
        }
        let schema = &*self.cached_schema;
        let mut operands = SmallVec::new();
        index_plan::disjuncts(expr, schema, &mut operands);
        if operands.len() != reads.len() {
            return Ok(None);
        }

        // An operand whose read declines joins the scanned ones
        let mut indexed_row_ids: Vec<RowIdVec> = Vec::new();
        let mut unindexed_operands: Vec<Box<dyn Expression>> = Vec::new();
        for (read, &operand) in reads.iter().zip(&operands) {
            match read
                .as_ref()
                .and_then(|plan| self.read_indexes(plan, operand))
            {
                Some(row_ids) => indexed_row_ids.push(row_ids),
                None => unindexed_operands.push(operand.clone_box()),
            }
        }

        // Only useful when we have BOTH indexed and non-indexed operands
        if indexed_row_ids.is_empty() || unindexed_operands.is_empty() {
            return Ok(None);
        }

        // Bail if there are local transaction changes (complex merge needed)
        let txn_versions = self.local();
        if txn_versions.has_local_changes() {
            return Ok(None);
        }
        drop(txn_versions);

        read_by(true);
        // Phase 1: Fetch rows matching indexed branches
        // Build a bitset/set of indexed row IDs for dedup
        const MAX_BITSET_WORDS: usize = 131_072;
        let mut max_id = 0i64;
        let mut min_id = 0i64;
        let total_indexed: usize = indexed_row_ids.iter().map(|v| v.len()).sum();
        for ids in &indexed_row_ids {
            for &id in ids.iter() {
                if id > max_id {
                    max_id = id;
                }
                if id < min_id {
                    min_id = id;
                }
            }
        }

        // Deduplicate indexed row IDs into a single RowIdVec + build lookup set
        let num_words = if max_id >= 0 {
            (max_id as usize / 64) + 1
        } else {
            0
        };
        let use_bitset = min_id >= 0 && num_words <= MAX_BITSET_WORDS;

        let mut deduped_ids = RowIdVec::with_capacity(total_indexed);
        let mut bitset = if use_bitset {
            vec![0u64; num_words]
        } else {
            vec![]
        };
        let mut id_set = if !use_bitset {
            I64Set::with_capacity(total_indexed)
        } else {
            I64Set::new()
        };

        for ids in &indexed_row_ids {
            for &id in ids.iter() {
                if use_bitset {
                    let idx = id as usize;
                    let word = idx / 64;
                    let mask = 1u64 << (idx % 64);
                    if (bitset[word] & mask) == 0 {
                        bitset[word] |= mask;
                        deduped_ids.push(id);
                    }
                } else if id_set.insert(id) {
                    deduped_ids.push(id);
                }
            }
        }

        // Fetch indexed rows
        let mut result = RowVec::with_capacity(limit.min(total_indexed + 64));
        let mut skipped = 0usize;
        let fallible = expr.can_fail();
        let mut failed = None;

        self.version_store.for_each_visible(
            &deduped_ids,
            self.reader(),
            deadline,
            |row_id, row_data| {
                let row = self.normalize_row_to_schema(row_data, schema);
                // Re-apply full OR filter to ensure correctness (index may return superset)
                match passes(expr, fallible, &row) {
                    Ok(true) => {
                        if skipped < offset {
                            skipped += 1;
                        } else {
                            result.push((row_id, row));
                            if result.len() >= limit {
                                return false;
                            }
                        }
                    }
                    Ok(false) => {}
                    Err(e) => {
                        failed = Some(e);
                        return false;
                    }
                }
                true
            },
        )?;
        if let Some(e) = failed {
            return Err(e);
        }

        if result.len() >= limit {
            return Ok(Some(result));
        }

        read_by(false);
        // Phase 2: Scan for rows matching non-indexed branches (skip already-found rows)
        // Build filter from non-indexed operands only
        let mut unindexed_filter: Box<dyn Expression> = if unindexed_operands.len() == 1 {
            unindexed_operands.into_iter().next().unwrap()
        } else {
            Box::new(OrExpr::new(unindexed_operands))
        };
        unindexed_filter.prepare_for_schema(schema);

        let remaining_offset = offset.saturating_sub(skipped);
        let mut scan_skipped = 0usize;

        // Rows phase 1 answered, left out before the filter is asked of them
        let already_found = |row_id: i64| {
            if use_bitset {
                let idx = row_id as usize;
                idx / 64 < bitset.len() && (bitset[idx / 64] & (1u64 << (idx % 64))) != 0
            } else {
                id_set.contains(row_id)
            }
        };

        // Streaming scan: filter + dedup + limit inline, no bulk materialization
        self.version_store.for_each_visible_filtered(
            self.reader(),
            unindexed_filter.as_ref(),
            already_found,
            deadline,
            |row_id, row_data| {
                let row = self.normalize_row_to_schema(row_data, schema);
                if scan_skipped < remaining_offset {
                    scan_skipped += 1;
                } else {
                    result.push((row_id, row));
                    if result.len() >= limit {
                        return false; // stop
                    }
                }
                true // continue
            },
        )?;

        Ok(Some(result))
    }

    /// Returns the row count visible to this transaction
    ///
    /// OPTIMIZATION: Uses single-pass counting instead of per-row visibility checks.
    /// Reduces lock acquisitions from O(N) to O(1) for the global store.
    pub fn row_count(&self, deadline: Deadline) -> Result<usize> {
        // Count global visible versions in single pass (O(1) lock instead of O(N))
        let mut count = self
            .version_store
            .count_visible_rows(self.reader(), deadline)?;

        // Adjust for local changes (uncommitted in this transaction)
        let txn_versions = self.local();
        let mut unpaid = 0;
        for (row_id, version) in txn_versions.iter_local() {
            unpaid += 1;
            if unpaid == CHARGE_BEAT {
                unpaid = 0;
                deadline.charge(DeadlineSite::StorageRead, CHARGE_BEAT)?;
            }
            // Check if this row exists in global store
            let exists_in_global = self.version_store.quick_check_row_existence(row_id);

            if version.is_deleted() {
                // If deleted locally and existed in global, subtract from count
                if exists_in_global {
                    count = count.saturating_sub(1);
                }
            } else {
                // If inserted locally and not in global, add to count
                if !exists_in_global {
                    count += 1;
                }
            }
        }

        Ok(count)
    }

    /// Fast O(1) row count for COUNT(*) queries without local changes
    ///
    /// Returns Some(count) if the fast path can be used (no local changes),
    /// Returns None if the caller should fall back to the full row_count() method.
    ///
    /// OPTIMIZATION: This uses the pre-computed committed_row_count which is O(1)
    /// instead of iterating all rows with visibility checks.
    #[inline]
    pub fn fast_row_count(&self) -> Option<usize> {
        // Check if there are any local changes
        let txn_versions = self.local();
        if txn_versions.has_local_changes() {
            return None;
        }
        // A commit moves the count as it publishes, before it is visible,
        // and the count includes rows a snapshot does not see. Under a view
        // only commits that add or remove rows move it
        if self.version_store.needs_snapshot_isolation(self.txn_id) {
            return None;
        }
        let token = || match self.view.as_ref() {
            Some(view) => self.version_store.membership_token(view),
            None => self.version_store.publish_epoch_if_quiet(),
        };
        let quiet = token()?;
        let count = self.version_store.committed_row_count();
        (token() == Some(quiet)).then_some(count)
    }

    /// `ids`, sorted, with the transaction's own inserts in `txn_versions`
    /// added and its deletes taken out; `TIMED` charges `deadline` a run of
    /// its rows at a time, and the committed ids before they are sorted
    #[inline(always)]
    pub(super) fn merge_local_ids<const TIMED: bool>(
        txn_versions: &LocalRows<'_>,
        ids: &mut Vec<i64>,
        deadline: Deadline,
    ) -> Result<()> {
        let mut deleted = crate::common::I64Set::new();
        let mut inserted = Vec::new();
        let mut unpaid = 0usize;
        for (row_id, version) in txn_versions.iter_local() {
            if TIMED {
                deadline.charge_one(DeadlineSite::StorageRead, &mut unpaid)?;
            }
            if version.is_deleted() {
                deleted.insert(row_id);
            } else {
                inserted.push(row_id);
            }
        }
        if TIMED {
            deadline.charge(DeadlineSite::StorageRead, ids.len())?;
        }
        ids.retain(|id| !deleted.contains(*id));
        ids.extend(inserted);
        ids.sort_unstable();
        ids.dedup();
        Ok(())
    }

    /// [`Self::merge_local_ids`] charged, compiled apart so the untimed
    /// loop holds no charge
    #[inline(never)]
    pub(super) fn merge_local_ids_timed(
        txn_versions: &LocalRows<'_>,
        ids: &mut Vec<i64>,
        deadline: Deadline,
    ) -> Result<()> {
        Self::merge_local_ids::<true>(txn_versions, ids, deadline)
    }

    /// The ids of the transaction's own rows in `txn_versions`; `TIMED`
    /// charges `deadline` a run of them at a time
    #[inline(always)]
    fn local_ids<const TIMED: bool>(
        txn_versions: &LocalRows<'_>,
        deadline: Deadline,
    ) -> Result<LocalIds> {
        let mut ids = LocalIds {
            ids: I64Set::new(),
            min: false,
        };
        let mut unpaid = 0usize;
        for (row_id, _) in txn_versions.iter_local() {
            if TIMED {
                deadline.charge_one(DeadlineSite::StorageRead, &mut unpaid)?;
            }
            if row_id == i64::MIN {
                ids.min = true;
            } else {
                ids.ids.insert(row_id);
            }
        }
        Ok(ids)
    }

    /// The transaction's own rows in `txn_versions` it did not delete, as
    /// the schema reads them; the guard goes with them, so a filter asked of
    /// them runs without it. `TIMED` charges `deadline` a run of them at a
    /// time
    #[inline(always)]
    fn local_rows<const TIMED: bool>(
        &self,
        txn_versions: LocalRows<'_>,
        deadline: Deadline,
    ) -> Result<RowVec> {
        let mut rows = RowVec::new();
        let mut unpaid = 0usize;
        for (row_id, version) in txn_versions.iter_local() {
            if TIMED {
                deadline.charge_one(DeadlineSite::StorageRead, &mut unpaid)?;
            }
            if version.is_deleted() {
                continue;
            }
            let row = self.normalize_row_to_schema(version.data.clone(), &self.cached_schema);
            rows.push((row_id, row));
        }
        Ok(rows)
    }

    /// Collect all visible rows, optionally filtered
    ///
    /// Optimized to use batch fetch even when there are local changes,
    /// then merge the results.
    /// Returns RowVec for zero-allocation reuse across queries.
    #[inline]
    pub(super) fn collect_visible_rows(
        &self,
        filter: Option<&dyn Expression>,
        deadline: Deadline,
    ) -> Result<RowVec> {
        let txn_versions = self.local();
        let schema = &self.cached_schema;

        // Check if we have local versions (uncommitted changes in this transaction)
        let has_local = txn_versions.has_local_changes();

        if !has_local {
            drop(txn_versions);
            // No local versions - use thread-local cached Vec for zero-allocation reuse
            // Arena storage provides 50x+ faster scans via contiguous memory access
            if let Some(expr) = filter {
                // Use filtered version - returns RowVec directly
                return self.version_store.get_all_visible_rows_filtered(
                    self.reader(),
                    expr,
                    deadline,
                );
            }

            // Use cached version for unfiltered scans (main optimization)
            let raw_rows = self
                .version_store
                .get_all_visible_rows_cached(self.reader(), deadline)?;

            // OPTIMIZATION: Skip normalization if first row matches schema column count
            // This is the common case when no ALTER TABLE ADD/DROP COLUMN has occurred
            let schema_cols = schema.columns.len();
            if raw_rows
                .first()
                .is_none_or(|(_, row)| row.len() == schema_cols)
            {
                // Fast path: all rows should have same column count, skip normalization
                return Ok(raw_rows);
            }

            // Slow path: need to normalize rows for schema evolution
            // Iterate over cached vec (drains it), collect into RowVec
            return Ok(raw_rows
                .into_iter()
                .map(|(row_id, row)| (row_id, self.normalize_row_to_schema(row, schema)))
                .collect());
        }
        let fallible = filter.is_some_and(|expr| expr.can_fail());

        // Has local versions - use batch fetch then merge
        // Step 1: Get all global rows in one batch (single lock acquisition)
        // Uses thread-local cached Vec for zero-allocation reuse
        let global_rows = self
            .version_store
            .get_all_visible_rows_cached(self.reader(), deadline)?;

        // Step 2: The local rows and their ids, the guard let go
        let (local_ids, local_rows) = match deadline.is_none() {
            true => (
                Self::local_ids::<false>(&txn_versions, deadline)?,
                self.local_rows::<false>(txn_versions, deadline)?,
            ),
            false => (
                Self::local_ids::<true>(&txn_versions, deadline)?,
                self.local_rows::<true>(txn_versions, deadline)?,
            ),
        };

        // Step 3: Pre-allocate result
        let mut rows = RowVec::with_capacity(global_rows.len() + local_rows.len());

        // Step 4: Add global rows that don't have local overrides
        for (row_id, row) in global_rows {
            deadline.charge(DeadlineSite::StorageRead, 1)?;
            if local_ids.hides(row_id) {
                continue; // Local version takes precedence
            }
            // Normalize row to match current schema (handles ALTER TABLE ADD/DROP COLUMN)
            let row = self.normalize_row_to_schema(row, schema);
            if let Some(expr) = filter
                && !passes(expr, fallible, &row)?
            {
                continue;
            }
            rows.push((row_id, row));
        }

        // Step 5: Add local versions (both updates and inserts)
        for (row_id, row) in local_rows {
            deadline.charge(DeadlineSite::StorageRead, 1)?;
            if let Some(expr) = filter
                && !passes(expr, fallible, &row)?
            {
                continue;
            }
            rows.push((row_id, row));
        }

        Ok(rows)
    }

    /// Collect visible rows with early termination when limit is reached
    /// This is the LIMIT pushdown optimization
    pub(super) fn collect_visible_rows_with_limit(
        &self,
        access: ScanAccess<'_>,
        filter: Option<&dyn Expression>,
        limit: usize,
        offset: usize,
    ) -> Result<RowVec> {
        let none = Deadline::NONE;
        if let Some(rows) = self.access_rows_with_limit(access, filter, limit, offset, none)? {
            return Ok(rows);
        }
        read_by(false);
        self.visible_rows_with_limit(filter, limit, offset, none)
    }

    /// Up to `limit` visible rows past `offset` that `filter` keeps, in row
    /// order, read without the indexes; `deadline` is charged as rows are
    /// read
    fn visible_rows_with_limit(
        &self,
        filter: Option<&dyn Expression>,
        limit: usize,
        offset: usize,
        deadline: Deadline,
    ) -> Result<RowVec> {
        // The merge below checks the limit after taking a row
        if limit == 0 {
            return Ok(RowVec::new());
        }
        let schema = &self.cached_schema;
        let txn_versions = self.local();

        // Check if we have local versions (uncommitted changes in this transaction)
        let has_local = txn_versions.has_local_changes();

        if !has_local {
            drop(txn_versions);
            // No local versions - use optimized path with true LIMIT pushdown
            let raw_rows = if let Some(expr) = filter {
                // With filter + limit: use filtered limit pushdown
                // This early-terminates when limit is reached after filtering
                self.version_store.get_visible_rows_filtered_with_limit(
                    self.reader(),
                    expr,
                    limit,
                    offset,
                    deadline,
                )?
            } else {
                // No filter: use simple LIMIT pushdown
                // This avoids scanning all 10K rows for LIMIT 10 queries - ~30x speedup
                self.version_store.get_visible_rows_with_limit(
                    self.reader(),
                    limit,
                    offset,
                    deadline,
                )?
            };

            // Keep row IDs in RowVec
            return Ok(raw_rows
                .into_iter()
                .map(|(row_id, row)| (row_id, self.normalize_row_to_schema(row, schema)))
                .collect());
        }
        let bounds = (limit, offset);
        match deadline.is_none() {
            true => self.merged_rows_with_limit::<false>(txn_versions, filter, bounds, deadline),
            false => self.merged_rows_with_limit::<true>(txn_versions, filter, bounds, deadline),
        }
    }

    /// [`Self::visible_rows_with_limit`] in a transaction with rows of its
    /// own, merged over the committed ones; `TIMED` charges `deadline` a run
    /// of the rows gathered and asked at a time. Each copy stays out of its
    /// caller
    #[inline(never)]
    fn merged_rows_with_limit<const TIMED: bool>(
        &self,
        txn_versions: LocalRows<'_>,
        filter: Option<&dyn Expression>,
        (limit, offset): (usize, usize),
        deadline: Deadline,
    ) -> Result<RowVec> {
        let schema = &self.cached_schema;
        let fallible = filter.is_some_and(|expr| expr.can_fail());

        // Has local versions - use batch fetch then merge with early termination
        // Uses thread-local cached Vec for zero-allocation reuse
        let global_rows = self
            .version_store
            .get_all_visible_rows_cached(self.reader(), deadline)?;

        // A filter is asked of the local rows as they stood before it ran,
        // copied and the guard let go; with none the guard stays, and a row
        // the limit does not reach is not cloned
        let local_ids = Self::local_ids::<TIMED>(&txn_versions, deadline)?;
        let (txn_versions, local_rows) = match filter {
            Some(_) => (None, self.local_rows::<TIMED>(txn_versions, deadline)?),
            None => (Some(txn_versions), RowVec::new()),
        };

        // A user-supplied limit can be i64::MAX; only pre-allocate what
        // can actually be returned
        let mut result = RowVec::with_capacity(limit.min(4096));
        let mut count = 0;
        let mut unpaid = 0usize;

        // Add global rows that don't have local overrides
        for (row_id, row) in global_rows {
            if TIMED {
                deadline.charge_one(DeadlineSite::StorageRead, &mut unpaid)?;
            }
            if local_ids.hides(row_id) {
                continue; // Local version takes precedence
            }
            let row = self.normalize_row_to_schema(row, schema);
            if let Some(expr) = filter
                && !passes(expr, fallible, &row)?
            {
                continue;
            }
            if count >= offset {
                result.push((row_id, row));
                if result.len() >= limit {
                    return Ok(result);
                }
            }
            count += 1;
        }

        // Add local versions (both updates and inserts)
        if let Some(txn_versions) = txn_versions {
            for (row_id, version) in txn_versions.iter_local() {
                if TIMED {
                    deadline.charge_one(DeadlineSite::StorageRead, &mut unpaid)?;
                }
                if version.is_deleted() {
                    continue;
                }
                if count >= offset {
                    let row = self.normalize_row_to_schema(version.data.clone(), schema);
                    result.push((row_id, row));
                    if result.len() >= limit {
                        return Ok(result);
                    }
                }
                count += 1;
            }
            return Ok(result);
        }
        for (row_id, row) in local_rows {
            if TIMED {
                deadline.charge_one(DeadlineSite::StorageRead, &mut unpaid)?;
            }
            if let Some(expr) = filter
                && !passes(expr, fallible, &row)?
            {
                continue;
            }
            if count >= offset {
                result.push((row_id, row));
                if result.len() >= limit {
                    return Ok(result);
                }
            }
            count += 1;
        }

        Ok(result)
    }

    /// Collect visible rows with LIMIT without guaranteeing deterministic order.
    /// This is an optimization for queries with LIMIT but without ORDER BY.
    /// Since SQL doesn't guarantee order for LIMIT without ORDER BY, we can
    /// skip sorting and return rows in arbitrary order, enabling true early termination.
    pub(super) fn collect_visible_rows_with_limit_unordered(
        &self,
        access: ScanAccess<'_>,
        filter: Option<&dyn Expression>,
        limit: usize,
        offset: usize,
        deadline: Deadline,
    ) -> Result<RowVec> {
        if let Some(rows) = self.access_rows_with_limit(access, filter, limit, offset, deadline)? {
            return Ok(rows);
        }
        read_by(false);
        self.limited_rows_unordered(filter, limit, offset, deadline)
    }

    /// Up to `limit` rows past `offset` that `access` reads and `filter`
    /// keeps; None when it reads every row, or declines to. `deadline` is
    /// charged as rows are read
    fn access_rows_with_limit(
        &self,
        access: ScanAccess<'_>,
        filter: Option<&dyn Expression>,
        limit: usize,
        offset: usize,
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        let (ScanAccess::Index(plan), Some(filter)) = (access, filter) else {
            return Ok(None);
        };
        match plan {
            IndexPlan::Mixed(reads) => {
                return self.mixed_rows_with_limit(reads, filter, limit, offset, deadline)
            }
            // The one row a key names is past an offset or under no limit
            IndexPlan::Key => {
                let mut rows = self.key_rows(filter, deadline)?;
                if rows.is_some() {
                    read_by(true);
                }
                if offset > 0 || limit == 0 {
                    rows.iter_mut().for_each(|rows| rows.clear());
                }
                return Ok(rows);
            }
            IndexPlan::Read {
                index,
                read: Read::Range,
            } if index.index_type() == IndexType::BTree => {
                if let Some(rows) =
                    self.walk_range_with_limit(&**index, filter, limit, offset, deadline)?
                {
                    crate::storage::scan_path::ScanPath::IndexWalked.taken();
                    return Ok(Some(rows));
                }
            }
            _ => {}
        }
        let Some(row_ids) = self.read_indexes(plan, filter) else {
            return Ok(None);
        };
        // A key list names the transaction's own rows, read by their ids
        if plan.names_keys() && self.local().has_local_changes() {
            read_by(true);
            let rows = self.fetch_rows_by_ids(&row_ids, filter, deadline)?;
            return Ok(Some(rows.into_iter().skip(offset).take(limit).collect()));
        }
        let schema = &self.cached_schema;
        let rows = self.try_fetch_from_index(row_ids, filter, schema, limit, offset, deadline)?;
        if rows.is_some() {
            read_by(true);
        }
        Ok(rows)
    }

    /// The fewest ids a LIMIT read walks before it may give up a thinned walk
    const THINNED_WALK: usize = 960;

    /// [`Self::access_rows_with_limit`] for a range of one column `index`
    /// reads, walked in chunks of ids whose rows are read before the next
    /// chunk is taken, stopping once `limit` rows past `offset` are read.
    /// None, the rows read dropped, when it cannot walk: no statement view,
    /// local changes, a filter that can fail, an index that does not walk,
    /// a filter that keeps too few of the rows walked, or a commit that
    /// took a key out of the range while it walked
    fn walk_range_with_limit(
        &self,
        index: &dyn Index,
        filter: &dyn Expression,
        limit: usize,
        offset: usize,
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        let Some(view) = self.view.as_ref() else {
            return Ok(None);
        };
        if limit == 0 || filter.can_fail() || self.local().has_local_changes() {
            return Ok(None);
        }
        let Some(epoch) = self.committed_candidate_epoch() else {
            return Ok(None);
        };
        let mut scope = SmallVec::new();
        index_plan::conjuncts(filter, &self.cached_schema, &mut scope);
        let (lower, upper) = column_bounds(index.column_names()[0].as_str(), &scope);
        if lower.is_none() && upper.is_none() {
            return Ok(None);
        }
        // NULL, the first key, is below no value
        let null = Value::Null(DataType::Null);
        let walked_lower = lower.or(Some((&null, false)));
        let schema = &self.cached_schema;
        let mut rows = RowVec::with_capacity(limit.min(64));
        let mut skipped = 0usize;
        let mut batch: Vec<i64> = Vec::with_capacity(64);
        let mut room = 64usize;
        let mut failed = None;
        let mut unpaid = 0;
        // The rows of a batch of ids, false once `limit` rows are read
        let mut read = |batch: &[i64], rows: &mut RowVec, skipped: &mut usize| -> Result<bool> {
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::mvcc::hot_index_rows_add(batch.len());
            // Room for the batch's rows before the version locks are taken
            let wanted = batch.len().min(limit - rows.len());
            rows.reserve(wanted);
            let capacity = rows.capacity();
            self.version_store.for_each_visible_with_charge(
                batch,
                self.reader(),
                deadline,
                &mut unpaid,
                |row_id, row| {
                    let row = self.normalize_row_to_schema(row, schema);
                    if !filter.evaluate_fast(&row) {
                        return true;
                    }
                    if *skipped < offset {
                        *skipped += 1;
                        return true;
                    }
                    rows.push((row_id, row));
                    rows.len() < limit
                },
            )?;
            debug_assert_eq!(rows.capacity(), capacity);
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::mvcc::hot_ids_stepped();
            Ok(rows.len() < limit)
        };
        // A walk whose filter kept under half the rows it read gives up
        // past `Self::THINNED_WALK` ids: a key walked costs more than one
        // collected
        let (mut walked, mut thinned) = (0usize, false);
        let walks = index.walk_prefix_ordered(&[], walked_lower, upper, true, &mut |row_id, _| {
            batch.push(row_id);
            if batch.len() < room {
                return true;
            }
            walked += batch.len();
            let more = read(&batch, &mut rows, &mut skipped).unwrap_or_else(|error| {
                failed = Some(error);
                false
            });
            batch.clear();
            room = (room * 2).min(CHARGE_BEAT);
            thinned = more && walked >= Self::THINNED_WALK && (rows.len() + skipped) * 2 < walked;
            more && !thinned
        });
        if let Some(error) = failed {
            return Err(error);
        }
        if !walks || thinned {
            return Ok(None);
        }
        if !batch.is_empty() && rows.len() < limit {
            read(&batch, &mut rows, &mut skipped)?;
        }
        // A key taken out of the range while it walked may have moved a row
        // to a key walked later, or one passed
        let history = HistoryProbe::new(&self.version_store, view);
        let mut removed = false;
        history.add_to(
            index,
            &|key| key.first().is_some_and(|first| within(first, lower, upper)),
            &mut |_| removed = true,
        );
        if removed || history.declined() || self.committed_candidate_epoch() != Some(epoch) {
            return Ok(None);
        }
        Ok(Some(rows))
    }

    /// Up to `limit` visible rows past `offset` that `filter` keeps, read
    /// in no order and stopping once that many are read; `deadline` is
    /// charged as rows are read
    fn limited_rows_unordered(
        &self,
        filter: Option<&dyn Expression>,
        limit: usize,
        offset: usize,
        deadline: Deadline,
    ) -> Result<RowVec> {
        #[cfg(test)]
        self.full_scans
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let schema = &self.cached_schema;
        let txn_versions = self.local();

        // Check if we have local versions (uncommitted changes in this transaction)
        let has_local = txn_versions.has_local_changes();

        if !has_local {
            drop(txn_versions);
            // No local versions - use optimized unordered path with true early termination
            let raw_rows = if let Some(expr) = filter {
                self.version_store
                    .get_visible_rows_filtered_with_limit_unordered(
                        self.reader(),
                        expr,
                        limit,
                        offset,
                        deadline,
                    )?
            } else {
                self.version_store.get_visible_rows_with_limit_unordered(
                    self.reader(),
                    limit,
                    offset,
                    deadline,
                )?
            };

            // Keep row IDs in RowVec
            return Ok(raw_rows
                .into_iter()
                .map(|(row_id, row)| (row_id, self.normalize_row_to_schema(row, schema)))
                .collect());
        }

        // Has local versions - use same path as ordered (local changes are rare)
        // Early termination is already implemented in visible_rows_with_limit
        // when there are local changes
        drop(txn_versions);
        self.visible_rows_with_limit(filter, limit, offset, deadline)
    }

    /// The rows `access` reads, this transaction's own rows among them, that
    /// `filter` keeps; None for a scan of every row
    pub(super) fn access_rows(
        &self,
        access: ScanAccess<'_>,
        filter: Option<&dyn Expression>,
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        let (ScanAccess::Index(plan), Some(filter)) = (access, filter) else {
            return Ok(None);
        };
        if let IndexPlan::Key = plan {
            let rows = self.key_rows(filter, deadline)?;
            self.check_read()?;
            if rows.is_some() {
                read_by(true);
            }
            return Ok(rows);
        }
        let Some(mut row_ids) = self.read_indexes(plan, filter) else {
            return Ok(None);
        };
        read_by(true);
        if !plan.names_keys() {
            row_ids.extend(self.local_ids_missing_from(plan, filter, &row_ids));
        }
        let mut rows = RowVec::with_capacity(row_ids.len());
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::hot_index_rows_add(row_ids.len());
        self.fetch_rows_charged(&row_ids, filter, &mut rows, deadline)?;
        Ok(Some(rows))
    }

    /// The rows of `row_ids` that `filter` keeps, the transaction's own
    /// versions first, added to `rows`; `deadline` is charged a run of ids
    /// at a time. Untimed, the store's rows are read in one batch
    pub(super) fn fetch_rows_charged(
        &self,
        row_ids: &[i64],
        filter: &dyn Expression,
        rows: &mut RowVec,
        deadline: Deadline,
    ) -> Result<()> {
        let txn_versions = self.local();
        let schema = &self.cached_schema;
        let fallible = filter.can_fail();

        // Without local changes every id reads the global store, as given
        let mut global_row_ids = Vec::new();
        let global_ids: &[i64] = if txn_versions.has_local_changes() {
            // Don't pre-allocate based on row_ids.len() — for volume-backed tables,
            // indexes may contain row_ids that exist in frozen volumes but not in
            // the version store. Most lookups will be misses, so pre-allocating
            // for all of them wastes memory.
            global_row_ids.reserve(row_ids.len().min(4096));

            // Step 1: Check local versions first (uncommitted changes in this transaction)
            let start = rows.len();
            for ids in row_ids.chunks(CHARGE_BEAT) {
                deadline.charge(DeadlineSite::StorageRead, ids.len())?;
                for &row_id in ids {
                    if let Some(version) = txn_versions.get_local_version(row_id) {
                        if !version.is_deleted() {
                            // Normalize row to match current schema (handles ALTER TABLE ADD/DROP COLUMN)
                            let row = self.normalize_row_to_schema(version.data.clone(), schema);
                            rows.push((row_id, row));
                        }
                        // Skip global lookup - local version takes precedence
                    } else {
                        // Need to fetch from global store
                        global_row_ids.push(row_id);
                    }
                }
            }
            drop(txn_versions);
            let kept = keep_passing(
                rows.as_mut_slice(),
                start,
                |(_, row)| row,
                filter,
                fallible,
                deadline,
                DeadlineSite::StorageRead,
            )?;
            rows.truncate(kept);
            &global_row_ids
        } else {
            drop(txn_versions);
            row_ids
        };

        // Step 2: Batch fetch from global store (single lock acquisition)
        if !global_ids.is_empty() {
            if !deadline.is_none() {
                return self.fetch_global_timed(global_ids, filter, rows, deadline);
            }
            let global_rows = self
                .version_store
                .get_visible_versions_batch(global_ids, self.reader());
            self.check_read()?;

            // Apply filter to fetched rows
            for (row_id, row) in global_rows {
                // Normalize row to match current schema (handles ALTER TABLE ADD/DROP COLUMN)
                let row = self.normalize_row_to_schema(row, schema);
                if passes(filter, fallible, &row)? {
                    rows.push((row_id, row));
                }
            }
            return Ok(());
        }
        self.check_read()
    }

    /// The store's rows of [`Self::fetch_rows_charged`], a run of ids at a
    /// time, read as `for_each_visible` charges them: the run, and each run
    /// of older versions a chain walk passes. The filter is asked after the
    /// store's locks are let go. Compiled apart so the untimed loop holds no
    /// charge, which costs it registers
    #[inline(never)]
    fn fetch_global_timed(
        &self,
        global_ids: &[i64],
        filter: &dyn Expression,
        rows: &mut RowVec,
        deadline: Deadline,
    ) -> Result<()> {
        let fallible = filter.can_fail();
        for ids in global_ids.chunks(CHARGE_BEAT) {
            let mut batch = self.version_store.get_visible_versions_batch_charged(
                ids,
                self.reader(),
                deadline,
            )?;
            self.check_read()?;
            for (row_id, row) in batch.iter_mut() {
                let row = self.normalize_row_to_schema(std::mem::take(row), &self.cached_schema);
                if passes(filter, fallible, &row)? {
                    rows.push((*row_id, row));
                }
            }
        }
        Ok(())
    }

    /// The committed rows of `row_ids` this transaction sees, added to `rows`
    #[inline(always)]
    pub(super) fn visible_rows_of(&self, row_ids: &[i64], rows: &mut RowVec) {
        for &row_id in row_ids.iter() {
            if let Some(version) = self
                .version_store
                .get_visible_version(row_id, self.reader())
                && !version.is_deleted()
            {
                rows.push((row_id, version.data.clone()));
            }
        }
    }

    /// [`Self::visible_rows_of`] a run of ids at a time, each charged to
    /// `deadline` before it is read; compiled apart so the untimed loop
    /// holds no charge
    #[inline(never)]
    pub(super) fn visible_rows_timed(
        &self,
        row_ids: &[i64],
        rows: &mut RowVec,
        deadline: Deadline,
    ) -> Result<()> {
        for ids in row_ids.chunks(CHARGE_BEAT) {
            deadline.charge(DeadlineSite::StorageRead, ids.len())?;
            self.visible_rows_of(ids, rows);
        }
        Ok(())
    }

    /// The row an `IndexPlan::Key` names in `filter`, the transaction's own
    /// version before the committed one, when `filter` keeps it; None when
    /// the key is not an integer, which leaves the rows to the scan. A timed
    /// read charges `deadline` the older versions it passes
    fn key_rows(&self, filter: &dyn Expression, deadline: Deadline) -> Result<Option<RowVec>> {
        let schema = &self.cached_schema;
        // A filter that is the key equality alone keeps the row it names
        let whole = pk_equality_id(filter, schema);
        let Some(id) = whole.or_else(|| pk_conjunct_id(filter, schema)) else {
            return Ok(None);
        };
        // get_local_version keeps a local delete, which txn_versions.get()
        // would hide behind the committed row
        let row = {
            let txn_versions = self.local();
            match txn_versions.get_local_version(id) {
                Some(local) => (!local.is_deleted()).then(|| local.data.clone()),
                None => match deadline.is_none() {
                    true => self.version_store.get_visible_version(id, self.reader()),
                    false => self.version_store.get_visible_version_charged(
                        id,
                        self.reader(),
                        (deadline, &mut 0),
                    )?,
                }
                .filter(|version| !version.is_deleted())
                .map(|version| version.data.clone()),
            }
        };
        let mut rows = RowVec::new();
        if let Some(row) = row {
            let row = self.normalize_row_to_schema(row, schema);
            if whole.is_some() || passes(filter, filter.can_fail(), &row)? {
                rows.push((id, row));
            }
        }
        Ok(Some(rows))
    }

    /// Every visible row `where_expr` keeps, read through the statement's
    /// view when it has one
    pub(super) fn scan_every(
        &self,
        schema: CompactArc<Schema>,
        column_indices: &[usize],
        where_expr: Option<&dyn Expression>,
        deadline: Deadline,
    ) -> Result<Box<dyn Scanner>> {
        // Fall back to full scan - use MVCCScanner with RowVec for cache reuse
        #[cfg(test)]
        self.full_scans
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // Through a statement view the rows read later are the ones read now
        let shared = !self.local().has_local_changes();
        if let Some(view) = self.view.as_ref().filter(|_| shared) {
            let Some(rows) = self.version_store.hot_rows() else {
                return Ok(Box::new(MVCCScanner::empty(column_indices.to_vec())));
            };
            self.check_read()?;
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::mvcc::hot_scan_checked();
            return Ok(Box::new(HotScanner::new(
                rows,
                self.reader(),
                view.clone(),
                where_expr,
                schema,
                column_indices,
                deadline,
            )));
        }
        let rows = self.collect_visible_rows(where_expr, deadline)?;
        self.check_read()?;
        let scanner = MVCCScanner::from_rows(rows, schema, column_indices.to_vec());
        Ok(Box::new(scanner))
    }
}
