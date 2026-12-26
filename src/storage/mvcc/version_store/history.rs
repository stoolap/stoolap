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

use std::sync::atomic::Ordering;
use std::sync::Arc;

use crate::common::deadline::{Deadline, DeadlineSite, CHARGE_BEAT};
use crate::common::KeySet;
use crate::core::{Error, RowVec};
use crate::storage::mvcc::commit_log::ReadPoint;
use crate::storage::mvcc::registry::HistoryEvent;
use smallvec::SmallVec;

#[cfg(not(test))]
use super::VisibilityChecker;
use super::{
    chain_prefix, chain_reaches, unpack_arena_idx, CommitOf, RowVersion, VersionChainEntry,
    VersionStore, UNSTAMPED,
};

/// What a new head keeps of the chain it replaces
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum KeptHistory {
    /// The replaced head and the history behind it
    Whole,
    /// The first versions of the chain, the replaced head counted: the
    /// last of them is one every open snapshot reaches first
    Prefix(usize),
    /// Nothing: the head is displaced
    Nothing,
}

impl VersionStore {
    /// What a new head keeps of `existing`'s chain. Past the history limit
    /// the chain goes, except what a snapshot or view still reads: cut below
    /// a version the maintenance limit sees within the first `limit`
    /// versions, since every reader walking from the head stops there;
    /// kept whole when the oldest reader reads further back. Both walks
    /// stop at the limit, so a write does not traverse a long chain. A cut
    /// raises the history mark to the oldest version kept, `head_stamp`
    /// being the new head's
    pub(super) fn history_kept(
        &self,
        existing: &VersionChainEntry,
        head_stamp: i64,
    ) -> KeptHistory {
        let limit = self.max_version_history;
        // An unstamped head has not committed: every point until it does reads below it
        if limit == 0 || head_stamp == UNSTAMPED || !chain_reaches(existing, limit) {
            return KeptHistory::Whole;
        }
        let Some(checker) = self.visibility_checker.as_ref() else {
            self.raise_history_mark(head_stamp);
            return KeptHistory::Nothing;
        };
        // The writer holds the row, so every version of the chain is complete
        let Some(bound) = checker.history_limit() else {
            self.raise_history_mark(head_stamp);
            return KeptHistory::Nothing;
        };
        let mut walked: SmallVec<[&VersionChainEntry; 16]> = SmallVec::new();
        let mut current = Some(existing);
        while let Some(node) = current {
            if walked.len() == limit {
                break;
            }
            walked.push(node);
            current = node.prev.as_deref();
        }
        let sees =
            |node: &VersionChainEntry| checker.is_committed_before(node.version.txn_id, bound - 1);
        // Any version it sees will do: the cut keeps every version above it
        let (mut low, mut high) = (0, walked.len() - 1);
        if !sees(walked[high]) {
            return KeptHistory::Whole;
        }
        while low < high {
            let mid = (low + high) / 2;
            if sees(walked[mid]) {
                high = mid;
            } else {
                low = mid + 1;
            }
        }
        if chain_reaches(walked[high], 2) {
            self.raise_history_mark(walked[high].version.create_time);
        }
        KeptHistory::Prefix(high + 1)
    }

    /// Raises the mark a historical point must pass: called before the
    /// discard it guards becomes visible
    pub fn raise_history_mark(&self, seq: i64) {
        // Callers pass a committed version's stamp: unstamped, every point so far
        let seq = match seq {
            UNSTAMPED => self
                .visibility_checker
                .as_ref()
                .map_or(0, |checker| checker.get_current_sequence()),
            seq => seq,
        };
        self.history_mark.fetch_max(seq, Ordering::AcqRel);
    }

    /// The sequence a historical point must have completed through
    pub fn history_mark(&self) -> i64 {
        self.history_mark.load(Ordering::Acquire)
    }

    /// Every row as it stood at `point`: per chain the newest version the
    /// point sees, unless that is a delete marker. `authority` collects every
    /// row with such a version, a delete marker included. Fails when the
    /// table no longer holds what the point needs, checked before and after
    /// the read
    pub fn rows_at(
        &self,
        point: &ReadPoint,
        mut authority: Option<&mut KeySet<i64>>,
        deadline: Deadline,
    ) -> Result<RowVec, Error> {
        self.check_history(point)?;
        let versions = self.versions.read().clone();
        let mut rows = RowVec::new();
        let mut unpaid = 0;
        for (&row_id, head) in versions.iter() {
            unpaid += 1;
            if unpaid == CHARGE_BEAT {
                unpaid = 0;
                deadline.charge(DeadlineSite::StorageRead, CHARGE_BEAT)?;
            }
            let mut current = Some(head);
            while let Some(entry) = current {
                if self.point_sees(point, &entry.version)? {
                    if let Some(authority) = authority.as_deref_mut() {
                        authority.insert(row_id);
                    }
                    if !entry.version.is_deleted() {
                        rows.push((row_id, entry.version.data.clone()));
                    }
                    break;
                }
                current = entry.prev.as_deref();
                // Each older version read counts as a row
                unpaid += 1;
                if unpaid == CHARGE_BEAT {
                    unpaid = 0;
                    deadline.charge(DeadlineSite::StorageRead, CHARGE_BEAT)?;
                }
            }
        }
        self.check_history(point)?;
        Ok(rows)
    }

    /// The commit of `version`: its stamp, or for an unstamped one the registry's answer
    #[inline]
    fn commit_of(&self, version: &RowVersion) -> CommitOf {
        if version.create_time != UNSTAMPED {
            return CommitOf::Committed(version.create_time);
        }
        self.visibility_checker
            .as_ref()
            .map_or(CommitOf::Unknown, |checker| {
                checker.commit_of(version.txn_id)
            })
    }

    /// Whether `version` had committed by `point`. An unstamped one asks the
    /// registry for its commit; one the registry no longer records cannot
    /// be placed, and the read fails rather than guess
    fn point_sees(&self, point: &ReadPoint, version: &RowVersion) -> Result<bool, Error> {
        match self.commit_of(version) {
            CommitOf::Committed(seq) => Ok(point.sees(seq)),
            CommitOf::NotCommitted => Ok(false),
            CommitOf::Unknown => Err(Error::invalid_argument(format!(
                "AS OF point is older than table '{}' still holds: a version \
                 of transaction {} can no longer be placed",
                self.table_name, version.txn_id
            ))),
        }
    }

    /// Whether this table still holds everything `point` needs
    pub fn check_history(&self, point: &ReadPoint) -> Result<(), Error> {
        let mark = self.history_mark();
        if point.completed_through() >= mark {
            return Ok(());
        }
        let oldest = self
            .visibility_checker
            .as_ref()
            .and_then(|checker| checker.oldest_time_through(mark))
            .map_or_else(
                || "no earlier point than the next commit".to_string(),
                |nanos| {
                    let time = chrono::DateTime::from_timestamp_nanos(nanos);
                    format!("its oldest point is {time}")
                },
            );
        Err(Error::invalid_argument(format!(
            "AS OF point is older than table '{}' still holds: {oldest}",
            self.table_name
        )))
    }

    /// Begins a change that destroys this table's history, held until the
    /// change is done or undone: no point taken before it reads past it
    pub fn begin_history_event(&self) -> Option<HistoryEvent> {
        #[cfg(not(test))]
        let event = self
            .visibility_checker
            .as_ref()
            .map(|registry| registry.begin_history_event());
        #[cfg(test)]
        let event: Option<HistoryEvent> = None;
        if let Some(event) = &event {
            self.raise_history_mark(event.seq());
        }
        event
    }

    /// The point a retention pass for `retention` takes: a version it sees
    /// is older. Without a registry nothing keeps history, so None
    fn retention_point(&self, retention: std::time::Duration) -> Option<ReadPoint> {
        let time = super::commit_log::wall_clock() - retention.as_nanos() as i64;
        self.visibility_checker
            .as_ref()
            .and_then(|checker| checker.retention_point(time))
    }

    /// Whether a retention pass at `point` finds `version` past retention.
    /// One the registry no longer places stays: no mark could bound its discard
    fn past_retention(&self, point: Option<&ReadPoint>, version: &RowVersion) -> bool {
        point.is_none_or(|point| match self.commit_of(version) {
            CommitOf::Committed(seq) => point.sees(seq),
            CommitOf::NotCommitted | CommitOf::Unknown => false,
        })
    }

    /// Cleanup deleted rows that are older than the retention period.
    ///
    /// This removes soft-deleted rows that are no longer visible to any active
    /// transaction and are older than the specified retention period.
    /// Also clears the arena slots to release memory.
    pub fn cleanup_deleted_rows(&self, retention_period: std::time::Duration) -> i32 {
        if self.closed.load(Ordering::Acquire) || self.is_cold_restricted() {
            return 0;
        }
        // Held through the index maintenance and the release of the slots'
        // data after the versions lock; the slots' identity is cleared under it
        let Some(mut admitted) = self.admit_gc() else {
            return 0;
        };

        let point = self.retention_point(retention_period);

        let mut rows_to_delete = Vec::new();
        // A delete committed below the bound is complete and seen by every reader
        let checker = self.visibility_checker.as_ref();
        let cutoff = checker.map_or(i64::MAX, |checker| checker.maintenance_limit() - 1);
        let removable = |version: &RowVersion| {
            version.is_deleted()
                && checker.is_none_or(|checker| {
                    checker.is_committed_before(version.deleted_at_txn_id, cutoff)
                })
        };

        // Clone CowBTree once (O(1) Arc clone) to choose rows without the lock
        let versions = self.versions.read().clone();

        // First pass: identify deleted rows older than retention period
        for (&row_id, chain) in versions.iter() {
            if self.past_retention(point.as_ref(), &chain.version) && removable(&chain.version) {
                rows_to_delete.push(row_id);
            }
        }

        if rows_to_delete.is_empty() {
            return 0;
        }
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::mvcc::gc_rows_chosen();

        // Second pass: acquire write lock and re-validate before removing.
        // Between the snapshot (first pass) and now, a concurrent transaction may have
        // committed a new version for a row_id we marked for deletion (e.g., re-INSERT
        // with the same PK value). We must re-check that each row is still deleted
        // before removing it to prevent data loss.
        // Arena indices are read directly from the live entry under the write lock
        // to avoid index misalignment with the rows_to_delete vector.
        let mut actually_deleted = 0usize;
        let mut actual_arena_indices = Vec::with_capacity(rows_to_delete.len());
        let resets = {
            let mut versions = self.versions.write();
            for &row_id in &rows_to_delete {
                // Re-check: the row must still exist AND still be deleted below the bound
                if let Some(entry) = versions.get(row_id)
                    && removable(&entry.version)
                    && self.past_retention(point.as_ref(), &entry.version)
                {
                    if let Some(idx) = unpack_arena_idx(entry.arena_idx) {
                        actual_arena_indices.push(idx);
                    }
                    // A point before the delete would need the row
                    self.raise_history_mark(entry.version.create_time);
                    versions.remove(row_id);
                    actually_deleted += 1;
                }
            }
            // Readers probe slot row_id - 1 before the chain, so the slot must
            // stop naming the row before a reinsert can commit it elsewhere
            (!actual_arena_indices.is_empty())
                .then(|| self.arena.clear_meta_batch(&actual_arena_indices))
        };

        if actually_deleted == 0 {
            return 0;
        }
        admitted.removed = true;
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::mvcc::gc_rows_removed();

        // Commit and replay already removed the reclaimed rows' index entries.
        // Removing them again here could erase a newer row that reused the
        // same key and ID, so only index-specific maintenance runs (e.g. HNSW
        // graph compaction), outside the index map lock
        for index in self.get_all_indexes() {
            if !index.column_ids().is_empty() {
                let _ = index.cleanup();
            }
        }

        // A slot reaches the free list only here, after its row is gone; a
        // TRUNCATE since may have put new rows in these slots
        if let Some(resets) = resets {
            self.arena.release_batch(&actual_arena_indices, resets);
        }

        actually_deleted as i32
    }

    /// Cleanup old previous versions that are no longer needed
    ///
    /// This prunes old version chains, keeping only versions that are:
    /// 1. Needed by active transactions
    /// 2. Within the retention period (for AS OF TIMESTAMP queries)
    pub fn cleanup_old_previous_versions(&self) -> i32 {
        let trimmed = self.trim_history_past_limit();
        // Default 24-hour retention for background cleanup
        trimmed as i32
            + self.cleanup_old_previous_versions_with_retention(std::time::Duration::from_secs(
                24 * 60 * 60,
            ))
    }

    /// Cuts every chain longer than the history limit whose head is
    /// committed: below the first version the maintenance limit sees,
    /// however deep, keeping at least the history limit. A publication
    /// looks no further than the limit, so this pass reclaims what it
    /// leaves. Returns the versions dropped
    pub fn trim_history_past_limit(&self) -> usize {
        let limit = self.max_version_history;
        if limit == 0 || self.closed.load(Ordering::Acquire) {
            return 0;
        }
        let Some(checker) = self.visibility_checker.as_ref() else {
            return 0;
        };
        let candidates: Vec<i64> = {
            let versions = self.versions.read().clone();
            versions
                .iter()
                .filter(|(_, entry)| chain_reaches(entry, limit + 1))
                .map(|(&row_id, _)| row_id)
                .collect()
        };
        if candidates.is_empty() {
            return 0;
        }
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::trim_lock_starting();
        let mut dropped = 0;
        let mut versions = self.versions.write();
        // Read under the lock, so no commit can replace a head a newer snapshot reads
        let cutoff = checker.maintenance_limit() - 1;
        for row_id in candidates {
            let Some(entry) = versions.get(row_id) else {
                continue;
            };
            // A head below the bound is committed; one not yet committed may
            // be taken back onto its history
            let head_seen = checker.is_committed_before(entry.version.txn_id, cutoff);
            if !head_seen && !checker.is_committed_before(entry.version.txn_id, i64::MAX) {
                continue;
            }
            let mut depth = 0;
            let mut seen_at = head_seen.then_some(0);
            let mut current = Some(entry);
            while let Some(node) = current {
                if seen_at.is_none() && checker.is_committed_before(node.version.txn_id, cutoff) {
                    seen_at = Some(depth);
                }
                depth += 1;
                current = node.prev.as_deref();
            }
            let keep = match seen_at {
                Some(at) => limit.max(at + 1),
                None => depth,
            };
            if keep >= depth {
                continue;
            }
            // A point before the oldest kept version would need a dropped one
            let mut oldest = entry;
            for _ in 1..keep {
                match oldest.prev.as_deref() {
                    Some(prev) => oldest = prev,
                    None => break,
                }
            }
            self.raise_history_mark(oldest.version.create_time);
            let prefix = entry
                .prev
                .as_deref()
                .and_then(|p| chain_prefix(p, keep - 1));
            if let Some(entry) = versions.get_mut(row_id) {
                entry.prev = prefix;
                dropped += depth - keep;
            }
        }
        dropped
    }

    pub fn cleanup_old_previous_versions_with_retention(
        &self,
        retention_period: std::time::Duration,
    ) -> i32 {
        if self.closed.load(Ordering::Acquire) || self.is_cold_restricted() {
            return 0;
        }

        let checker = match self.visibility_checker.as_ref() {
            Some(c) => c,
            None => return 0, // Need visibility checker for cleanup
        };

        let point = self.retention_point(retention_period);

        // A version committed below the bound is seen by every reader
        let cutoff = checker.maintenance_limit() - 1;

        // First pass (read lock): identify row_ids that MAY need pruning
        let mut candidate_row_ids: Vec<i64> = Vec::new();
        {
            let versions = self.versions.read().clone();
            for (&row_id, chain_entry) in versions.iter() {
                // Quick check: does this entry have any prev versions?
                if chain_entry.prev.is_none() {
                    continue;
                }
                candidate_row_ids.push(row_id);
            }
        }

        if candidate_row_ids.is_empty() {
            return 0;
        }

        // Second pass (write lock): re-read each entry from live data and prune in-place.
        // This prevents the race where a concurrent commit adds a new HEAD between
        // the snapshot read and the write — we always work on the current live entry.
        let mut cleaned = 0;
        let mut versions = self.versions.write();

        for row_id in candidate_row_ids {
            let Some(chain_entry) = versions.get(row_id) else {
                continue; // Row was removed between passes
            };

            // Collect previous versions from the LIVE entry
            let mut prev_versions: Vec<Arc<VersionChainEntry>> = Vec::new();
            let mut current = chain_entry.prev.as_ref();
            while let Some(prev_entry) = current {
                prev_versions.push(prev_entry.clone());
                current = prev_entry.prev.as_ref();
            }

            if prev_versions.is_empty() {
                continue;
            }

            // Every reader stops at the first version committed below the bound.
            // A head above it keeps that version: its readers read it, and a
            // failed commit's undo restores it
            let mut keep_count = if checker.is_committed_before(chain_entry.version.txn_id, cutoff)
            {
                0
            } else {
                prev_versions
                    .iter()
                    .position(|prev| checker.is_committed_before(prev.version.txn_id, cutoff))
                    .map_or(prev_versions.len(), |at| at + 1)
            };
            // Versions within the retention period stay, with all newer ones
            for (i, prev_entry) in prev_versions.iter().enumerate() {
                if !self.past_retention(point.as_ref(), &prev_entry.version) {
                    keep_count = keep_count.max(i + 1);
                }
            }

            // If we need to prune some versions, modify the live entry
            if keep_count < prev_versions.len() {
                // A point before the oldest kept version would need a dropped one
                let oldest_kept = match keep_count {
                    0 => &chain_entry.version,
                    n => &prev_versions[n - 1].version,
                };
                self.raise_history_mark(oldest_kept.create_time);
                let to_remove = prev_versions.len() - keep_count;
                cleaned += to_remove as i32;

                // Clone the LIVE entry (not stale snapshot) and modify
                let mut modified_entry = chain_entry.clone();

                if keep_count == 0 {
                    modified_entry.prev = None;
                } else {
                    // Rebuild chain with only kept versions
                    let kept_versions: Vec<_> =
                        prev_versions.into_iter().take(keep_count).collect();

                    // Build chain from oldest to newest (reversed)
                    let mut new_prev: Option<Arc<VersionChainEntry>> = None;
                    for entry in kept_versions.into_iter().rev() {
                        let mut cloned = (*entry).clone();
                        cloned.prev = new_prev;
                        new_prev = Some(Arc::new(cloned));
                    }
                    modified_entry.prev = new_prev;
                }

                versions.insert(row_id, modified_entry);
            }
        }

        cleaned
    }

    /// Iterate over committed (non-deleted) versions with a commit sequence
    /// cutoff for consistent snapshots: only transactions committed before
    /// the given `commit_seq_cutoff`. This ensures consistent
    /// point-in-time snapshots even when new transactions commit during iteration.
    ///
    /// # Arguments
    /// * `callback` - Called for each visible, non-deleted version
    /// * `commit_seq_cutoff` - Only include transactions with commit_seq < cutoff (0 = no filter)
    pub fn for_each_committed_version_with_cutoff<F>(&self, mut callback: F, commit_seq_cutoff: i64)
    where
        F: FnMut(i64, &RowVersion) -> bool,
    {
        if self.closed.load(Ordering::Acquire) {
            return;
        }

        // Get visibility checker for determining committed status
        let checker = match self.visibility_checker.as_ref() {
            Some(c) => c,
            None => return,
        };

        // Use a very high txn_id to see all committed rows
        let snapshot_txn_id = i64::MAX;
        let use_cutoff = commit_seq_cutoff > 0;

        // Iterate all versions
        let versions = self.versions.read().clone();
        for (&row_id, chain_entry) in versions.iter() {
            // Walk the version chain to find the visible version
            let mut current: Option<&VersionChainEntry> = Some(chain_entry);

            while let Some(e) = current {
                let version_txn_id = e.version.txn_id;
                let deleted_at_txn_id = e.version.deleted_at_txn_id;

                // Check if this version is visible
                if checker.is_visible(version_txn_id, snapshot_txn_id) {
                    // When cutoff is specified, only include versions from transactions
                    // that committed before the cutoff to ensure snapshot consistency.
                    // CRITICAL: Do NOT walk the prev chain. The extraction snapshot
                    // captures the HEAD txn_id, and classify_sealed_rows compares against
                    // it. If we extract an older version but the HEAD txn_id matches,
                    // the HEAD is removed from hot, permanently losing the newer version.
                    // The row stays entirely in hot where MVCC handles visibility.
                    if use_cutoff && !checker.is_committed_before(version_txn_id, commit_seq_cutoff)
                    {
                        break;
                    }

                    // Skip if deleted and deletion is visible (and within cutoff if specified)
                    if deleted_at_txn_id != 0
                        && checker.is_visible(deleted_at_txn_id, snapshot_txn_id)
                        && (!use_cutoff
                            || checker.is_committed_before(deleted_at_txn_id, commit_seq_cutoff))
                    {
                        break; // Row is deleted, skip
                    }

                    // Found visible, non-deleted version
                    if !callback(row_id, &e.version) {
                        return; // Callback wants to stop
                    }
                    break;
                }

                // Try older version
                current = e.prev.as_ref().map(|arc| arc.as_ref());
            }
        }
    }
}
