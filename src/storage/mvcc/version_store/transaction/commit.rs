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

use crate::core::types::DataType;
use crate::core::{Error, Row, Value};
use crate::storage::Index;
use smallvec::SmallVec;

use super::super::publication::{held_removals, undo_index_entries, CompletedIndexOp, IndexUndo};
use super::super::removals::{HistoryName, RemoveList};
#[cfg(not(test))]
use super::super::VisibilityChecker;
use super::super::{
    key_stripe, Applied, KeyLocks, ParkedPublication, Removals, RowVersion, VersionStore,
    WriteSetEntry, WriterState, UNSTAMPED,
};
use super::{unique_error, FreshRows, TransactionVersionStore};

impl TransactionVersionStore {
    /// Takes back everything this transaction's commit applied before its
    /// marker failed: the index updates in reverse, then the versions, so
    /// the store describes the rows that stayed visible
    /// Lets go of what the commit kept for its undo, once it is visible
    pub fn release_applied(&self) {
        drop(std::mem::take(&mut *self.applied.lock()));
        self.end_removals();
        self.index_undo.lock().clear();
        self.release_held_claims();
    }

    /// The sequence the commit of this transaction publishes under, given
    /// before the commit touches an index
    pub fn note_commit_seq(&self, commit_seq: i64) {
        self.commit_seq.store(commit_seq, Ordering::Relaxed);
    }

    pub fn undo_publication(&self) {
        self.undo_index_updates();
        let applied: SmallVec<[Applied; 2]> = std::mem::take(&mut *self.applied.lock());
        for entry in applied.iter().rev() {
            self.parent_store.unpublish_version(entry, self.txn_id);
        }
        // The rows the transaction claimed are free for the next writer now,
        // not when the last handle to this store is dropped
        self.release_all_claims();
        self.claims_released.store(true, Ordering::Relaxed);
    }

    /// Takes back the index updates of this transaction's commit, in reverse
    pub fn undo_index_updates(&self) {
        let undo: SmallVec<[IndexUndo; 2]> = std::mem::take(&mut *self.index_undo.lock());
        let removals = self.removals.lock().clone();
        undo_index_entries(&self.parent_store, &undo, removals.as_deref());
        // With the entries back, the keys stay readable to older views
        self.end_removals();
    }

    /// Moves this commit's published removals among the ended ones
    fn end_removals(&self) {
        if let Some(removals) = self.removals.lock().take() {
            self.parent_store.end_removals(&removals);
        }
    }

    /// Publishes the keys the commit takes out of the indexes, before any
    /// goes. Keys the history cannot name keep older views off the indexes
    fn publish_removals(&self, removals: Removals, covered: bool) {
        if !covered || removals.seq <= 0 || self.parent_store.visibility_checker.is_none() {
            self.parent_store.note_index_removal();
            return;
        }
        self.parent_store.note_index_change();
        if removals.is_empty() {
            return;
        }
        let removals = Arc::new(removals);
        self.parent_store.publish_removals(&removals);
        if let Some(earlier) = self.removals.lock().replace(removals) {
            self.parent_store.end_removals(&earlier);
        }
    }

    /// How the history names the keys taken out of `index`, whose identity
    /// the index map gave as `identity`
    fn history_name(index: &dyn Index, identity: Option<u64>) -> HistoryName {
        if index.index_type() == crate::core::IndexType::Hnsw {
            return HistoryName::Unread;
        }
        match VersionStore::history_name_of(index, || identity) {
            Some(identity) => HistoryName::Named(identity),
            None => HistoryName::Unnamed,
        }
    }

    /// OCC validation that tolerates seal-removed rows.
    ///
    /// If a row is missing from the hot B-tree, it was moved to cold by seal.
    /// This is not a conflict for READ COMMITTED transactions. The transaction
    /// read the row data into its local txn_versions before seal removed it.
    /// On commit, the updated version is re-inserted into hot, and the
    /// skip-set dedup mechanism ensures the stale cold version is shadowed.
    /// Seal also skips rows claimed by active transactions (uncommitted_writes).
    ///
    /// For INSERT paths (read_version is None), we still check whether another
    /// transaction concurrently inserted the same row_id to prevent lost writes
    /// when explicit PK values are used.
    pub fn detect_conflicts_safe(&self) -> Result<(), Error> {
        self.check_and_hold_keys(&self.parent_store).map(drop)
    }

    /// `detect_conflicts_safe` for the commit, which holds the stripes of
    /// its new keys, locked in order before they are checked, until its rows
    /// are published
    fn check_and_hold_keys<'p>(&self, parent: &'p VersionStore) -> Result<KeyLocks<'p>, Error> {
        let mut stripes = 0u64;
        if let Some(fresh) = self.fresh.as_ref() {
            let ids = (fresh.iter().map(|(row_id, _)| row_id)).chain(fresh.moved.iter().copied());
            for row_id in ids {
                stripes |= key_stripe(row_id);
                if stripes == u64::MAX {
                    break;
                }
            }
        }
        // The write set's new keys: how many, and the first
        let (mut set_inserts, mut first_insert) = (0usize, 0i64);
        if let Some(write_set) = self.write_set.as_ref() {
            for (row_id, write_entry) in write_set.iter() {
                let Some(read_version) = &write_entry.read_version else {
                    stripes |= key_stripe(row_id);
                    set_inserts += 1;
                    first_insert = row_id;
                    continue;
                };
                // UPDATE path: check that the row hasn't been modified concurrently
                match self.parent_store.get_latest_version_id(row_id) {
                    Some(latest_txn_id) if latest_txn_id != read_version.txn_id => {
                        let table = self.parent_store.name_now();
                        return Err(Error::write_conflict(
                            table.as_str(),
                            Some(row_id),
                            Some(latest_txn_id),
                            format!("row {row_id} of table '{table}' was modified by another transaction"),
                        ));
                    }
                    Some(_) => {}
                    None => {
                        // Row is absent from the hot B-tree. This happens when seal
                        // moved the row to cold storage between our read and commit.
                        // This is NOT a real conflict — the row data is unchanged,
                        // just relocated. Skip the conflict check for this row.
                        // The commit will add the updated version to hot, and the
                        // skip-set mechanism at scan time handles dedup with cold.
                        // Its index entries come before any version of it in memory
                        stripes |= key_stripe(row_id);
                    }
                }
            }
        }
        let keys = parent.lock_key_stripes(stripes);
        // A fresh row, or one moved out of the fresh rows, is an insert where
        // none was seen, asked as one, a chunk under one hold of the
        // parent's versions
        if let Some(fresh) = self.fresh.as_ref() {
            let mut chunk = Vec::with_capacity((fresh.len() + fresh.moved.len()).min(4096));
            let mut ids = (fresh.iter().map(|(row_id, _)| row_id))
                .chain(fresh.moved.iter().copied())
                .peekable();
            while ids.peek().is_some() {
                chunk.clear();
                chunk.extend(ids.by_ref().take(4096));
                // A key another transaction took: the same answer a key
                // it sealed gives at the commit's recheck
                self.parent_store.check_new_keys(&chunk, self.txn_id)?;
            }
        }
        // INSERT path: no other transaction took a row_id this one inserted
        // where it saw none, explicit or auto-increment; a lone one is asked
        // without walking the write set again
        match (set_inserts, self.write_set.as_ref()) {
            (0, _) | (_, None) => {}
            (1, _) => self
                .parent_store
                .check_new_keys(&[first_insert], self.txn_id)?,
            (_, Some(write_set)) => {
                for (row_id, entry) in write_set.iter() {
                    if entry.read_version.is_none() {
                        self.parent_store.check_new_keys(&[row_id], self.txn_id)?;
                    }
                }
            }
        }
        Ok(keys)
    }

    /// Commit local changes to parent store
    ///
    /// Performance: This method drains local_versions to take ownership of
    /// RowVersion values, avoiding expensive clones. The transaction is
    /// consumed after commit anyway, so this is safe.
    pub fn commit(&mut self) -> Result<(), Error> {
        if self.has_local_changes() {
            return self.publish_outside_commit();
        }
        self.publish()
    }

    /// The engine has counted this store in `begin_publish`.
    pub(crate) fn commit_published(&mut self) -> Result<(), Error> {
        self.publish()
    }

    /// A direct publication: the records park in
    /// the place taken before the rows became visible. The place is taken
    /// before an index build is looked for, and a build looks for places
    /// once it holds the table, so one of them sees the other: a build of
    /// the transaction's own is refused, or this publication is, as a write
    /// conflict that publishes nothing. It does not wait: its caller holds
    /// this store, which a build of the transaction's own reads. A build
    /// seen before the place is taken refuses it with no place taken, and
    /// a transaction that ended gets its own error, build or not. A rename,
    /// a drop or a truncate holds the table as a build does, and refuses it
    /// the same
    #[cold]
    fn publish_outside_commit(&mut self) -> Result<(), Error> {
        let (store, txn_id) = (Arc::clone(&self.parent_store), self.txn_id);
        // Asked without touching the transaction's state: an open one is
        // refused as a conflict, one that ended goes on to its own error
        let building = || {
            store.index_building()
                && (store.visibility_checker.as_ref())
                    .is_none_or(|checker| matches!(checker.writer_state(txn_id), WriterState::Open))
        };
        let conflict = || {
            Error::write_conflict(
                store.table_name(),
                None,
                None,
                "the table was held for an index build, a rename, a drop or a truncate",
            )
        };
        if building() {
            return Err(conflict());
        }
        let place = (store.visibility_checker.as_ref())
            .and_then(|checker| checker.reserve_publication_in(txn_id, &store));
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::raw_publication_reserved();
        self.note_commit_seq(0);
        let schema = store.schema();
        let published = if store.is_managed_history() {
            Err(crate::storage::mvcc::engine::history_refused(
                store.table_name(),
                "a direct commit",
            ))
        } else if schema.is_versioned() {
            Err(crate::storage::mvcc::engine::versioned_refused(
                store.table_name(),
                "a direct commit",
            ))
        } else if building() {
            Err(conflict())
        } else {
            self.publish()
        };
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::raw_publication_made();
        if place.is_some()
            || !self.applied.get_mut().is_empty()
            || !self.index_undo.get_mut().is_empty()
        {
            self.park_publication(place);
        }
        published
    }

    /// Publishes the local changes: the indexes, then the versions
    fn publish(&mut self) -> Result<(), Error> {
        // Before any index or version is touched: a transaction that ended
        // publishes nothing
        if self.has_local_changes() && !self.parent_store.admit_publication(self.txn_id) {
            return Err(Error::TransactionEnded);
        }
        // Rows written under a layout a column change has since replaced
        // would be read at the wrong positions: refused here before the
        // indexes take them, and again under the versions lock as they
        // are published
        let layout = self.layout_bound();
        self.parent_store.check_layout(layout)?;
        // OCC validation: detect concurrent write conflicts.
        // Rows removed by seal (missing from hot B-tree) are not conflicts —
        // they were moved to cold segments, not modified by another transaction.
        let keys = self.check_and_hold_keys(&self.parent_store)?;
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::commit_index_capture_next();

        // Update indexes BEFORE committing versions
        self.update_indexes_on_commit()?;
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::mvcc::indexes_published();

        // Commit local versions to parent store, each stamped with the
        // commit's sequence in place of its write time
        let stamp = match self.parent_store.committing_sequence(self.txn_id) {
            // Published before the commit took a sequence: 0 is recovered state
            0 => UNSTAMPED,
            seq => seq,
        };
        let stamped = |mut version: RowVersion| {
            version.create_time = stamp;
            version
        };
        let fresh = self.fresh.take();
        if let Some(local_versions) = self.local_versions.as_mut() {
            if local_versions.len() == 1 && fresh.is_none() {
                // Single-row fast path: avoid Vec allocation
                let single = local_versions
                    .drain()
                    .next()
                    .and_then(|(row_id, mut versions)| {
                        versions.pop().map(|v| (row_id, stamped(v)))
                    });
                if let Some((row_id, version)) = single {
                    match self
                        .parent_store
                        .add_version_single(row_id, version, layout)
                    {
                        Ok(applied) => self.applied.lock().push(applied),
                        Err(error) => {
                            self.undo_index_updates();
                            return Err(error);
                        }
                    }
                }
            } else {
                // Multi-row path: the fresh rows' slots become the batch
                let mut batch: Vec<(i64, RowVersion)> = match fresh {
                    Some(FreshRows {
                        rows,
                        positions,
                        moved,
                    }) => {
                        drop((positions, moved));
                        (rows.into_iter())
                            .filter_map(|(row_id, version)| Some((row_id, stamped(version?))))
                            .collect()
                    }
                    None => Vec::new(),
                };
                batch.extend(local_versions.drain().filter_map(|(row_id, mut versions)| {
                    versions.pop().map(|v| (row_id, stamped(v)))
                }));

                // Sort by row_id to ensure deterministic locking order; the
                // ids are distinct, so an unstable sort orders them the same
                batch.sort_unstable_by_key(|(row_id, _)| *row_id);

                match self.parent_store.add_versions_batch(batch, layout) {
                    Ok(applied) => self.applied.lock().extend(applied),
                    Err(error) => {
                        self.undo_index_updates();
                        return Err(error);
                    }
                }
            }
        }

        // Release ALL claims from write_set (includes both local and external claims).
        // Must drain the entire write_set — external claims from track_external_claim()
        // have no corresponding local_versions entry. A held row has no
        // version to guard it until the commit is visible: its claim stays
        let held = self.held.get_mut().as_ref().filter(|held| !held.is_empty());
        if let Some(write_set) = self.write_set.as_mut() {
            if write_set.len() == 1 && held.is_none() {
                // Single-claim fast path: avoid Vec allocation
                if let Some((row_id, _)) = write_set.drain().next() {
                    self.parent_store.release_row_claim(row_id, self.txn_id);
                }
            } else {
                let mut unheld = (write_set.drain())
                    .map(|(row_id, _)| row_id)
                    .filter(|&row_id| held.is_none_or(|held| !held.contains_key(row_id)));
                // Rows every one held reserve nothing; from the first row no
                // hold keeps, the entries left bound the list
                if let Some(first) = unheld.next() {
                    let mut row_ids: Vec<i64> =
                        Vec::with_capacity(1 + unheld.size_hint().1.unwrap_or(0));
                    row_ids.push(first);
                    row_ids.extend(unheld);
                    // Sort by row_id to ensure deterministic locking order
                    row_ids.sort_unstable();
                    self.parent_store
                        .release_row_claims_batch(&row_ids, self.txn_id);
                }
            }
        }
        // The rows are the parent store's now, where a lowering sees them
        self.stop_inserting();
        drop(keys);

        Ok(())
    }

    /// Update indexes during commit
    ///
    /// This method updates all indexes with the changes from this transaction.
    /// For each row being committed:
    /// - If there's an old version (UPDATE/DELETE), remove the old indexed values
    /// - If the new version is not deleted (INSERT/UPDATE), add the new indexed values
    ///
    /// Uses two paths:
    /// - Single-row fast path: SmallVec + immediate apply (zero heap allocation for 1-2 column indexes)
    /// - Multi-row batch path: Collects changes, then applies in batch (reduces lock acquisitions)
    ///
    /// Returns an error if a unique constraint is violated.
    fn update_indexes_on_commit(&self) -> Result<(), Error> {
        // Early exit if no local changes
        let local = self.local_rows();
        if local.len() == 0 {
            return Ok(());
        }

        // Get all indexes, each with its identity at the same position - early
        // exit if none
        let (indexes, identities) = self.parent_store.indexes_with_identities();
        // The set taken binds the positions of the layout the rows are in
        self.parent_store.check_layout(self.layout_bound())?;
        if indexes.is_empty() {
            // Without an index to tell inserts from updates, any row counts
            self.parent_store.note_membership_change();
            return Ok(());
        }

        // FAST PATH: Single-row commit (most common case for auto-commit INSERT/UPDATE/DELETE)
        // Uses SmallVec to avoid heap allocation for 1-2 column indexes
        if local.len() == 1 && self.fresh.is_none() {
            return self.update_indexes_single_row(&indexes, &identities);
        }

        // BATCH PATH: Multi-row commit
        // Sort indexes by name for deterministic lock ordering (prevents deadlocks)
        let mut indexes: SmallVec<[_; 4]> = indexes.into_iter().zip(identities).collect();
        indexes.sort_by(|a, b| a.0.name().cmp(b.0.name()));

        let num_indexes = indexes.len();

        // Pre-allocate per-index batch vectors
        let mut add_batches: Vec<Vec<(i64, Vec<crate::core::Value>)>> =
            (0..num_indexes).map(|_| Vec::new()).collect();
        let mut remove_batches: Vec<Vec<(i64, Vec<crate::core::Value>)>> =
            (0..num_indexes).map(|_| Vec::new()).collect();
        // The removals of keys the index never held, as runs of places in
        // each index's removals: an undo puts back only what the commit
        // took out. Sized at the first one
        let mut unheld: Vec<Vec<std::ops::Range<usize>>> = Vec::new();
        let mut membership = false;

        // Collect index updates for each row
        for (row_id, versions) in local.iter() {
            // Get the latest version for this row (last in the list)
            let Some(new_version) = versions.last() else {
                continue;
            };

            let is_deleted = new_version.is_deleted();
            let new_row = &new_version.data;

            let entry = self.write_set.as_ref().and_then(|ws| ws.get(row_id));
            let (old_row, checkerless) = self.previous_index_row(entry, row_id, is_deleted);
            let old_row = old_row.or(checkerless.as_ref());
            let sealed = entry.is_some_and(|entry| entry.sealed);
            membership |= is_deleted || old_row.is_none() || sealed;

            for (idx, (index, _)) in indexes.iter().enumerate() {
                let column_ids = index.column_ids();
                if column_ids.is_empty() {
                    continue;
                }
                // A volume's copy was never in a hot index: to those the row
                // is new, its old keys are removed only where they are, and
                // its deletion takes nothing out
                let kept_sealed = index.index_type() == crate::core::IndexType::Hnsw;
                if sealed && !kept_sealed && is_deleted {
                    continue;
                }
                let old_row = if sealed && !kept_sealed {
                    None
                } else {
                    old_row
                };

                // OPTIMIZATION: For UPDATEs, check if any indexed column changed
                // BEFORE allocating Vecs
                if let Some(old_r) = old_row
                    && !is_deleted
                {
                    // UPDATE case: check if indexed columns differ
                    let any_changed = column_ids.iter().any(|&col_id| {
                        let col_idx = col_id as usize;
                        let old_val = old_r.get(col_idx);
                        let new_val = new_row.get(col_idx);
                        old_val != new_val
                    });

                    if !any_changed {
                        // Indexed columns unchanged - skip this index
                        continue;
                    }

                    // Values differ - collect old and new values
                    let old_values: Vec<crate::core::Value> = column_ids
                        .iter()
                        .map(|&col_id| {
                            old_r
                                .get(col_id as usize)
                                .cloned()
                                .unwrap_or(crate::core::Value::Null(crate::core::DataType::Null))
                        })
                        .collect();

                    let new_values: Vec<crate::core::Value> = column_ids
                        .iter()
                        .map(|&col_id| {
                            new_row
                                .get(col_id as usize)
                                .cloned()
                                .unwrap_or(crate::core::Value::Null(crate::core::DataType::Null))
                        })
                        .collect();

                    remove_batches[idx].push((row_id, old_values));
                    add_batches[idx].push((row_id, new_values));
                    continue;
                }

                if is_deleted {
                    // DELETE: collect values to remove from index
                    // Use old_row if available, otherwise fall back to new_row
                    let source_row = old_row.unwrap_or(new_row);
                    // A hot index held no key of a row with no version before
                    // this transaction: one it wrote, or a volume's
                    if old_row.is_none() && !kept_sealed {
                        if unheld.is_empty() {
                            unheld.resize_with(num_indexes, Vec::new);
                        }
                        let place = remove_batches[idx].len();
                        match unheld[idx].last_mut() {
                            Some(run) if run.end == place => run.end += 1,
                            _ => unheld[idx].push(place..place + 1),
                        }
                    }
                    let values_to_remove: Vec<crate::core::Value> = column_ids
                        .iter()
                        .map(|&col_id| {
                            source_row
                                .get(col_id as usize)
                                .cloned()
                                .unwrap_or(crate::core::Value::Null(crate::core::DataType::Null))
                        })
                        .collect();
                    remove_batches[idx].push((row_id, values_to_remove));
                } else {
                    // INSERT: collect values to add to index
                    // (old_row.is_some() cases with !is_deleted are handled above with continue)
                    let new_values: Vec<crate::core::Value> = column_ids
                        .iter()
                        .map(|&col_id| {
                            new_row
                                .get(col_id as usize)
                                .cloned()
                                .unwrap_or(crate::core::Value::Null(crate::core::DataType::Null))
                        })
                        .collect();
                    add_batches[idx].push((row_id, new_values));
                }
            }
        }

        if membership {
            self.parent_store.note_membership_change();
        }
        let remove_batches: SmallVec<[Option<RemoveList>; 4]> = remove_batches
            .into_iter()
            .map(|batch| (!batch.is_empty()).then(|| Arc::new(batch)))
            .collect();
        if remove_batches.iter().any(Option::is_some) {
            let mut removals = Removals::new(self.commit_seq.load(Ordering::Relaxed));
            let covered = indexes.iter().zip(&remove_batches).enumerate().all(
                |(idx, ((index, identity), list))| {
                    let identity = *identity;
                    let Some(list) = list else {
                        return true;
                    };
                    match Self::history_name(&**index, identity) {
                        HistoryName::Named(identity) => {
                            let unheld = unheld.get(idx).map_or(&[][..], Vec::as_slice);
                            removals.push_batch(identity, Arc::clone(list), unheld);
                            true
                        }
                        HistoryName::Unread => true,
                        HistoryName::Unnamed => false,
                    }
                },
            );
            self.publish_removals(removals, covered);
        } else if add_batches.iter().any(|batch| !batch.is_empty()) {
            self.parent_store.note_index_change();
        }
        let removed_at = |idx: usize| -> &[(i64, Vec<crate::core::Value>)] {
            remove_batches[idx].as_deref().map_or(&[], Vec::as_slice)
        };

        // PHASE 1: Pre-validate ALL unique indexes before modifying ANY index
        // This prevents index pollution when a later index fails
        for (idx, (index, _)) in indexes.iter().enumerate() {
            if !index.is_unique() || add_batches[idx].is_empty() {
                continue;
            }

            // Build a set of row_ids being removed for O(1) conflict resolution
            // For unique indexes, if a row_id is being removed, its current value is being removed.
            // We don't need to track values - just knowing the row_id is sufficient.
            let removals_set: crate::common::I64Set =
                removed_at(idx).iter().map(|(row_id, _)| *row_id).collect();

            // Check for intra-batch duplicates first
            let mut seen: ahash::AHashMap<&[crate::core::Value], i64> =
                ahash::AHashMap::with_capacity(add_batches[idx].len());

            let is_hnsw = index.index_type() == crate::core::IndexType::Hnsw;

            for (row_id, values) in &add_batches[idx] {
                // Skip NULLs - they don't violate uniqueness
                if values.iter().any(|v| v.is_null()) {
                    continue;
                }

                // Check intra-batch duplicates (applies to all index types, including HNSW)
                if let Some(&existing_row_id) = seen.get(values.as_slice())
                    && existing_row_id != *row_id
                {
                    return Err(Error::unique_constraint(
                        index.name(),
                        index.column_names().join(", "),
                        values.to_vec(),
                    ));
                }
                seen.insert(values.as_slice(), *row_id);

                if is_hnsw {
                    // HNSW uniqueness: use exact vector-byte duplicate check.
                    // This is metric-independent and avoids threshold-based false negatives.
                    let Some(hnsw_index) = index
                        .as_any()
                        .downcast_ref::<crate::storage::index::HnswIndex>()
                    else {
                        return Err(Error::internal(format!(
                            "index '{}' advertised HNSW type but cannot be downcast",
                            index.name()
                        )));
                    };

                    if let Some(value) = values.first()
                        && let Some(existing_row_id) =
                            hnsw_index.find_exact_duplicate(value, *row_id, Some(&removals_set))
                    {
                        let dims = value.as_vector_f32().map_or(0, |v| v.len());
                        return Err(Error::unique_constraint(
                            index.name(),
                            index.column_names().join(", "),
                            crate::core::ConflictValues::Vector {
                                dims,
                                holder: Some(existing_row_id),
                            },
                        ));
                    }
                } else {
                    // Non-HNSW: standard equality-based uniqueness check
                    // Check against existing index entries
                    let existing = index.get_row_ids_equal(values);

                    // Identify potential conflicts (exclude self and rows being removed)
                    // O(1) lookup using removals_set instead of O(N) scan
                    let has_real_conflict = existing.iter().any(|&conflict_id| {
                        conflict_id != *row_id && !removals_set.contains(conflict_id)
                    });

                    if has_real_conflict {
                        return Err(Error::unique_constraint(
                            index.name(),
                            index.column_names().join(", "),
                            values.to_vec(),
                        ));
                    }
                }
            }
        }

        // PHASE 2: All validations passed - now modify all indexes
        // Track modifications for rollback if a later index fails (race condition protection)
        // Between Phase 1 validation and Phase 2 modification, another transaction could commit,
        // causing a unique constraint violation that wasn't detected in Phase 1.
        let mut completed_removals: Vec<usize> = Vec::new();
        let mut completed_additions: Vec<usize> = Vec::new();

        for (idx, (index, _)) in indexes.iter().enumerate() {
            // Remove old entries first (for UPDATE correctness)
            if !removed_at(idx).is_empty() {
                let batch: Vec<(i64, &[crate::core::Value])> = removed_at(idx)
                    .iter()
                    .map(|(row_id, values)| (*row_id, values.as_slice()))
                    .collect();
                // Note: remove_batch_slice can fail (e.g., I/O error), but typically succeeds
                if index.remove_batch_slice(&batch).is_ok() {
                    completed_removals.push(idx);
                }
            }

            // Add new entries
            if !add_batches[idx].is_empty() {
                let batch: Vec<(i64, &[crate::core::Value])> = add_batches[idx]
                    .iter()
                    .map(|(row_id, values)| (*row_id, values.as_slice()))
                    .collect();

                // A failed batch may have left some of its entries: the
                // rollback takes the whole batch out
                let added = index.add_batch_slice(&batch);
                completed_additions.push(idx);
                let added = added.and_then(|()| {
                    self.check_removed_keys(&**index, batch.iter().map(|&(_, key)| key))
                });
                if let Err(e) = added {
                    // ROLLBACK: A later index failed - undo all previous modifications
                    // This prevents index corruption where indexes point to uncommitted rows

                    // 1. Remove additions we made to earlier indexes
                    for &rollback_idx in &completed_additions {
                        let rollback_batch: Vec<(i64, &[crate::core::Value])> = add_batches
                            [rollback_idx]
                            .iter()
                            .map(|(row_id, values)| (*row_id, values.as_slice()))
                            .collect();
                        let index = &indexes[rollback_idx].0;
                        // A batch an index refused part way may lack some
                        // entries: each of the others still goes
                        if index.remove_batch_slice(&rollback_batch).is_err() {
                            for &(row_id, values) in &rollback_batch {
                                let _ = index.remove(values, row_id, row_id);
                            }
                        }
                    }

                    // 2. Re-add removals we made to earlier indexes
                    let removals = self.removals.lock().clone();
                    for &rollback_idx in &completed_removals {
                        let rollback_batch = held_removals(
                            removed_at(rollback_idx),
                            unheld.get(rollback_idx).map_or(&[], Vec::as_slice),
                        );
                        self.parent_store.restore_removed_keys(
                            &*indexes[rollback_idx].0,
                            &rollback_batch,
                            removals.as_deref(),
                        );
                    }

                    return Err(e);
                }
            }
        }

        let mut undo = self.index_undo.lock();
        for (idx, (index, _)) in indexes.iter().enumerate() {
            if add_batches[idx].is_empty() && remove_batches[idx].is_none() {
                continue;
            }
            undo.push(IndexUndo::Batch {
                index: Arc::clone(index),
                added: std::mem::take(&mut add_batches[idx]),
                removed: remove_batches[idx].clone(),
                unheld: unheld.get_mut(idx).map(std::mem::take).unwrap_or_default(),
            });
        }

        Ok(())
    }

    fn previous_index_row<'a>(
        &self,
        entry: Option<&'a WriteSetEntry>,
        row_id: i64,
        is_deleted: bool,
    ) -> (Option<&'a Row>, Option<Row>) {
        let judged = entry
            .and_then(|entry| entry.read_version.as_ref())
            .map(|version| &version.data);
        let checkerless = if is_deleted && judged.is_none() {
            self.parent_store.checkerless_index_row(row_id)
        } else {
            None
        };
        (judged, checkerless)
    }

    /// Fast path for single-row index updates
    ///
    /// Uses SmallVec to avoid heap allocation for indexes with 1-2 columns (most common case).
    /// Applies changes immediately without batching overhead.
    fn update_indexes_single_row(
        &self,
        indexes: &[Arc<dyn Index>],
        identities: &[Option<u64>],
    ) -> Result<(), Error> {
        let local_versions = self.local_versions.as_ref().unwrap();

        // Get the single row entry
        let Some((row_id, versions)) = local_versions.iter().next() else {
            return Ok(());
        };

        let Some(new_version) = versions.last() else {
            return Ok(());
        };

        let is_deleted = new_version.is_deleted();
        let new_row = &new_version.data;

        let entry = self.write_set.as_ref().and_then(|ws| ws.get(row_id));
        let (old_row, checkerless) = self.previous_index_row(entry, row_id, is_deleted);
        let old_row = old_row.or(checkerless.as_ref());
        let sealed = entry.is_some_and(|entry| entry.sealed);
        if is_deleted || old_row.is_none() || sealed {
            self.parent_store.note_membership_change();
            self.parent_store.note_index_change();
        }
        // The keys the row leaves the indexes with go to the history first
        if is_deleted || old_row.is_some() {
            let mut removals = Removals::new(self.commit_seq.load(Ordering::Relaxed));
            let mut covered = true;
            let mut key_moved = false;
            for (index, &identity) in indexes.iter().zip(identities) {
                let Some(key) =
                    Self::single_row_removal(&**index, old_row, new_row, is_deleted, sealed)
                else {
                    continue;
                };
                key_moved = true;
                match Self::history_name(&**index, identity) {
                    HistoryName::Named(identity) => removals.push_row(identity, row_id, key),
                    HistoryName::Unread => {}
                    HistoryName::Unnamed => covered = false,
                }
            }
            if !removals.is_empty() || !covered {
                self.publish_removals(removals, covered);
            }
            // A hot UPDATE that moves no key changes no index entry
            if !key_moved && !is_deleted && !sealed {
                return Ok(());
            }
        }

        // Every index call made so far, with the key it was made with, for
        // rollback on error and for the undo log on success
        let mut completed_ops: SmallVec<[CompletedIndexOp; 4]> = SmallVec::new();

        for (idx, index) in indexes.iter().enumerate() {
            let column_ids = index.column_ids();
            if column_ids.is_empty() {
                continue;
            }
            // A volume's copy was never in a hot index: to those the row is
            // new, its old keys are removed only where they are, and its
            // deletion takes nothing out
            let kept_sealed = index.index_type() == crate::core::IndexType::Hnsw;
            if sealed && !kept_sealed && is_deleted {
                continue;
            }
            let old_row = if sealed && !kept_sealed {
                None
            } else {
                old_row
            };

            // OPTIMIZATION: For UPDATEs, check if any indexed column changed BEFORE allocating
            if let Some(old_r) = old_row
                && !is_deleted
            {
                // UPDATE case: check if indexed columns differ (no allocation)
                let any_changed = column_ids.iter().any(|&col_id| {
                    let col_idx = col_id as usize;
                    old_r.get(col_idx) != new_row.get(col_idx)
                });

                if !any_changed {
                    // Indexed columns unchanged - skip this index entirely
                    continue;
                }

                // Values differ - collect and update using SmallVec (stack allocation for 1-2 cols)
                let old_values: SmallVec<[Value; 2]> = column_ids
                    .iter()
                    .map(|&col_id| {
                        old_r
                            .get(col_id as usize)
                            .cloned()
                            .unwrap_or(Value::Null(DataType::Null))
                    })
                    .collect();

                let new_values: SmallVec<[Value; 2]> = column_ids
                    .iter()
                    .map(|&col_id| {
                        new_row
                            .get(col_id as usize)
                            .cloned()
                            .unwrap_or(Value::Null(DataType::Null))
                    })
                    .collect();

                // Remove old, add new; the removal is in completed_ops,
                // so a failed add re-adds it through the rollback
                self.parent_store.note_index_change();
                let _ = index.remove(&old_values, row_id, row_id);
                #[cfg(feature = "test-failpoints")]
                crate::storage::failpoints::mvcc::commit_index_removed();
                completed_ops.push((idx, false, old_values));

                if let Err(e) = index.add(&new_values, row_id, row_id) {
                    self.rollback_single_row_ops(&completed_ops, indexes, row_id);
                    return Err(e);
                }
                completed_ops.push((idx, true, new_values));
                let added = &completed_ops[completed_ops.len() - 1].2[..];
                if let Err(e) = self.check_removed_keys(&**index, [added]) {
                    self.rollback_single_row_ops(&completed_ops, indexes, row_id);
                    return Err(e);
                }
                continue;
            }

            if is_deleted {
                // DELETE: remove from index
                let source_row = old_row.unwrap_or(new_row);
                let values_to_remove: SmallVec<[Value; 2]> = column_ids
                    .iter()
                    .map(|&col_id| {
                        source_row
                            .get(col_id as usize)
                            .cloned()
                            .unwrap_or(Value::Null(DataType::Null))
                    })
                    .collect();
                let _ = index.remove(&values_to_remove, row_id, row_id);
                // A hot index held no key of a row with no version before
                // this transaction: an undo puts back only what it took out
                if old_row.is_some() || kept_sealed {
                    completed_ops.push((idx, false, values_to_remove));
                }
            } else {
                // INSERT: add values to index
                let new_values: SmallVec<[Value; 2]> = column_ids
                    .iter()
                    .map(|&col_id| {
                        new_row
                            .get(col_id as usize)
                            .cloned()
                            .unwrap_or(Value::Null(DataType::Null))
                    })
                    .collect();

                if let Err(e) = index.add(&new_values, row_id, row_id) {
                    self.rollback_single_row_ops(&completed_ops, indexes, row_id);
                    return Err(e);
                }
                completed_ops.push((idx, true, new_values));
                #[cfg(feature = "test-failpoints")]
                if index.index_type() != crate::core::IndexType::PrimaryKey {
                    crate::storage::failpoints::mvcc::commit_index_added();
                }
                let added = &completed_ops[completed_ops.len() - 1].2[..];
                if let Err(e) = self.check_removed_keys(&**index, [added]) {
                    self.rollback_single_row_ops(&completed_ops, indexes, row_id);
                    return Err(e);
                }
            }
        }

        let mut undo = self.index_undo.lock();
        for (idx, is_add, values) in completed_ops {
            undo.push(IndexUndo::Row {
                index: Arc::clone(&indexes[idx]),
                row_id,
                values,
                is_add,
            });
        }

        Ok(())
    }

    /// The key `index` loses when the row commits, as the single-row update
    /// decides it, or None when it loses none
    fn single_row_removal(
        index: &dyn Index,
        old_row: Option<&Row>,
        new_row: &Row,
        is_deleted: bool,
        sealed: bool,
    ) -> Option<SmallVec<[Value; 2]>> {
        let column_ids = index.column_ids();
        if column_ids.is_empty() {
            return None;
        }
        let kept_sealed = index.index_type() == crate::core::IndexType::Hnsw;
        if sealed && !kept_sealed && is_deleted {
            return None;
        }
        let old_row = if sealed && !kept_sealed {
            None
        } else {
            old_row
        };
        let source = match (old_row, is_deleted) {
            (Some(old), false) => {
                let changed = column_ids
                    .iter()
                    .any(|&col_id| old.get(col_id as usize) != new_row.get(col_id as usize));
                if !changed {
                    return None;
                }
                old
            }
            // A hot index held no key of a row with no version before this
            // transaction: one it wrote, or a volume's
            (None, true) if !(sealed && kept_sealed) => return None,
            (old, true) => old.unwrap_or(new_row),
            (None, false) => return None,
        };
        Some(
            column_ids
                .iter()
                .map(|&col_id| {
                    source
                        .get(col_id as usize)
                        .cloned()
                        .unwrap_or(Value::Null(DataType::Null))
                })
                .collect(),
        )
    }

    /// Refuses the keys a commit added to the unique `index` when another
    /// commit, not yet visible, took one of them out: its row holds the key
    /// until then. Asked after the add, so a removal the add's own check
    /// missed was published before it. A failed commit puts such a key back
    /// only after this check took the added entry out, and its removals end
    /// after that
    #[inline]
    fn check_removed_keys<'k>(
        &self,
        index: &dyn Index,
        keys: impl IntoIterator<Item = &'k [Value]>,
    ) -> Result<(), Error> {
        match self.parent_store.removals_in_flight.load(Ordering::SeqCst) {
            0 => Ok(()),
            in_flight => self.check_removed_keys_in_flight(index, keys, in_flight),
        }
    }

    #[cold]
    #[inline(never)]
    fn check_removed_keys_in_flight<'k>(
        &self,
        index: &dyn Index,
        keys: impl IntoIterator<Item = &'k [Value]>,
        in_flight: usize,
    ) -> Result<(), Error> {
        if !index.is_unique()
            || matches!(
                index.index_type(),
                crate::core::IndexType::PrimaryKey | crate::core::IndexType::Hnsw
            )
            // The commit's own removals only
            || (in_flight == 1 && self.removals.lock().is_some())
        {
            return Ok(());
        }
        let seq = self.commit_seq.load(Ordering::Relaxed);
        for key in keys {
            if key.iter().any(Value::is_null) {
                continue;
            }
            if let Some(holder) = self.parent_store.removed_key_holder(index, key, seq) {
                return Err(unique_error(index, key, holder));
            }
        }
        Ok(())
    }

    /// Rollback helper for single-row operations
    #[inline]
    fn rollback_single_row_ops(
        &self,
        completed_ops: &[CompletedIndexOp],
        indexes: &[Arc<dyn Index>],
        row_id: i64,
    ) {
        let removals = self.removals.lock().clone();
        for (idx, is_add, values) in completed_ops.iter().rev() {
            let index = &indexes[*idx];
            if *is_add {
                let _ = index.remove(values, row_id, row_id);
            } else {
                (self.parent_store).restore_removed_key(
                    &**index,
                    values,
                    row_id,
                    removals.as_deref(),
                );
            }
        }
    }

    /// Hands the records of a publication no commit holds to the
    /// transaction's end, in `place` when the publication took one; one
    /// that ended already settles them here
    #[cold]
    pub(super) fn park_publication(&mut self, place: Option<usize>) {
        let parked = Box::new(ParkedPublication {
            store: Arc::clone(&self.parent_store),
            txn_id: self.txn_id,
            applied: std::mem::take(self.applied.get_mut()),
            index_undo: std::mem::take(self.index_undo.get_mut()),
            removals: self.removals.get_mut().take(),
        });
        let checker = self.parent_store.visibility_checker.as_ref();
        let parked = match checker {
            Some(checker) => checker.park_publication(self.txn_id, place, parked),
            None => Err(parked),
        };
        if let Err(parked) = parked {
            match checker.map(|checker| checker.writer_state(self.txn_id)) {
                Some(WriterState::RolledBack) => parked.undo(),
                _ => parked.release(),
            }
        }
    }
}
