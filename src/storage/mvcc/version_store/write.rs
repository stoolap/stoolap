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

use crate::common::deadline::Deadline;
use crate::common::CompactArc;
use crate::core::{Error, Row};

use super::history::KeptHistory;
use super::layout::is_closed;
#[cfg(not(test))]
use super::VisibilityChecker;
use super::{
    chain_prefix, key_stripe, newest_change, pack_arena_idx, read_for_delete, unpack_arena_idx,
    Applied, KeyLocks, MetKey, NewestWrite, RowVersion, VersionChainEntry, VersionStore,
    WriterState,
};

impl VersionStore {
    /// The stamp versions of `txn_id` carry as it publishes them
    pub(super) fn committing_sequence(&self, txn_id: i64) -> i64 {
        self.visibility_checker
            .as_ref()
            .map_or(0, |checker| checker.committing_sequence(txn_id))
    }

    /// Adds a new version for a row
    ///
    /// Touches no index: the caller keeps the indexes in step with the
    /// version it adds. Reclaiming a deleted row leaves its index entries
    /// alone, so a delete added here keeps its keys in every index until the
    /// caller removes them
    pub fn add_version(&self, row_id: i64, version: RowVersion) {
        if self.closed.load(Ordering::Acquire) {
            return;
        }

        let is_new_version_deleted = version.deleted_at_txn_id != 0;

        // Use write lock for the entire operation (MVCC single-writer semantics)
        let mut versions = self.versions.write();

        // Use entry API to avoid double traversal
        match versions.entry(row_id) {
            crate::common::cow_btree::Entry::Occupied(mut occupied) => {
                // Extract existing data from the entry
                let existing = occupied.get();
                let existing_arena_idx = existing.arena_idx;
                let was_deleted = existing.version.deleted_at_txn_id != 0;

                // Update committed row count based on delete state transitions
                if was_deleted && !is_new_version_deleted {
                    // Row was deleted, now being re-inserted -> increment
                    self.committed_row_count.fetch_add(1, Ordering::Relaxed);
                } else if !was_deleted && is_new_version_deleted {
                    // Row was visible, now being deleted -> decrement
                    self.committed_row_count.fetch_sub(1, Ordering::Relaxed);
                }

                // O(k) chain management - depth computed by traversal
                // When limit exceeded: drop old chain AND reuse arena slot
                let kept = self.history_kept(existing, version.create_time);
                let can_reuse_arena = kept == KeptHistory::Nothing;

                // Only clone existing version data when needed:
                // 1. For delete operations that need to preserve data
                // 2. When keeping version history (not pruning)
                let mut new_version = version;
                if new_version.deleted_at_txn_id != 0 && new_version.data.is_empty() {
                    // For deletes, preserve data from current version
                    new_version.data = existing.version.data.clone();
                }

                // Store in arena (only for non-deleted versions)
                // OPTIMIZATION: Always reuse arena slot - historical data is in prev_chain
                let arena_idx = if new_version.deleted_at_txn_id == 0 {
                    // Convert Row to Arc once (takes ownership, no copy if already Arc)
                    let arc_data = std::mem::take(&mut new_version.data).into_arc();

                    // Always reuse existing arena slot if available
                    // Historical versions are stored in prev_chain.version.data
                    let idx = if let Some(old_idx) = unpack_arena_idx(existing_arena_idx) {
                        // Reuse the arena slot - prevents unbounded growth
                        self.arena.update_at(
                            old_idx,
                            row_id,
                            new_version.txn_id,
                            CompactArc::clone(&arc_data),
                        );
                        old_idx
                    } else {
                        // No existing slot (shouldn't happen for updates), append
                        self.arena.insert_arc(
                            row_id,
                            new_version.txn_id,
                            CompactArc::clone(&arc_data),
                        )
                    };

                    // Reuse the Arc for the version's data - enables O(1) clone on read
                    new_version.data = Row::from_arc(arc_data);

                    pack_arena_idx(idx)
                } else {
                    // Deleted version - mark arena as deleted for visibility
                    if let Some(old_arena_idx) = unpack_arena_idx(existing_arena_idx) {
                        self.arena.mark_deleted(old_arena_idx, new_version.txn_id);
                    }
                    existing_arena_idx
                };

                // Build version chain entry
                // When limit exceeded: drop entire history (no prev_chain allocation)
                // When under limit: create prev_chain with existing version
                let final_prev = if can_reuse_arena {
                    // Exceeded limit - drop all history, no allocation
                    None
                } else {
                    // Under limit - clone existing version and create chain
                    let existing_version = existing.version.clone();
                    let existing_prev = match kept {
                        KeptHistory::Prefix(keep) => existing
                            .prev
                            .as_deref()
                            .and_then(|p| chain_prefix(p, keep - 1)),
                        _ => existing.prev.clone(),
                    };
                    Some(Arc::new(VersionChainEntry {
                        version: existing_version,
                        prev: existing_prev,
                        // Historical versions don't use arena (slot reused by new HEAD)
                        arena_idx: None,
                    }))
                };

                let new_entry = VersionChainEntry {
                    version: new_version,
                    prev: final_prev,
                    arena_idx,
                };

                // Replace entry in-place (no additional tree traversal)
                occupied.insert(new_entry);
            }
            crate::common::cow_btree::Entry::Vacant(vacant) => {
                // First version for this row - store in arena
                // OPTIMIZATION: Convert Row to Arc once, then just clone Arc (no data copy)
                let (arena_idx, final_version) = if version.deleted_at_txn_id == 0 {
                    // New non-deleted row -> increment counter
                    self.committed_row_count.fetch_add(1, Ordering::Relaxed);

                    let mut v = version;
                    // Convert Row to Arc once (takes ownership, no copy if already Arc)
                    let arc_data = std::mem::take(&mut v.data).into_arc();
                    // Insert Arc into arena (just Arc::clone, no data copy)
                    let idx = self
                        .arena
                        .insert_arc(row_id, v.txn_id, CompactArc::clone(&arc_data));
                    // Create version with Arc-backed data for O(1) clone
                    v.data = Row::from_arc(arc_data);
                    (pack_arena_idx(idx), v)
                } else {
                    (None, version)
                };

                let new_entry = VersionChainEntry {
                    version: final_version,
                    prev: None,
                    arena_idx,
                };

                // Insert into vacant slot (no additional traversal)
                vacant.insert(new_entry);
            }
        }
    }

    /// Adds multiple versions in batch - used by commit
    ///
    /// Updates both the version store and the arena atomically per row.
    /// Arena updates are O(1) per row (just an insert), so this is efficient.
    /// Row arena index updates are batched under a single lock acquisition.
    /// Version data uses Arc-backed storage for O(1) clones on read.
    #[inline]
    /// Applies committed versions at the heads of their rows' chains; the
    /// rows that did not exist before come back, for an undo to remove.
    /// Touches no index, as [`Self::add_version`]
    pub fn add_versions_batch(
        &self,
        batch: Vec<(i64, RowVersion)>,
        layout: Option<u64>,
    ) -> Result<Vec<Applied>, Error> {
        let mut applied = Vec::with_capacity(batch.len());
        if self.closed.load(Ordering::Acquire) || batch.is_empty() {
            return Ok(applied);
        }

        // Use write lock for the entire batch operation (MVCC single-writer semantics)
        let mut versions = self.versions.write();
        self.check_layout(layout)?;

        // Track row count delta: positive for inserts, negative for deletes
        let mut count_delta: isize = 0;

        for (row_id, version) in batch {
            let is_new_version_deleted = version.deleted_at_txn_id != 0;

            // Use entry API to avoid double traversal
            match versions.entry(row_id) {
                crate::common::cow_btree::Entry::Occupied(mut occupied) => {
                    // Extract existing data from the entry
                    let existing = occupied.get();
                    let existing_arena_idx = existing.arena_idx;
                    let was_deleted = existing.version.deleted_at_txn_id != 0;

                    // Track row count changes based on delete state transitions
                    if was_deleted && !is_new_version_deleted {
                        count_delta += 1; // Row re-inserted
                    } else if !was_deleted && is_new_version_deleted {
                        count_delta -= 1; // Row deleted
                    }

                    // O(k) chain management - depth computed by traversal
                    // When limit exceeded: drop the chain below the displaced version
                    let kept = self.history_kept(existing, version.create_time);

                    // Only clone existing version data when needed:
                    // 1. For delete operations that need to preserve data
                    // 2. When keeping version history (not pruning)
                    let mut new_version = version;
                    if new_version.deleted_at_txn_id != 0 && new_version.data.is_empty() {
                        // For deletes, preserve data from current version
                        new_version.data = existing.version.data.clone();
                    }

                    // Update arena with Arc reuse for O(1) clones on read
                    // OPTIMIZATION: Always reuse arena slot - historical data is in prev_chain
                    let arena_idx = if new_version.deleted_at_txn_id == 0 {
                        // Convert Row to Arc once (takes ownership, no copy if already Arc)
                        let arc_data = std::mem::take(&mut new_version.data).into_arc();

                        // Always reuse existing arena slot if available
                        // Historical versions are stored in prev_chain.version.data
                        let idx = if let Some(old_idx) = unpack_arena_idx(existing_arena_idx) {
                            // Reuse the arena slot - prevents unbounded growth
                            self.arena.update_at(
                                old_idx,
                                row_id,
                                new_version.txn_id,
                                CompactArc::clone(&arc_data),
                            );
                            old_idx
                        } else {
                            // No existing slot (shouldn't happen for updates), append
                            self.arena.insert_arc(
                                row_id,
                                new_version.txn_id,
                                CompactArc::clone(&arc_data),
                            )
                        };

                        // Reuse the Arc for the version's data
                        new_version.data = Row::from_arc(arc_data);

                        pack_arena_idx(idx)
                    } else {
                        // Deleted version - mark arena as deleted for visibility
                        if let Some(old_arena_idx) = unpack_arena_idx(existing_arena_idx) {
                            self.arena.mark_deleted(old_arena_idx, new_version.txn_id);
                        }
                        existing_arena_idx
                    };

                    // The displaced version stays as prev until the new head's
                    // commit completes; history below it goes past the limit
                    let existing_prev = match kept {
                        KeptHistory::Whole => existing.prev.clone(),
                        KeptHistory::Prefix(keep) => existing
                            .prev
                            .as_deref()
                            .and_then(|p| chain_prefix(p, keep - 1)),
                        KeptHistory::Nothing => None,
                    };
                    let final_prev = Some(Arc::new(VersionChainEntry {
                        version: existing.version.clone(),
                        prev: existing_prev,
                        // Historical versions don't use arena (slot reused by new HEAD)
                        arena_idx: None,
                    }));

                    let new_entry = VersionChainEntry {
                        version: new_version,
                        prev: final_prev,
                        arena_idx,
                    };

                    // Replace entry in-place (no additional tree traversal)
                    occupied.insert(new_entry);
                    applied.push(Applied {
                        row_id,
                        created: false,
                    });
                }
                crate::common::cow_btree::Entry::Vacant(vacant) => {
                    // First version for this row - store in arena with Arc reuse
                    // OPTIMIZATION: Convert Row to Arc once, then just clone Arc (no data copy)
                    let (arena_idx, final_version) = if version.deleted_at_txn_id == 0 {
                        // New non-deleted row -> will increment counter
                        count_delta += 1;

                        let mut v = version;
                        // Convert Row to Arc once (takes ownership, no copy if already Arc)
                        let arc_data = std::mem::take(&mut v.data).into_arc();
                        // Insert Arc into arena (just Arc::clone, no data copy)
                        let idx =
                            self.arena
                                .insert_arc(row_id, v.txn_id, CompactArc::clone(&arc_data));
                        // Create version with Arc-backed data for O(1) clone
                        v.data = Row::from_arc(arc_data);
                        (pack_arena_idx(idx), v)
                    } else {
                        (None, version)
                    };

                    let new_entry = VersionChainEntry {
                        version: final_version,
                        prev: None,
                        arena_idx,
                    };

                    // Insert into vacant slot (no additional traversal)
                    vacant.insert(new_entry);
                    applied.push(Applied {
                        row_id,
                        created: true,
                    });
                }
            }
        }

        // Apply count delta in a single atomic operation
        if count_delta > 0 {
            self.committed_row_count
                .fetch_add(count_delta as usize, Ordering::Relaxed);
        } else if count_delta < 0 {
            self.committed_row_count
                .fetch_sub((-count_delta) as usize, Ordering::Relaxed);
        }
        Ok(applied)
    }

    /// Rows written under `layout` are published only while it is the
    /// rows' layout still; a column change since would read them at the
    /// wrong positions. Checked under the versions lock the change holds
    /// while it moves the rows, so no change slips between the check and
    /// the publication
    pub(crate) fn check_layout(&self, layout: Option<u64>) -> Result<(), Error> {
        // An odd layout is a table closed for a column change
        if layout.is_some_and(|seen| seen != self.layout() || is_closed(seen)) {
            return Err(Error::SchemaChanged {
                table: self.table_name.to_string(),
            });
        }
        Ok(())
    }

    /// Add a single version to the store (optimized for auto-commit single-row inserts)
    ///
    /// This avoids Vec allocation for the common single-row commit case.
    /// True when the row did not exist before, so an undo removes it rather
    /// than restoring the version before. Touches no index, as
    /// [`Self::add_version`]
    #[inline]
    pub fn add_version_single(
        &self,
        row_id: i64,
        version: RowVersion,
        layout: Option<u64>,
    ) -> Result<Applied, Error> {
        if self.closed.load(Ordering::Acquire) {
            return Ok(Applied {
                row_id,
                created: false,
            });
        }

        let is_new_version_deleted = version.deleted_at_txn_id != 0;
        let mut versions = self.versions.write();
        self.check_layout(layout)?;

        let applied = match versions.entry(row_id) {
            crate::common::cow_btree::Entry::Occupied(mut occupied) => {
                // Extract existing data from the entry
                let existing = occupied.get();
                let existing_arena_idx = existing.arena_idx;
                let was_deleted = existing.version.deleted_at_txn_id != 0;

                // Update committed row count based on delete state transitions
                if was_deleted && !is_new_version_deleted {
                    // Row was deleted, now being re-inserted -> increment
                    self.committed_row_count.fetch_add(1, Ordering::Relaxed);
                } else if !was_deleted && is_new_version_deleted {
                    // Row was visible, now being deleted -> decrement
                    self.committed_row_count.fetch_sub(1, Ordering::Relaxed);
                }

                // O(k) chain management - depth computed by traversal
                // When limit exceeded: drop the chain below the displaced version
                let kept = self.history_kept(existing, version.create_time);

                // Only clone existing version data when needed:
                // 1. For delete operations that need to preserve data
                // 2. When keeping version history (not pruning)
                let mut new_version = version;
                if new_version.deleted_at_txn_id != 0 && new_version.data.is_empty() {
                    // For deletes, preserve data from current version
                    new_version.data = existing.version.data.clone();
                }

                // OPTIMIZATION: Always reuse arena slot - historical data is in prev_chain
                let arena_idx = if new_version.deleted_at_txn_id == 0 {
                    let arc_data = std::mem::take(&mut new_version.data).into_arc();

                    // Always reuse existing arena slot if available
                    // Historical versions are stored in prev_chain.version.data
                    let idx = if let Some(old_idx) = unpack_arena_idx(existing_arena_idx) {
                        // Reuse the arena slot - prevents unbounded growth
                        self.arena.update_at(
                            old_idx,
                            row_id,
                            new_version.txn_id,
                            CompactArc::clone(&arc_data),
                        );
                        old_idx
                    } else {
                        // No existing slot (shouldn't happen for updates), append
                        self.arena.insert_arc(
                            row_id,
                            new_version.txn_id,
                            CompactArc::clone(&arc_data),
                        )
                    };

                    new_version.data = Row::from_arc(arc_data);

                    pack_arena_idx(idx)
                } else {
                    // Deleted version - mark arena as deleted for visibility
                    if let Some(old_arena_idx) = unpack_arena_idx(existing_arena_idx) {
                        self.arena.mark_deleted(old_arena_idx, new_version.txn_id);
                    }
                    existing_arena_idx
                };

                // The displaced version stays as prev until the new head's
                // commit completes; history below it goes past the limit
                let existing_prev = match kept {
                    KeptHistory::Whole => existing.prev.clone(),
                    KeptHistory::Prefix(keep) => existing
                        .prev
                        .as_deref()
                        .and_then(|p| chain_prefix(p, keep - 1)),
                    KeptHistory::Nothing => None,
                };
                let final_prev = Some(Arc::new(VersionChainEntry {
                    version: existing.version.clone(),
                    prev: existing_prev,
                    // Historical versions don't use arena (slot reused by new HEAD)
                    arena_idx: None,
                }));

                let new_entry = VersionChainEntry {
                    version: new_version,
                    prev: final_prev,
                    arena_idx,
                };

                occupied.insert(new_entry);
                Applied {
                    row_id,
                    created: false,
                }
            }
            crate::common::cow_btree::Entry::Vacant(vacant) => {
                let (arena_idx, final_version) = if version.deleted_at_txn_id == 0 {
                    // New non-deleted row -> increment counter
                    self.committed_row_count.fetch_add(1, Ordering::Relaxed);

                    let mut v = version;
                    let arc_data = std::mem::take(&mut v.data).into_arc();
                    let idx = self
                        .arena
                        .insert_arc(row_id, v.txn_id, CompactArc::clone(&arc_data));
                    v.data = Row::from_arc(arc_data);
                    (pack_arena_idx(idx), v)
                } else {
                    (None, version)
                };

                let new_entry = VersionChainEntry {
                    version: final_version,
                    prev: None,
                    arena_idx,
                };

                vacant.insert(new_entry);
                Applied {
                    row_id,
                    created: true,
                }
            }
        };
        Ok(applied)
    }

    /// Takes back the version `txn_id` put at the head of `row_id`'s chain
    /// when its commit failed after the version was applied: the version
    /// before it is the head again, in the arena too, a row the commit
    /// created leaves, and the committed row count is what it was.
    /// Touches no index: the caller puts back the keys its publication
    /// changed, and a key it never removed is still found.
    pub fn unpublish_version(&self, applied: &Applied, txn_id: i64) {
        if self.closed.load(Ordering::Acquire) {
            return;
        }
        let Applied { row_id, created } = *applied;
        let mut versions = self.versions.write();
        let Some(head) = versions.get(row_id) else {
            return;
        };
        if head.version.txn_id != txn_id {
            return;
        }
        let head_deleted = head.version.deleted_at_txn_id != 0;
        let arena_idx = unpack_arena_idx(head.arena_idx);
        if created {
            versions.remove(row_id);
            if let Some(idx) = arena_idx {
                self.arena.clear_at(idx);
            }
            if !head_deleted {
                self.committed_row_count.fetch_sub(1, Ordering::Relaxed);
            }
            return;
        }
        // The version before, which the chain keeps until the commit is visible
        let Some(prev) = head.prev.clone() else {
            return;
        };
        let (prev_version, prev_prev) = (prev.version.clone(), prev.prev.clone());
        let prev_deleted = prev_version.deleted_at_txn_id != 0;
        if let Some(idx) = arena_idx {
            self.arena.update_at(
                idx,
                row_id,
                prev_version.txn_id,
                prev_version.data.clone().into_arc(),
            );
            if prev_deleted {
                self.arena.mark_deleted(idx, prev_version.deleted_at_txn_id);
            }
        }
        if head_deleted && !prev_deleted {
            self.committed_row_count.fetch_add(1, Ordering::Relaxed);
        } else if !head_deleted && prev_deleted {
            self.committed_row_count.fetch_sub(1, Ordering::Relaxed);
        }
        let restored = VersionChainEntry {
            version: prev_version,
            prev: prev_prev,
            arena_idx: head.arena_idx,
        };
        versions.insert(row_id, restored);
    }

    /// The key lock stripes `stripes` names, taken in stripe order
    pub(super) fn lock_key_stripes(&self, mut stripes: u64) -> KeyLocks<'_> {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::key_stripes_locking({
            let (mut held, mut rest) = (false, stripes);
            while rest != 0 {
                held |= self.key_stripes[rest.trailing_zeros() as usize].is_locked();
                rest &= rest - 1;
            }
            held
        });
        let mut held = KeyLocks::new();
        while stripes != 0 {
            held.push(self.key_stripes[stripes.trailing_zeros() as usize].lock());
            stripes &= stripes - 1;
        }
        held
    }

    /// The transaction whose commit took `commit_seq` and is not yet
    /// visible, if one is: a volume row its tombstone names holds its keys
    pub(crate) fn committing_at(&self, commit_seq: u64) -> Option<i64> {
        (self.visibility_checker.as_ref())?.committing_at(commit_seq as i64)
    }

    /// The key lock stripe of `row_id`, once no commit holds it: one that
    /// published an index entry for it before its row has published both.
    /// Held, no commit publishes an entry for it
    pub(crate) fn hold_key_publication(&self, row_id: i64) -> parking_lot::MutexGuard<'_, ()> {
        self.key_stripes[key_stripe(row_id).trailing_zeros() as usize].lock()
    }

    /// Whether `txn_id` may insert at `row_id`, a row it sees: the row holds
    /// the key, also when its newest write is one `txn_id` published, unless
    /// that write is another transaction's delete committed since, which
    /// frees it. An open writer's write is a write conflict with it
    pub fn check_seen_key(&self, row_id: i64, txn_id: i64) -> Result<(), Error> {
        let versions = self.versions.read();
        match self.newest_write(versions.get(row_id), txn_id) {
            NewestWrite::Open(writer) => {
                drop(versions);
                Err(self.open_write(row_id, writer))
            }
            NewestWrite::Ended => Ok(()),
            NewestWrite::Own | NewestWrite::Live(_) | NewestWrite::Absent => {
                Err(Error::PrimaryKeyConstraint { row_id })
            }
        }
    }

    /// Whether `txn_id` may publish new rows at `row_ids`: a key whose newest
    /// version is another transaction's committed live row is taken, and one
    /// whose writer, inserting or deleting, has not ended is a write conflict
    /// with it. A rolled back writer's version is passed over for the one
    /// before it. A store without a visibility checker judges none
    pub fn check_new_keys(&self, row_ids: &[i64], txn_id: i64) -> Result<(), Error> {
        if self.visibility_checker.is_none() || self.closed.load(Ordering::Acquire) {
            return Ok(());
        }
        let versions = self.versions.read();
        for &row_id in row_ids {
            match self.newest_write(versions.get(row_id), txn_id) {
                NewestWrite::Open(writer) => {
                    drop(versions);
                    return Err(self.open_write(row_id, writer));
                }
                NewestWrite::Live(_) => return Err(Error::PrimaryKeyConstraint { row_id }),
                _ => {}
            }
        }
        Ok(())
    }

    /// How the key a unique check met at `row_id` stands for `txn_id`;
    /// `holds` tells whether a committed live row's values hold it
    pub(crate) fn met_key(
        &self,
        row_id: i64,
        txn_id: i64,
        holds: impl FnOnce(&Row) -> bool,
    ) -> MetKey {
        if self.visibility_checker.is_none() || self.closed.load(Ordering::Acquire) {
            return MetKey::Unjudged;
        }
        let versions = self.versions.read();
        match self.newest_write(versions.get(row_id), txn_id) {
            NewestWrite::Open(writer) => {
                drop(versions);
                MetKey::Open(self.open_write(row_id, writer))
            }
            NewestWrite::Live(version) if holds(&version.data) => MetKey::Held,
            NewestWrite::Live(_) | NewestWrite::Ended => MetKey::Gone,
            NewestWrite::Own => MetKey::Held,
            NewestWrite::Absent => MetKey::Absent,
        }
    }

    /// The newest write in `entry`'s chain that is not rolled back, as a key
    /// check judges it for `txn_id`; the store has a visibility checker
    #[inline]
    fn newest_write<'v>(
        &self,
        mut entry: Option<&'v VersionChainEntry>,
        txn_id: i64,
    ) -> NewestWrite<'v> {
        let Some(checker) = self.visibility_checker.as_ref() else {
            return NewestWrite::Absent;
        };
        if entry.is_none() {
            return NewestWrite::Absent;
        }
        while let Some(version) = entry.map(|e| &e.version) {
            let (writer, live) = match version.deleted_at_txn_id {
                0 => (version.txn_id, true),
                deleter => (deleter, false),
            };
            if writer == txn_id {
                return NewestWrite::Own;
            }
            match checker.writer_state(writer) {
                WriterState::RolledBack => entry = entry.and_then(|e| e.prev.as_deref()),
                WriterState::Open => return NewestWrite::Open(writer),
                WriterState::Ended if live => return NewestWrite::Live(version),
                WriterState::Ended => return NewestWrite::Ended,
            }
        }
        NewestWrite::Ended
    }

    /// The write conflict with `writer`, whose write to `row_id` is open
    #[cold]
    fn open_write(&self, row_id: i64, writer: i64) -> Error {
        let table = self.name_now();
        Error::write_conflict(
            table.as_str(),
            Some(row_id),
            Some(writer),
            format!(
                "row {row_id} of table '{table}' has uncommitted changes from transaction {writer}"
            ),
        )
    }

    /// Apply a recovered row version during WAL replay
    ///
    /// This is used during database recovery to apply row versions from the WAL.
    /// Unlike normal operations, this directly adds the version without visibility checks.
    /// Also updates any existing indexes with the new row data.
    /// Also updates the auto_increment counter if row_id is higher than current.
    ///
    /// Duplicate Detection: If the row already exists with identical data (same values),
    /// the version is skipped to avoid duplicate entries in the version chain. This can
    /// occur when snapshot and WAL both contain the same committed data due to race
    /// conditions during snapshot creation.
    pub fn apply_recovered_version(&self, row_id: i64, mut version: RowVersion) {
        // Recovered state is the open point's, before every stamp of this run
        version.create_time = 0;
        let is_deleted = version.is_deleted();
        let row_data = version.data.clone();

        // Check for duplicate: if row already exists with identical data, skip adding
        // This prevents duplicate version chain entries when both snapshot and WAL
        // contain the same row data (can happen due to race conditions during snapshot)
        // No need to clone tree for single-row lookup - just hold read guard
        let replaced = {
            let versions = self.versions.read();
            match versions.get(row_id) {
                Some(existing_entry) => {
                    let existing = &existing_entry.version;
                    // Check if data is identical (both deleted status and row data)
                    if existing.is_deleted() == is_deleted && existing.data == row_data {
                        // Identical data already exists, skip to avoid duplicate
                        // Still update auto_increment counter
                        if row_id > 0 {
                            self.set_auto_increment_counter(row_id);
                        }
                        return;
                    }
                    (!existing.is_deleted()).then(|| existing.data.clone())
                }
                None => None,
            }
        };

        // Add the version to the store
        self.add_version(row_id, version);

        // The row's keys in the indexes are the version's it replaces
        if let Some(old_data) = replaced {
            self.remove_from_indexes(row_id, &old_data);
        }

        // Update auto_increment counter if this row_id is higher
        // This ensures the counter is restored to at least the max seen row_id
        if row_id > 0 {
            self.set_auto_increment_counter(row_id);
        }

        // Update indexes with the new row data (if not deleted)
        if !is_deleted {
            let indexes = self.indexes.read();
            for index in indexes.values().map(|entry| &entry.index) {
                let column_ids = index.column_ids();
                if column_ids.is_empty() {
                    continue;
                }
                if column_ids.len() == 1 {
                    let col_id = column_ids[0] as usize;
                    if let Some(value) = row_data.get(col_id) {
                        let _ = index.add(std::slice::from_ref(value), row_id, row_id);
                    }
                } else {
                    let values: Vec<crate::core::Value> = column_ids
                        .iter()
                        .map(|&col_id| {
                            row_data
                                .get(col_id as usize)
                                .cloned()
                                .unwrap_or(crate::core::Value::Null(crate::core::DataType::Null))
                        })
                        .collect();
                    let _ = index.add(&values, row_id, row_id);
                }
            }
        }
    }

    // A checkerless store has no snapshot view, but deletion still needs the live index key.
    pub(super) fn checkerless_index_row(&self, row_id: i64) -> Option<Row> {
        if self.visibility_checker.is_some() || self.closed.load(Ordering::Acquire) {
            return None;
        }
        self.versions
            .read()
            .get(row_id)
            .filter(|entry| !entry.version.is_deleted())
            .map(|entry| entry.version.data.clone())
    }

    /// Mark a row as deleted during WAL replay
    ///
    /// This creates a deleted version for the row during recovery.
    /// Also removes the row from any existing indexes.
    pub fn mark_deleted(&self, row_id: i64, txn_id: i64) {
        // Get the old row data for index removal BEFORE creating the deleted version
        let old_row = self
            .get_visible_version(row_id, txn_id.into())
            .map(|v| v.data)
            .or_else(|| self.checkerless_index_row(row_id));

        // Create a deleted version (empty data with deleted flag)
        let deleted_version = RowVersion {
            txn_id,
            deleted_at_txn_id: txn_id,
            data: Row::new(),
            create_time: 0,
        };
        self.add_version(row_id, deleted_version);

        // Remove from indexes using old row data
        if let Some(old_data) = old_row {
            self.remove_from_indexes(row_id, &old_data);
        }
    }

    /// Takes the keys `old_data` gives `row_id` out of every index, during
    /// recovery: an index finds a row's entry by its key
    fn remove_from_indexes(&self, row_id: i64, old_data: &Row) {
        let indexes = self.indexes.read();
        for index in indexes.values().map(|entry| &entry.index) {
            let column_ids = index.column_ids();
            if column_ids.is_empty() {
                continue;
            }
            if column_ids.len() == 1 {
                let col_id = column_ids[0] as usize;
                if let Some(value) = old_data.get(col_id) {
                    let _ = index.remove(std::slice::from_ref(value), row_id, row_id);
                }
            } else {
                let values: Vec<crate::core::Value> = column_ids
                    .iter()
                    .map(|&col_id| {
                        old_data
                            .get(col_id as usize)
                            .cloned()
                            .unwrap_or(crate::core::Value::Null(crate::core::DataType::Null))
                    })
                    .collect();
                let _ = index.remove(&values, row_id, row_id);
            }
        }
    }

    /// Get the transaction ID of the latest committed version for a row.
    ///
    /// This retrieves the "head" of the version chain, effectively checking
    /// the most recently committed change. This is critical for conflict
    /// detection (First-Committer-Wins).
    ///
    /// Returns:
    /// - Some(txn_id) if the row exists
    /// - None if the row does not exist
    pub fn get_latest_version_id(&self, row_id: i64) -> Option<i64> {
        if self.closed.load(Ordering::Acquire) {
            return None;
        }

        let versions = self.versions.read();
        versions.get(row_id).map(|entry| entry.version.txn_id)
    }

    /// The transaction of the newest change to `row_id`'s head, its write
    /// or its delete, read waiting for no longer than `deadline`; None when
    /// the hot store holds no version of it
    pub(crate) fn newest_change_of(
        &self,
        row_id: i64,
        deadline: Deadline,
    ) -> Result<Option<i64>, Error> {
        if self.closed.load(Ordering::Acquire) {
            return Ok(None);
        }
        let versions = read_for_delete(&self.versions, deadline)?;
        Ok(versions
            .get(row_id)
            .map(|entry| newest_change(&entry.version)))
    }

    /// A held row's refusal: its newest change, `head`'s, is not the
    /// version the UPDATE read
    pub(crate) fn held_read_changed(&self, row_id: i64, head: Option<i64>) -> Error {
        let table = self.name_now();
        Error::write_conflict(
            table.as_str(),
            Some(row_id),
            head,
            format!("row {row_id} of table '{table}' was modified by another transaction"),
        )
    }

    /// The head of `row_id`'s chain whatever its visibility, read by a
    /// delete that holds the row's claim and waited for no longer than
    /// `deadline`. Every write of a live head sets its data and its arena
    /// slot to the same row under the versions write lock, so a live head's
    /// own data is the arena's. A deleted head's data may differ from the
    /// slot (marking it deleted changes only the slot's metadata); the
    /// delete's writer check decides such a row, not its data
    pub(crate) fn head_for_delete(
        &self,
        row_id: i64,
        deadline: Deadline,
    ) -> Result<Option<RowVersion>, Error> {
        if self.closed.load(Ordering::Acquire) {
            return Ok(None);
        }
        let versions = read_for_delete(&self.versions, deadline)?;
        Ok(versions.get(row_id).map(|chain| chain.version.clone()))
    }

    pub(crate) fn verify_delete_version(
        &self,
        row_id: i64,
        txn_id: i64,
        writer: i64,
        deadline: Deadline,
    ) -> Result<(), Error> {
        let head = if self.closed.load(Ordering::Acquire) {
            None
        } else {
            read_for_delete(&self.versions, deadline)?
                .get(row_id)
                .map(|entry| newest_change(&entry.version))
        };
        if head != Some(writer) {
            return Err(self.delete_read_changed(row_id, head));
        }
        let owner = read_for_delete(&self.uncommitted_writes, deadline)?
            .get(row_id)
            .copied();
        if owner != Some(txn_id) {
            let table = self.name_now();
            return Err(Error::write_conflict(
                table.as_str(),
                Some(row_id),
                owner,
                format!("DELETE no longer holds the claim on row {row_id} of table '{table}'"),
            ));
        }
        Ok(())
    }
}
