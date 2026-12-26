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

use crate::storage::mvcc::next_write_order;

use super::*;

/// Removes the tombstones `doomed` accepts. The candidates are walked when
/// they have fewer buckets than the map, else the map is. A shared map is
/// first searched and copied only when something goes; a map held alone is
/// walked once. Returns whether anything went.
fn remove_tombstones_where<I: Iterator<Item = i64>>(
    ts: &mut Arc<KeyMap<i64, u64>>,
    candidates_capacity: usize,
    candidates: impl Fn() -> I,
    doomed: impl Fn(i64, u64) -> bool,
) -> bool {
    let hit = |map: &KeyMap<i64, u64>, rid: i64| {
        count_cleanup_visit();
        map.get(&rid).is_some_and(|&seq| doomed(rid, seq))
    };
    let walk_candidates = candidates_capacity < ts.capacity();
    if Arc::get_mut(ts).is_none() {
        let any = if walk_candidates {
            candidates().any(|rid| hit(ts, rid))
        } else {
            ts.iter().any(|(&rid, &seq)| {
                count_cleanup_visit();
                doomed(rid, seq)
            })
        };
        if !any {
            return false;
        }
    }
    let map = Arc::make_mut(ts);
    let before = map.len();
    if walk_candidates {
        for rid in candidates() {
            if hit(map, rid) {
                map.remove(&rid);
            }
        }
    } else {
        map.retain(|&rid, &mut seq| {
            count_cleanup_visit();
            !doomed(rid, seq)
        });
    }
    map.len() != before
}

impl SegmentManager {
    /// Add tombstone row_ids with their commit_seq (when the tombstone was created).
    /// Lock order: manifest FIRST, then tombstones (matches read paths like
    /// deduped_row_count, total_row_count, check_value_exists_in_segments).
    /// The commit_seq enables snapshot isolation: older snapshots don't see
    /// newer tombstones, so the original cold row remains visible to them.
    pub fn add_tombstones(&self, row_ids: &[i64], commit_seq: u64) {
        if row_ids.is_empty() {
            return;
        }
        let _manifest = self.manifest.write();
        let mut ts_guard = self.tombstones.write();
        let ts = Arc::make_mut(&mut *ts_guard);
        let mut changed = false;
        for &rid in row_ids {
            // An existing tombstone takes the new commit_seq when it differs,
            // so repeated seal-skip tombstones get a fresh sequence that
            // won't match an older compaction snapshot
            if ts.insert(rid, commit_seq) != Some(commit_seq) {
                changed = true;
            }
        }
        if changed {
            self.invalidate_count();
        }
    }

    /// Remove tombstones only for row_ids that were in the compacted volumes.
    /// Used by partial compaction (merging a subset of volumes) where tombstones
    /// for unmerged volumes must remain.
    pub fn remove_tombstones_for_rows(&self, row_ids: &KeySet<i64>) {
        if row_ids.is_empty() {
            return;
        }
        let _manifest = self.manifest.write();
        let mut ts_guard = self.tombstones.write();
        let removed = remove_tombstones_where(
            &mut ts_guard,
            row_ids.capacity(),
            || row_ids.iter().copied(),
            |rid, _| row_ids.contains(&rid),
        );
        if removed {
            self.invalidate_count();
        }
    }

    /// Remove the tombstones a compaction applied, given as (row_id,
    /// commit_seq): each goes only while its commit_seq is still that one,
    /// so a newer stamp stays. A shared map is copied only when one goes.
    pub fn remove_applied_tombstones(&self, applied: &[(i64, u64)]) {
        if applied.is_empty() {
            return;
        }
        let _manifest = self.manifest.write();
        let mut ts_guard = self.tombstones.write();
        let current = |map: &KeyMap<i64, u64>, &(rid, seq): &(i64, u64)| {
            count_cleanup_visit();
            map.get(&rid) == Some(&seq)
        };
        if Arc::get_mut(&mut ts_guard).is_none() && !applied.iter().any(|p| current(&ts_guard, p)) {
            return;
        }
        let map = Arc::make_mut(&mut ts_guard);
        let before = map.len();
        for pair in applied {
            if current(map, pair) {
                map.remove(&pair.0);
            }
        }
        if map.len() != before {
            self.invalidate_count();
        }
    }

    /// Get an Arc reference to the tombstone map. O(1) — no data clone.
    /// Use this for read-only access (membership checks, iteration).
    /// Keys are row_ids, values are commit_seq (for snapshot filtering).
    pub fn tombstone_set_arc(&self) -> Arc<KeyMap<i64, u64>> {
        Arc::clone(&*self.tombstones.read())
    }

    /// Check if the tombstone set is empty without cloning.
    pub fn is_tombstone_set_empty(&self) -> bool {
        self.tombstones.read().is_empty()
    }

    // ---- Per-transaction pending tombstones ----

    /// Track a cold row_id as pending tombstone for a transaction.
    /// Called during DML (UPDATE/DELETE of cold rows).
    pub fn add_pending_tombstone(&self, txn_id: i64, row_id: i64) {
        self.pending_txn_tombstones
            .write()
            .entry(txn_id)
            .or_default()
            .entry(row_id)
            .or_insert_with(next_write_order);
    }

    /// Get pending tombstone row_ids for a transaction (for WAL recording).
    pub fn get_pending_tombstones(&self, txn_id: i64) -> Vec<i64> {
        self.pending_txn_tombstones
            .read()
            .get(&txn_id)
            .map(|set| set.keys().copied().collect())
            .unwrap_or_default()
    }

    /// Insert pending tombstones for a transaction directly into a set (no Vec clone).
    pub fn insert_pending_tombstones_into(
        &self,
        of: Pending,
        dest: &mut crate::common::KeySet<i64>,
    ) {
        if let Some(ids) = self.pending_txn_tombstones.read().get(&of.txn_id) {
            for (&id, &at) in ids {
                if at <= of.cut {
                    dest.insert(id);
                }
            }
        }
    }

    /// Get the count of pending tombstones for a transaction without cloning.
    pub fn pending_tombstone_count(&self, of: Pending) -> usize {
        let pending = self.pending_txn_tombstones.read();
        let Some(ids) = pending.get(&of.txn_id) else {
            return 0;
        };
        match of.cut {
            EVERY_WRITE => ids.len(),
            cut => ids.values().filter(|&&at| at <= cut).count(),
        }
    }

    /// Check if a specific row_id is a pending tombstone for a transaction.
    /// O(1) with KeySet (was O(n) with Vec).
    pub fn is_pending_tombstone(&self, of: Pending, row_id: i64) -> bool {
        self.pending_txn_tombstones
            .read()
            .get(&of.txn_id)
            .and_then(|set| set.get(&row_id))
            .is_some_and(|&at| at <= of.cut)
    }

    /// The ids among `ids` with a pending tombstone of `of`; none looked
    /// up when the transaction has no pending set. Room for more than fit
    /// inline is made with the lock released, then the ids are read again
    pub(crate) fn pending_among(
        &self,
        of: Pending,
        ids: impl Iterator<Item = i64> + Clone,
    ) -> smallvec::SmallVec<[i64; 4]> {
        let mut found = smallvec::SmallVec::new();
        loop {
            let pending = self.pending_txn_tombstones.read();
            #[cfg(feature = "test-failpoints")]
            let locked = crate::storage::failpoints::volume::PendingSetLock::enter();
            found.clear();
            let Some(set) = pending.get(&of.txn_id) else {
                return found;
            };
            let held = |id: &i64| set.get(id).is_some_and(|&at| at <= of.cut);
            let mut needed = 0;
            for id in ids.clone().filter(held) {
                if found.len() < found.capacity() {
                    found.push(id);
                }
                needed += 1;
            }
            if needed <= found.capacity() {
                return found;
            }
            #[cfg(feature = "test-failpoints")]
            drop(locked);
            drop(pending);
            found.reserve_exact(needed);
        }
    }

    /// Commit pending tombstones: move from per-txn pending to shared tombstone set.
    /// The commit_seq is the transaction's commit sequence, used for snapshot
    /// isolation: older snapshots won't see these tombstones.
    pub fn commit_pending_tombstones(&self, txn_id: i64, commit_seq: u64) {
        let pending = self.pending_txn_tombstones.write().remove(&txn_id);
        if let Some(ids) = pending
            && !ids.is_empty()
        {
            let id_vec: Vec<i64> = ids.into_keys().collect();
            self.add_tombstones(&id_vec, commit_seq);
        }
    }

    /// Rollback pending tombstones: discard without applying.
    pub fn rollback_pending_tombstones(&self, txn_id: i64) {
        self.pending_txn_tombstones.write().remove(&txn_id);
    }

    /// Discard the pending tombstones made after a timestamp (savepoint rollback)
    /// and return the row_ids discarded, so their row claims can be released.
    pub fn rollback_pending_tombstones_after(&self, txn_id: i64, timestamp: i64) -> Vec<i64> {
        let mut discarded = Vec::new();
        if let Some(ids) = self.pending_txn_tombstones.write().get_mut(&txn_id) {
            ids.retain(|&row_id, tombstoned_at| {
                let keep = *tombstoned_at <= timestamp;
                if !keep {
                    discarded.push(row_id);
                }
                keep
            });
        }
        discarded
    }

    /// Check if a txn has any pending tombstones (for has_local_changes):
    /// whatever their order, so a read at a cut declines a shortcut too
    pub fn has_pending_tombstones(&self, txn_id: i64) -> bool {
        self.pending_txn_tombstones
            .read()
            .get(&txn_id)
            .is_some_and(|v| !v.is_empty())
    }

    /// Check if a row_id is tombstoned (any commit_seq).
    pub fn is_tombstoned(&self, row_id: i64) -> bool {
        self.tombstones.read().contains_key(&row_id)
    }
}
