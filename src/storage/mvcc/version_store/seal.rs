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

use crate::common::{new_i64_map, I64Map};
use crate::core::{RowVec, Value, NULL_VALUE};
use crate::storage::Index;

#[cfg(not(test))]
use super::VisibilityChecker;
use super::{unpack_arena_idx, CommitOf, RowVersion, VersionChainEntry, VersionStore, UNSTAMPED};

/// Opaque snapshot of the version store at extraction time, the root the
/// copied heads were read from. Used by `classify_sealed_rows`.
pub struct ExtractionSnapshot {
    inner: crate::common::CowBTree<VersionChainEntry>,
}

#[cfg(test)]
thread_local! {
    /// Entries a seal's classification walked past, and walks it began, on this thread
    pub(super) static SEAL_WALK_SKIPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static SEAL_WALKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Walks a seal's classification began on this thread
#[cfg(test)]
pub(crate) fn seal_walks() -> usize {
    SEAL_WALKS.with(|w| w.get())
}

/// The value at `key` in an ascending walk, moving the walk past smaller
/// keys and spending a step of `budget` for each; None once it runs out
fn seek<'a, V: 'a>(
    walk: &mut std::iter::Peekable<impl Iterator<Item = (&'a i64, &'a V)>>,
    key: i64,
    budget: &mut usize,
) -> Option<Option<&'a V>> {
    while walk.next_if(|&(&k, _)| k < key).is_some() {
        #[cfg(test)]
        SEAL_WALK_SKIPS.with(|s| s.set(s.get() + 1));
        *budget = budget.checked_sub(1)?;
    }
    Some(walk.next_if(|&(&k, _)| k == key).map(|(_, v)| v))
}

/// What a seal does with each row it extracted, decided under its fence
#[derive(Default)]
pub struct SealOutcome {
    /// Committed head still the extracted version and unclaimed: its copy
    /// gets authority and the row leaves the hot store
    pub moved: Vec<i64>,
    /// A newer head committed, or no hot head is left: its copy never gets
    /// authority and the hot state stays
    pub dead: Vec<i64>,
    /// Claimed by an open transaction, or committed after an open snapshot
    /// began: like a dead copy, and tried again by the next seal
    pub deferred: Vec<i64>,
}

/// Token holding pre-removal snapshot data needed for deferred index cleanup.
/// Created by `remove_moved_rows`, consumed by `remove_sealed_index_entries`.
#[derive(Default)]
pub struct SealedIndexCleanup {
    /// Row IDs that were removed from the version store.
    pub removed_ids: Vec<i64>,
}

/// A seal's hot indexes, each with its removal buffers when it has them,
/// and what the ones without take their keys through, made before the fence
pub struct SealIndexCleaners {
    indexes: Vec<(
        Arc<dyn Index>,
        Option<crate::storage::traits::RemovalBuffers>,
    )>,
    /// Each sealed row's position in the rows the seal passes; empty when
    /// every index removes by id
    positions: I64Map<usize>,
}

impl VersionStore {
    /// Extract the rows whose head is visible to `txn_id` and live, AND the
    /// root they were read from. Used by seal: `classify_sealed_rows`
    /// compares each copied head's `txn_id` with the current head's.
    pub fn extract_for_seal(&self, txn_id: i64) -> (RowVec, ExtractionSnapshot) {
        let Some(checker) = self.visibility_checker.as_ref() else {
            return self.extract_heads(Some(0), |_| false);
        };
        self.extract_heads(None, |v| {
            checker.is_visible(v.txn_id, txn_id)
                && (v.deleted_at_txn_id == 0 || !checker.is_visible(v.deleted_at_txn_id, txn_id))
        })
    }

    /// Extract committed rows for seal, filtered by commit_seq cutoff.
    /// Only includes rows committed at or before `commit_seq_cutoff`, ensuring
    /// the snapshots and views that see the cutoff can still see those rows
    /// after they move to cold storage. A view's cutoff may be 0.
    pub fn extract_for_seal_with_cutoff(
        &self,
        commit_seq_cutoff: i64,
    ) -> (RowVec, ExtractionSnapshot) {
        let Some(checker) = self.visibility_checker.as_ref() else {
            return self.extract_heads(Some(0), |_| false);
        };
        // The live rows, not the deleted heads the root also keeps
        self.extract_heads(Some(self.committed_row_count()), |v| {
            checker.is_visible(v.txn_id, i64::MAX)
                && checker.is_committed_before(v.txn_id, commit_seq_cutoff)
                && !(v.deleted_at_txn_id != 0
                    && checker.is_visible(v.deleted_at_txn_id, i64::MAX)
                    && checker.is_committed_before(v.deleted_at_txn_id, commit_seq_cutoff))
        })
    }

    /// The rows of one captured root whose head `copies` accepts, and the
    /// root, room reserved for `reserve` rows or else one per head. Only heads
    /// are copied, never an older version behind a head that is not yet
    /// visible: such a row stays hot for a later seal
    fn extract_heads(
        &self,
        reserve: Option<usize>,
        copies: impl Fn(&RowVersion) -> bool,
    ) -> (RowVec, ExtractionSnapshot) {
        let root = self.snapshot_versions();
        let mut rows = RowVec::new();
        if !self.closed.load(Ordering::Acquire) {
            rows.reserve(reserve.unwrap_or(root.len()));
            for (&row_id, chain) in root.iter() {
                if copies(&chain.version) {
                    rows.push((row_id, chain.version.data.clone()));
                }
            }
        }
        (rows, ExtractionSnapshot { inner: root })
    }

    /// Whether a live row committed at or before `committed` is hot, read from
    /// one captured root without a lock. Every commit at or below `complete`
    /// had finished before the call; the registry is asked about one above it.
    /// A version of a commit not finished keeps the one it replaced behind it,
    /// so the row is judged by the first finished version. One the registry has
    /// forgotten may have been rolled back since the capture: the row counts
    pub(crate) fn holds_row_from(&self, committed: i64, complete: i64) -> bool {
        let commit_of = |version: &RowVersion| {
            if version.create_time <= complete {
                return CommitOf::Committed(version.create_time);
            }
            (self.visibility_checker.as_ref()).map_or(CommitOf::Unknown, |checker| {
                checker.commit_of(version.txn_id)
            })
        };
        let root = self.snapshot_versions();
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::cut_root_captured(&self.schema().table_name_lower);
        root.iter().any(|(_, head)| {
            let mut next = Some(head);
            while let Some(entry) = next {
                let version = &entry.version;
                // An unstamped one tells nothing of its commit
                if version.create_time == UNSTAMPED {
                    return true;
                }
                match commit_of(version) {
                    CommitOf::Committed(_) => {
                        return version.create_time <= committed && !version.is_deleted();
                    }
                    CommitOf::Unknown => return true,
                    CommitOf::NotCommitted => next = entry.prev.as_deref(),
                }
            }
            false
        })
    }

    /// Sorts the rows a seal extracted into moved, dead and deferred without
    /// changing anything. Every copy is its root's head, so the same head txn
    /// now proves the copy current. Called under the table's seal fence: every
    /// claim is taken under its read side, so a moved row stays movable.
    /// With `snapshot_begin`, a head not committed before it is deferred.
    pub fn classify_sealed_rows(
        &self,
        row_ids: &[i64],
        extraction_snapshot: &ExtractionSnapshot,
        snapshot_begin: Option<i64>,
    ) -> SealOutcome {
        const SUB_BATCH_SIZE: usize = 2_000;
        let mut outcome = SealOutcome {
            moved: Vec::with_capacity(row_ids.len()),
            ..SealOutcome::default()
        };
        let recheck = snapshot_begin.zip(self.visibility_checker.as_ref());
        // Answers by the id's low bits; a txn found in its slot is not asked again
        const SLOTS: usize = 256;
        let mut answers = [(i64::MIN, false); SLOTS];
        // Ascending ids walk the root once for the call and the hot store once
        // per chunk, under its lock, while the entries passed over stay within
        // four per candidate; others are looked up one by one
        let mut skip_budget = row_ids.len() * 4;
        let mut roots = row_ids
            .first()
            .zip(row_ids.last())
            .filter(|_| row_ids.windows(2).all(|w| w[0] < w[1]))
            .map(|(&lo, &hi)| extraction_snapshot.inner.range(lo..=hi).peekable());
        for chunk in row_ids.chunks(SUB_BATCH_SIZE) {
            let uncommitted = self.uncommitted_writes.read();
            let versions = self.versions.read();
            let mut walks = match (roots.as_mut(), chunk.first(), chunk.last()) {
                (Some(roots), Some(&lo), Some(&hi)) => {
                    #[cfg(test)]
                    SEAL_WALKS.with(|w| w.set(w.get() + 1));
                    Some((roots, versions.range(lo..=hi).peekable()))
                }
                _ => None,
            };
            for &row_id in chunk {
                if uncommitted.contains_key(row_id) {
                    outcome.deferred.push(row_id);
                    continue;
                }
                let walked = walks.as_mut().and_then(|(roots, heads)| {
                    let extracted = seek(roots, row_id, &mut skip_budget)?;
                    Some((extracted, seek(heads, row_id, &mut skip_budget)?))
                });
                let (extracted, head) = match walked {
                    Some(found) => found,
                    None => {
                        walks = None;
                        (extraction_snapshot.inner.get(row_id), versions.get(row_id))
                    }
                };
                let extracted = extracted.map(|e| e.version.txn_id);
                match head {
                    Some(entry) if Some(entry.version.txn_id) == extracted => {
                        let txn_id = entry.version.txn_id;
                        let visible = recheck.is_none_or(|(begin, checker)| {
                            let slot = &mut answers[txn_id as usize & (SLOTS - 1)];
                            if slot.0 != txn_id {
                                *slot = (txn_id, checker.is_committed_before(txn_id, begin));
                            }
                            slot.1
                        });
                        if visible {
                            outcome.moved.push(row_id)
                        } else {
                            outcome.deferred.push(row_id)
                        }
                    }
                    _ => outcome.dead.push(row_id),
                }
            }
            if walks.is_none() {
                roots = None;
            }
        }
        outcome
    }

    /// Remove sealed rows from the hot version store (phase 1 of seal).
    /// Removes version data and arena slots but KEEPS hot index entries.
    /// The stale index entries act as a safety net: unique constraint checks
    /// still find them, preventing duplicate inserts during the seal window
    /// when the row has moved to cold but might not yet be visible to a
    /// cold check that took a snapshot before register_volume.
    ///
    /// Callers MUST also call `subtract_committed_row_count(n)` with the
    /// returned count to keep the committed row count accurate.
    ///
    /// Takes the rows `classify_sealed_rows` found moved, under the same
    /// fence, so they are removed without being checked again.
    /// Returns `(removed_count, index_cleanup)`.
    pub fn remove_moved_rows(&self, row_ids: &[i64]) -> (usize, SealedIndexCleanup) {
        if row_ids.is_empty() {
            return (0, SealedIndexCleanup::default());
        }

        // Remove rows in small sub-batches to reduce write lock hold time.
        // Each sub-batch acquires versions.write() briefly, then releases it,
        // giving concurrent commits a chance to proceed between sub-batches.
        // Without this, a 50K-row seal batch holds the write lock for the
        // entire removal, blocking all commits on this table for ~100ms+.
        const SUB_BATCH_SIZE: usize = 2_000;
        let mut removed_ids: Vec<i64> = Vec::with_capacity(row_ids.len());
        let mut arena_indices_to_clear: Vec<usize> = Vec::new();

        for chunk in row_ids.chunks(SUB_BATCH_SIZE) {
            let mut versions = self.versions.write();
            for &row_id in chunk {
                if let Some(entry) = versions.remove(row_id) {
                    if let Some(idx) = unpack_arena_idx(entry.arena_idx) {
                        arena_indices_to_clear.push(idx);
                    }
                    removed_ids.push(row_id);
                }
            }
            // Locks released here — concurrent commits can proceed
        }

        // Invalidate sealed arena slots so speculative probes don't return
        // stale data. This sets row_id=0 in the meta, making the probe fail.
        if !arena_indices_to_clear.is_empty() {
            self.arena.clear_batch(&arena_indices_to_clear);
        }

        let count = removed_ids.len();
        (count, SealedIndexCleanup { removed_ids })
    }

    /// The hot indexes a seal cleans, every index but HNSW, each with the
    /// buffers its cleanup uses for calls of up to `batch_rows` rows, and the
    /// positions of `rows`, the sealed rows, when an index removes by key.
    /// Taken under the DDL guard before the fence, so nothing is made under it.
    pub fn seal_index_cleaners(&self, batch_rows: usize, rows: &RowVec) -> SealIndexCleaners {
        let indexes: Vec<(
            Arc<dyn Index>,
            Option<crate::storage::traits::RemovalBuffers>,
        )> = self
            .indexes
            .read()
            .values()
            .map(|entry| &entry.index)
            .filter(|idx| idx.index_type() != crate::core::IndexType::Hnsw)
            .map(|index| (Arc::clone(index), index.removal_buffers(batch_rows)))
            .collect();
        let mut positions = new_i64_map();
        if indexes.iter().any(|(_, buffers)| buffers.is_none()) {
            positions.reserve(rows.len());
            for (pos, (row_id, _)) in rows.iter().enumerate() {
                positions.insert(*row_id, pos);
            }
        }
        SealIndexCleaners { indexes, positions }
    }

    /// Remove stale hot index entries for sealed rows (phase 2 of seal).
    /// Called while the table's seal fence is still held so INSERT cannot race
    /// between cold constraint checks and hot-index cleanup.
    /// Indexes with removal buffers remove by row id; the others get their
    /// values from `rows`, the sealed rows. `cleaners` comes from
    /// `seal_index_cleaners`, and what the indexes release stays in it.
    pub fn remove_sealed_index_entries(
        &self,
        cleanup: SealedIndexCleanup,
        rows: &RowVec,
        cleaners: &mut SealIndexCleaners,
    ) {
        if cleanup.removed_ids.is_empty() || cleaners.indexes.is_empty() {
            return;
        }

        let positions = &cleaners.positions;
        for (index, buffers) in cleaners.indexes.iter_mut() {
            if let Some(buffers) = buffers
                && index
                    .remove_batch_ids(&cleanup.removed_ids, buffers)
                    .is_some()
            {
                continue;
            }
            // Every row's key in one buffer, so nothing is allocated per row
            let col_ids = index.column_ids();
            let mut ids: Vec<i64> = Vec::with_capacity(cleanup.removed_ids.len());
            let mut keys: Vec<Value> = Vec::with_capacity(ids.capacity() * col_ids.len());
            for &row_id in &cleanup.removed_ids {
                let Some(&pos) = positions.get(row_id) else {
                    continue;
                };
                let row = &rows[pos].1;
                ids.push(row_id);
                keys.extend(
                    col_ids
                        .iter()
                        .map(|&col_id| row.get(col_id as usize).unwrap_or(&NULL_VALUE).clone()),
                );
            }
            if ids.is_empty() || col_ids.is_empty() {
                continue;
            }
            let entries: Vec<(i64, &[Value])> = ids
                .iter()
                .copied()
                .zip(keys.chunks(col_ids.len()))
                .collect();
            let _ = index.remove_batch_slice(&entries);
        }
    }
}
