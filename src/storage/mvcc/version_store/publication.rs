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

use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;

use crate::core::Value;
use crate::storage::mvcc::registry::{CommitCut, StatementView};
use crate::storage::Index;
use smallvec::SmallVec;

use super::layout::is_closed;
use super::removals::RemoveList;
#[cfg(not(test))]
use super::VisibilityChecker;
use super::{Applied, Removals, RowVersion, TxnTableStore, VersionStore};

/// Held for a table from the first index update of a commit until the
/// commit is visible or undone; see VersionStore::begin_publish
pub struct PublishGuard {
    store: Arc<VersionStore>,
}

impl Drop for PublishGuard {
    fn drop(&mut self) {
        self.store.publish_epoch.fetch_add(1, Ordering::SeqCst);
        self.store.publishing.fetch_sub(1, Ordering::SeqCst);
    }
}

/// New commits held off a table while an index is built on it, its name
/// goes or it is truncated; see VersionStore::hold_commits
pub struct CommitsHold<'a>(&'a VersionStore);

impl Drop for CommitsHold<'_> {
    fn drop(&mut self) {
        self.0.index_build.store(false, Ordering::SeqCst);
    }
}

/// A table closed for a change of a column's definition, opened again when
/// this goes, whether the change completed or not
pub struct ColumnClosure {
    store: Arc<VersionStore>,
    reopen: bool,
}

impl ColumnClosure {
    /// Closes `store`; the caller then waits for what was counted before
    pub fn close(store: Arc<VersionStore>) -> Self {
        store.close_for_column_change();
        Self {
            store,
            reopen: true,
        }
    }

    pub fn store(&self) -> &VersionStore {
        &self.store
    }

    /// Leaves the table closed until the database reopens: a change whose
    /// outcome is durable, or may be, and could not complete
    pub fn keep_closed(mut self) {
        self.reopen = false;
    }
}

impl Drop for ColumnClosure {
    fn drop(&mut self) {
        if self.reopen {
            self.store.open_after_column_change();
        }
    }
}

/// A GC pass, counted as `PublishGuard` counts a commit; see
/// VersionStore::admit_gc. A pass that removed no row publishes nothing
pub struct GcAdmission<'a> {
    store: &'a VersionStore,
    pub(super) removed: bool,
}

impl Drop for GcAdmission<'_> {
    fn drop(&mut self) {
        if self.removed {
            self.store.publish_epoch.fetch_add(1, Ordering::SeqCst);
        }
        self.store.publishing.fetch_sub(1, Ordering::SeqCst);
    }
}

/// What a committing transaction holds while it publishes: a guard per
/// table it writes, and the tables' stores so their index updates can be
/// undone if the commit fails after they were applied. Four tables fit
/// inline; past that the vectors grow as a Vec would
#[derive(Default)]
pub struct PublishHold {
    guards: SmallVec<[PublishGuard; 4]>,
    stores: SmallVec<[Arc<TxnTableStore>; 4]>,
    /// A table was held, for an index build, its name's change or a
    /// truncate, as the commit was counted on it
    building: bool,
}

impl PublishHold {
    pub fn add(
        &mut self,
        version_store: &Arc<VersionStore>,
        txn_store: Arc<TxnTableStore>,
        commit_seq: i64,
    ) {
        self.guards.push(version_store.begin_publish(commit_seq));
        // Read after the count: a build raises its flag before it reads
        // the count, so one of the two sees the other
        self.building |= version_store.index_build.load(Ordering::SeqCst);
        self.stores.push(txn_store);
    }

    /// Keeps a store that publishes nothing and holds rows the transaction
    /// matched and left as they are: their claims go when the commit is
    /// visible or undone, not when the commit drops the store
    pub fn hold_claims(&mut self, txn_store: Arc<TxnTableStore>) {
        self.stores.push(txn_store);
    }

    /// Waits, counted on none of its tables, while an index is built on
    /// any of them: the build waits for its table's count to reach zero,
    /// and the commit, counted again once none is built, reads the indexes
    /// with the new ones among them. A rename, a drop or a truncate is
    /// waited for as a build is. Called with no lock held
    pub fn wait_for_index_builds(&self) {
        if self.building {
            self.step_out_for_index_builds();
        }
    }

    #[inline]
    fn building(&self) -> bool {
        (self.guards.iter()).any(|guard| guard.store.index_build.load(Ordering::SeqCst))
    }

    #[cold]
    #[inline(never)]
    fn step_out_for_index_builds(&self) {
        while self.building() {
            for guard in &self.guards {
                guard.store.publishing.fetch_sub(1, Ordering::SeqCst);
            }
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::mvcc::commit_waiting_for_index();
            // Single-threaded: no build runs beside a commit
            #[cfg(not(target_arch = "wasm32"))]
            while self.building() {
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
            for guard in &self.guards {
                guard.store.publishing.fetch_add(1, Ordering::SeqCst);
            }
        }
    }

    /// True when a table this commit wrote holds `max_rows` committed hot
    /// rows or `max_bytes` hot bytes or more (0 = no limit); asked once the
    /// commit is visible, so the seal it requests can extract the rows
    pub fn any_table_at(&self, max_rows: usize, max_bytes: usize) -> bool {
        self.stores.iter().any(|store| {
            let s = store.read();
            let parent = &s.parent_store;
            (max_rows > 0 && parent.committed_row_count() >= max_rows)
                || (max_bytes > 0 && parent.hot_bytes() >= max_bytes)
        })
    }

    /// Takes back what a commit applied before it failed: the index
    /// updates and the versions, so the store and its indexes describe the
    /// rows that stayed visible; and releases the rows the transaction
    /// claimed, whatever handles to its stores are still held
    pub fn undo_publication(&self) {
        for store in &self.stores {
            store.read().undo_publication();
        }
    }

    /// The commit is visible: nothing of it will be taken back, so what
    /// each store kept for the undo goes
    pub fn release_publication(&self) {
        for store in &self.stores {
            store.read().release_applied();
        }
    }
}

/// One index call a single-row commit has made: index position, whether it
/// was an add, and the key it was made with
pub(super) type CompletedIndexOp = (usize, bool, SmallVec<[Value; 2]>);

/// The index entries a commit added and removed for one index, kept until
/// the commit is visible or undone. The single-row form carries the key
/// the index call was made with, so recording it allocates nothing.
pub(super) enum IndexUndo {
    Row {
        index: Arc<dyn Index>,
        row_id: i64,
        values: SmallVec<[Value; 2]>,
        is_add: bool,
    },
    Batch {
        index: Arc<dyn Index>,
        added: Vec<(i64, Vec<Value>)>,
        removed: Option<RemoveList>,
        /// The places in `removed` of keys the index never held, as runs:
        /// the undo puts back only what the commit took out
        unheld: Vec<std::ops::Range<usize>>,
    },
}

/// The removals in `list` but the places in `unheld`, runs in order
pub(super) fn held_removals<'a>(
    list: &'a [(i64, Vec<Value>)],
    unheld: &[std::ops::Range<usize>],
) -> Vec<(i64, &'a [Value])> {
    let unheld_len: usize = unheld.iter().map(|run| run.len()).sum();
    let mut held = Vec::with_capacity(list.len() - unheld_len);
    let mut from = 0;
    for run in unheld
        .iter()
        .chain(std::iter::once(&(list.len()..list.len())))
    {
        held.extend(
            (list[from..run.start].iter()).map(|(row_id, values)| (*row_id, values.as_slice())),
        );
        from = run.end;
    }
    held
}

/// Takes back a commit's index updates, in reverse; a key it took out goes
/// back to its row as `restore_removed_key` puts it
pub(super) fn undo_index_entries(
    store: &VersionStore,
    undo: &[IndexUndo],
    removals: Option<&Removals>,
) {
    for entry in undo.iter().rev() {
        match entry {
            IndexUndo::Row {
                index,
                row_id,
                values,
                is_add: true,
            } => {
                let _ = index.remove(values, *row_id, *row_id);
            }
            IndexUndo::Row {
                index,
                row_id,
                values,
                is_add: false,
            } => store.restore_removed_key(&**index, values, *row_id, removals),
            IndexUndo::Batch {
                index,
                added,
                removed,
                unheld,
            } => {
                if !added.is_empty() {
                    let batch: Vec<(i64, &[Value])> = added
                        .iter()
                        .map(|(row_id, values)| (*row_id, values.as_slice()))
                        .collect();
                    let _ = index.remove_batch_slice(&batch);
                }
                if let Some(removed) = removed.as_ref() {
                    let batch = held_removals(removed, unheld);
                    store.restore_removed_keys(&**index, &batch, removals);
                }
            }
        }
    }
}

/// What a store dropped before its transaction ended had published: the
/// records its commit kept for an undo. The registry holds them until the
/// transaction commits, which lets them go, or rolls back, which takes the
/// publication back
pub struct ParkedPublication {
    pub(super) store: Arc<VersionStore>,
    pub(super) txn_id: i64,
    pub(super) applied: SmallVec<[Applied; 2]>,
    pub(super) index_undo: SmallVec<[IndexUndo; 2]>,
    pub(super) removals: Option<Arc<Removals>>,
}

impl ParkedPublication {
    /// The transaction rolled back: its index updates in reverse, then its
    /// versions, as a failed commit's undo takes them back
    pub(crate) fn undo(self) {
        undo_index_entries(&self.store, &self.index_undo, self.removals.as_deref());
        self.release();
        for entry in self.applied.iter().rev() {
            self.store.unpublish_version(entry, self.txn_id);
        }
    }

    /// Whether this publication left versions or index updates in its store
    pub(crate) fn changed(&self) -> bool {
        !(self.applied.is_empty() && self.index_undo.is_empty() && self.removals.is_none())
    }

    /// The id of the store this publication was made in
    pub(crate) fn store_id(&self) -> u64 {
        self.store.store_id
    }

    /// The published removals end: after an undo the keys are back, after
    /// a commit the removals are its own
    pub(crate) fn release(&self) {
        if let Some(removals) = &self.removals {
            self.store.end_removals(removals);
        }
    }
}

impl VersionStore {
    /// Whether the registry lets versions of `txn_id` into this store
    pub fn admit_publication(&self, txn_id: i64) -> bool {
        self.visibility_checker
            .as_ref()
            .is_none_or(|checker| checker.admit_publication(txn_id))
    }

    /// Check if a transaction requires snapshot isolation visibility checks.
    /// When true, the O(1) committed_row_count is inaccurate because it includes
    /// rows committed after this transaction's snapshot point.
    #[inline]
    /// Marks a commit's publish, from its index updates until its versions
    /// are visible or undone, so a reader that trusts the index order can
    /// stand down
    pub fn begin_publish(self: &Arc<Self>, commit_seq: i64) -> PublishGuard {
        self.newest_commit_seq
            .fetch_max(commit_seq, Ordering::SeqCst);
        self.publishing.fetch_add(1, Ordering::SeqCst);
        PublishGuard {
            store: Arc::clone(self),
        }
    }

    /// Holds new commits off the table until the returned hold goes, once
    /// those publishing now are done: an index filled and added under it
    /// misses no row a commit publishes, and a name changed under it changes
    /// between two commits' records. None when another hold has the table,
    /// or a publication is still running, at `deadline`
    pub fn hold_commits(
        &self,
        deadline: crate::common::time_compat::Instant,
    ) -> Option<CommitsHold<'_>> {
        while self
            .index_build
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::mvcc::index_build_waiting();
            if cfg!(target_arch = "wasm32")
                || crate::common::time_compat::Instant::now() >= deadline
            {
                return None;
            }
            #[cfg(not(target_arch = "wasm32"))]
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
        let hold = CommitsHold(self);
        self.wait_until_quiet(deadline).then_some(hold)
    }

    /// Whether an index build holds the table: a publication outside a
    /// commit counts in no commit the build waits for, so it asks once its
    /// place is taken; see [`Self::published_early_by`]
    pub(super) fn index_building(&self) -> bool {
        self.index_build.load(Ordering::SeqCst)
    }

    /// Whether `txn_id` published rows here outside its commit, or is
    /// publishing them: asked by a build that holds the table, as an index
    /// filled from the committed rows would miss them once it commits
    pub(crate) fn published_early_by(&self, txn_id: i64) -> bool {
        (self.visibility_checker.as_ref())
            .is_some_and(|checker| checker.published_early(txn_id, self))
    }

    /// Whether any open transaction published rows here outside its
    /// commit, or is publishing them; see [`Self::published_early_by`]
    pub(crate) fn published_early_by_any(&self) -> bool {
        (self.visibility_checker.as_ref())
            .is_some_and(|checker| checker.published_early_by_any(self))
    }

    /// Admits a GC pass until the guard goes; None once a column change
    /// closed the table. The count is taken before the layout is read and
    /// the change closes before it reads the count, so one sees the other
    pub fn admit_gc(&self) -> Option<GcAdmission<'_>> {
        self.publishing.fetch_add(1, Ordering::SeqCst);
        if is_closed(self.layout.load(Ordering::SeqCst)) {
            self.publishing.fetch_sub(1, Ordering::SeqCst);
            return None;
        }
        Some(GcAdmission {
            store: self,
            removed: false,
        })
    }

    /// Closes the table for a change of a column's definition: GC passes are
    /// refused from here, commits by the layout checks, and those counted
    /// before are waited for with `wait_until_quiet`
    pub fn close_for_column_change(&self) {
        let _schema = self.schema.write();
        self.layout.fetch_add(1, Ordering::SeqCst);
    }

    /// Opens the table a column change closed
    pub fn open_after_column_change(&self) {
        let _schema = self.schema.write();
        debug_assert!(is_closed(self.layout()), "opened a table not closed");
        self.layout.fetch_add(1, Ordering::AcqRel);
    }

    /// Waits until no publication counted before the close is running;
    /// false when one still is at `deadline`
    pub fn wait_until_quiet(&self, deadline: crate::common::time_compat::Instant) -> bool {
        while self.publishing.load(Ordering::SeqCst) != 0 {
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::mvcc::waiting_for_commits();
            // Single-threaded: a publication still running never finishes
            if cfg!(target_arch = "wasm32")
                || crate::common::time_compat::Instant::now() >= deadline
            {
                return false;
            }
            #[cfg(not(target_arch = "wasm32"))]
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
        true
    }

    /// Whether a version in the store, a head or behind one, was written or
    /// deleted by a transaction `open` names
    pub fn holds_versions_of(&self, open: &dyn Fn(i64) -> bool) -> bool {
        let of_open = |v: &RowVersion| {
            open(v.txn_id) || (v.deleted_at_txn_id != 0 && open(v.deleted_at_txn_id))
        };
        let root = self.snapshot_versions();
        for (_, chain) in root.iter() {
            if of_open(&chain.version) {
                return true;
            }
            let mut behind = chain.prev.as_ref();
            while let Some(node) = behind {
                if of_open(&node.version) {
                    return true;
                }
                behind = node.prev.as_ref();
            }
        }
        false
    }

    /// The publish epoch while no commit is publishing; None while one is.
    /// Equal values before and after a read mean no publish overlapped it.
    pub fn publish_epoch_if_quiet(&self) -> Option<u64> {
        if self.publishing.load(Ordering::SeqCst) != 0 {
            return None;
        }
        Some(self.publish_epoch.load(Ordering::SeqCst))
    }

    /// Whether `view` sees every commit that published here. Asked after a
    /// quiet epoch and before the same epoch is read again, it holds for the
    /// newest committed state read in between
    pub fn view_sees_newest(&self, view: &StatementView) -> bool {
        self.newest_commit_seq.load(Ordering::SeqCst) <= view.floor()
    }

    /// The commits complete now
    #[inline]
    pub fn commit_cut(&self) -> CommitCut {
        self.visibility_checker
            .as_ref()
            .map_or_else(CommitCut::every, |checker| checker.commit_cut())
    }

    /// Notes, before a commit changes an index entry, that it does
    pub fn note_index_change(&self) {
        let seq = self.newest_commit_seq.load(Ordering::SeqCst);
        self.index_seq.fetch_max(seq, Ordering::SeqCst);
    }

    /// Notes, before a change takes an entry out of an index or builds one,
    /// that it does: the entries may then miss a row an older view sees
    pub fn note_index_removal(&self) {
        let seq = self.newest_commit_seq.load(Ordering::SeqCst);
        self.index_removal_seq.fetch_max(seq, Ordering::SeqCst);
        self.index_seq.fetch_max(seq, Ordering::SeqCst);
    }

    /// Notes, before a commit adds or removes a row, that it does
    pub fn note_membership_change(&self) {
        let seq = self.newest_commit_seq.load(Ordering::SeqCst);
        self.membership_seq.fetch_max(seq, Ordering::SeqCst);
    }

    /// The token under which the indexes hold the keys `view` sees: no
    /// wholesale change running, and every commit that changed an entry
    /// visible to it. A probe answers when the same token holds after it
    pub fn index_token(&self, view: &StatementView) -> Option<u64> {
        self.token(&self.index_seq, view)
    }

    /// The token under which the indexes name every row `view` sees under
    /// a key, and maybe rows it does not: a probe's rows are read through
    /// the view and their keys checked again
    pub fn candidate_token(&self, view: &StatementView) -> Option<u64> {
        self.token(&self.index_removal_seq, view)
    }

    /// The token under which the committed row count is `view`'s
    pub fn membership_token(&self, view: &StatementView) -> Option<u64> {
        self.token(&self.membership_seq, view)
    }

    fn token(&self, seq: &AtomicI64, view: &StatementView) -> Option<u64> {
        let epoch = self.index_epoch.load(Ordering::SeqCst);
        (epoch.is_multiple_of(2) && seq.load(Ordering::SeqCst) <= view.floor()).then_some(epoch)
    }

    /// Marks a wholesale change of the indexes or rows begun or ended
    pub(super) fn move_index_epoch(&self) {
        self.index_epoch.fetch_add(1, Ordering::SeqCst);
    }
}
