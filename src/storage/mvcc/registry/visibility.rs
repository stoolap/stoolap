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

//! Whether a transaction's versions are visible. The `VisibilityChecker` implementation also
//! holds the methods that park and find publications made before a commit.

use std::sync::atomic::Ordering;

use super::status::{slot_committing, slot_published, TxnStatus, SLOT_ABORTED, SLOT_UNKNOWN};
use super::view::{CommitCut, StatementView};
use super::{TransactionRegistry, RECOVERY_TRANSACTION_ID};
use crate::storage::mvcc::commit_log::ReadPoint;
use crate::storage::mvcc::version_store::{CommitOf, ParkedPublication, VersionStore};
use crate::storage::VisibilityChecker;

impl TransactionRegistry {
    /// Checks if a version is visible (main entry point).
    ///
    /// Hot path - optimized with single lock acquisition.
    #[inline(always)]
    pub fn is_visible(&self, version_txn_id: i64, viewer_txn_id: i64) -> bool {
        // FAST PATH 1: Own writes always visible
        if version_txn_id == viewer_txn_id {
            return true;
        }

        // FAST PATH 2: Recovery transactions always visible
        if version_txn_id == RECOVERY_TRANSACTION_ID {
            return true;
        }

        if self.snapshot_count.load(Ordering::Acquire) > 0 {
            let snapshots = self.snapshots.lock();
            if let Some(snapshot) = snapshots.get(viewer_txn_id) {
                return self
                    .is_visible_from(version_txn_id, snapshot.base, |seq| snapshot.cut.sees(seq));
            }
        }
        self.check_committed(version_txn_id)
    }

    /// Checks if a transaction is committed (READ COMMITTED visibility).
    ///
    /// Answered without the lock from the base or the status table; only an
    /// id the table does not cover takes the lock.
    #[inline(always)]
    pub(super) fn check_committed(&self, txn_id: i64) -> bool {
        if txn_id <= 0 {
            return false;
        }
        if txn_id < self.base.load(Ordering::Acquire)
            && txn_id > self.aborted_floor.load(Ordering::Acquire)
        {
            return true;
        }
        match self.status.get(txn_id) {
            Some(SLOT_UNKNOWN) | None => {}
            Some(slot) => return slot > 0,
        }
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::note_read("registry.check_committed.locked");

        // If in map = Active, Committing, or Aborted = not committed
        if self.transactions.lock().contains_key(txn_id) {
            return false;
        }

        // Not in map - committed if valid txn_id
        txn_id <= self.next_txn_id.load(Ordering::Acquire)
    }

    /// Checks if a version is directly visible (for READ COMMITTED).
    pub fn is_directly_visible(&self, version_txn_id: i64) -> bool {
        if version_txn_id == RECOVERY_TRANSACTION_ID {
            return true;
        }
        self.check_committed(version_txn_id)
    }

    /// Gets the commit sequence for a transaction.
    #[cfg(test)]
    pub fn get_commit_sequence(&self, txn_id: i64) -> Option<i64> {
        // Check snapshot_seqs first
        if let Some(&seq) = self.snapshot_seqs.lock().get(txn_id) {
            return Some(seq);
        }

        // Check if still active/aborted
        if let Some(state) = self.transactions.lock().get(txn_id)
            && (state.is_aborted() || state.is_active_or_committing())
        {
            return None;
        }

        // Valid committed transaction (GC'd from snapshot_seqs)
        let next = self.next_txn_id.load(Ordering::Acquire);
        if txn_id > 0 && txn_id <= next {
            return Some(0); // Committed but commit_seq unknown
        }

        None
    }

    /// Gets the commit sequence for a transaction that is currently committing.
    /// Returns 0 if the transaction is not found or not in committing state.
    pub fn get_committing_sequence(&self, txn_id: i64) -> i64 {
        self.transactions
            .lock()
            .get(txn_id)
            .map(|e| e.commit_seq())
            .unwrap_or(0)
    }

    /// The transaction whose commit took `commit_seq` and is not yet
    /// visible, if one is
    pub fn committing_at(&self, commit_seq: i64) -> Option<i64> {
        if self.commits_in_flight.load(Ordering::Acquire) == 0 {
            return None;
        }
        let txns = self.transactions.lock();
        if !txns.committing.contains(&commit_seq) {
            return None;
        }
        (txns.iter())
            .find(|(_, state)| state.commit_seq() == commit_seq)
            .map(|(id, _)| id)
    }

    /// Whether `version_txn_id`'s version is visible to a statement of
    /// `viewer_txn_id` under `view`
    #[inline(always)]
    pub fn is_visible_at(
        &self,
        version_txn_id: i64,
        viewer_txn_id: i64,
        view: &StatementView,
    ) -> bool {
        if version_txn_id == viewer_txn_id || version_txn_id == RECOVERY_TRANSACTION_ID {
            return true;
        }
        self.is_visible_from(version_txn_id, view.state.base, |seq| view.sees_commit(seq))
    }

    /// Whether another transaction's version is visible to a reader whose
    /// view was taken at `base` and sees the commits `sees` accepts
    #[inline(always)]
    fn is_visible_from(&self, version_txn_id: i64, base: i64, sees: impl Fn(i64) -> bool) -> bool {
        if version_txn_id <= 0 {
            return false;
        }
        // Finished before the view was taken: committed or aborted for good
        if version_txn_id < base {
            return self.check_committed(version_txn_id);
        }
        match self.status.get(version_txn_id) {
            Some(slot) if slot > 0 => return sees(slot),
            // Open, published, committing or aborted: a commit completing
            // after this read completed after the view was taken
            Some(slot) if slot < 0 => return false,
            _ => {}
        }
        self.is_visible_from_locked(version_txn_id, &sees)
    }

    /// [`Self::is_visible_from`] for an id the status table holds no slot for
    #[cold]
    #[inline(never)]
    fn is_visible_from_locked(&self, version_txn_id: i64, sees: &dyn Fn(i64) -> bool) -> bool {
        let txns = self.transactions.lock();
        match self.status.get(version_txn_id) {
            Some(slot) if slot > 0 => return sees(slot),
            Some(slot) if slot < 0 => return false,
            _ => {}
        }
        if txns.contains_key(version_txn_id) {
            return false;
        }
        match txns.slotless.get(version_txn_id) {
            Some(&seq) => sees(seq),
            // An id no transaction was given yet
            None if version_txn_id > self.next_txn_id.load(Ordering::Acquire) => false,
            None => {
                debug_assert!(
                    false,
                    "transaction {version_txn_id} at or above a live view's base has no commit record"
                );
                false
            }
        }
    }

    /// Checks if a transaction is active.
    pub fn is_active(&self, txn_id: i64) -> bool {
        self.transactions
            .lock()
            .get(txn_id)
            .map(|e| e.status() == TxnStatus::Active)
            .unwrap_or(false)
    }

    /// Whether a transaction is active or committing: its applied versions
    /// may still become visible, or be taken back
    pub fn is_open(&self, txn_id: i64) -> bool {
        self.transactions
            .lock()
            .get(txn_id)
            .is_some_and(|e| matches!(e.status(), TxnStatus::Active | TxnStatus::Committing))
    }

    /// Checks if a transaction is committed.
    #[cfg(test)]
    pub fn is_committed(&self, txn_id: i64) -> bool {
        // Check if in transactions map
        if self.transactions.lock().contains_key(txn_id) {
            // If aborted or active/committing, not committed
            return false;
        }

        // Not in map - committed if valid ID
        let next = self.next_txn_id.load(Ordering::Acquire);
        txn_id > 0 && txn_id <= next
    }

    /// Checks if a transaction is in committing state.
    #[cfg(test)]
    pub fn is_committing(&self, txn_id: i64) -> bool {
        self.transactions
            .lock()
            .get(txn_id)
            .map(|e| e.status() == TxnStatus::Committing)
            .unwrap_or(false)
    }

    /// Checks if a transaction was committed before a given sequence.
    pub fn is_committed_before(&self, txn_id: i64, cutoff_commit_seq: i64) -> bool {
        // Special case: negative IDs are always "old"
        if txn_id < 0 {
            return true;
        }

        // A slot answers without a lock: the commit sequence, or not complete
        match self.status.get(txn_id) {
            Some(slot) if slot > 0 => return slot <= cutoff_commit_seq,
            Some(slot) if slot < 0 => return false,
            _ => {}
        }

        {
            let txns = self.transactions.lock();
            // If aborted or still active/committing, not committed
            if txns.contains_key(txn_id) {
                return false;
            }
            if let Some(&commit_seq) = txns.slotless.get(txn_id) {
                return commit_seq <= cutoff_commit_seq;
            }
        }

        // Check snapshot_seqs for exact commit_seq
        if let Some(&commit_seq) = self.snapshot_seqs.lock().get(txn_id) {
            return commit_seq <= cutoff_commit_seq;
        }

        // Not in snapshot_seqs = old committed (GC'd)
        // GC'd means commit_seq was < min_active_begin_seq
        // Therefore definitely < cutoff_commit_seq
        let next = self.next_txn_id.load(Ordering::Acquire);
        txn_id > 0 && txn_id <= next
    }
}

impl VisibilityChecker for TransactionRegistry {
    #[inline(always)]
    fn is_visible(&self, version_txn_id: i64, viewing_txn_id: i64) -> bool {
        TransactionRegistry::is_visible(self, version_txn_id, viewing_txn_id)
    }

    #[inline(always)]
    fn is_visible_at(
        &self,
        version_txn_id: i64,
        viewing_txn_id: i64,
        view: &StatementView,
    ) -> bool {
        TransactionRegistry::is_visible_at(self, version_txn_id, viewing_txn_id, view)
    }

    fn get_current_sequence(&self) -> i64 {
        TransactionRegistry::get_current_sequence(self)
    }

    fn is_committed_before(&self, txn_id: i64, cutoff_commit_seq: i64) -> bool {
        TransactionRegistry::is_committed_before(self, txn_id, cutoff_commit_seq)
    }

    #[inline(always)]
    fn needs_snapshot_isolation(&self, txn_id: i64) -> bool {
        TransactionRegistry::needs_snapshot_isolation(self, txn_id)
    }

    fn admit_publication(&self, txn_id: i64) -> bool {
        if self.status.leave_open(txn_id, slot_published(txn_id)) {
            return true;
        }
        // A read the run check confirms; a slot reused since reads as None
        match self.status.get(txn_id) {
            // Published before, or committing: start_commit precedes publication
            Some(slot) if slot == slot_published(txn_id) || slot_committing(slot) => true,
            Some(slot) if slot == SLOT_ABORTED || slot > 0 => false,
            _ => self
                .transactions
                .lock()
                .get(txn_id)
                .is_some_and(|state| state.is_active_or_committing()),
        }
    }

    fn ddl_guard(&self) -> Option<&parking_lot::ReentrantMutex<()>> {
        Some(self.ddl_serial())
    }

    fn maintenance_limit(&self) -> i64 {
        TransactionRegistry::maintenance_limit(self)
    }

    fn history_limit(&self) -> Option<i64> {
        if self.global_isolation_level.load(Ordering::Relaxed) != 1
            && self.override_count.load(Ordering::Relaxed) == 0
            && self.live_views.load(Ordering::Acquire) == 0
        {
            return None;
        }
        Some(TransactionRegistry::maintenance_limit(self))
    }

    fn committing_sequence(&self, txn_id: i64) -> i64 {
        match self.status.get(txn_id) {
            Some(slot) if slot_committing(slot) => -slot,
            _ => self.get_committing_sequence(txn_id),
        }
    }

    fn oldest_time_through(&self, seq: i64) -> Option<i64> {
        self.commit_log.oldest_time_through(seq)
    }

    fn commit_cut(&self) -> CommitCut {
        TransactionRegistry::commit_cut(self)
    }

    fn commit_of(&self, txn_id: i64) -> CommitOf {
        match self.status.get(txn_id) {
            Some(slot) if slot > 0 => return CommitOf::Committed(slot),
            Some(SLOT_UNKNOWN) | None => {}
            Some(_) => return CommitOf::NotCommitted,
        }
        let txns = self.transactions.lock();
        if txns.get(txn_id).is_some() {
            return CommitOf::NotCommitted;
        }
        match txns.slotless.get(txn_id) {
            Some(&seq) => CommitOf::Committed(seq),
            None => CommitOf::Unknown,
        }
    }

    fn committing_at(&self, commit_seq: i64) -> Option<i64> {
        TransactionRegistry::committing_at(self, commit_seq)
    }

    fn writer_state(&self, txn_id: i64) -> crate::storage::mvcc::version_store::WriterState {
        use crate::storage::mvcc::version_store::WriterState;
        match self.status.get(txn_id) {
            Some(SLOT_ABORTED) => WriterState::RolledBack,
            Some(slot) if slot > 0 => WriterState::Ended,
            Some(SLOT_UNKNOWN) | None => match self.transactions.lock().get(txn_id) {
                Some(state) if state.is_aborted() => WriterState::RolledBack,
                Some(_) => WriterState::Open,
                None => WriterState::Ended,
            },
            Some(_) => WriterState::Open,
        }
    }

    /// A place for a store not named: an index build on any table of the
    /// transaction counts it while it is open
    fn reserve_publication(&self, txn_id: i64) -> Option<usize> {
        self.reserve_place(txn_id, None)
    }

    fn reserve_publication_in(&self, txn_id: i64, store: &VersionStore) -> Option<usize> {
        self.reserve_place(txn_id, Some(store.store_id()))
    }

    /// Parked under the lock the transaction's end takes its parked
    /// publications in, so an end never misses one parked before it; the
    /// last place filled after the end settles the list
    fn park_publication(
        &self,
        txn_id: i64,
        place: Option<usize>,
        parked: Box<ParkedPublication>,
    ) -> Result<(), Box<ParkedPublication>> {
        let mut txns = self.transactions.lock();
        let Some(place) = place else {
            if !(txns.get(txn_id)).is_some_and(|state| state.is_active_or_committing()) {
                return Err(parked);
            }
            let list = txns.parked.entry(txn_id).or_default();
            list.places.push((Some(parked.store_id()), Some(*parked)));
            return Ok(());
        };
        let Some(list) = txns.parked.get_mut(txn_id) else {
            return Err(parked);
        };
        let Some((_, slot)) = list.places.get_mut(place) else {
            return Err(parked);
        };
        *slot = Some(*parked);
        list.open -= 1;
        let rolled_back = match list.ended {
            Some(rolled_back) if list.open == 0 => rolled_back,
            _ => return Ok(()),
        };
        let list = txns.remove_parked(txn_id, rolled_back);
        drop(txns);
        if let Some(list) = list {
            self.settle_parked(txn_id, list, rolled_back);
        }
        Ok(())
    }

    /// Asked under the lock places are taken and filled in, so a place
    /// taken before the ask is found, filled or not
    fn published_early(&self, txn_id: i64, store: &VersionStore) -> bool {
        let txns = self.transactions.lock();
        (txns.parked.get(txn_id)).is_some_and(|list| list.publishes_to(store.store_id()))
    }

    fn published_early_by_any(&self, store: &VersionStore) -> bool {
        let txns = self.transactions.lock();
        (txns.parked.values()).any(|list| list.publishes_to(store.store_id()))
    }

    /// When the log does not reach `time`, the point that sees what no
    /// AS OF can still read
    fn retention_point(&self, time: i64) -> Option<ReadPoint> {
        let cut = self.historical_cut();
        let point = self.commit_log.point_at_time(time, cut);
        Some(point.unwrap_or_else(|_| self.commit_log.unreadable_point()))
    }
}
