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

//! Transaction registry for MVCC visibility.
//!
//! Optimized design with minimal memory footprint:
//! - Active/Committing/Aborted transactions: tracked in single map
//! - Committed transactions: implicit (not in map = committed)
//! - READ COMMITTED checks read a status table and a base, without a lock
//!
//! Memory: O(active_transactions + aborted_transactions)

mod gc;
mod spans;
mod status;
mod txns;
mod view;
mod visibility;

use std::sync::atomic::{
    AtomicBool, AtomicI64, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering,
};
use std::sync::Arc;

use parking_lot::{Condvar, Mutex};

use super::commit_log::{wall_clock, CommitLog, Completion, COMMIT_LOG_CAPACITY};
use crate::common::I64Map;
use crate::core::IsolationLevel;

use spans::StampSpans;
use status::{slot_open, TxnStatusTable, SLOT_ABORTED, SLOT_ID_LIMIT};
use txns::{ParkedList, TxnTable};
use view::SnapshotCut;

pub use status::{TxnState, TxnStatus};
pub(crate) use view::ReaderAdmission;
pub use view::{CommitCut, HistoryEvent, StatementView, ViewDestruction, ViewState};

/// Invalid transaction ID returned when registry is not accepting new transactions.
pub const INVALID_TRANSACTION_ID: i64 = -999999999;

/// Special transaction ID for recovery transactions (always visible).
pub const RECOVERY_TRANSACTION_ID: i64 = -1;

/// Transaction registry with minimal memory footprint.
///
/// Design:
/// - `transactions`: Single map for Active/Committing/Aborted
/// - If txn_id not in map and valid → committed (implicit)
/// - `snapshot_seqs`: Commit sequences for snapshot isolation
///
/// Memory: O(active + aborted) instead of O(total)
pub struct TransactionRegistry {
    /// All tracked transactions, and what is kept beside them under one lock
    transactions: Mutex<TxnTable>,

    /// For SNAPSHOT ISOLATION: txn_id -> commit_seq.
    /// GC removes old entries when commit_seq < min_active_begin_seq.
    snapshot_seqs: Mutex<I64Map<i64>>,

    /// The cut each snapshot transaction reads; taken under the transactions
    /// lock, never locked while that lock is held
    snapshots: Mutex<I64Map<SnapshotCut>>,

    /// Entries in `snapshots`: none skips the lookup
    snapshot_count: AtomicUsize,

    /// Last assigned transaction ID (after begin_transaction, equals txn_id).
    next_txn_id: AtomicI64,

    /// Last assigned sequence number (after begin/commit, equals that seq).
    next_sequence: AtomicI64,

    /// Global isolation level (0 = ReadCommitted, 1 = SnapshotIsolation).
    global_isolation_level: AtomicU8,

    /// Per-transaction isolation level overrides.
    isolation_overrides: Mutex<I64Map<u8>>,

    /// Count of active isolation overrides (skip lookup when 0).
    override_count: AtomicUsize,

    /// Count of active transactions (O(1) lookup).
    active_txn_count: AtomicUsize,

    /// Whether new transactions are being accepted.
    accepting: AtomicBool,

    /// Per-transaction status for visibility checks without the lock.
    status: TxnStatusTable,

    /// Every id below this finished; written under the transactions lock.
    base: AtomicI64,

    /// The highest id below `base` the map still holds as aborted, or 0.
    /// Written before `base`, read after it.
    aborted_floor: AtomicI64,

    /// The number of live statement views; written under the transactions lock
    live_views: AtomicUsize,

    /// Commits holding a sequence that are not complete: raised before the
    /// sequence is taken, lowered once the status says how it ended
    commits_in_flight: AtomicUsize,

    /// Moves as a truncate or drop begins and again as it ends; written
    /// under the transactions lock, read by a view checking it still holds
    destruction_epoch: AtomicU64,

    /// Truncates and drops taking rows away now; written under the
    /// transactions lock, read there by a capture and outside it by a wait
    destructions_active: AtomicU32,

    /// The order commits complete in: the points AS OF reads at
    commit_log: CommitLog,

    /// Held by the one versioned commit in flight, or by a statement that
    /// begins or ends a history; taken before the DDL guard
    versioned_turn: parking_lot::FairMutex<()>,

    /// Told when the versioned commit in flight is visible or undone;
    /// waited on with the transactions lock
    stamp_ended: Condvar,

    /// Whether the next versioned commit brings room for more spans: read
    /// outside the transactions lock, so none is allocated under it
    span_chunk_wanted: AtomicBool,

    /// Versioned tables have been published since the last open or restore.
    pub(crate) versioned: AtomicBool,

    /// The engine's DDL guard, kept here for the table handles to reach
    ddl_serial: Arc<parking_lot::ReentrantMutex<()>>,
}

/// The commit log's slots: a test may ask for fewer
fn log_capacity() -> usize {
    #[cfg(feature = "test-failpoints")]
    if let Some(slots) = crate::storage::failpoints::persistence::commit_log_capacity() {
        return slots;
    }
    COMMIT_LOG_CAPACITY
}

impl TransactionRegistry {
    /// Creates a new transaction registry.
    pub fn new() -> Self {
        Self::with_capacity(1024)
    }

    /// Creates a new transaction registry with pre-allocated capacity.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            transactions: Mutex::new(TxnTable::with_capacity(capacity, log_capacity())),
            snapshot_seqs: Mutex::new(I64Map::new()),
            snapshots: Mutex::new(I64Map::new()),
            snapshot_count: AtomicUsize::new(0),
            next_txn_id: AtomicI64::new(0),
            next_sequence: AtomicI64::new(0),
            global_isolation_level: AtomicU8::new(0),
            isolation_overrides: Mutex::new(I64Map::new()),
            override_count: AtomicUsize::new(0),
            active_txn_count: AtomicUsize::new(0),
            accepting: AtomicBool::new(true),
            status: TxnStatusTable::new(),
            base: AtomicI64::new(1),
            aborted_floor: AtomicI64::new(0),
            live_views: AtomicUsize::new(0),
            commits_in_flight: AtomicUsize::new(0),
            destruction_epoch: AtomicU64::new(0),
            destructions_active: AtomicU32::new(0),
            commit_log: CommitLog::new(log_capacity()),
            versioned_turn: parking_lot::FairMutex::new(()),
            stamp_ended: Condvar::new(),
            span_chunk_wanted: AtomicBool::new(true),
            versioned: AtomicBool::new(false),
            ddl_serial: Arc::new(parking_lot::ReentrantMutex::new(())),
        }
    }

    #[inline(always)]
    const fn isolation_to_u8(level: IsolationLevel) -> u8 {
        match level {
            IsolationLevel::ReadCommitted => 0,
            IsolationLevel::SnapshotIsolation => 1,
        }
    }

    #[inline(always)]
    const fn u8_to_isolation(value: u8) -> IsolationLevel {
        match value {
            0 => IsolationLevel::ReadCommitted,
            _ => IsolationLevel::SnapshotIsolation,
        }
    }

    /// Sets the global isolation level.
    pub fn set_global_isolation_level(&self, level: IsolationLevel) {
        self.global_isolation_level
            .store(Self::isolation_to_u8(level), Ordering::Release);
    }

    /// Gets the current global isolation level.
    #[inline(always)]
    pub fn get_global_isolation_level(&self) -> IsolationLevel {
        Self::u8_to_isolation(self.global_isolation_level.load(Ordering::Acquire))
    }

    /// Sets the isolation level for a specific transaction. One turning to
    /// snapshot isolation reads the commits complete now; one already reading
    /// a snapshot keeps it
    pub fn set_transaction_isolation_level(&self, txn_id: i64, level: IsolationLevel) {
        {
            let mut map = self.isolation_overrides.lock();
            let is_new = !map.contains_key(txn_id);
            map.insert(txn_id, Self::isolation_to_u8(level));
            if is_new {
                self.override_count.fetch_add(1, Ordering::Relaxed);
            }
        }
        self.read_at(txn_id, level);
    }

    /// Removes the isolation level override for a transaction: it reads at
    /// the default level from then on
    pub fn remove_transaction_isolation_level(&self, txn_id: i64) {
        if self.override_count.load(Ordering::Relaxed) > 0
            && self.isolation_overrides.lock().remove(txn_id).is_some()
        {
            self.override_count.fetch_sub(1, Ordering::Relaxed);
        }
        self.read_at(txn_id, self.get_global_isolation_level());
    }

    /// Makes active `txn_id` read at `level`: a snapshot it holds stays, one
    /// it takes now reads the commits complete now
    fn read_at(&self, txn_id: i64, level: IsolationLevel) {
        if level != IsolationLevel::SnapshotIsolation {
            if let Some(view) = self.release_snapshot(txn_id) {
                self.remove_view(&mut self.transactions.lock(), view);
            }
            return;
        }
        if self.needs_snapshot_isolation(txn_id) {
            return;
        }
        let cut = {
            let mut txns = self.transactions.lock();
            txns.get(txn_id)
                .is_some_and(|state| state.is_active_or_committing())
                .then(|| self.take_snapshot_cut(&mut txns))
        };
        if let Some(cut) = cut {
            self.hold_snapshot(txn_id, cut);
        }
    }

    /// Gets the isolation level for a specific transaction.
    #[inline(always)]
    pub fn get_isolation_level(&self, txn_id: i64) -> IsolationLevel {
        if self.override_count.load(Ordering::Relaxed) > 0
            && let Some(&level) = self.isolation_overrides.lock().get(txn_id)
        {
            return Self::u8_to_isolation(level);
        }
        self.get_global_isolation_level()
    }

    /// Whether `txn_id` reads a snapshot
    #[inline(always)]
    fn needs_snapshot_isolation(&self, txn_id: i64) -> bool {
        self.snapshot_count.load(Ordering::Acquire) > 0
            && self.snapshots.lock().contains_key(txn_id)
    }

    /// Begins a new transaction.
    pub fn begin_transaction(&self) -> (i64, i64) {
        self.begin_transaction_at(IsolationLevel::ReadCommitted)
    }

    /// Begins a transaction at `level`. A snapshot takes its cut under the
    /// same lock its sequence is taken in, the lock commits take theirs in,
    /// and is registered there, so maintenance keeps what it reads.
    pub fn begin_transaction_at(&self, level: IsolationLevel) -> (i64, i64) {
        if !self.accepting.load(Ordering::Acquire) {
            return (INVALID_TRANSACTION_ID, 0);
        }

        let (txn_id, begin_seq, snapshot) = {
            let mut txns = self.transactions.lock();
            // Taken under the lock, so no id is handed out the map does not hold
            let txn_id = self.next_txn_id.fetch_add(1, Ordering::AcqRel) + 1;
            if txns.is_empty() {
                self.aborted_floor.store(0, Ordering::Release);
                self.base.store(txn_id, Ordering::Release);
            }
            // A snapshot keeps its level whatever the default becomes later
            if level == IsolationLevel::SnapshotIsolation
                || level != self.get_global_isolation_level()
            {
                let mut map = self.isolation_overrides.lock();
                map.insert(txn_id, Self::isolation_to_u8(level));
                self.override_count.fetch_add(1, Ordering::AcqRel);
            }
            let begin_seq = self.next_sequence.fetch_add(1, Ordering::AcqRel) + 1;
            txns.insert(txn_id, TxnState::new_active(begin_seq));
            debug_assert!(txn_id < SLOT_ID_LIMIT && begin_seq < SLOT_ID_LIMIT);
            let base_run = TxnStatusTable::run_of(self.status_kept_from(&txns));
            if self.status.hold(TxnStatusTable::run_of(txn_id), base_run) {
                self.status.set(txn_id, slot_open(txn_id));
            }
            let snapshot = (level == IsolationLevel::SnapshotIsolation)
                .then(|| self.take_snapshot_cut(&mut txns));
            (txn_id, begin_seq, snapshot)
        };
        if let Some(snapshot) = snapshot {
            self.hold_snapshot(txn_id, snapshot);
        }
        self.active_txn_count.fetch_add(1, Ordering::Relaxed);

        (txn_id, begin_seq)
    }

    /// Starts the commit process (two-phase commit). The sequence is taken in
    /// the lock section that marks the transaction committing, so a view
    /// never sees a sequence it does not also see as in flight
    #[inline]
    pub fn start_commit(&self, txn_id: i64) -> i64 {
        let mut txns = self.transactions.lock();
        self.start_commit_in(&mut txns, txn_id)
    }

    /// Takes the data stamp in the same lock section as the commit sequence.
    /// The caller holds the versioned turn: one such commit is in flight at
    /// a time, and a reader finds it in its cut or meets a later stamp
    pub(crate) fn start_versioned_commit(
        &self,
        txn_id: i64,
    ) -> (i64, chrono::DateTime<chrono::Utc>) {
        let spare = (self.span_chunk_wanted.load(Ordering::Relaxed)).then(StampSpans::chunk);
        let mut txns = self.transactions.lock();
        let seq = self.start_commit_in(&mut txns, txn_id);
        let stamp = self.commit_log.next_time(wall_clock());
        // Only a commit the table tracks tells its end
        if txns.committing.last() == Some(&seq) {
            txns.spans.begin(stamp, seq, spare);
            self.span_chunk_wanted.store(false, Ordering::Relaxed);
        }
        (seq, chrono::DateTime::from_timestamp_nanos(stamp))
    }

    /// The stamp of a DDL that starts a history, in the same clock as commits.
    pub(crate) fn take_stamp(&self) -> chrono::DateTime<chrono::Utc> {
        let _txns = self.transactions.lock();
        chrono::DateTime::from_timestamp_nanos(self.commit_log.next_time(wall_clock()))
    }

    #[inline]
    fn start_commit_in(&self, txns: &mut TxnTable, txn_id: i64) -> i64 {
        self.commits_in_flight.fetch_add(1, Ordering::AcqRel);
        let commit_seq = self.next_sequence.fetch_add(1, Ordering::AcqRel) + 1;
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::mvcc::commit_seq_taken();

        if let Some(entry) = txns.get_mut(txn_id) {
            entry.set_committing(commit_seq);
            debug_assert!(commit_seq < SLOT_ID_LIMIT);
            self.status.set(txn_id, -commit_seq);
            txns.committing.push(commit_seq);
        } else {
            self.commits_in_flight.fetch_sub(1, Ordering::AcqRel);
        }

        commit_seq
    }

    /// Completes the commit process (two-phase commit).
    #[inline]
    pub fn complete_commit(&self, txn_id: i64) {
        let snapshot = self.release_snapshot(txn_id);
        let parked = {
            let mut txns = self.transactions.lock();
            if let Some(view) = snapshot {
                self.remove_view(&mut txns, view);
            }
            let seq = txns.get(txn_id).map(|e| e.commit_seq()).unwrap_or(0);
            if seq > 0 {
                txns.uncommitting(seq);
                let completed = self.log_completion(&txns, txn_id, seq);
                if txns.spans.complete(seq, completed) {
                    self.span_chunk_wanted
                        .store(txns.spans.wants_chunk(), Ordering::Relaxed);
                    self.stamp_ended.notify_all();
                }
            }

            // Store commit_seq for snapshot isolation while holding transactions lock
            // This prevents a race where the transaction is removed from txns but not yet
            // in snapshot_seqs, which could cause concurrent readers to incorrectly
            // treat it as an "old committed" transaction (visible).
            if self.global_isolation_level.load(Ordering::Relaxed) == 1
                || self.override_count.load(Ordering::Relaxed) > 0
            {
                self.snapshot_seqs.lock().insert(txn_id, seq);
            }

            txns.remove(txn_id);
            // With no slot to hold it, a view that asks later learns the sequence here
            if !self.status.set(txn_id, seq) && seq > 0 {
                txns.slotless.insert(txn_id, seq);
            }
            if seq > 0 {
                self.commits_in_flight.fetch_sub(1, Ordering::AcqRel);
            }
            self.advance_base(&txns);
            txns.take_parked(txn_id, false)
        };
        self.active_txn_count.fetch_sub(1, Ordering::Relaxed);
        if let Some(parked) = parked {
            self.settle_parked(txn_id, parked, false);
        }
    }

    /// Commits a transaction (single-phase). Its sequence is taken in the
    /// lock section that makes it visible, as `start_commit` does
    pub fn commit_transaction(&self, txn_id: i64) -> i64 {
        let snapshot = self.release_snapshot(txn_id);
        let commit_seq;
        let parked = {
            let mut txns = self.transactions.lock();
            if let Some(view) = snapshot {
                self.remove_view(&mut txns, view);
            }
            self.commits_in_flight.fetch_add(1, Ordering::AcqRel);
            commit_seq = self.next_sequence.fetch_add(1, Ordering::AcqRel) + 1;
            self.log_completion(&txns, txn_id, commit_seq);

            // Store commit_seq for snapshot isolation while holding transactions lock
            if self.global_isolation_level.load(Ordering::Relaxed) == 1
                || self.override_count.load(Ordering::Relaxed) > 0
            {
                self.snapshot_seqs.lock().insert(txn_id, commit_seq);
            }

            txns.remove(txn_id);
            // With no slot to hold it, a view that asks later learns the sequence here
            if !self.status.set(txn_id, commit_seq) {
                txns.slotless.insert(txn_id, commit_seq);
            }
            self.commits_in_flight.fetch_sub(1, Ordering::AcqRel);
            self.advance_base(&txns);
            txns.take_parked(txn_id, false)
        };
        self.active_txn_count.fetch_sub(1, Ordering::Relaxed);
        if let Some(parked) = parked {
            self.settle_parked(txn_id, parked, false);
        }

        commit_seq
    }

    /// Aborts a transaction.
    #[inline]
    pub fn abort_transaction(&self, txn_id: i64) {
        // Replace with aborted marker (don't remove - need to track for visibility)
        // Only decrement counter if transaction was actually active/committing
        //
        // CRITICAL: We must check if the transaction exists before inserting the aborted marker.
        // If it's not in the map, it's already committed (or invalid), and we must NOT
        // resurrect it as an aborted transaction.
        let snapshot = self.release_snapshot(txn_id);
        let (should_decrement, parked) = {
            let mut txns = self.transactions.lock();
            if let Some(view) = snapshot {
                self.remove_view(&mut txns, view);
            }
            let parked = txns.take_parked(txn_id, true);
            let should_decrement = if let Some(state) = txns.get_mut(txn_id) {
                let was_active = state.is_active_or_committing();
                let committing =
                    (state.status() == TxnStatus::Committing).then(|| state.commit_seq());
                *state = TxnState::new_aborted();
                if let Some(seq) = committing {
                    txns.uncommitting(seq);
                    if txns.spans.undone(seq) {
                        self.stamp_ended.notify_all();
                    }
                }
                self.status.set(txn_id, SLOT_ABORTED);
                if committing.is_some() {
                    self.commits_in_flight.fetch_sub(1, Ordering::AcqRel);
                }
                self.advance_base(&txns);
                was_active
            } else {
                false
            };
            (should_decrement, parked)
        };

        if should_decrement {
            self.active_txn_count.fetch_sub(1, Ordering::Relaxed);
        }
        if let Some(parked) = parked {
            self.settle_parked(txn_id, parked, true);
        }
    }

    /// Taken under the lock the transaction's end takes its parked
    /// publications in: an end that comes first refuses the publication,
    /// one that comes after finds its place. It remembers `store`, the id
    /// of the store published to, when the caller gave it
    fn reserve_place(&self, txn_id: i64, store: Option<u64>) -> Option<usize> {
        let mut txns = self.transactions.lock();
        if !txns
            .get(txn_id)
            .is_some_and(|state| state.is_active_or_committing())
        {
            return None;
        }
        let list = txns.parked.entry(txn_id).or_default();
        list.places.push((store, None));
        list.open += 1;
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::publication_place_taken();
        Some(list.places.len() - 1)
    }

    /// Settles the publications a transaction that ended had parked, taken
    /// in the lock section of its end: a rollback takes them back, the
    /// newest first, a commit lets them go
    #[cold]
    fn settle_parked(&self, txn_id: i64, parked: ParkedList, rolled_back: bool) {
        #[cfg(feature = "test-failpoints")]
        if rolled_back {
            crate::storage::failpoints::mvcc::parked_undo();
        }
        for (_, publication) in parked.places.into_iter().rev() {
            let Some(publication) = publication else {
                continue;
            };
            if rolled_back {
                publication.undo();
            } else {
                publication.release();
            }
        }
        if rolled_back {
            self.undone(txn_id);
        }
    }

    /// Ends the mark a rollback of `txn_id` left on the stores it took
    /// publications back from, once its undo is done
    fn undone(&self, txn_id: i64) {
        let mut txns = self.transactions.lock();
        if (txns.parked.get(txn_id)).is_some_and(|list| list.places.is_empty()) {
            txns.parked.remove(txn_id);
        }
    }

    /// Ends a transaction that wrote nothing: no version carries its id, so
    /// it leaves no aborted record behind. The slot closes in the same step
    /// a publication would take; one that published, or one the table does
    /// not cover, is aborted instead
    pub fn forget_transaction(&self, txn_id: i64) {
        if !self.status.leave_open(txn_id, SLOT_ABORTED) {
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::mvcc::forgotten_transaction_kept();
            self.abort_transaction(txn_id);
            return;
        }
        let snapshot = self.release_snapshot(txn_id);
        let (was_active, parked) = {
            let mut txns = self.transactions.lock();
            if let Some(view) = snapshot {
                self.remove_view(&mut txns, view);
            }
            let was_active = txns
                .remove(txn_id)
                .is_some_and(|state| state.is_active_or_committing());
            self.advance_base(&txns);
            // A publication that took its place and was not let in yet
            (was_active, txns.take_parked(txn_id, true))
        };
        if was_active {
            self.active_txn_count.fetch_sub(1, Ordering::Relaxed);
        }
        if let Some(parked) = parked {
            self.settle_parked(txn_id, parked, true);
        }
    }

    /// Makes the next transaction id greater than `txn_id`, without marking
    /// anything committed
    pub fn reserve_txn_ids_through(&self, txn_id: i64) {
        let txns = self.transactions.lock();
        self.next_txn_id.fetch_max(txn_id, Ordering::AcqRel);
        self.rebase(&txns);
    }

    /// Recovers a committed transaction during startup recovery.
    pub fn recover_committed_transaction(&self, txn_id: i64, commit_seq: i64) {
        // Store in snapshot_seqs for visibility checks
        self.snapshot_seqs.lock().insert(txn_id, commit_seq);

        // Update next_txn_id if necessary (next_txn_id = last assigned)
        loop {
            let current = self.next_txn_id.load(Ordering::Acquire);
            if txn_id > current {
                if self
                    .next_txn_id
                    .compare_exchange(current, txn_id, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    break;
                }
            } else {
                break;
            }
        }

        // Update next_sequence if necessary (next_sequence = last assigned)
        loop {
            let current = self.next_sequence.load(Ordering::Acquire);
            if commit_seq > current {
                if self
                    .next_sequence
                    .compare_exchange(current, commit_seq, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    break;
                }
            } else {
                break;
            }
        }
    }

    /// Records an aborted transaction during recovery.
    #[cfg(test)]
    pub fn recover_aborted_transaction(&self, txn_id: i64) {
        {
            let mut txns = self.transactions.lock();
            txns.insert(txn_id, TxnState::new_aborted());
            self.status.set(txn_id, SLOT_ABORTED);
            if txn_id < self.base.load(Ordering::Relaxed) {
                self.aborted_floor.fetch_max(txn_id, Ordering::AcqRel);
            }
        }

        // Update next_txn_id if necessary (next_txn_id = last assigned)
        loop {
            let current = self.next_txn_id.load(Ordering::Acquire);
            if txn_id > current {
                if self
                    .next_txn_id
                    .compare_exchange(current, txn_id, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    break;
                }
            } else {
                break;
            }
        }
    }

    /// Gets the current sequence number.
    pub fn get_current_sequence(&self) -> i64 {
        self.next_sequence.load(Ordering::Acquire)
    }

    /// Gets the current commit sequence number.
    pub fn current_commit_sequence(&self) -> i64 {
        self.next_sequence.load(Ordering::Acquire)
    }

    /// Gets a snapshot-safe commit sequence cutoff.
    ///
    /// Returns the minimum commit_seq among all in-flight (committing)
    /// transactions minus 1, or `current_commit_sequence()` if none are
    /// in-flight. This guarantees all commits with seq ≤ the returned
    /// value have fully completed (versions applied, tombstones applied,
    /// removed from transactions map).
    pub fn safe_snapshot_cutoff(&self) -> i64 {
        let txns = self.transactions.lock();
        Self::completed_through(&txns, self.next_sequence.load(Ordering::Acquire))
    }

    /// Waits at most `timeout`, holding nothing, until every commit at or
    /// below `seq` is complete
    pub(crate) fn wait_complete_through(&self, seq: i64, timeout: std::time::Duration) {
        let deadline = crate::common::time_compat::Instant::now() + timeout;
        while self.safe_snapshot_cutoff() < seq
            && crate::common::time_compat::Instant::now() < deadline
        {
            // Single-threaded: no other commit can end while this one waits
            if cfg!(target_arch = "wasm32") {
                break;
            }
            #[cfg(not(target_arch = "wasm32"))]
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// Every commit at or below the returned sequence is complete. Read under
    /// the lock `start_commit` takes its sequence in, with `current` loaded
    /// under it
    fn completed_through(txns: &TxnTable, current: i64) -> i64 {
        txns.committing.iter().min().map_or(current, |&seq| seq - 1)
    }

    /// Records a completion in the commit log, in the lock section that
    /// makes it visible; `commit_seq` has left the in-flight list
    /// The time, which it gives back, is read here, in that section: read
    /// before it, a reader could see the commit absent at a later time
    fn log_completion(&self, txns: &TxnTable, txn_id: i64, commit_seq: i64) -> i64 {
        let clock = wall_clock();
        let assigned_through = self.next_sequence.load(Ordering::Acquire);
        let completion = Completion {
            txn_id,
            commit_seq,
            completed_through: Self::completed_through(txns, assigned_through),
            assigned_through,
        };
        self.commit_log.append(completion, clock)
    }

    /// Waits for active transactions to complete with timeout.
    pub fn wait_for_active_transactions(&self, timeout: std::time::Duration) -> i32 {
        let deadline = crate::common::time_compat::Instant::now() + timeout;

        loop {
            if crate::common::time_compat::Instant::now() > deadline {
                break;
            }

            let count = self.active_count();
            if count == 0 {
                return 0;
            }

            // Single-threaded: no other transaction can end while this one waits
            if cfg!(target_arch = "wasm32") {
                break;
            }
            #[cfg(not(target_arch = "wasm32"))]
            std::thread::sleep(std::time::Duration::from_millis(10));
        }

        self.active_count() as i32
    }

    /// Stops accepting new transactions.
    pub fn stop_accepting_transactions(&self) {
        self.accepting.store(false, Ordering::Release);
    }

    /// Starts accepting new transactions.
    pub fn start_accepting_transactions(&self) {
        self.accepting.store(true, Ordering::Release);
    }

    /// Checks if the registry is accepting new transactions.
    #[cfg(test)]
    pub fn is_accepting(&self) -> bool {
        self.accepting.load(Ordering::Acquire)
    }

    /// Admits a statement that reads through its view without a transaction
    /// as a transaction begins: None while not accepting, else counted
    /// active until the admission drops
    pub(crate) fn admit_reader(self: &Arc<Self>) -> Option<ReaderAdmission> {
        if !self.accepting.load(Ordering::Acquire) {
            return None;
        }
        self.active_txn_count.fetch_add(1, Ordering::Relaxed);
        Some(ReaderAdmission(Arc::clone(self)))
    }

    /// Counts one more transaction active until the hold drops, accepting
    /// or not: one that left the registry and still undoes its changes
    pub(crate) fn hold_active(self: &Arc<Self>) -> ReaderAdmission {
        self.active_txn_count.fetch_add(1, Ordering::Relaxed);
        ReaderAdmission(Arc::clone(self))
    }

    /// Gets the count of active transactions.
    #[inline]
    pub fn active_count(&self) -> usize {
        self.active_txn_count.load(Ordering::Relaxed)
    }
}

impl Default for TransactionRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests;
