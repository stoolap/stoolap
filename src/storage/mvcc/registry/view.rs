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

//! What a reader sees: statement views, snapshots, commit cuts and the points AS OF reads at.

use std::sync::atomic::{fence, AtomicUsize, Ordering};
use std::sync::Arc;

use smallvec::SmallVec;

use super::spans::SpanAt;
use super::status::TxnStatus;
use super::txns::TxnTable;
use super::TransactionRegistry;
use crate::common::deadline::Deadline;
use crate::common::time_compat::Instant;
use crate::core::{Error, Value};
use crate::storage::mvcc::commit_log::{wall_clock, HistoricalCut, ReadPoint};
use crate::storage::mvcc::txn_gate::TxnGate;

/// What the registry keeps of a live statement view
#[derive(Clone, Copy)]
pub(super) struct LiveView {
    id: u64,
    floor: i64,
    pub(super) base: i64,
}

/// What a snapshot transaction reads: the commits complete when it took its
/// cut, registered as live view `view` until the transaction ends
pub(super) struct SnapshotCut {
    view: u64,
    pub(super) base: i64,
    pub(super) cut: CommitCut,
}

/// The memory of a statement view. Its leases are the [`StatementView`]
/// handles out; one memory is taken again only once no `Arc` of it is left
/// but the caller's, which the last lease keeps until it has unregistered
pub struct ViewState {
    registry: Arc<TransactionRegistry>,
    id: u64,
    /// The sequence the view was taken at
    seq: i64,
    /// Commit sequences at or below `seq` not complete at the start
    pub(super) in_flight: SmallVec<[i64; 4]>,
    /// Every id below this finished before the view was taken
    pub(super) base: i64,
    /// The registry's destruction epoch when the view was taken, and whether
    /// a truncate or drop was taking rows away then
    destructions: u64,
    destroying: bool,
    leases: AtomicUsize,
}

/// A reader without a transaction counted among the active transactions,
/// so what waits for them waits for it too
pub(crate) struct ReaderAdmission(pub(super) Arc<TransactionRegistry>);

impl Drop for ReaderAdmission {
    fn drop(&mut self) {
        self.0.active_txn_count.fetch_sub(1, Ordering::Relaxed);
    }
}

/// One statement's view of the commits: those complete at its start, read
/// through `is_visible_at`. Registered while a handle lives, so maintenance
/// keeps what it reads and the commit metadata it asks about
pub struct StatementView {
    pub(super) state: Arc<ViewState>,
}

impl StatementView {
    /// The sequence the view was taken at
    pub fn seq(&self) -> i64 {
        self.state.seq
    }

    /// Whether a truncate or drop took rows away since the view was taken,
    /// or while it was: what the view reads may be gone
    #[inline]
    pub fn overtaken(&self) -> bool {
        self.state.destroying
            || self
                .state
                .registry
                .destruction_epoch
                .load(Ordering::Acquire)
                != self.state.destructions
    }

    /// Err once the view is overtaken: what was read through it may be gone
    pub fn held(&self) -> crate::core::Result<()> {
        if self.overtaken() {
            return Err(crate::core::Error::ViewOvertaken);
        }
        Ok(())
    }

    /// Every commit at or below this sequence is visible to the view
    pub fn floor(&self) -> i64 {
        self.state
            .in_flight
            .iter()
            .min()
            .map_or(self.state.seq, |&s| s - 1)
    }

    /// Whether a commit that completed with `commit_seq` is visible to the view
    #[inline]
    pub fn sees_commit(&self, commit_seq: i64) -> bool {
        commit_seq <= self.state.seq && !self.state.in_flight.contains(&commit_seq)
    }

    /// The memory under this view, for a later capture to take again once
    /// every handle is gone; it reads nothing through it
    pub(crate) fn spare(&self) -> Arc<ViewState> {
        Arc::clone(&self.state)
    }
}

impl Clone for StatementView {
    fn clone(&self) -> Self {
        self.state.leases.fetch_add(1, Ordering::Relaxed);
        Self {
            state: Arc::clone(&self.state),
        }
    }
}

impl std::fmt::Debug for StatementView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StatementView")
            .field("seq", &self.state.seq)
            .field("in_flight", &self.state.in_flight)
            .field("base", &self.state.base)
            .finish()
    }
}

/// The commits a tombstone counts for: a snapshot's, or those complete when
/// a read without a view began, before it read the hot store and then the
/// volumes, so no row is missing from both layers
#[derive(Clone, Debug)]
pub struct CommitCut {
    /// Every commit at or below this was complete at the cut
    floor: i64,
    seq: i64,
    in_flight: SmallVec<[i64; 4]>,
}

impl CommitCut {
    /// The cut that counts every commit
    pub fn every() -> Self {
        Self::through(i64::MAX)
    }

    /// The cut that counts the commits at or below `seq`, a snapshot's
    pub fn through(seq: i64) -> Self {
        Self {
            floor: seq,
            seq,
            in_flight: SmallVec::new(),
        }
    }

    /// Whether the commit with `commit_seq` was complete at the cut
    #[inline(always)]
    pub fn sees(&self, commit_seq: i64) -> bool {
        commit_seq <= self.floor || self.sees_past_floor(commit_seq)
    }

    /// Whether a read at the cut sees the commit `commit_seq`: one the cut
    /// counts, and one its statement view sees when it has one
    #[inline(always)]
    pub fn shows(&self, commit_seq: i64, view: Option<&StatementView>) -> bool {
        self.sees(commit_seq) && view.is_none_or(|view| view.sees_commit(commit_seq))
    }

    /// [`Self::shows`] to ask of many tombstones: what it reads of the cut
    /// and the view for all but the latest commits is taken once
    #[inline]
    pub fn shows_each<'a>(
        &'a self,
        view: Option<&'a StatementView>,
    ) -> impl Fn(u64) -> bool + Copy + 'a {
        let floor = view.map_or(self.floor, |view| view.floor().min(self.floor));
        move |seq| seq as i64 <= floor || self.shows(seq as i64, view)
    }

    /// Whether every commit at or below `seq` was complete at the cut
    #[inline]
    pub fn sees_through(&self, seq: i64) -> bool {
        seq <= self.floor
    }

    #[cold]
    #[inline(never)]
    fn sees_past_floor(&self, commit_seq: i64) -> bool {
        commit_seq <= self.seq && !self.in_flight.contains(&commit_seq)
    }

    /// Whether every commit that took its sequence before the cut was
    /// complete at it
    pub fn whole(&self) -> bool {
        self.in_flight.is_empty()
    }
}

impl Drop for StatementView {
    fn drop(&mut self) {
        // The last handle unregisters before its Arc goes, so no capture
        // takes this memory again while it is still listed
        if self.state.leases.fetch_sub(1, Ordering::Release) != 1 {
            return;
        }
        fence(Ordering::Acquire);
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::last_view_lease_released();
        let registry = &self.state.registry;
        registry.remove_view(&mut registry.transactions.lock(), self.state.id);
    }
}

/// A change that destroys history, from `begin_history_event` until this
/// drops on any exit: no point taken before it reads what it changed
pub struct HistoryEvent {
    registry: Arc<TransactionRegistry>,
    seq: i64,
}

impl HistoryEvent {
    /// The sequence a point must have completed through to read past it
    pub fn seq(&self) -> i64 {
        self.seq
    }
}

impl Drop for HistoryEvent {
    fn drop(&mut self) {
        let registry = &self.registry;
        let mut txns = registry.transactions.lock();
        txns.uncommitting(self.seq);
        registry.log_completion(&txns, 0, self.seq);
        registry.commits_in_flight.fetch_sub(1, Ordering::AcqRel);
    }
}

/// A truncate or drop taking rows away, from `begin_destruction` until this
/// drops on any exit: a view taken inside it, or before it, is overtaken
pub struct ViewDestruction {
    registry: Arc<TransactionRegistry>,
}

impl Drop for ViewDestruction {
    fn drop(&mut self) {
        let _txns = self.registry.transactions.lock();
        self.registry
            .destructions_active
            .fetch_sub(1, Ordering::Release);
        self.registry
            .destruction_epoch
            .fetch_add(1, Ordering::Release);
    }
}

impl TransactionRegistry {
    /// The commits `txn_id` reads as a snapshot, None when it reads committed
    pub fn snapshot_cut(&self, txn_id: i64) -> Option<CommitCut> {
        if self.snapshot_count.load(Ordering::Acquire) == 0 {
            return None;
        }
        self.snapshots
            .lock()
            .get(txn_id)
            .map(|snapshot| snapshot.cut.clone())
    }

    /// A snapshot of the commits complete now, registered as a live view so
    /// maintenance keeps what it reads; called under the transactions lock
    pub(super) fn take_snapshot_cut(&self, txns: &mut TxnTable) -> SnapshotCut {
        let base = self.base.load(Ordering::Acquire);
        let seq = self.next_sequence.load(Ordering::Acquire);
        let floor = Self::completed_through(txns, seq);
        let view = self.add_view(txns, floor, base);
        SnapshotCut {
            view,
            base,
            cut: CommitCut {
                floor,
                seq,
                in_flight: txns.committing.iter().copied().collect(),
            },
        }
    }

    /// Makes `cut` the snapshot `txn_id` reads, outside the transactions lock
    pub(super) fn hold_snapshot(&self, txn_id: i64, cut: SnapshotCut) {
        self.snapshots.lock().insert(txn_id, cut);
        self.snapshot_count.fetch_add(1, Ordering::AcqRel);
    }

    /// Takes `txn_id`'s snapshot out, before the transactions lock: the view
    /// the caller removes under it
    pub(super) fn release_snapshot(&self, txn_id: i64) -> Option<u64> {
        if self.snapshot_count.load(Ordering::Acquire) == 0 {
            return None;
        }
        let snapshot = self.snapshots.lock().remove(txn_id)?;
        self.snapshot_count.fetch_sub(1, Ordering::AcqRel);
        Some(snapshot.view)
    }

    /// Registers a live view with `floor` and `base`, under the transactions lock
    fn add_view(&self, txns: &mut TxnTable, floor: i64, base: i64) -> u64 {
        let id = txns.next_view_id;
        txns.next_view_id += 1;
        txns.views.push(LiveView { id, floor, base });
        self.live_views.fetch_add(1, Ordering::Release);
        id
    }

    /// Takes view `id` off the live views, under the transactions lock
    pub(super) fn remove_view(&self, txns: &mut TxnTable, id: u64) {
        if let Some(position) = txns.views.iter().position(|view| view.id == id) {
            txns.views.swap_remove(position);
            self.live_views.fetch_sub(1, Ordering::Release);
        }
    }

    /// The lowest id whose status slot must stay: the base, or a live view's
    /// base below it, since a view may ask about any id at or above its own
    pub(super) fn status_kept_from(&self, txns: &TxnTable) -> i64 {
        let base = self.base.load(Ordering::Relaxed);
        txns.oldest_view_base()
            .map_or(base, |view_base| view_base.min(base))
    }

    /// Readies the commit log outside every lock, before a commit that
    /// writes takes its sequence
    pub fn prepare_commit_log(&self) {
        self.commit_log.prepare();
    }

    /// A statement's bounds for the points it reads AS OF, taken once at
    /// its start
    pub fn historical_cut(&self) -> HistoricalCut {
        let txns = self.transactions.lock();
        let completed = Self::completed_through(&txns, self.next_sequence.load(Ordering::Acquire));
        (self.commit_log).cut(wall_clock(), completed, txns.spans.in_flight())
    }

    /// Waits until the versioned commit stamped `stamp` is visible or
    /// undone; an error to retry where that commit may wait for this thread
    pub(crate) fn wait_for_stamp(&self, stamp: i64, deadline: Deadline) -> crate::core::Result<()> {
        let mut txns = self.transactions.lock();
        if txns.spans.in_flight() != Some(stamp) {
            return Ok(());
        }
        if let Some(inside) = self.may_hold_a_commit_up() {
            return Err(Error::CommitInFlight { inside });
        }
        #[cfg(feature = "test-failpoints")]
        parking_lot::MutexGuard::unlocked(
            &mut txns,
            crate::storage::failpoints::mvcc::stamp_waited_for,
        );
        while txns.spans.in_flight() == Some(stamp) {
            deadline.check()?;
            match deadline.instant() {
                None => self.stamp_ended.wait(&mut txns),
                Some(at) => {
                    let left = at.saturating_duration_since(Instant::now());
                    // wasm32, where it panics, was refused above
                    #[allow(clippy::disallowed_methods)]
                    self.stamp_ended.wait_for(&mut txns, left);
                }
            }
        }
        Ok(())
    }

    /// What this thread runs inside that a commit past its stamp may wait
    /// for: the DDL guard an index build holds, a write through a handle, a
    /// statement's locks that a function or a closure it calls runs under,
    /// or the thread pool. None for a statement run on its own
    fn may_hold_a_commit_up(&self) -> Option<&'static str> {
        if self.ddl_serial.is_owned_by_current_thread() {
            return Some("a DDL statement");
        }
        if TxnGate::admits_here() {
            return Some("a write");
        }
        if crate::storage::held::holds_lock() {
            return Some("another statement");
        }
        // A worker sees no lock of the thread that waits for it, and a
        // commit may want the pool that waiting workers would fill
        #[cfg(feature = "parallel")]
        if rayon::current_thread_index().is_some() {
            return Some("the thread pool");
        }
        // One thread runs both: the commit cannot go on
        cfg!(target_arch = "wasm32").then_some("the only thread")
    }

    /// An error when a statement that reads system-versioned tables and
    /// others at `time`, at most its cut's now, has no single answer: a
    /// commit stamped at or before `time` completed after it, or had not at
    /// `cut`. It asks of no table which ones the commit wrote: a reader of
    /// two commits may see the later one alone just the same
    pub(crate) fn check_mixed_time(
        &self,
        time: i64,
        cut: &HistoricalCut,
    ) -> crate::core::Result<()> {
        // As a TIMESTAMP is written, to be read AS OF
        let at = |nanos| Value::Timestamp(chrono::DateTime::from_timestamp_nanos(nanos));
        let inside = |stamp: i64, end: String| {
            Err(Error::invalid_argument(format!(
                "read at or before {}, or {end}: AS OF TIMESTAMP {} falls inside a commit to a \
                 system-versioned table, where a statement that also reads a table without \
                 system versioning has no single answer; either bound may be out of reach",
                at(stamp - 1),
                at(time),
            )))
        };
        if let Some(stamp) = cut.stamp_in_flight_at(time) {
            return inside(
                stamp,
                "once that commit, still completing, is done".to_string(),
            );
        }
        // A commit that began after the cut has a stamp above `time`
        let span = self.transactions.lock().spans.at(time);
        match span {
            SpanAt::Outside => Ok(()),
            SpanAt::Inside { stamp, completed } => {
                inside(stamp, format!("at or after {}", at(completed)))
            }
            SpanAt::Forgotten => Err(self.commit_log.out_of_reach()),
        }
    }

    /// Lets go of the spans of versioned commits before now: a RESTORE
    /// replaced the rows they wrote
    pub(crate) fn forget_stamp_spans(&self) {
        let mut txns = self.transactions.lock();
        txns.spans.forget(self.commit_log.latest_time());
        self.span_chunk_wanted.store(true, Ordering::Relaxed);
    }

    /// The point AS OF TIMESTAMP `time` (nanoseconds) reads under `cut`
    pub fn point_at_time(&self, time: i64, cut: HistoricalCut) -> crate::core::Result<ReadPoint> {
        self.commit_log.point_at_time(time, cut)
    }

    /// The point right after transaction `txn_id` completed its commit
    pub fn point_of_transaction(
        &self,
        txn_id: i64,
        cut: HistoricalCut,
    ) -> crate::core::Result<ReadPoint> {
        // History events log as transaction 0; no transaction has an id below 1
        if txn_id > 0
            && let Some(point) = self.commit_log.point_of_transaction(txn_id, cut)?
        {
            return Ok(point);
        }
        let why = match self.transactions.lock().get(txn_id).map(|e| e.status()) {
            Some(TxnStatus::Aborted) => "was rolled back",
            Some(_) => "has not committed",
            None => "has no committed write in the history the database keeps",
        };
        Err(Error::invalid_argument(format!(
            "AS OF TRANSACTION {txn_id}: the transaction {why}"
        )))
    }

    /// Opens history at a recovered state: every sequence at or below
    /// `seq` is part of it. Called before the first commit
    pub fn open_history_at(&self, seq: i64) {
        loop {
            let current = self.next_sequence.load(Ordering::Acquire);
            if current >= seq
                || self
                    .next_sequence
                    .compare_exchange(current, seq, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            {
                break;
            }
        }
        let open = self.next_sequence.load(Ordering::Acquire);
        self.commit_log.open_at(open, wall_clock());
    }

    /// Moves the opened history up to `stamp`, the largest commit stamp the
    /// recovered rows hold: a clock set back since then gives no later
    /// commit a time at or below it, and AS OF reads no time before it
    pub(crate) fn resume_history_at(&self, stamp: i64) {
        let _txns = self.transactions.lock();
        self.commit_log.resume_at(stamp);
    }

    /// Refuses a turn waiter inside a callback whose locks the holder may
    /// need, and on a pool worker, which sees no lock of the thread that
    /// waits for it
    pub(crate) fn check_versioned_turn(&self, statement: &str) -> crate::core::Result<()> {
        let inside = if self.ddl_serial.is_owned_by_current_thread() {
            "a DDL statement"
        } else if crate::storage::held::holds_lock() {
            "a statement holding storage locks"
        } else {
            #[cfg(feature = "parallel")]
            if rayon::current_thread_index().is_some() {
                return Err(Error::NotSupported(format!(
                    "{statement} on a worker of a thread pool; run it outside the thread pool"
                )));
            }
            return Ok(());
        };
        Err(Error::NotSupported(format!(
            "{statement} inside a function called by {inside}; run it outside the function"
        )))
    }

    /// Waits for the turn of versioned commits and of the statements that
    /// begin, end or change a history, first come first served
    pub(crate) fn versioned_turn(&self) -> parking_lot::FairMutexGuard<'_, ()> {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::versioned_turn_next();
        self.versioned_turn.lock()
    }

    /// The guard a DDL statement of the engine holds
    pub(crate) fn ddl_serial(&self) -> &Arc<parking_lot::ReentrantMutex<()>> {
        &self.ddl_serial
    }

    /// Takes a sequence for a change that destroys history, in flight
    /// until the returned guard drops on any exit, which completes it. It
    /// never allocates the log: before the first commit its completion
    /// moves the open point
    pub fn begin_history_event(self: &Arc<Self>) -> HistoryEvent {
        let mut txns = self.transactions.lock();
        self.commits_in_flight.fetch_add(1, Ordering::AcqRel);
        let seq = self.next_sequence.fetch_add(1, Ordering::AcqRel) + 1;
        txns.committing.push(seq);
        HistoryEvent {
            registry: Arc::clone(self),
            seq,
        }
    }

    /// The commits complete now. With none in flight, every sequence taken
    /// so far is complete and no lock is taken: a commit raises the count
    /// before it takes its sequence and lowers it once its status is set
    #[inline]
    pub fn commit_cut(&self) -> CommitCut {
        let seq = self.next_sequence.load(Ordering::Acquire);
        if self.commits_in_flight.load(Ordering::Acquire) == 0 {
            return CommitCut {
                floor: seq,
                seq,
                in_flight: SmallVec::new(),
            };
        }
        self.commit_cut_locked()
    }

    #[cold]
    #[inline(never)]
    fn commit_cut_locked(&self) -> CommitCut {
        let txns = self.transactions.lock();
        let seq = self.next_sequence.load(Ordering::Acquire);
        CommitCut {
            floor: Self::completed_through(&txns, seq),
            seq,
            in_flight: txns.committing.iter().copied().collect(),
        }
    }

    /// Takes a statement view: the commits complete now, plus the reader's
    /// own writes, and nothing that completes later. Registered under the
    /// lock commits take their sequence in, so maintenance and the status
    /// table keep what it reads until it drops
    pub fn capture_view(self: &Arc<Self>) -> StatementView {
        self.capture_view_reusing(None)
    }

    /// Whether a truncate or drop is taking rows away now: a view taken while
    /// one is would be overtaken from the start
    pub fn destruction_running(&self) -> bool {
        self.destructions_active.load(Ordering::Acquire) > 0
    }

    /// Marks a truncate or drop taking rows away until the guard drops. Taken
    /// before the rows go, under the lock views are taken in
    pub fn begin_destruction(self: &Arc<Self>) -> ViewDestruction {
        let txns = self.transactions.lock();
        self.destructions_active.fetch_add(1, Ordering::Release);
        self.destruction_epoch.fetch_add(1, Ordering::Release);
        drop(txns);
        ViewDestruction {
            registry: Arc::clone(self),
        }
    }

    /// [`Self::capture_view`] into the memory `spare` when it is this
    /// registry's and no other `Arc` of it is left, else into new memory.
    /// The capture and its registration are the same either way
    pub fn capture_view_reusing(self: &Arc<Self>, spare: Option<Arc<ViewState>>) -> StatementView {
        let mut spare = spare.filter(|state| Arc::ptr_eq(&state.registry, self));
        let mut txns = self.transactions.lock();
        let base = self.base.load(Ordering::Acquire);
        let seq = self.next_sequence.load(Ordering::Acquire);
        // Both move only under this lock, so the view orders with each truncate or drop
        let destructions = self.destruction_epoch.load(Ordering::Acquire);
        let destroying = self.destructions_active.load(Ordering::Acquire) > 0;
        let floor = Self::completed_through(&txns, seq);
        let id = self.add_view(&mut txns, floor, base);
        let fresh = match spare.as_mut().and_then(Arc::get_mut) {
            Some(state) => {
                state.id = id;
                state.seq = seq;
                state.base = base;
                state.destructions = destructions;
                state.destroying = destroying;
                state.in_flight.clear();
                state.in_flight.extend(txns.committing.iter().copied());
                *state.leases.get_mut() = 1;
                None
            }
            None => Some(txns.committing.iter().copied().collect()),
        };
        drop(txns);
        let state = match (spare, fresh) {
            (Some(state), None) => state,
            (_, in_flight) => Arc::new(ViewState {
                registry: Arc::clone(self),
                id,
                seq,
                in_flight: in_flight.unwrap_or_default(),
                base,
                destructions,
                destroying,
                leases: AtomicUsize::new(1),
            }),
        };
        StatementView { state }
    }

    /// The sequence maintenance may act below: a commit with a lower sequence
    /// is complete and visible to every snapshot and every live view.
    /// Removals act only on what they classified before reading it
    pub fn maintenance_limit(&self) -> i64 {
        let txns = self.transactions.lock();
        let completed = Self::completed_through(&txns, self.next_sequence.load(Ordering::Acquire));
        let views = txns.views.iter().map(|view| view.floor).min();
        drop(txns);
        views.map_or(completed, |floor| floor.min(completed)) + 1
    }

    /// Every commit at or below the returned sequence is seen by every open
    /// snapshot and live view, a snapshot being one; None with none. It says
    /// nothing about commits still in flight: a caller classifies by state first
    pub fn min_reader_seq(&self) -> Option<i64> {
        let txns = self.transactions.lock();
        txns.views.iter().map(|view| view.floor).min()
    }
}
