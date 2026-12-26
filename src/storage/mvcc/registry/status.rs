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

//! A transaction's state in the map, and the status table visibility checks read without a lock.

use std::sync::atomic::{fence, AtomicI64, AtomicU32, Ordering};
use std::sync::OnceLock;

/// Sentinel value for aborted transactions (negative begin_seq).
const ABORTED_SENTINEL: i64 = -1;

/// Transaction status.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum TxnStatus {
    /// Transaction is in progress
    Active = 0,
    /// Two-phase commit in progress
    Committing = 1,
    /// Transaction was aborted
    Aborted = 2,
}

/// Packed transaction state (16 bytes).
///
/// - For Active/Committing: begin_seq > 0, state_seq encodes status + commit_seq
/// - For Aborted: begin_seq = ABORTED_SENTINEL (-1)
#[derive(Clone, Copy, Debug)]
pub struct TxnState {
    /// Sequence when transaction began (negative = aborted sentinel)
    begin_seq: i64,
    /// Packed: lower 62 bits = commit_seq, upper 2 bits = status
    state_seq: i64,
}

const STATUS_SHIFT: u32 = 62;
const SEQ_MASK: i64 = (1i64 << STATUS_SHIFT) - 1;

impl TxnState {
    /// Creates a new active transaction state.
    #[inline]
    pub(super) const fn new_active(begin_seq: i64) -> Self {
        Self {
            begin_seq,
            state_seq: 0, // Active=0, commit_seq=0
        }
    }

    /// Creates an aborted transaction marker.
    #[inline]
    pub(super) const fn new_aborted() -> Self {
        Self {
            begin_seq: ABORTED_SENTINEL,
            state_seq: (TxnStatus::Aborted as i64) << STATUS_SHIFT,
        }
    }

    /// Returns true if this is an aborted transaction.
    #[inline(always)]
    pub const fn is_aborted(&self) -> bool {
        self.begin_seq == ABORTED_SENTINEL
    }

    /// Returns the begin sequence (0 if aborted).
    #[inline(always)]
    pub const fn begin_seq(&self) -> i64 {
        if self.begin_seq == ABORTED_SENTINEL {
            0
        } else {
            self.begin_seq
        }
    }

    /// Returns the transaction status.
    #[inline(always)]
    pub const fn status(&self) -> TxnStatus {
        if self.begin_seq == ABORTED_SENTINEL {
            return TxnStatus::Aborted;
        }
        match (self.state_seq >> STATUS_SHIFT) as u8 {
            0 => TxnStatus::Active,
            1 => TxnStatus::Committing,
            _ => TxnStatus::Aborted,
        }
    }

    /// Returns true if Active or Committing (not aborted).
    #[inline(always)]
    pub const fn is_active_or_committing(&self) -> bool {
        self.begin_seq != ABORTED_SENTINEL
    }

    /// Sets status to Committing with given commit_seq.
    #[inline(always)]
    pub(super) fn set_committing(&mut self, commit_seq: i64) {
        self.state_seq = commit_seq | (1i64 << STATUS_SHIFT);
    }

    /// Returns the commit sequence (0 if not committing).
    #[inline(always)]
    pub const fn commit_seq(&self) -> i64 {
        self.state_seq & SEQ_MASK
    }
}

/// Transaction ids per segment of the status table (128 KiB of slots)
const STATUS_SEGMENT_SHIFT: u32 = 14;
pub(super) const STATUS_SEGMENT_LEN: usize = 1 << STATUS_SEGMENT_SHIFT;
/// Segments the table holds at once: a window of about four million ids
pub(super) const STATUS_SEGMENTS: usize = 256;

/// A slot no transaction begun in this process wrote: the map decides
pub(super) const SLOT_UNKNOWN: i64 = 0;
/// A slot whose transaction aborted
pub(super) const SLOT_ABORTED: i64 = i64::MIN;
/// Ids and commit sequences stay below this, so the states below are disjoint
pub(super) const SLOT_ID_LIMIT: i64 = 1 << 60;

/// The slot of active `txn_id`: carries the id, so a compare-and-swap never
/// matches another transaction that reuses the slot
#[inline(always)]
pub(super) const fn slot_open(txn_id: i64) -> i64 {
    -(2 * SLOT_ID_LIMIT + txn_id)
}

/// The slot of active `txn_id` once it put versions in a shared store
#[inline(always)]
pub(super) const fn slot_published(txn_id: i64) -> i64 {
    -(3 * SLOT_ID_LIMIT + txn_id)
}

/// Whether `slot` is a committing one, the negated commit sequence
#[inline(always)]
pub(super) const fn slot_committing(slot: i64) -> bool {
    slot < 0 && slot > -SLOT_ID_LIMIT
}

/// The status of one run of transaction ids: a positive slot is the commit
/// sequence, a committing one its negation
struct StatusSegment {
    /// The run held, or -1 while the segment is being reused
    run: AtomicI64,
    slots: Box<[AtomicI64]>,
}

impl StatusSegment {
    fn new() -> Self {
        Self {
            run: AtomicI64::new(-1),
            slots: (0..STATUS_SEGMENT_LEN)
                .map(|_| AtomicI64::new(SLOT_UNKNOWN))
                .collect(),
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Map lookups and records visited by base advances on this thread
    pub(super) static BASE_WORK: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Transaction status read without a lock. Segments are created on demand,
/// never freed, and reused once their run is below the base; a reader checks
/// the run before and after its read. Writers hold the transactions lock.
pub(super) struct TxnStatusTable {
    /// Pool position + 1 of the segment holding run r, at r % STATUS_SEGMENTS
    pub(super) directory: Box<[AtomicU32]>,
    pool: Box<[OnceLock<StatusSegment>]>,
}

impl TxnStatusTable {
    pub(super) fn new() -> Self {
        Self {
            directory: (0..STATUS_SEGMENTS).map(|_| AtomicU32::new(0)).collect(),
            pool: (0..STATUS_SEGMENTS).map(|_| OnceLock::new()).collect(),
        }
    }

    #[inline(always)]
    pub(super) fn run_of(txn_id: i64) -> i64 {
        txn_id >> STATUS_SEGMENT_SHIFT
    }

    #[inline(always)]
    fn segment_at(&self, run: i64, order: Ordering) -> Option<&StatusSegment> {
        let position = self.directory[run as usize % STATUS_SEGMENTS].load(order);
        self.pool.get((position as usize).checked_sub(1)?)?.get()
    }

    /// The slot of a positive `txn_id`, or None when no segment holds its run
    #[inline(always)]
    pub(super) fn get(&self, txn_id: i64) -> Option<i64> {
        let run = Self::run_of(txn_id);
        let segment = self.segment_at(run, Ordering::Acquire)?;
        if segment.run.load(Ordering::Acquire) != run {
            return None;
        }
        // Acquire keeps the second run read after this one, and pairs with
        // the release fence a reuse puts before clearing the slots
        let slot =
            segment.slots[txn_id as usize & (STATUS_SEGMENT_LEN - 1)].load(Ordering::Acquire);
        (segment.run.load(Ordering::Relaxed) == run).then_some(slot)
    }

    /// Stores `slot` for `txn_id` when a segment holds its run; false when none does
    pub(super) fn set(&self, txn_id: i64, slot: i64) -> bool {
        let run = Self::run_of(txn_id);
        if let Some(segment) = self.segment_at(run, Ordering::Relaxed)
            && segment.run.load(Ordering::Relaxed) == run
        {
            segment.slots[txn_id as usize & (STATUS_SEGMENT_LEN - 1)]
                .store(slot, Ordering::Release);
            return true;
        }
        false
    }

    /// Moves the open slot of `txn_id` to `to` in one step; false when it is
    /// not open or no segment holds it. The segment may be reused between the
    /// run check and the swap; the expected value names `txn_id`, so the swap
    /// then fails instead of changing the transaction that took the slot
    pub(super) fn leave_open(&self, txn_id: i64, to: i64) -> bool {
        let run = Self::run_of(txn_id);
        self.segment_at(run, Ordering::Acquire)
            .filter(|segment| segment.run.load(Ordering::Acquire) == run)
            .is_some_and(|segment| {
                #[cfg(feature = "test-failpoints")]
                crate::storage::failpoints::mvcc::status_run_checked();
                segment.slots[txn_id as usize & (STATUS_SEGMENT_LEN - 1)]
                    .compare_exchange(slot_open(txn_id), to, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            })
    }

    /// Gives `run` a segment, reusing one whose run is below `base_run`.
    /// False when another run still in use holds its directory entry or no
    /// segment is free; its ids are then decided by the map.
    pub(super) fn hold(&self, run: i64, base_run: i64) -> bool {
        let index = run as usize % STATUS_SEGMENTS;
        if let Some(segment) = self.segment_at(run, Ordering::Relaxed) {
            let held = segment.run.load(Ordering::Relaxed);
            if held == run {
                return true;
            }
            if held >= base_run {
                return false;
            }
        }
        let reusable = |p: &usize| {
            self.pool[*p]
                .get()
                .is_some_and(|s| s.run.load(Ordering::Relaxed) < base_run)
        };
        let Some(position) = (0..STATUS_SEGMENTS)
            .find(reusable)
            .or_else(|| (0..STATUS_SEGMENTS).find(|p| self.pool[*p].get().is_none()))
        else {
            return false;
        };
        let segment = self.pool[position].get_or_init(StatusSegment::new);
        let old_run = segment.run.load(Ordering::Relaxed);
        if old_run >= 0 {
            let _ = self.directory[old_run as usize % STATUS_SEGMENTS].compare_exchange(
                position as u32 + 1,
                0,
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
        }
        segment.run.store(-1, Ordering::Relaxed);
        fence(Ordering::Release);
        for slot in segment.slots.iter() {
            slot.store(SLOT_UNKNOWN, Ordering::Relaxed);
        }
        segment.run.store(run, Ordering::Release);
        self.directory[index].store(position as u32 + 1, Ordering::Release);
        true
    }
}
