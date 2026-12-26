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

//! Moving the base past finished transactions, and dropping the records no reader asks for.

use std::sync::atomic::Ordering;

use super::status::TxnState;
#[cfg(test)]
use super::status::BASE_WORK;
use super::TransactionRegistry;
use crate::common::I64Map;

impl TransactionRegistry {
    /// Moves the base past every finished id from the current one, noting
    /// aborted ones the map keeps. Called under the transactions lock; the
    /// work is the smaller of the ids passed and the records the map holds.
    pub(super) fn advance_base(&self, txns: &I64Map<TxnState>) {
        let next = self.next_txn_id.load(Ordering::Acquire);
        let mut base = self.base.load(Ordering::Relaxed);
        let mut floor = self.aborted_floor.load(Ordering::Relaxed);
        if txns
            .get(base)
            .is_some_and(|state| state.is_active_or_committing())
        {
            return;
        }
        if next.saturating_sub(base) > txns.len() as i64 {
            let open = txns
                .iter()
                .filter(|(id, s)| *id >= base && s.is_active_or_committing())
                .map(|(id, _)| id)
                .min()
                .unwrap_or(next + 1);
            let aborted = txns
                .iter()
                .filter(|(id, s)| *id >= base && *id < open && s.is_aborted())
                .map(|(id, _)| id)
                .max();
            #[cfg(test)]
            BASE_WORK.with(|work| work.set(work.get() + 2 * txns.len()));
            floor = floor.max(aborted.unwrap_or(0));
            base = open;
        } else {
            while base <= next {
                #[cfg(test)]
                BASE_WORK.with(|work| work.set(work.get() + 1));
                match txns.get(base) {
                    Some(state) if state.is_active_or_committing() => break,
                    Some(_) => floor = base,
                    None => {}
                }
                base += 1;
            }
        }
        self.aborted_floor.store(floor, Ordering::Release);
        self.base.store(base, Ordering::Release);
    }

    /// Recomputes the base and the aborted floor from the whole map, for
    /// after recovery and GC. Called under the transactions lock.
    pub(super) fn rebase(&self, txns: &I64Map<TxnState>) {
        let next = self.next_txn_id.load(Ordering::Acquire);
        let base = txns
            .iter()
            .filter(|(_, s)| s.is_active_or_committing())
            .map(|(id, _)| id)
            .min()
            .unwrap_or(next + 1)
            .max(self.base.load(Ordering::Relaxed));
        let floor = txns
            .iter()
            .filter(|(id, s)| s.is_aborted() && *id < base)
            .map(|(id, _)| id)
            .max()
            .unwrap_or(0);
        self.aborted_floor.store(floor, Ordering::Release);
        self.base.store(base, Ordering::Release);
    }

    /// Runs garbage collection.
    ///
    /// Removes:
    /// - Old aborted entries (txn_id < min_active_txn_id - buffer)
    /// - Old snapshot_seqs entries (commit_seq < min_active_begin_seq)
    /// - Isolation overrides for completed transactions
    pub fn run_gc(&self) -> usize {
        let mut removed = 0;

        // Step 1: Collect override keys FIRST if any exist (O(Overrides))
        // This avoids building O(ActiveTxns) set just to filter O(Overrides) entries
        let override_keys: Vec<i64> = if self.override_count.load(Ordering::Relaxed) > 0 {
            self.isolation_overrides.lock().keys().collect()
        } else {
            Vec::new()
        };

        // Step 2: Single lock on transactions to:
        // - Calculate min values
        // - Remove old aborted entries, slotless records and snapshot_seqs,
        //   so no view registers between a bound and the removal it allows
        // - Check which override keys are no longer active
        let invalid_overrides = {
            let mut txns = self.transactions.lock();
            let mut min_begin = i64::MAX;
            let mut min_id = i64::MAX;

            for (id, state) in txns.iter() {
                if state.is_active_or_committing() {
                    min_begin = min_begin.min(state.begin_seq());
                    min_id = min_id.min(id);
                }
            }

            if min_id == i64::MAX {
                min_id = self.next_txn_id.load(Ordering::Acquire);
            }

            // GC aborted entries while holding lock, keeping any a live view may ask about
            let view_base = txns.oldest_view_base().unwrap_or(i64::MAX);
            let aborted_cutoff = min_id.saturating_sub(10000).min(view_base);
            if aborted_cutoff > 0 {
                let len_before = txns.len();
                txns.retain(|id, state| !state.is_aborted() || id >= aborted_cutoff);
                removed += len_before - txns.len();
            }
            self.rebase(&txns);

            // A slotless record goes once its id is below the base and below every view's
            let slotless_cutoff = self.base.load(Ordering::Relaxed).min(view_base);
            let len_before = txns.slotless.len();
            txns.slotless.retain(|id, _| id >= slotless_cutoff);
            removed += len_before - txns.slotless.len();

            {
                let mut seqs = self.snapshot_seqs.lock();
                let len_before = seqs.len();
                seqs.retain(|_, &mut commit_seq| commit_seq >= min_begin);
                removed += len_before - seqs.len();
            }

            // Check which override keys are no longer active (O(Overrides) lookups)
            let invalid: Vec<i64> = override_keys
                .iter()
                .filter(|&&txn_id| {
                    // Invalid if not in transactions map (committed/unknown)
                    // or if aborted
                    match txns.get(txn_id) {
                        None => true, // Not active = committed or never existed
                        Some(state) => state.is_aborted(),
                    }
                })
                .copied()
                .collect();

            invalid
        };

        // Step 3: Remove invalid isolation overrides (O(InvalidOverrides))
        if !invalid_overrides.is_empty() {
            let mut overrides = self.isolation_overrides.lock();
            let mut actual_removals = 0usize;
            for txn_id in &invalid_overrides {
                if overrides.remove(*txn_id).is_some() {
                    removed += 1;
                    actual_removals += 1;
                }
            }
            if actual_removals > 0 {
                self.override_count
                    .fetch_sub(actual_removals, Ordering::Relaxed);
            }
        }

        removed
    }

    /// Cleans up old transactions (legacy API).
    pub fn cleanup_old_transactions(&self, _max_age: std::time::Duration) -> i32 {
        self.run_gc() as i32
    }
}
