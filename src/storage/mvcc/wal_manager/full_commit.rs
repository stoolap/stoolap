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

use parking_lot::{Condvar, Mutex, MutexGuard};
use std::sync::atomic::{AtomicUsize, Ordering};

use super::{Need, WALManager, WALOperationType};
use crate::core::Result;

#[derive(Default)]
struct State {
    active: bool,
    generation: u64,
}

#[derive(Default)]
pub(super) struct Rounds {
    state: Mutex<State>,
    finished: Condvar,
    /// Changed under `state`, sampled by the leader without nesting locks.
    waiters: AtomicUsize,
}

impl Rounds {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock()
    }

    fn wait<'a>(&'a self, mut state: MutexGuard<'a, State>) -> MutexGuard<'a, State> {
        let generation = state.generation;
        self.waiters
            .store(self.waiters.load(Ordering::Relaxed) + 1, Ordering::Relaxed);
        #[cfg(any(test, feature = "test-failpoints"))]
        {
            drop(state);
            crate::storage::failpoints::persistence::full_wal_waiting();
            crate::storage::failpoints::persistence::wal_sync_starting();
            state = self.lock();
        }
        while generation == state.generation {
            self.finished.wait(&mut state);
        }
        self.waiters
            .store(self.waiters.load(Ordering::Relaxed) - 1, Ordering::Relaxed);
        state
    }

    pub(super) fn has_waiters(&self) -> bool {
        self.waiters.load(Ordering::Relaxed) != 0
    }
}

struct Leader<'a>(&'a Rounds);

impl Drop for Leader<'_> {
    fn drop(&mut self) {
        let mut state = self.0.lock();
        state.active = false;
        state.generation = state.generation.wrapping_add(1);
        let wake = self.0.has_waiters();
        drop(state);
        if wake {
            self.0.finished.notify_all();
        }
    }
}

impl WALManager {
    pub(super) fn finish_full_commit(&self, lsn: u64) -> Result<()> {
        let mut state = self.full_commits.lock();
        loop {
            if lsn <= self.synced_lsn.load(Ordering::Acquire) {
                #[cfg(any(test, feature = "test-failpoints"))]
                {
                    drop(state);
                    crate::storage::failpoints::persistence::wal_sync_starting();
                }
                return Ok(());
            }
            if !state.active {
                state.active = true;
                break;
            }
            state = self.full_commits.wait(state);
        }
        drop(state);
        let _leader = Leader(&self.full_commits);
        #[cfg(any(test, feature = "test-failpoints"))]
        {
            crate::storage::failpoints::persistence::full_wal_leader_flushing();
            crate::storage::failpoints::persistence::wal_sync_starting();
        }
        self.flush_round(lsn, Need::Synced, true, Some(WALOperationType::Commit))
    }
}
