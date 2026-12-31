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

//! The locks this thread holds while it calls out: a filter's function or a
//! caller's closure may run a statement of its own, and one that waits for
//! a commit asks here first, as that commit may want the lock.

use std::cell::Cell;
use std::marker::PhantomData;

thread_local! {
    /// The locks in the low half, the seal fences above them, then `KEEPS`
    static HELD: Cell<u64> = const { Cell::new(0) };
}

/// One seal fence in `HELD`
const FENCE: u64 = 1 << 32;

/// Set in `HELD` while something is kept for the end of the outermost fence
const KEEPS: u64 = 1 << 63;

/// Counts the read side of a table's seal fence this thread took
#[inline(always)]
pub(crate) fn enter_fence() {
    HELD.with(|held| held.set(held.get() + FENCE));
}

/// Counts a seal fence this thread let go; true when it was the outermost
/// and something was kept for its end, which is then the caller's to let go
#[inline(always)]
pub(crate) fn leave_fence() -> bool {
    let left = HELD.with(|held| {
        let left = held.get() - FENCE;
        held.set(left);
        left
    });
    left >= KEEPS && kept_until_now()
}

/// Whether no fence is left, clearing `KEEPS` if so
#[cold]
#[inline(never)]
fn kept_until_now() -> bool {
    HELD.with(|held| {
        let left = held.get() & !KEEPS;
        let ended = left < FENCE;
        if ended {
            held.set(left);
        }
        ended
    })
}

/// Whether this thread holds the read side of a table's seal fence
#[inline(always)]
pub(crate) fn under_fence() -> bool {
    HELD.with(Cell::get) >= FENCE
}

/// Makes the end of the outermost fence tell that something is kept for it
pub(crate) fn keep_for_fence_end() {
    debug_assert!(under_fence());
    HELD.with(|held| held.set(held.get() | KEEPS));
}

/// Counted for as long as it lives: a store's or an index's lock held across
/// a callback
pub(crate) struct HeldLock {
    /// Let go on the thread that took it
    on_this_thread: PhantomData<*const ()>,
}

impl HeldLock {
    #[inline(always)]
    pub(crate) fn enter() -> Self {
        HELD.with(|held| held.set(held.get() + 1));
        Self {
            on_this_thread: PhantomData,
        }
    }
}

impl Drop for HeldLock {
    #[inline(always)]
    fn drop(&mut self) {
        HELD.with(|held| held.set(held.get() - 1));
    }
}

/// Whether this thread is inside a call that holds such a lock or a seal fence
pub(crate) fn holds_lock() -> bool {
    HELD.with(Cell::get) > 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_thread_counts_its_own_locks() {
        assert!(!holds_lock());
        let outer = HeldLock::enter();
        let inner = HeldLock::enter();
        drop(outer);
        assert!(holds_lock(), "one is still held");
        let elsewhere = std::thread::spawn(holds_lock).join();
        assert!(!elsewhere.expect("the thread ends"), "another thread's");
        drop(inner);
        assert!(!holds_lock());
    }

    #[test]
    fn only_the_outermost_fence_tells_that_something_is_kept() {
        enter_fence();
        assert!(!leave_fence(), "nothing is kept");
        let lock = HeldLock::enter();
        assert!(!under_fence(), "a lock is no fence");
        enter_fence();
        enter_fence();
        keep_for_fence_end();
        assert!(!leave_fence(), "one fence is still held");
        assert!(under_fence());
        assert!(leave_fence());
        assert!(!under_fence());
        assert!(holds_lock(), "the lock is still held");
        drop(lock);
        assert!(!holds_lock());
    }
}
