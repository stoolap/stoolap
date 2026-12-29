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
    static HELD: Cell<usize> = const { Cell::new(0) };
}

/// Counted for as long as it lives: a store's or an index's read lock held
/// across a callback, or the read side of a table's seal fence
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

/// Whether this thread is inside a call that holds such a lock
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
}
