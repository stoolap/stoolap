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

//! A cleanup of a table's tombstones that no reader holds allocates nothing,
//! whatever the share it removes: a seal runs it with every writer waiting

// The jemalloc feature, on by default, sets the library's own global allocator
#![cfg(not(feature = "jemalloc"))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use stoolap::storage::volume::manifest::SegmentManager;

struct ThreadCounting;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for ThreadCounting {
    // SAFETY: forwards to the system allocator; the counter is a const
    // thread-local Cell, which never allocates
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|a| a.set(a.get() + 1));
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.with(|a| a.set(a.get() + 1));
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static COUNTING: ThreadCounting = ThreadCounting;

const ALL: i64 = 20_000;

/// Allocations of a cleanup of the first `gone` of `ALL` tombstones, as a
/// seal or as a compaction runs it; the tombstones left are checked
fn allocations(gone: i64, seal: bool, read_beside: bool) -> usize {
    let mgr = SegmentManager::new("t", None);
    mgr.add_tombstones(&(0..ALL).collect::<Vec<_>>(), 1);
    let rows: Vec<i64> = (0..gone).collect();
    let applied: Vec<(i64, u64)> = (0..gone).map(|id| (id, 1)).collect();
    let reader = read_beside.then(|| mgr.tombstone_set());
    let before = ALLOCATIONS.with(Cell::get);
    if seal {
        mgr.remove_tombstones_for_rows(&rows);
    } else {
        mgr.remove_applied_tombstones(&applied);
    }
    let allocations = ALLOCATIONS.with(Cell::get) - before;
    let left = mgr.tombstone_set();
    assert_eq!(left.len() as i64, ALL - gone);
    assert!((0..ALL).all(|id| left.contains_key(&id) == (id >= gone)));
    assert!(reader.is_none_or(|set| set.len() as i64 == ALL));
    allocations
}

#[test]
fn a_cleanup_no_reader_is_beside_allocates_nothing() {
    for gone in [1, ALL / 10, ALL * 6 / 10, ALL - 1, ALL] {
        for seal in [true, false] {
            assert_eq!(allocations(gone, seal, false), 0, "{gone}, seal {seal}");
        }
    }
    // Counted at all: a reader keeps its set, so the rest go into a new one
    assert!(allocations(ALL / 10, true, true) > 0);
}
