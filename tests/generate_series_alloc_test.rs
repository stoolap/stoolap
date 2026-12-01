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

//! A series read to its end by an aggregate makes each row as it is read:
//! its allocations do not grow with its length

// The jemalloc feature, on by default, sets the library's own global allocator
#![cfg(not(feature = "jemalloc"))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use stoolap::Database;

struct Counting;

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    // SAFETY: forwards to the system allocator; the counter is an atomic
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

/// Allocations of a second run of `sql`, read to its one row
fn allocations(db: &Database, sql: &str) -> usize {
    let statement = db.prepare(sql).unwrap();
    assert_eq!(statement.query(()).unwrap().count(), 1, "{sql}");
    let before = ALLOCATIONS.load(Ordering::Relaxed);
    assert_eq!(statement.query(()).unwrap().count(), 1, "{sql}");
    ALLOCATIONS.load(Ordering::Relaxed) - before
}

#[test]
fn a_series_read_by_an_aggregate_allocates_the_same_at_any_length() {
    let db = Database::open("memory://generate_series_alloc").unwrap();
    let shapes = [
        "SELECT COUNT(*) FROM generate_series(1, {n}) g",
        "SELECT SUM(value) FROM generate_series(1, {n}) g WHERE value % 2 = 0",
        "SELECT MAX(value) FROM generate_series(0.0, {n}.0 - 1, 1.0) g",
        "SELECT COUNT(*) FROM generate_series(TIMESTAMP '2000-01-01', \
         TIMESTAMP '2000-01-01' + INTERVAL '{n} seconds', '1 second') g",
        "SELECT COUNT(*) FROM generate_series(1, (SELECT {n})) g",
    ];
    for shape in shapes {
        let short = allocations(&db, &shape.replace("{n}", "1000"));
        let long = allocations(&db, &shape.replace("{n}", "1000000"));
        assert!(
            long <= short + 64,
            "{shape}: {long} allocations over a million rows, {short} over a thousand"
        );
    }
}
