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

//! A seal clears the tombstones of the rows it sealed again with every writer
//! waiting: finding them and removing them allocates nothing

// The jemalloc feature, on by default, sets the library's own global allocator
#![cfg(all(feature = "test-failpoints", not(feature = "jemalloc")))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use stoolap::test_failpoints::{in_seal_after_indexes_cleaned, in_seal_after_tombstones_cleared};
use stoolap::Database;

struct ThreadCounting;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    /// The count when the cleanup began, and its allocations once it ended
    static BEGAN: Cell<usize> = const { Cell::new(0) };
    static CLEANUP: Cell<Option<usize>> = const { Cell::new(None) };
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

/// A table of 20,000 sealed rows, those of `updated` hot again with a
/// tombstone each, and the last 1,000 deleted
fn updated_again(dir: &tempfile::TempDir, updated: &str) -> Database {
    let db = Database::open(&format!(
        "file://{}?sync_mode=none&checkpoint_on_close=off&checkpoint_interval=0&hot_max_rows=0",
        dir.path().display()
    ))
    .unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)",
        "INSERT INTO t SELECT value, value FROM generate_series(1, 20000)",
        "PRAGMA CHECKPOINT",
        "DELETE FROM t WHERE id > 19000",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let update = format!("UPDATE t SET v = -v WHERE {updated}");
    db.execute(&update, ()).unwrap();
    db
}

#[test]
fn a_seal_clears_the_tombstones_of_its_rows_without_allocating() {
    // A few of the tombstones, and most
    for (updated, rows) in [("id <= 100", 100), ("id <= 15000", 15_000)] {
        // With no dead or deferred row, and with one an open writer holds
        for claimed in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let db = updated_again(&dir, updated);
            let mut writer = claimed.then(|| {
                let mut tx = db.begin().unwrap();
                tx.execute("UPDATE t SET v = 0 WHERE id = 7", ()).unwrap();
                tx
            });

            CLEANUP.with(|c| c.set(None));
            in_seal_after_indexes_cleaned(|| BEGAN.with(|b| b.set(ALLOCATIONS.with(Cell::get))));
            in_seal_after_tombstones_cleared(|| {
                let made = ALLOCATIONS.with(Cell::get) - BEGAN.with(Cell::get);
                CLEANUP.with(|c| c.set(Some(made)));
            });
            db.execute("PRAGMA CHECKPOINT", ()).unwrap();
            assert_eq!(CLEANUP.with(Cell::get), Some(0), "{updated}, {claimed}");

            if let Some(tx) = writer.as_mut() {
                tx.rollback().unwrap();
            }
            let sum = |of: &str| -> i64 {
                let sql = format!("SELECT COALESCE(SUM({of}), 0) FROM t");
                db.query_one(&sql, ()).unwrap()
            };
            assert_eq!(sum("1"), 19_000);
            assert_eq!(sum("CASE WHEN v < 0 THEN 1 ELSE 0 END"), rows);
            assert_eq!(sum("ABS(v)"), 19_000 * 19_001 / 2);
        }
    }
}
