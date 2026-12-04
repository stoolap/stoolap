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

//! A storage aggregate whose WHERE prunes every volume gathers none of its
//! transaction's pending tombstones, which only hide sealed rows

// The jemalloc feature, on by default, sets the library's own global allocator
#![cfg(not(feature = "jemalloc"))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use stoolap::Database;

struct ThreadCounting;

thread_local! {
    static ALLOCATED: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for ThreadCounting {
    // SAFETY: forwards to the system allocator; the counter is a const
    // thread-local Cell, which never allocates
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATED.with(|a| a.set(a.get() + layout.size()));
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATED.with(|a| a.set(a.get() + new_size));
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static COUNTING: ThreadCounting = ThreadCounting;

/// Bytes a grouped aggregate over `table`'s negative values allocates,
/// which no sealed row holds
fn pruned_aggregate_allocates(db: &Database, table: &str) -> usize {
    let sql = format!("SELECT g, COUNT(*), SUM(v) FROM {table} WHERE v < 0 GROUP BY g");
    assert_eq!(db.query(&sql, ()).unwrap().count(), 1);
    let before = ALLOCATED.with(Cell::get);
    assert_eq!(db.query(&sql, ()).unwrap().count(), 1);
    ALLOCATED.with(Cell::get) - before
}

#[test]
fn a_where_that_prunes_every_volume_gathers_no_pending_tombstones() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=3600",
        dir.path().display()
    ))
    .unwrap();
    for table in ["few", "many"] {
        db.execute(
            &format!("CREATE TABLE {table} (id INTEGER PRIMARY KEY, g TEXT, v INTEGER)"),
            (),
        )
        .unwrap();
        db.execute(
            &format!("INSERT INTO {table} SELECT value, 'g', value FROM generate_series(1, 40000)"),
            (),
        )
        .unwrap();
    }
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db.execute("BEGIN", ()).unwrap();
    for (table, deleted) in [("few", 10), ("many", 30000)] {
        db.execute(&format!("DELETE FROM {table} WHERE id <= {deleted}"), ())
            .unwrap();
        db.execute(&format!("INSERT INTO {table} VALUES (50000, 'g', -1)"), ())
            .unwrap();
    }
    let few = pruned_aggregate_allocates(&db, "few");
    let many = pruned_aggregate_allocates(&db, "many");
    db.execute("ROLLBACK", ()).unwrap();
    // The hot read passes over the transaction's own deletes, near 35 bytes
    // each; gathering their tombstones would cost near 38 more
    assert!(
        many < few + 30000 * 50,
        "with 30000 pending tombstones the aggregate allocated {many} bytes, with 10 {few}"
    );
}
