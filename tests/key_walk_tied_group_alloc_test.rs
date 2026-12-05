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

//! The several-column key walk reads a tied group that holds one key from
//! that key's own ids, which are in row id order already: it gathers none
//! of them

// The jemalloc feature, on by default, sets the library's own global allocator
#![cfg(all(not(feature = "jemalloc"), not(feature = "test-filedb")))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use stoolap::Database;

/// The rows of the table, all of one key
const ROWS: usize = 20_000;

struct LargestCounting;

thread_local! {
    static LARGEST: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for LargestCounting {
    // SAFETY: forwards to the system allocator; the counter is a const
    // thread-local Cell, which never allocates
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = LARGEST.try_with(|n| n.set(n.get().max(layout.size())));
        unsafe { System.alloc(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = LARGEST.try_with(|n| n.set(n.get().max(new_size)));
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static COUNTING: LargestCounting = LargestCounting;

#[test]
fn a_lone_key_of_a_tied_group_is_read_without_gathering_its_ids() {
    let db = Database::open("memory://key_walk_tied_group_alloc").unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, w INTEGER, u INTEGER, x INTEGER)",
        (),
    )
    .unwrap();
    db.execute("CREATE INDEX twux ON t(w, u, x)", ()).unwrap();
    db.execute(
        "INSERT INTO t SELECT value, 0, 0, 0 FROM generate_series(1, $1)",
        (ROWS as i64,),
    )
    .unwrap();
    let sql = "SELECT id FROM t ORDER BY w, u LIMIT 1";
    let ids = |db: &Database| -> Vec<i64> {
        db.query(sql, ())
            .unwrap()
            .map(|row| row.unwrap().get::<i64>(0).unwrap())
            .collect()
    };
    assert_eq!(ids(&db), [1]);
    LARGEST.with(|n| n.set(0));
    assert_eq!(ids(&db), [1]);
    let largest = LARGEST.with(Cell::get);
    assert!(
        largest < ROWS * 8,
        "{sql} allocated {largest} bytes at once over {ROWS} rows of one key"
    );
}
