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

//! A window step whose rows do not come in row id order puts its output in
//! that order for the statement's ORDER BY in place: no column of the
//! output is built again

// The jemalloc feature, on by default, sets the library's own global allocator
#![cfg(all(not(feature = "jemalloc"), not(feature = "test-filedb")))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use stoolap::{Database, Value};

/// The rows of the table
const ROWS: usize = 4000;

struct ColumnCounting;

thread_local! {
    static COLUMNS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for ColumnCounting {
    // SAFETY: forwards to the system allocator; the counter is a const
    // thread-local Cell, which never allocates
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() == ROWS * std::mem::size_of::<Value>() {
            let _ = COLUMNS.try_with(|n| n.set(n.get() + 1));
        }
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static COUNTING: ColumnCounting = ColumnCounting;

/// The allocations of one value per row that one run of `sql` makes
fn columns_built(db: &Database, sql: &str) -> usize {
    let before = COLUMNS.with(Cell::get);
    assert_eq!(db.query(sql, ()).unwrap().count(), ROWS, "{sql}");
    COLUMNS.with(Cell::get) - before
}

#[test]
fn a_window_puts_rows_out_of_row_id_order_in_order_in_place() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!(
        "file://{}?checkpoint_interval=3600&checkpoint_on_close=off",
        dir.path().display()
    );
    let db = Database::open(&dsn).unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, w INTEGER, u INTEGER)",
        (),
    )
    .unwrap();
    db.execute(
        "INSERT INTO t SELECT value, value % 2, value % 7 FROM generate_series(1, $1)",
        (ROWS as i64,),
    )
    .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let sql = "SELECT id, u, ROW_NUMBER() OVER () AS r FROM t ORDER BY w + 0";
    // Sealed, the rows come in row id order
    let in_order = columns_built(&db, sql);
    // A later version of every other row comes after the sealed ones
    db.execute("UPDATE t SET u = u WHERE id % 2 = 0", ())
        .unwrap();
    let moved = columns_built(&db, sql);
    assert_eq!(
        moved, in_order,
        "columns of {ROWS} values: {moved} out of row id order, {in_order} in it"
    );
}
