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

//! A flowing read that keeps the first columns of a row, with an OFFSET or
//! without: a sealed row at most twice as wide is the one handed on, a
//! wider one leaves no wide storage in the rows a caller keeps, and a hot
//! row read in place takes no allocation, counted in the allocations and
//! the bytes the query holds on its thread

// The jemalloc feature, on by default, sets the library's own global allocator
#![cfg(not(feature = "jemalloc"))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use stoolap::Database;

struct ThreadCounting;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    /// Bytes allocated on this thread less those freed on it
    static HELD: Cell<isize> = const { Cell::new(0) };
}

fn hold(bytes: usize, sign: isize) {
    HELD.with(|h| h.set(h.get() + sign * bytes as isize));
}

unsafe impl GlobalAlloc for ThreadCounting {
    // SAFETY: forwards to the system allocator; the counters are const
    // thread-local Cells, which never allocate
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|a| a.set(a.get() + 1));
        hold(layout.size(), 1);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        hold(layout.size(), -1);
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.with(|a| a.set(a.get() + 1));
        hold(layout.size(), -1);
        hold(new_size, 1);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static COUNTING: ThreadCounting = ThreadCounting;

const ROWS: usize = 20_000;

/// The rows of `sql`'s second run, and the allocations it took
fn allocated(db: &Database, sql: &str) -> (usize, usize) {
    let rows = |db: &Database| {
        db.query(sql, ())
            .unwrap()
            .map(|row| row.unwrap().get::<i64>(0).unwrap())
            .count()
    };
    rows(db);
    let before = ALLOCATIONS.with(Cell::get);
    let count = rows(db);
    (count, ALLOCATIONS.with(Cell::get) - before)
}

#[test]
fn a_sealed_column_prefix_read_allocates_once_per_row() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=3600",
        dir.path().display()
    ))
    .unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER, b INTEGER, c TEXT, d FLOAT, e INTEGER)",
        (),
    )
    .unwrap();
    db.execute(
        &format!(
            "INSERT INTO t SELECT value, value % 7, value % 11, 'c' || CAST(value AS TEXT), \
             value * 0.5, value % 13 FROM generate_series(1, {ROWS})"
        ),
        (),
    )
    .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let mut wrong = Vec::new();
    for (sql, want) in [
        ("SELECT id, a, b FROM t", ROWS),
        ("SELECT id, a, b FROM t OFFSET 1", ROWS - 1),
        ("SELECT id, a, b FROM t WHERE e >= 0 OFFSET 10", ROWS - 10),
    ] {
        let (count, allocations) = allocated(&db, sql);
        assert_eq!(count, want, "{sql}");
        // The row the scan reads, of twice the kept columns, is the one
        // handed on: one allocation each
        if allocations > ROWS + ROWS / 10 {
            wrong.push(format!("{sql}: {allocations} allocations over {ROWS} rows"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The columns of the wide table, past its id
const WIDE: usize = 127;

#[test]
fn collected_rows_of_a_narrow_prefix_keep_no_wide_storage() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=3600",
        dir.path().display()
    ))
    .unwrap();
    let columns: String = (1..=WIDE).map(|i| format!(", c{i} INTEGER")).collect();
    db.execute(
        &format!("CREATE TABLE t (id INTEGER PRIMARY KEY{columns})"),
        (),
    )
    .unwrap();
    let values = ", value".repeat(WIDE);
    db.execute(
        &format!("INSERT INTO t SELECT value{values} FROM generate_series(1, {ROWS})"),
        (),
    )
    .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let mut wrong = Vec::new();
    for (sql, want) in [
        ("SELECT id FROM t", ROWS),
        ("SELECT id FROM t OFFSET 1", ROWS - 1),
        ("SELECT id, c1 FROM t WHERE c2 >= 0 OFFSET 10", ROWS - 10),
    ] {
        db.query(sql, ()).unwrap().collect_vec().unwrap();
        let before = HELD.with(Cell::get);
        let rows = db.query(sql, ()).unwrap().collect_vec().unwrap();
        let held = (HELD.with(Cell::get) - before) as usize;
        assert_eq!(rows.len(), want, "{sql}");
        // A kept row of one or two values, not of the table's 128
        if held > rows.len() * 256 {
            wrong.push(format!("{sql}: {held} bytes held by {} rows", rows.len()));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_hot_column_prefix_read_by_reference_allocates_no_row_per_row() {
    let db = Database::open("memory://offset_prefix_hot_advance").unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER, b INTEGER, c TEXT, d FLOAT, e INTEGER)",
        (),
    )
    .unwrap();
    db.execute(
        &format!(
            "INSERT INTO t SELECT value, value % 7, value % 11, 'c' || CAST(value AS TEXT), \
             value * 0.5, value % 13 FROM generate_series(1, {ROWS})"
        ),
        (),
    )
    .unwrap();
    let mut wrong = Vec::new();
    for (sql, want) in [
        ("SELECT id FROM t", ROWS),
        ("SELECT id FROM t OFFSET 1", ROWS - 1),
        ("SELECT id, a FROM t WHERE e >= 0 OFFSET 10", ROWS - 10),
    ] {
        let read = || {
            let mut rows = db.query(sql, ()).unwrap();
            let mut count = 0;
            while rows.advance() {
                std::hint::black_box(rows.current_row());
                count += 1;
            }
            assert!(rows.error().is_none(), "{sql}");
            count
        };
        read();
        let before = ALLOCATIONS.with(Cell::get);
        let count = read();
        let allocations = ALLOCATIONS.with(Cell::get) - before;
        assert_eq!(count, want, "{sql}");
        // The output row's storage is kept across the rows read in place
        if allocations > ROWS / 10 {
            wrong.push(format!("{sql}: {allocations} allocations over {ROWS} rows"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
