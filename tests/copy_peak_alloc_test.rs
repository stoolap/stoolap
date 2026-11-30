// Copyright 2026 Stoolap Contributors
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

//! The peak heap of bulk loads through a transaction, so the per-row cost
//! of their transaction cannot grow back.
//!
//! Under `test-filedb` a memory DSN opens a file database, whose large COPY
//! writes volumes instead, so the peak means something else there.

// The jemalloc feature, on by default, sets the library's own global allocator
#![cfg(all(not(feature = "jemalloc"), not(feature = "test-filedb")))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Mutex;

use stoolap::Database;

static LIVE: AtomicI64 = AtomicI64::new(0);
static PEAK: AtomicI64 = AtomicI64::new(0);

/// The counters are process-wide, so the tests in this file never overlap
static SERIAL: Mutex<()> = Mutex::new(());

struct Counting;

impl Counting {
    fn change(by: i64) {
        let live = LIVE.fetch_add(by, Ordering::Relaxed) + by;
        PEAK.fetch_max(live, Ordering::Relaxed);
    }
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        Self::change(layout.size() as i64);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        Self::change(-(layout.size() as i64));
        unsafe { System.dealloc(ptr, layout) }
    }

    // Counted by the change, as a buffer grown in place is one buffer
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        Self::change(new_size as i64 - layout.size() as i64);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

const ROWS: i64 = 100_000;

#[test]
fn a_copy_through_the_table_peaks_below_its_per_row_budget() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    let csv = dir.path().join("rows.csv");
    let mut text = String::from("id,a,b,s\n");
    for id in 1..=ROWS {
        text.push_str(&format!("{id},{},{}.5,name_{id}\n", id * 7, id));
    }
    std::fs::write(&csv, text).unwrap();
    let db = Database::open("memory://copy_peak_alloc").unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER, b FLOAT, s TEXT)",
        (),
    )
    .unwrap();
    let sql = format!("COPY t FROM '{}'", csv.display());
    let base = LIVE.load(Ordering::Relaxed);
    PEAK.store(base, Ordering::Relaxed);
    assert_eq!(db.execute(&sql, ()).unwrap(), ROWS);
    let per_row = (PEAK.load(Ordering::Relaxed) - base) / ROWS;
    eprintln!("peak heap of the COPY: {per_row} bytes a row");
    // 661 with each new row in a version map and a write set entry, 336
    // with new rows past the first ones kept in a dense list
    assert!(
        per_row <= 450,
        "a COPY of {ROWS} rows peaks at {per_row} bytes a row"
    );
}

#[test]
fn a_transaction_updating_every_row_it_inserted_peaks_below_its_per_row_budget() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let db = Database::open("memory://update_peak_alloc").unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER, s TEXT)",
        (),
    )
    .unwrap();
    let base = LIVE.load(Ordering::Relaxed);
    PEAK.store(base, Ordering::Relaxed);
    db.execute("BEGIN", ()).unwrap();
    db.execute(
        &format!(
            "INSERT INTO t SELECT value, value, 'name_' || CAST(value AS TEXT) \
             FROM generate_series(1, {ROWS})"
        ),
        (),
    )
    .unwrap();
    db.execute("UPDATE t SET n = n + 1", ()).unwrap();
    db.execute("COMMIT", ()).unwrap();
    let per_row = (PEAK.load(Ordering::Relaxed) - base) / ROWS;
    eprintln!("peak heap of the insert and update: {per_row} bytes a row");
    // 645 with every new row in a version map and a write set entry, 785
    // with the dense list keeping the slots of the rows updated, 556 with
    // them closed up and the moved rows checked without a write set entry
    assert!(
        per_row <= 600,
        "inserting and updating {ROWS} rows peaks at {per_row} bytes a row"
    );
}

/// The heap left after a rollback to a savepoint taking back `ROWS` new
/// rows, each updated first when `update` is given
fn heap_left_by_rows_rolled_back(name: &str, update: Option<&str>) -> i64 {
    let db = Database::open(&format!("memory://{name}")).unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER, s TEXT)",
        (),
    )
    .unwrap();
    let insert = |from: i64, to: i64| {
        db.execute(
            &format!(
                "INSERT INTO t SELECT value, value, 'name_' || CAST(value AS TEXT) \
                 FROM generate_series({from}, {to})"
            ),
            (),
        )
        .unwrap();
    };
    db.execute("BEGIN", ()).unwrap();
    insert(1, 300);
    if let Some(update) = update {
        // Its plan cached before the count starts, finding no row yet
        db.execute(update, ()).unwrap();
    }
    db.execute("SAVEPOINT s", ()).unwrap();
    let base = LIVE.load(Ordering::Relaxed);
    insert(301, 300 + ROWS);
    if let Some(update) = update {
        db.execute(update, ()).unwrap();
    }
    db.execute("ROLLBACK TO SAVEPOINT s", ()).unwrap();
    let left = LIVE.load(Ordering::Relaxed) - base;
    db.execute("COMMIT", ()).unwrap();
    left
}

#[test]
fn a_rollback_to_a_savepoint_gives_back_the_room_of_the_rows_after_it() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let left = heap_left_by_rows_rolled_back("savepoint_room_alloc", None);
    eprintln!("heap left by the rows rolled back: {left} bytes");
    // 7.3 MB with the list's room kept, none with it given back
    assert!(
        left <= 256 * 1024,
        "the rolled back rows leave {left} bytes"
    );
}

#[test]
fn a_rollback_to_a_savepoint_gives_back_the_room_of_the_rows_moved_after_it() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    // Moves the new rows out of the dense list, onto its list of moved rows
    let update = "UPDATE t SET n = -1 WHERE id > 300";
    let left = heap_left_by_rows_rolled_back("savepoint_moved_room_alloc", Some(update));
    eprintln!("heap left by the updated rows rolled back: {left} bytes");
    // 854 KB without the dense list, left by the update elsewhere; 862 KB
    // with it, 1.9 MB with the moved rows' room kept
    assert!(
        left <= 1024 * 1024,
        "the rolled back rows leave {left} bytes"
    );
}
