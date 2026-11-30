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

//! The peak heap of a COPY that loads its rows through the table, so the
//! per-row cost of a bulk load's transaction cannot grow back.
//!
//! Under `test-filedb` a memory DSN opens a file database, whose large COPY
//! writes volumes instead, so the peak means something else there.

// The jemalloc feature, on by default, sets the library's own global allocator
#![cfg(all(not(feature = "jemalloc"), not(feature = "test-filedb")))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicI64, Ordering};

use stoolap::Database;

static LIVE: AtomicI64 = AtomicI64::new(0);
static PEAK: AtomicI64 = AtomicI64::new(0);

struct Counting;

impl Counting {
    fn grow(size: usize) {
        let live = LIVE.fetch_add(size as i64, Ordering::Relaxed) + size as i64;
        PEAK.fetch_max(live, Ordering::Relaxed);
    }

    fn shrink(size: usize) {
        LIVE.fetch_sub(size as i64, Ordering::Relaxed);
    }
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        Self::grow(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        Self::shrink(layout.size());
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        Self::grow(new_size);
        Self::shrink(layout.size());
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

const ROWS: i64 = 100_000;

#[test]
fn a_copy_through_the_table_peaks_below_its_per_row_budget() {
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
