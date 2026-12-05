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

//! A sealed top-k read that leaves its walk for the index read builds a
//! row's other columns only once the row is past the OFFSET, as the walk
//! does: the rows the OFFSET drops cost their keys alone

// The jemalloc feature, on by default, sets the library's own global allocator
#![cfg(all(feature = "test-failpoints", not(feature = "jemalloc")))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use stoolap::test_failpoints::top_k_index_reads;
use stoolap::Database;

struct CountingBytes;

thread_local! {
    static BYTES: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingBytes {
    // SAFETY: forwards to the system allocator; the counter is a const
    // thread-local Cell, which never allocates
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = BYTES.try_with(|b| b.set(b.get() + layout.size()));
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = BYTES.try_with(|b| b.set(b.get() + new_size));
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static COUNTING: CountingBytes = CountingBytes;

#[test]
fn the_index_read_builds_only_the_rows_past_the_offset() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=0",
        dir.path().display()
    ))
    .unwrap();
    // 200,000 sealed rows in v's order; the last 5,000 hold u = 500 and a
    // JSON payload of about 4 KiB each, which a read copies per value
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER, u INTEGER, p JSON)",
        "CREATE INDEX tv ON t(v)",
        "CREATE INDEX tu ON t(u)",
        "INSERT INTO t SELECT value, value, \
         CASE WHEN value > 195000 THEN 500 WHEN value % 997 = 500 THEN 501 \
         ELSE value % 997 END, \
         CASE WHEN value > 195000 THEN '{\"k\":\"' || value || REPEAT('x', 4096) || '\"}' END \
         FROM generate_series(1, 200000)",
        "PRAGMA CHECKPOINT",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let sql = "SELECT id, p FROM t WHERE u = 500 ORDER BY v LIMIT 1 OFFSET 4999";
    let reads = top_k_index_reads();
    let before = BYTES.with(Cell::get);
    let mut rows = Vec::new();
    for row in db.query(sql, ()).unwrap() {
        let row = row.unwrap();
        rows.push((row.get::<i64>(0).unwrap(), row.get::<String>(1).unwrap()));
    }
    let bytes = BYTES.with(Cell::get) - before;
    assert_eq!(top_k_index_reads(), reads + 1, "the walk did not leave");
    assert!(
        matches!(rows.as_slice(), [(200000, p)] if p.starts_with("{\"k\":\"200000x")),
        "{:?}",
        rows.iter().map(|(id, p)| (id, p.len())).collect::<Vec<_>>()
    );
    // As counted: 16 MB, 14 MB of it the payload column read once for the
    // row returned (2 MB without it); with each of the 5,000 payloads
    // copied as its row is kept, 74 MB
    assert!(bytes < 32 << 20, "{bytes} bytes allocated");
}
