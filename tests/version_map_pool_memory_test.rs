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

//! A large transaction's version maps are freed when it ends instead of
//! going back to the process-wide pools, counted in the live bytes of the
//! whole process

// The jemalloc feature, on by default, sets the library's own global allocator
#![cfg(not(feature = "jemalloc"))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Mutex;

use stoolap::storage::mvcc::clear_version_map_pools;
use stoolap::Database;

struct Counting;

static LIVE: AtomicI64 = AtomicI64::new(0);

unsafe impl GlobalAlloc for Counting {
    // SAFETY: forwards to the system allocator; the counter is an atomic
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LIVE.fetch_add(layout.size() as i64, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as i64, Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        LIVE.fetch_add(new_size as i64 - layout.size() as i64, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

// The byte counter and the pools are process-wide, so the tests in this
// file never overlap
static SERIAL: Mutex<()> = Mutex::new(());

/// The bytes the pools let go when they are emptied
fn pooled_bytes() -> i64 {
    let before = LIVE.load(Ordering::Relaxed);
    clear_version_map_pools();
    before - LIVE.load(Ordering::Relaxed)
}

#[test]
fn a_large_transaction_leaves_no_map_in_the_pools() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let db = Database::open("memory://version_map_pool_large").unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER)", ())
        .unwrap();
    for (what, sql) in [
        (
            "insert",
            "INSERT INTO t SELECT value, value FROM generate_series(1, 100000)",
        ),
        ("update", "UPDATE t SET a = a + 1"),
        ("delete", "DELETE FROM t"),
    ] {
        clear_version_map_pools();
        db.execute("BEGIN", ()).unwrap();
        db.execute(sql, ()).unwrap();
        db.execute("COMMIT", ()).unwrap();
        let pooled = pooled_bytes();
        assert!(pooled < 1 << 20, "{what}: the pools held {pooled} bytes");
    }
}

#[test]
fn small_transactions_keep_their_maps_in_the_pools() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let db = Database::open("memory://version_map_pool_small").unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER)", ())
        .unwrap();
    clear_version_map_pools();
    db.execute("BEGIN", ()).unwrap();
    db.execute("INSERT INTO t VALUES (1, 1), (2, 2)", ())
        .unwrap();
    db.execute("COMMIT", ()).unwrap();
    assert!(
        pooled_bytes() > 0,
        "a small transaction's map was not pooled"
    );
}
