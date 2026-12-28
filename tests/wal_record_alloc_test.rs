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

//! A row's log record is encoded in buffers its thread keeps: it allocates
//! nothing, and an outsized one does not stay behind

// The jemalloc feature, on by default, sets the library's own global allocator
#![cfg(not(feature = "jemalloc"))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use stoolap::core::{Row, Value};
use stoolap::storage::mvcc::persistence::PersistenceManager;
use stoolap::storage::mvcc::version_store::RowVersion;
use stoolap::storage::mvcc::wal_manager::WALOperationType;
use stoolap::{PersistenceConfig, SyncMode};

struct ThreadCounting;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    static LARGEST: Cell<usize> = const { Cell::new(0) };
}

/// The hash table an LZ4 compressor allocates when it is made
const COMPRESSOR_TABLE: usize = 8 * 1024;

fn count(size: usize) {
    ALLOCATIONS.with(|a| a.set(a.get() + 1));
    LARGEST.with(|l| l.set(l.get().max(size)));
}

unsafe impl GlobalAlloc for ThreadCounting {
    // SAFETY: forwards to the system allocator; the counters are const
    // thread-local Cells, which never allocate
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static COUNTING: ThreadCounting = ThreadCounting;

#[test]
fn a_row_record_allocates_nothing_once_its_buffers_are_warm() {
    let dir = tempfile::tempdir().unwrap();
    let config = PersistenceConfig {
        enabled: true,
        sync_mode: SyncMode::None,
        ..Default::default()
    };
    let pm = PersistenceManager::new(Some(dir.path()), &config).unwrap();
    pm.start().unwrap();
    let version = |values: Vec<Value>| RowVersion::new(1, Row::from_values(values));
    let narrow = version(vec![Value::Integer(1)]);
    let wide = version(
        (0..32)
            .map(|n| match n % 2 {
                0 => Value::Integer(n * 7919),
                _ => Value::text(format!("a text of column {n}")),
            })
            .collect(),
    );
    let outsized = version(vec![Value::text("0123456789abcdef".repeat(8 * 1024))]);
    let allocations = |version: &RowVersion, records: i64| {
        let before = ALLOCATIONS.with(Cell::get);
        for id in 0..records {
            for op in [
                WALOperationType::Insert,
                WALOperationType::Update,
                WALOperationType::Delete,
            ] {
                pm.record_dml_operation(1, "orders", id, op, version)
                    .unwrap();
            }
        }
        ALLOCATIONS.with(Cell::get) - before
    };

    // Past the write of a full log buffer, which grows to its size once
    allocations(&wide, 1_000);
    assert_eq!(allocations(&wide, 1_000), 0, "32 columns");
    assert_eq!(allocations(&narrow, 1_000), 0, "one column");

    allocations(&outsized, 1);
    assert!(
        allocations(&narrow, 1) > 0,
        "the buffers of a 128 KiB row stay with the thread"
    );
    assert_eq!(allocations(&narrow, 1_000), 0, "after an outsized row");

    // A new thread makes the compressor's table for its first data that is
    // long enough to compress
    std::thread::scope(|threads| {
        threads.spawn(|| {
            LARGEST.with(|l| l.set(0));
            pm.record_commit(1).unwrap();
            allocations(&narrow, 1);
            let largest = LARGEST.with(Cell::get);
            assert!(largest < COMPRESSOR_TABLE, "{largest} bytes at once");
            allocations(&wide, 1);
            let largest = LARGEST.with(Cell::get);
            assert!(largest >= COMPRESSOR_TABLE, "{largest} bytes at once");
        });
    });
    pm.stop().unwrap();
}
