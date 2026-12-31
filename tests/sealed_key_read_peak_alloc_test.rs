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

//! A read of one sealed row by its key, whose columns the decoded group cache
//! has no room for, holds the decoded group of one column at a time

// The jemalloc feature, on by default, sets the library's own global allocator
#![cfg(not(feature = "jemalloc"))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use stoolap::core::{DataType, Row, SchemaBuilder, Value};
use stoolap::storage::volume::group_cache::{DECODED_GROUPS, DEFAULT_BUDGET_BYTES};
use stoolap::storage::volume::io::serialize_v4_public;
use stoolap::storage::volume::writer::{ColumnMapping, RowReader, VolumeBuilder};
use stoolap::Database;

struct Counting;

static LIVE: AtomicI64 = AtomicI64::new(0);
static PEAK: AtomicI64 = AtomicI64::new(0);
static CALLS: AtomicI64 = AtomicI64::new(0);
static GROUP_LIVE: AtomicI64 = AtomicI64::new(0);
static GROUP_PEAK: AtomicI64 = AtomicI64::new(0);

impl Counting {
    fn change(by: i64) {
        CALLS.fetch_add(i64::from(by > 0), Ordering::Relaxed);
        let live = LIVE.fetch_add(by, Ordering::Relaxed) + by;
        PEAK.fetch_max(live, Ordering::Relaxed);
    }

    // The full INTEGER groups in this fixture allocate values and nulls separately.
    fn group_bytes(by: i64) {
        if matches!(by.abs(), ROWS | GROUP_VALUES_BYTES) {
            let live = GROUP_LIVE.fetch_add(by, Ordering::Relaxed) + by;
            GROUP_PEAK.fetch_max(live, Ordering::Relaxed);
        }
    }
}

// SAFETY: forwards to the system allocator; the counters are atomics
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        Self::change(layout.size() as i64);
        Self::group_bytes(layout.size() as i64);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        Self::change(-(layout.size() as i64));
        Self::group_bytes(-(layout.size() as i64));
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        Self::change(new_size as i64 - layout.size() as i64);
        Self::group_bytes(-(layout.size() as i64));
        Self::group_bytes(new_size as i64);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

// The cache's budget and the counters are process-wide: a test here takes
// this lock and hands the default budget back when it is done
static SERIAL: Mutex<()> = Mutex::new(());

struct Serial(#[allow(dead_code)] MutexGuard<'static, ()>);

fn serial() -> Serial {
    Serial(SERIAL.lock().unwrap_or_else(|e| e.into_inner()))
}

impl Drop for Serial {
    fn drop(&mut self) {
        DECODED_GROUPS.set_budget_bytes(DEFAULT_BUDGET_BYTES);
    }
}

/// One row group, 512 KiB of values a column
const ROWS: i64 = 65_536;
const COLUMNS: i64 = 16;
const GROUP_VALUES_BYTES: i64 = ROWS * 8;

/// `id` and COLUMNS integers of value `id + c`, sealed and opened again
fn sealed_table(dir: &tempfile::TempDir) -> Database {
    let dsn = format!(
        "file://{}?sync_mode=none&checkpoint_on_close=off&checkpoint_interval=0",
        dir.path().display()
    );
    let db = Database::open(&dsn).unwrap();
    let columns: String = (0..COLUMNS).map(|c| format!(", c{c} INTEGER")).collect();
    let values: String = (0..COLUMNS).map(|c| format!(", value + {c}")).collect();
    db.execute(
        &format!("CREATE TABLE t (id INTEGER PRIMARY KEY{columns})"),
        (),
    )
    .unwrap();
    db.execute(
        &format!("INSERT INTO t SELECT value{values} FROM generate_series(1, {ROWS})"),
        (),
    )
    .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    drop(db);
    Database::open(&dsn).unwrap()
}

/// A second column costs a key read of a sealed row no allocation: what it
/// takes from the decoded group cache is held on the stack
#[test]
fn a_key_read_of_two_sealed_columns_allocates_as_often_as_of_one() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = sealed_table(&dir);
    DECODED_GROUPS.set_budget_bytes(DEFAULT_BUDGET_BYTES);
    let calls = |sql: &str, columns: usize| {
        // The least of many reads: other threads allocate too
        (1..=50)
            .map(|id: i64| {
                let before = CALLS.load(Ordering::Relaxed);
                let mut rows = db.query(sql, (id,)).unwrap();
                let row = rows.next().unwrap().unwrap();
                for at in 0..columns {
                    assert_eq!(row.get::<i64>(at).unwrap(), id + 3 + at as i64);
                }
                drop((row, rows));
                CALLS.load(Ordering::Relaxed) - before
            })
            .min()
            .unwrap()
    };
    let one = calls("SELECT c3 FROM t WHERE id = $1", 1);
    let two = calls("SELECT c3, c4 FROM t WHERE id = $1", 2);
    assert_eq!(two, one);
}

#[test]
fn a_key_read_of_a_wide_sealed_row_holds_one_decoded_group_at_a_time() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = sealed_table(&dir);
    let read = |id: i64| {
        let mut rows = db.query("SELECT * FROM t WHERE id = $1", (id,)).unwrap();
        let row = rows.next().unwrap().unwrap();
        for c in 0..COLUMNS {
            assert_eq!(row.get::<i64>(c as usize + 1).unwrap(), id + c);
        }
    };
    // No cache, then one that holds a column's group and not two
    for budget in [0, 700 << 10] {
        DECODED_GROUPS.set_budget_bytes(budget);
        // The volume, the plan and what the cache keeps are there before the count
        read(5);
        let before = LIVE.load(Ordering::Relaxed);
        PEAK.store(before, Ordering::Relaxed);
        read(6);
        let held = PEAK.load(Ordering::Relaxed) - before;
        eprintln!("budget {budget}: a key read holds {held} bytes at its peak");
        assert!(
            held < 3 << 20,
            "budget {budget}: a key read of {COLUMNS} columns holds {held} bytes"
        );
    }

    const BUDGET: usize = 5 << 20;
    const GROUP_BYTES: usize = (GROUP_VALUES_BYTES + ROWS) as usize;
    DECODED_GROUPS.set_budget_bytes(0);
    DECODED_GROUPS.set_budget_bytes(BUDGET);
    read(5);
    let cached = DECODED_GROUPS.stats().bytes;
    assert_eq!(cached, 8 * GROUP_BYTES);
    let before = LIVE.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    let decoded_before = GROUP_LIVE.load(Ordering::Relaxed);
    GROUP_PEAK.store(decoded_before, Ordering::Relaxed);
    read(5);
    let peak = cached as i64 + PEAK.load(Ordering::Relaxed) - before;
    let decoded_peak = cached as i64 + GROUP_PEAK.load(Ordering::Relaxed) - decoded_before;
    eprintln!("budget {BUDGET}: peak {peak} bytes, {decoded_peak} bytes of decoded groups");
    assert!(
        decoded_peak < (BUDGET + GROUP_BYTES) as i64,
        "{decoded_peak} decoded bytes for a cache budget of {BUDGET}"
    );
}

#[test]
fn a_seventy_column_reader_changes_cached_groups_without_allocating() {
    let _serial = serial();
    DECODED_GROUPS.set_budget_bytes(DEFAULT_BUDGET_BYTES);
    let schema = (1..70)
        .fold(
            SchemaBuilder::new("t").add_primary_key("id", DataType::Integer),
            |schema, column| schema.add(format!("c{column}"), DataType::Integer),
        )
        .build();
    let mut builder = VolumeBuilder::new(&schema);
    let mut row = Row::from_values(vec![Value::Integer(0); 70]);
    for i in 0..=ROWS {
        for (c, value) in row.iter_mut().enumerate() {
            *value = Value::Integer(i + c as i64);
        }
        builder.add_row(i, &row);
    }
    let mut volume = builder.finish().unwrap();
    let (_, store) = serialize_v4_public(&volume).unwrap();
    volume.columns.attach_compressed_store(store);
    let mut reader = RowReader::new(Arc::new(volume.to_warm().unwrap()));
    let mapping = ColumnMapping {
        sources: Vec::new(),
        names: Vec::new(),
        is_identity: true,
    };
    reader.fill(0, &mapping, &[], &mut row).unwrap();
    reader.fill(ROWS as usize, &mapping, &[], &mut row).unwrap();
    let allocations = (0..16)
        .map(|turn| {
            let idx = (turn % 2) * ROWS as usize;
            let before = CALLS.load(Ordering::Relaxed);
            reader.fill(idx, &mapping, &[], &mut row).unwrap();
            let calls = CALLS.load(Ordering::Relaxed) - before;
            for (c, value) in row.iter().enumerate() {
                assert_eq!(*value, Value::Integer((idx + c) as i64));
            }
            calls
        })
        .min()
        .unwrap();
    assert_eq!(allocations, 0, "allocations when changing cached groups");
}
