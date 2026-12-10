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

//! A snapshot's write over sealed rows gathers the hot ids it sees into
//! the set it reads, with no buffer beside it

// The jemalloc feature, on by default, sets the library's own global allocator
#![cfg(not(feature = "jemalloc"))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use stoolap::Database;

struct Counting;

static BYTES: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    // SAFETY: forwards to the system allocator; the counter never allocates
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        BYTES.fetch_add(new_size, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

const SEALED: i64 = 10_000;
const HOT: i64 = 50_000;

/// A walk over every sealed row matching none, no zone map ruling a volume
/// out, so the statement's bytes are the walk's and the hot ids gathered
const WALK: &str = "UPDATE t SET v = 1 WHERE ABS(w) < 0";

fn bytes_of(db: &Database) -> usize {
    let before = BYTES.load(Ordering::Relaxed);
    assert_eq!(db.execute(WALK, ()).unwrap(), 0);
    BYTES.load(Ordering::Relaxed) - before
}

#[test]
fn a_snapshot_write_gathers_the_hot_ids_it_sees_with_no_buffer() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!(
        "file://{}?sync_mode=none&checkpoint_interval=0",
        dir.path().display()
    );
    let db = Database::open(&dsn).unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER, w INTEGER)",
        (),
    )
    .unwrap();
    db.execute(
        &format!("INSERT INTO t SELECT value, 0, value FROM generate_series(1, {SEALED})"),
        (),
    )
    .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let sees_none = db.clone();
    sees_none
        .execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
        .unwrap();
    let first = HOT * 10;
    db.execute(
        &format!(
            "INSERT INTO t SELECT value, 0, 0 FROM generate_series({first}, {})",
            first + HOT - 1
        ),
        (),
    )
    .unwrap();
    let sees_all = db.clone();
    sees_all
        .execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
        .unwrap();

    // Warmed, then each counted at its least of three runs
    bytes_of(&db);
    let least = |db: &Database| (0..3).map(|_| bytes_of(db)).min().unwrap();
    let read_committed = least(&db);
    let all = least(&sees_all);
    let none = least(&sees_none);

    // Seeing every hot row, the snapshot gathers the set a read committed
    // write gathers, of the same rows. That write sizes its set for every
    // hot row at once; the snapshot's grows as it meets the rows it sees,
    // the tables it outgrows costing less than a buffer of the ids would
    let ids = HOT as usize * std::mem::size_of::<i64>();
    assert!(
        all <= read_committed + ids,
        "a snapshot seeing {HOT} hot rows took {all} bytes, read committed {read_committed}"
    );
    // Seeing none, it gathers none: at least the ids' own bytes fewer
    assert!(
        none + ids <= read_committed,
        "a snapshot seeing no hot row took {none} bytes, read committed {read_committed}"
    );
}
