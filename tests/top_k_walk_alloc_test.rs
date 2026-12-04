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

//! A top-k read through an index walk, a correlated call's or a
//! statement's, costs a bounded number of allocations per call, counted
//! on the query's thread over prepared runs

// The jemalloc feature, on by default, sets the library's own global allocator
#![cfg(not(feature = "jemalloc"))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use stoolap::Database;

struct ThreadCounting;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for ThreadCounting {
    // SAFETY: forwards to the system allocator; the counter is a const
    // thread-local Cell, which never allocates
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|a| a.set(a.get() + 1));
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.with(|a| a.set(a.get() + 1));
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static COUNTING: ThreadCounting = ThreadCounting;

const RUNS: usize = 20;

/// The allocations of one run of `sql`, prepared, after a first run
fn per_run(db: &Database, sql: &str) -> usize {
    let statement = db.prepare(sql).unwrap();
    let run = || {
        for row in statement.query(()).unwrap() {
            row.unwrap();
        }
    };
    run();
    let before = ALLOCATIONS.with(Cell::get);
    for _ in 0..RUNS {
        run();
    }
    (ALLOCATIONS.with(Cell::get) - before) / RUNS
}

fn setup(db: &Database, sealed: bool) {
    for sql in [
        "CREATE TABLE e (id INTEGER PRIMARY KEY, k INTEGER NOT NULL, ts INTEGER NOT NULL, \
         v INTEGER NOT NULL, UNIQUE (k, ts))",
        "INSERT INTO e SELECT value, value % 50, value, value % 97 FROM generate_series(0, 4999)",
        "CREATE TABLE q (id INTEGER PRIMARY KEY, k INTEGER NOT NULL)",
        "INSERT INTO q SELECT value, value FROM generate_series(1, 20)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    if sealed {
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        db.execute(
            "INSERT INTO e SELECT value, value % 50, value, value % 97 \
             FROM generate_series(5000, 5999)",
            (),
        )
        .unwrap();
    }
}

#[cfg(not(feature = "test-filedb"))]
#[test]
fn a_top_k_read_through_an_index_walk_allocates_a_bounded_count_per_call() {
    let dir = tempfile::tempdir().unwrap();
    let mut costs = Vec::new();
    for (layout, dsn, sealed) in [
        ("memory", "memory://top_k_walk_alloc".to_string(), false),
        (
            "sealed and hot",
            format!("file://{}", dir.path().display()),
            true,
        ),
    ] {
        let db = Database::open(&dsn).unwrap();
        setup(&db, sealed);
        let calls = |outer: usize| {
            per_run(
                &db,
                &format!(
                    "SELECT q.id, (SELECT e.v FROM e WHERE e.k = q.k ORDER BY e.ts DESC LIMIT 1) \
                     FROM q WHERE q.id <= {outer}"
                ),
            )
        };
        // The calls of ten more outer rows, each its own key
        let per_call = (calls(20) - calls(10)) / 10;
        let statement = per_run(&db, "SELECT v FROM e WHERE k = 7 ORDER BY ts DESC LIMIT 1");
        costs.push((layout, per_call, statement));
    }
    // As counted: checking the walk by resolving its keys once more before
    // the read added two allocations to each call and statement
    let bounds = [("memory", 9, 17), ("sealed and hot", 27, 35)];
    assert!(
        costs
            .iter()
            .zip(bounds)
            .all(|((_, call, statement), (_, call_bound, statement_bound))| {
                *call <= call_bound && *statement <= statement_bound
            }),
        "(layout, allocations per call, per statement): {costs:?}, bounds {bounds:?}"
    );
}

/// A read whose hot rows no walk reads costs no index plan, a correlated
/// call's or a statement's: a FLOAT key's, and one in a transaction that
/// wrote to the table; a walk the hot rows decline costs no more than the
/// decline
#[cfg(not(feature = "test-filedb"))]
#[test]
fn a_read_the_walk_cannot_take_plans_no_walk() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!("file://{}", dir.path().display())).unwrap();
    setup(&db, true);
    // A primary key range beside `e`'s hot rows, which the hot rows' index
    // cannot walk; before the checkpoint below seals them
    let range = |outer: usize| {
        per_run(
            &db,
            &format!(
                "SELECT q.id, (SELECT t.v FROM e t WHERE t.id >= q.id * 100 \
                 AND t.id <= q.id * 100 + 50 ORDER BY t.id DESC LIMIT 1) FROM q WHERE q.id <= {outer}"
            ),
        )
    };
    let range = (range(20) - range(10)) / 10;
    for sql in [
        "CREATE TABLE f (id INTEGER PRIMARY KEY, k INTEGER NOT NULL, x FLOAT NOT NULL)",
        "CREATE INDEX f_kx ON f (k, x)",
        "INSERT INTO f SELECT value, value % 50, value * 0.5 FROM generate_series(0, 4999)",
        "PRAGMA CHECKPOINT",
        "INSERT INTO f SELECT value, value % 50, value * 0.5 FROM generate_series(5000, 5999)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let sql = |table: &str, order: &str, outer: usize| {
        format!(
            "SELECT q.id, (SELECT t.id FROM {table} t WHERE t.k = q.k ORDER BY t.{order} DESC \
             LIMIT 1) FROM q WHERE q.id <= {outer}"
        )
    };
    let statement = |table: &str, order: &str| {
        format!("SELECT id FROM {table} WHERE k = 7 ORDER BY {order} DESC LIMIT 1")
    };
    let float = (per_run(&db, &sql("f", "x", 20)) - per_run(&db, &sql("f", "x", 10))) / 10;
    let float_statement = per_run(&db, &statement("f", "x"));

    let mut tx = db.begin().unwrap();
    tx.execute("DELETE FROM e WHERE id = 1", ()).unwrap();
    // Run as written each time: its parse and plan cost the same at 10 and 20
    let mut written = |statement: &str| {
        let mut run = || {
            for row in tx.query(statement, ()).unwrap() {
                row.unwrap();
            }
        };
        run();
        let before = ALLOCATIONS.with(Cell::get);
        for _ in 0..RUNS {
            run();
        }
        (ALLOCATIONS.with(Cell::get) - before) / RUNS
    };
    let local = (written(&sql("e", "ts", 20)) - written(&sql("e", "ts", 10))) / 10;
    let local_statement = written(&statement("e", "ts"));
    tx.rollback().unwrap();

    let counts = [float, local, range, float_statement, local_statement];
    // As counted: planning the walk anyway added four allocations to each
    // FLOAT key's call and two to each call after a write, four to the
    // FLOAT key's statement and one to the statement after a write;
    // collecting the WHERE's comparisons before the decline, three to each
    // primary key range's call
    let bounds = [125, 159, 83, 31, 47];
    assert!(
        counts
            .iter()
            .zip(bounds)
            .all(|(count, bound)| *count <= bound),
        "allocations per call, FLOAT key, after a write, a primary key range, then per \
         statement: {counts:?}, bounds {bounds:?}"
    );
}
