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

//! A grouped join, gathered for a subquery in its output or aggregated in
//! parts, names its joined columns without copying them for each run: what
//! one run allocates does not grow with the columns its sides hold

// The jemalloc feature, on by default, sets the library's own global allocator
#![cfg(all(not(feature = "jemalloc"), not(feature = "test-filedb")))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use stoolap::Database;

struct ThreadCounting;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    static WIDTH_ALLOCATIONS: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
}

unsafe impl GlobalAlloc for ThreadCounting {
    // SAFETY: forwards to the system allocator; the counter is a const
    // thread-local Cell, which never allocates
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|a| a.set(a.get() + 1));
        WIDTH_ALLOCATIONS.with(|watch| {
            let (size, count) = watch.get();
            if layout.size() == size {
                watch.set((size, count + 1));
            }
        });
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

/// The allocations of one run of `sql`, prepared, over sides of `width`
/// columns each, in a database named after `name`
fn allocations(name: &str, width: usize, sql: &str) -> usize {
    let db = Database::open(&format!("memory://grouped_join_names_alloc_{name}_{width}")).unwrap();
    let extra: String = (0..width).map(|i| format!(", c{i} INTEGER")).collect();
    for table in ["l", "r"] {
        db.execute(
            &format!("CREATE TABLE {table} (id INTEGER PRIMARY KEY, k INTEGER{extra})"),
            (),
        )
        .unwrap();
        db.execute(
            &format!("INSERT INTO {table} (id, k) SELECT g.value, g.value % 4 FROM generate_series(1, 40) g"),
            (),
        )
        .unwrap();
    }
    let query = db.prepare(sql).unwrap();
    let run = || query.query(()).unwrap().count();
    assert_eq!(run(), 4, "{sql}");
    let before = ALLOCATIONS.with(Cell::get);
    run();
    ALLOCATIONS.with(Cell::get) - before
}

#[test]
fn a_grouped_join_copies_no_column_name_for_each_run() {
    // Each side gains this many columns; copying the names costs one more
    // allocation for each of them on top of what the run reads per column
    let added = 2 * (100 - 2);
    let sql = "SELECT l.k, COUNT(*), (SELECT 1) FROM l JOIN r ON r.id = l.id GROUP BY l.k";
    let narrow = allocations("gathered", 2, sql);
    let wide = allocations("gathered", 100, sql);
    assert!(
        wide - narrow < 5 * added,
        "{narrow} allocations over narrow sides, {wide} over wide ones"
    );
}

#[test]
fn a_join_aggregated_in_parts_copies_no_column_name_for_each_run() {
    // The run reads about five allocations per column; a copy of the names
    // costs one more for each
    let added = 2 * (100 - 2);
    let sql = "SELECT l.k, COUNT(*) FROM l JOIN r ON r.k = l.k GROUP BY l.k";
    let narrow = allocations("parts", 2, sql);
    let wide = allocations("parts", 100, sql);
    assert!(
        wide - narrow < 11 * added / 2,
        "{narrow} allocations over narrow sides, {wide} over wide ones"
    );
}

/// The allocations of a run of `sql`, prepared and run once before, over
/// l, r and q of 12 rows keyed by k1, k2 and k3, and s of 5
fn held_run(name: &str, sql: &str) -> usize {
    let db = Database::open(&format!("memory://grouped_join_names_alloc_{name}")).unwrap();
    for table in ["l", "r", "q"] {
        db.execute(
            &format!(
                "CREATE TABLE {table} (id INTEGER PRIMARY KEY, k1 INTEGER, k2 INTEGER, k3 INTEGER)"
            ),
            (),
        )
        .unwrap();
        db.execute(
            &format!(
                "INSERT INTO {table} SELECT g.value, g.value % 4, g.value % 2, 0 \
                 FROM generate_series(1, 12) g"
            ),
            (),
        )
        .unwrap();
    }
    db.execute("CREATE TABLE s (id INTEGER PRIMARY KEY, a INTEGER)", ())
        .unwrap();
    db.execute(
        "INSERT INTO s SELECT g.value, g.value FROM generate_series(1, 5) g",
        (),
    )
    .unwrap();
    let query = db.prepare(sql).unwrap();
    assert!(query.query(()).unwrap().count() > 0, "{sql}");
    // The fewest of three, past what a first run on this thread sets up
    (0..3)
        .map(|_| {
            let before = ALLOCATIONS.with(Cell::get);
            query.query(()).unwrap().count();
            ALLOCATIONS.with(Cell::get) - before
        })
        .min()
        .unwrap_or(0)
}

/// The most allocations a held run of each windowed join below makes, which
/// names the columns its merges hold apart on each run: 218 and 536 when
/// that copied each name it made bare and spilled the names it kept to the
/// heap, 214 and 531 renaming in place. Lower one when a change saves one
const MERGED_NAMES_RUNS: [(&str, usize); 2] = [
    (
        "SELECT k1, (SELECT MAX(s.a) FROM s), ROW_NUMBER() OVER () \
         FROM l JOIN r USING (k1, k2, k3)",
        214,
    ),
    (
        "SELECT k1, (SELECT MAX(s.a) FROM s), ROW_NUMBER() OVER () \
         FROM l RIGHT JOIN r USING (k1, k2) RIGHT JOIN q USING (k1, k2)",
        531,
    ),
];

#[test]
fn a_windowed_join_names_its_merged_columns_without_allocating_for_them() {
    let over: Vec<String> = (MERGED_NAMES_RUNS.into_iter().enumerate())
        .filter_map(|(i, (sql, most))| {
            let run = held_run(&format!("merged_names_{i}"), sql);
            (run > most).then(|| format!("{sql}: a held run allocated {run} times, at most {most}"))
        })
        .collect();
    assert!(over.is_empty(), "{}", over.join("\n"));
}

/// The process holds what it knows of a statement for every database, and a
/// database that closes on another thread leaves it
#[test]
fn a_held_run_allocates_the_same_after_another_database_closes() {
    let db = Database::open("memory://grouped_join_names_alloc_held").unwrap();
    for table in ["l", "r"] {
        db.execute(
            &format!("CREATE TABLE {table} (id INTEGER PRIMARY KEY, k INTEGER)"),
            (),
        )
        .unwrap();
        db.execute(&format!("INSERT INTO {table} VALUES (1, 1), (2, 2)"), ())
            .unwrap();
    }
    let query = db
        .prepare("SELECT k, (SELECT 1), ROW_NUMBER() OVER () FROM l JOIN r USING (k)")
        .unwrap();
    let run = || {
        let before = ALLOCATIONS.with(Cell::get);
        assert_eq!(query.query(()).unwrap().count(), 2);
        ALLOCATIONS.with(Cell::get) - before
    };
    run();
    // The fewest of three: a thread allocates twice the first time it waits
    // for a lock that another test holds
    let fewest = |close: &dyn Fn()| {
        (0..3)
            .map(|_| {
                close();
                run()
            })
            .min()
    };
    let held = fewest(&|| {});
    let database = fewest(&|| {
        std::thread::spawn(|| drop(Database::open_in_memory().unwrap()))
            .join()
            .unwrap();
    });
    assert_eq!(database, held, "after another database closed");
    let session = fewest(&|| {
        let session = db.clone();
        std::thread::spawn(|| drop(session)).join().unwrap();
    });
    assert_eq!(session, held, "after another session closed");
}

/// The allocations of a held run of `sql`, the fewest of three, over l and
/// r of 130 columns each, id and c0 to c128, three rows each
fn wide_held_run(name: &str, sql: &str) -> usize {
    let db = Database::open(&format!("memory://grouped_join_names_alloc_wide_{name}")).unwrap();
    let columns: String = (0..129).map(|i| format!(", c{i} INTEGER")).collect();
    for table in ["l", "r"] {
        db.execute(
            &format!("CREATE TABLE {table} (id INTEGER PRIMARY KEY{columns})"),
            (),
        )
        .unwrap();
        db.execute(
            &format!("INSERT INTO {table} (id, c0) SELECT g.value, 0 FROM generate_series(1, 3) g"),
            (),
        )
        .unwrap();
    }
    let query = db.prepare(sql).unwrap();
    assert_eq!(query.query(()).unwrap().count(), 3, "{sql}");
    (0..3)
        .map(|_| {
            let before = ALLOCATIONS.with(Cell::get);
            query.query(()).unwrap().count();
            ALLOCATIONS.with(Cell::get) - before
        })
        .min()
        .unwrap_or(0)
}

/// The most allocations a held run of each windowed join below makes over
/// 260 joined columns, more than the 256 its merged names mark inline:
/// 1486 and 1128 when the marks spanned every column, 1485 and 1127 with
/// no marks without a pair and marks up to the last pair column. Lower one
/// when a change saves one
const WIDE_NAMES_RUNS: [(&str, usize); 2] = [
    (
        "SELECT l.*, r.*, ROW_NUMBER() OVER (), (SELECT 1) FROM l JOIN r ON r.id = l.id",
        1485,
    ),
    (
        "SELECT l.c0, ROW_NUMBER() OVER (), (SELECT 1) FROM l JOIN r USING (id)",
        1127,
    ),
];

#[test]
fn a_wide_windowed_join_marks_its_merged_names_without_allocating() {
    let over: Vec<String> = (WIDE_NAMES_RUNS.into_iter().enumerate())
        .filter_map(|(i, (sql, most))| {
            let run = wide_held_run(&i.to_string(), sql);
            (run > most).then(|| format!("{sql}: a held run allocated {run} times, at most {most}"))
        })
        .collect();
    assert!(over.is_empty(), "{}", over.join("\n"));
}

/// The most allocations a run of the merged grouped join below makes once
/// its plan is held: 566 when its family first read the joined rows in
/// parts, its names held with the plan. Lower it when a change saves one
const MERGED_FAMILY_RUN: usize = 566;

#[test]
fn a_merged_grouped_join_read_in_parts_copies_no_column_name_for_each_run() {
    let db = Database::open("memory://grouped_join_names_alloc_merged_family").unwrap();
    for sql in [
        "CREATE TABLE l (id INTEGER PRIMARY KEY, k INTEGER)",
        "CREATE TABLE r (id INTEGER PRIMARY KEY, k INTEGER)",
        "CREATE TABLE s (id INTEGER PRIMARY KEY, a INTEGER)",
        "INSERT INTO l SELECT g.value, g.value % 4 FROM generate_series(1, 40) g",
        "INSERT INTO r SELECT g.value, g.value % 4 FROM generate_series(1, 40) g",
        "INSERT INTO s SELECT g.value, g.value FROM generate_series(1, 5) g",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let sql = "SELECT k, COUNT(*), (SELECT MAX(s.a) FROM s) FROM l JOIN r USING (k) GROUP BY k";
    let query = db.prepare(sql).unwrap();
    assert_eq!(query.query(()).unwrap().count(), 4, "{sql}");
    let before = ALLOCATIONS.with(Cell::get);
    query.query(()).unwrap().count();
    let run = ALLOCATIONS.with(Cell::get) - before;
    assert!(
        run <= MERGED_FAMILY_RUN,
        "{sql}: a held run allocated {run} times, at most {MERGED_FAMILY_RUN} before"
    );
}

#[test]
fn a_grouped_using_join_reserves_no_second_value_slot_for_the_same_column() {
    let db = Database::open("memory://grouped_join_names_alloc_value_slots").unwrap();
    for sql in [
        "CREATE TABLE l (id INTEGER PRIMARY KEY, k INTEGER)",
        "CREATE TABLE r (rid INTEGER PRIMARY KEY, k INTEGER)",
        "INSERT INTO l SELECT value, 1 FROM generate_series(1, 512)",
        "INSERT INTO r VALUES (1, 1)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let mut allocations = Vec::new();
    for (keys, scalar) in [("k", ""), ("k, l.k", ""), ("k, l.k", ", (SELECT 0)")] {
        let sql = format!("SELECT k, COUNT(*){scalar} FROM l JOIN r USING (k) GROUP BY {keys}");
        let query = db.prepare(&sql).unwrap();
        assert_eq!(query.query(()).unwrap().count(), 1, "{sql}");
        WIDTH_ALLOCATIONS.with(|watch| watch.set((5 * std::mem::size_of::<stoolap::Value>(), 0)));
        let mut rows = query.query(()).unwrap();
        assert_eq!(rows.next().unwrap().unwrap().get::<i64>(1).unwrap(), 512);
        assert!(rows.next().is_none());
        let (_, count) = WIDTH_ALLOCATIONS.with(|watch| watch.replace((0, 0)));
        allocations.push((sql, count));
    }
    assert!(
        allocations.iter().all(|(_, count)| *count < 64),
        "{allocations:?}"
    );
}
