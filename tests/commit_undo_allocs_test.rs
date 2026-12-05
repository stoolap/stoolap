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

//! Recording the index undo log at commit must not allocate for a
//! single-row statement; this pins the allocation count of a prepared
//! INSERT so the commit path cannot quietly grow again.
//!
//! Under `test-filedb` a memory DSN opens a file database, whose commit
//! also writes the WAL, so the count means something else there.

// The jemalloc feature, on by default, sets the library's own global allocator
#![cfg(all(not(feature = "jemalloc"), not(feature = "test-filedb")))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use stoolap::Database;

static ALLOCS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);

/// The counter is process-wide, so the tests in this file never overlap
static SERIAL: Mutex<()> = Mutex::new(());

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Allocations per prepared single-row INSERT into a table with only its
/// primary key index, measured after a warm-up
fn allocs_per_insert(db: &Database) -> f64 {
    let stmt = db.prepare("INSERT INTO t VALUES (?, ?, ?)").unwrap();
    let mut next = 0i64;
    for _ in 0..200 {
        stmt.execute((next, "k", next)).unwrap();
        next += 1;
    }
    let reps = 1000i64;
    let before = ALLOCS.load(Ordering::Relaxed);
    for _ in 0..reps {
        stmt.execute((next, "k", next)).unwrap();
        next += 1;
    }
    (ALLOCS.load(Ordering::Relaxed) - before) as f64 / reps as f64
}

#[test]
fn single_row_insert_commit_records_its_undo_without_allocating() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let db = Database::open("memory://commit_undo_allocs").unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, k TEXT NOT NULL, v INTEGER)",
        (),
    )
    .unwrap();
    let per_insert = allocs_per_insert(&db);
    eprintln!("allocations per prepared single-row INSERT: {per_insert:.2}");
    // 20 with the undo log recorded through fresh vectors, 13 with the
    // index keys moved into it; anything above 16 means the commit path
    // allocates per statement again
    assert!(
        per_insert <= 16.0,
        "a prepared single-row INSERT allocates {per_insert:.1} times"
    );
}

/// Allocations per COMMIT of an explicit transaction that inserted one row
/// into each of three tables, measured after a warm-up
fn allocs_per_three_table_commit(db: &Database) -> f64 {
    let run = |n: i64| {
        db.execute("BEGIN", ()).unwrap();
        for t in ["a", "b", "c"] {
            db.execute(&format!("INSERT INTO {t} VALUES ({n}, 1)"), ())
                .unwrap();
        }
        let before = ALLOCS.load(Ordering::Relaxed);
        db.execute("COMMIT", ()).unwrap();
        ALLOCS.load(Ordering::Relaxed) - before
    };
    for n in 0..200 {
        run(n);
    }
    let reps = 1000i64;
    let mut total = 0;
    for n in 200..200 + reps {
        total += run(n);
    }
    total as f64 / reps as f64
}

#[test]
fn a_three_table_commit_keeps_its_publish_state_inline() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let db = Database::open("memory://commit_undo_allocs_three_tables").unwrap();
    for t in ["a", "b", "c"] {
        db.execute(
            &format!("CREATE TABLE {t} (id INTEGER PRIMARY KEY, v INTEGER)"),
            (),
        )
        .unwrap();
    }
    let per_commit = allocs_per_three_table_commit(&db);
    eprintln!("allocations per three-table COMMIT: {per_commit:.2}");
    // 20 with the undo log recorded through fresh vectors, 7 with the hold
    // at inline capacity one spilling twice, 3 with four tables inline
    assert!(
        per_commit <= 4.0,
        "a three-table COMMIT allocates {per_commit:.1} times"
    );
}

/// Allocations of the COMMIT of a transaction that deletes `rows` committed
/// rows, and with `fresh` also a row it inserted itself
fn allocs_of_delete_commit(rows: i64, fresh: bool) -> u64 {
    let db = Database::open(&format!(
        "memory://commit_undo_allocs_delete_{rows}_{fresh}"
    ))
    .unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER)", ())
        .unwrap();
    db.execute("CREATE UNIQUE INDEX t_k ON t (k)", ()).unwrap();
    db.execute(
        &format!("INSERT INTO t SELECT g.value, g.value FROM generate_series(1, {rows}) g"),
        (),
    )
    .unwrap();
    db.execute("BEGIN", ()).unwrap();
    if fresh {
        db.execute("INSERT INTO t VALUES (0, 0)", ()).unwrap();
    }
    db.execute("DELETE FROM t", ()).unwrap();
    let before = ALLOCS.load(Ordering::Relaxed);
    db.execute("COMMIT", ()).unwrap();
    ALLOCS.load(Ordering::Relaxed) - before
}

/// A row the transaction inserted and deleted beside committed rows it
/// deletes adds the same allocations to the commit for few rows as for many:
/// its undo keeps the removals it shares, not a copy of the others' keys
#[test]
fn a_fresh_row_deleted_beside_committed_rows_adds_no_allocation_per_row() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let added = |rows: i64| {
        let (mixed, held) = (
            allocs_of_delete_commit(rows, true),
            allocs_of_delete_commit(rows, false),
        );
        mixed.checked_sub(held)
    };
    let (few, many) = (added(200), added(1600));
    assert!(few.is_some(), "{few:?}");
    assert_eq!(few, many, "allocations the fresh row adds to the COMMIT");
}

/// Another transaction's publication waiting for its end leaves the
/// allocations of every other commit as they are
#[test]
fn a_parked_publication_leaves_other_commits_alone() {
    use std::sync::Arc;
    use stoolap::core::{Row, Value};
    use stoolap::storage::mvcc::version_store::TransactionVersionStore;
    use stoolap::storage::mvcc::MVCCTable;
    use stoolap::storage::traits::{Engine, Table};

    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let table = |name: &str| {
        let db = Database::open(&format!("memory://commit_undo_allocs_{name}")).unwrap();
        db.execute(
            "CREATE TABLE t (id INTEGER PRIMARY KEY, k TEXT NOT NULL, v INTEGER)",
            (),
        )
        .unwrap();
        db
    };
    let alone = allocs_per_insert(&table("unparked"));
    let db = table("parked");
    let txn = db.engine().begin_transaction().unwrap();
    let store = db.engine().get_version_store("t").unwrap();
    let local = TransactionVersionStore::new(Arc::clone(&store), txn.id());
    let mut handle = MVCCTable::new(txn.id(), store, local);
    handle
        .insert(Row::from(vec![
            Value::Integer(-1),
            Value::text("parked"),
            Value::Integer(0),
        ]))
        .unwrap();
    handle
        .txn_versions()
        .unwrap()
        .write_store()
        .commit()
        .unwrap();
    drop(handle);
    let beside = allocs_per_insert(&db);
    drop(txn);
    assert_eq!(
        alone, beside,
        "allocations per INSERT alone and beside a parked publication"
    );
}

/// Bytes the rollback of a transaction allocates that published `rows`
/// rows it inserted and deleted outside its commit, with `unique` a unique
/// index beside the primary key's
fn rollback_bytes_of_unheld_rows(rows: i64, unique: bool) -> u64 {
    use std::sync::Arc;
    use stoolap::core::{Row, Value};
    use stoolap::storage::mvcc::version_store::TransactionVersionStore;
    use stoolap::storage::mvcc::MVCCTable;
    use stoolap::storage::traits::{Engine, Table};

    let db = Database::open(&format!(
        "memory://commit_undo_allocs_unheld_{rows}_{unique}"
    ))
    .unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER)", ())
        .unwrap();
    if unique {
        db.execute("CREATE UNIQUE INDEX t_k ON t (k)", ()).unwrap();
    }
    let mut txn = db.engine().begin_transaction().unwrap();
    let store = db.engine().get_version_store("t").unwrap();
    let local = TransactionVersionStore::new(Arc::clone(&store), txn.id());
    let mut handle = MVCCTable::new(txn.id(), store, local);
    let ids: Vec<i64> = (1..=rows).collect();
    for &id in &ids {
        handle
            .insert(Row::from(vec![Value::Integer(id), Value::Integer(id)]))
            .unwrap();
    }
    handle.delete_by_row_ids(&ids).unwrap();
    handle
        .txn_versions()
        .unwrap()
        .write_store()
        .commit()
        .unwrap();
    drop(handle);
    let before = BYTES.load(Ordering::Relaxed);
    txn.rollback().unwrap();
    BYTES.load(Ordering::Relaxed) - before
}

/// An index whose keys the rolled back rows never held adds the same bytes
/// to the rollback for few rows as for many: its undo puts nothing back,
/// so it sizes nothing by the rows
#[test]
fn an_undo_with_no_key_to_put_back_sizes_nothing_by_the_rows() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let added = |rows: i64| {
        let (with, without) = (
            rollback_bytes_of_unheld_rows(rows, true),
            rollback_bytes_of_unheld_rows(rows, false),
        );
        with.checked_sub(without)
    };
    let (few, many) = (added(200), added(1600));
    assert!(few.is_some(), "{few:?}");
    assert_eq!(few, many, "bytes the unique index adds to the ROLLBACK");
}
