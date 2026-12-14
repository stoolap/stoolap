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

//! A plain UPDATE that leaves a matched row stored as it is claims the row
//! until its transaction ends and writes nothing: no version, so a
//! snapshot older than its commit may still write the row

#![cfg(feature = "test-failpoints")]

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;

use stoolap::core::IsolationLevel;
use stoolap::test_failpoints;
use stoolap::{ApiTransaction as Transaction, Database, Error};

#[derive(Clone, Copy, Debug)]
enum Place {
    /// An in-memory database's hot store
    Memory,
    /// A persistent database's hot store
    Hot,
    /// A persistent database's volume
    Sealed,
}

const PLACES: [Place; 3] = [Place::Memory, Place::Hot, Place::Sealed];

/// Leaves row 1 of t as it is. Found by its unique key: an UPDATE of one
/// primary key takes the compiled key path, which writes the row
const SAME: &str = "UPDATE t SET v = 10 WHERE k = 1";

/// t holds (1, 10, 1), (2, 20, 2), (3, 30, 3) with `k` unique, u holds (1, 0)
fn open(place: Place) -> (Database, Option<tempfile::TempDir>) {
    let dir = match place {
        Place::Memory => None,
        Place::Hot | Place::Sealed => Some(tempfile::tempdir().unwrap()),
    };
    let db = match &dir {
        None => Database::open(&format!("memory://unchanged_update_claim_{}", unique())),
        Some(dir) => Database::open(&dsn(dir.path())),
    }
    .unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER, k INTEGER UNIQUE)",
        "INSERT INTO t VALUES (1, 10, 1), (2, 20, 2), (3, 30, 3)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY, w INTEGER)",
        "INSERT INTO u VALUES (1, 0)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    if matches!(place, Place::Sealed) {
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    (db, dir)
}

fn dsn(dir: &Path) -> String {
    format!(
        "file://{}?checkpoint_interval=3600&sync_mode=full",
        dir.display()
    )
}

fn unique() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// Whether another transaction's `sql` is refused as a write conflict
fn refused(db: &Database, sql: &str) -> bool {
    let mut other = db.begin().unwrap();
    let result = other.execute(sql, ());
    let _ = other.rollback();
    match result {
        Ok(_) => false,
        Err(Error::WriteConflict { .. }) => true,
        Err(other) => panic!("{sql}: {other:?}"),
    }
}

/// Whether `run`, committed, wrote row 1 of t: a snapshot taken before it
/// then conflicts writing the row
fn writes_row_one(db: &Database, run: impl FnOnce(&mut Transaction)) -> bool {
    let mut old = db
        .begin_with_isolation(IsolationLevel::SnapshotIsolation)
        .unwrap();
    old.query("SELECT v FROM t", ()).unwrap().for_each(drop);
    let mut txn = db.begin().unwrap();
    run(&mut txn);
    txn.commit().unwrap();
    old_write_conflicts(old, "UPDATE t SET v = v + 100 WHERE id = 1")
}

/// Whether `old` conflicts writing `sql`, at the statement or its commit
fn old_write_conflicts(mut old: Transaction, sql: &str) -> bool {
    let written = old.execute(sql, ()).and_then(|_| old.commit());
    let _ = old.rollback();
    match written {
        Ok(()) => false,
        Err(Error::WriteConflict { .. }) => true,
        Err(other) => panic!("{sql}: {other:?}"),
    }
}

fn values(db: &Database) -> Vec<(i64, i64)> {
    db.query("SELECT id, v FROM t ORDER BY id", ())
        .unwrap()
        .map(|row| {
            let row = row.unwrap();
            (row.get::<i64>(0).unwrap(), row.get::<i64>(1).unwrap())
        })
        .collect()
}

#[test]
fn a_row_left_as_it_is_is_held_while_its_transaction_is_open() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in PLACES {
        let (db, _dir) = open(place);
        let mut a = db.begin().unwrap();
        let counts = a.execute_counts(SAME, ()).unwrap();
        assert_eq!((counts.matched, counts.changed), (1, 0), "{place:?}");
        let returned: Vec<i64> = a
            .query("UPDATE t SET v = 10 WHERE k = 1 RETURNING v", ())
            .unwrap()
            .map(|row| row.unwrap().get::<i64>(0).unwrap())
            .collect();
        assert_eq!(returned, [10], "{place:?}");
        assert!(
            refused(&db, "UPDATE t SET v = 11 WHERE id = 1"),
            "{place:?}"
        );
        assert!(refused(&db, "DELETE FROM t WHERE id = 1"), "{place:?}");
        a.commit().unwrap();
        assert!(
            !refused(&db, "UPDATE t SET v = 11 WHERE id = 1"),
            "{place:?}"
        );
        assert_eq!(values(&db), [(1, 10), (2, 20), (3, 30)], "{place:?}");
    }
}

#[test]
fn an_older_snapshot_writes_a_row_a_commit_left_as_it_was() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in PLACES {
        let (db, _dir) = open(place);
        let same = |txn: &mut Transaction| {
            txn.execute(SAME, ()).unwrap();
        };
        assert!(!writes_row_one(&db, same), "{place:?}");
        let changed = |txn: &mut Transaction| {
            txn.execute("UPDATE t SET v = 11 WHERE id = 1", ()).unwrap();
        };
        assert!(writes_row_one(&db, changed), "{place:?}");
        // 11 -> 10 -> 11 between the snapshot and its write is two writes
        let back_and_forth = |txn: &mut Transaction| {
            txn.execute(SAME, ()).unwrap();
            txn.execute("UPDATE t SET v = 11 WHERE id = 1", ()).unwrap();
        };
        assert!(writes_row_one(&db, back_and_forth), "{place:?}");
    }
}

#[test]
fn a_value_changed_back_since_a_snapshot_still_conflicts() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in PLACES {
        let (db, _dir) = open(place);
        let mut old = db
            .begin_with_isolation(IsolationLevel::SnapshotIsolation)
            .unwrap();
        old.query("SELECT v FROM t", ()).unwrap().for_each(drop);
        db.execute("UPDATE t SET v = 11 WHERE id = 1", ()).unwrap();
        db.execute(SAME, ()).unwrap();
        // The snapshot reads 10, as the row is now; the writes between count
        assert!(old_write_conflicts(old, SAME), "{place:?}");
    }
}

#[test]
fn a_held_row_is_free_once_rollback_statement_error_or_savepoint_undo_it() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in PLACES {
        let (db, _dir) = open(place);
        let free = |db: &Database| !refused(db, "UPDATE t SET v = 11 WHERE id = 1");

        let mut a = db.begin().unwrap();
        a.execute(SAME, ()).unwrap();
        a.rollback().unwrap();
        assert!(free(&db), "{place:?}: rollback");

        // Rows 1 and 3 keep their key; row 2 takes row 1's and fails
        let mut a = db.begin().unwrap();
        let failed = a.execute("UPDATE t SET k = CASE WHEN id = 2 THEN 1 ELSE k END", ());
        assert!(failed.is_err(), "{place:?}: {failed:?}");
        assert!(free(&db), "{place:?}: statement error");
        assert!(
            !refused(&db, "UPDATE t SET v = 31 WHERE id = 3"),
            "{place:?}: statement error"
        );
        a.rollback().unwrap();

        let mut a = db.begin().unwrap();
        a.execute("SAVEPOINT s", ()).unwrap();
        a.execute(SAME, ()).unwrap();
        a.execute("ROLLBACK TO SAVEPOINT s", ()).unwrap();
        assert!(free(&db), "{place:?}: savepoint");
        a.rollback().unwrap();
        assert_eq!(values(&db), [(1, 10), (2, 20), (3, 30)], "{place:?}");
    }
}

#[test]
fn a_savepoint_undo_keeps_a_row_held_before_it() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in PLACES {
        let (db, _dir) = open(place);
        // A write of the held row after the savepoint, undone
        let mut a = db.begin().unwrap();
        a.execute(SAME, ()).unwrap();
        a.execute("SAVEPOINT s", ()).unwrap();
        a.execute("UPDATE t SET v = 12 WHERE id = 1", ()).unwrap();
        a.execute("ROLLBACK TO SAVEPOINT s", ()).unwrap();
        assert!(
            refused(&db, "UPDATE t SET v = 11 WHERE id = 1"),
            "{place:?}"
        );
        a.commit().unwrap();
        assert_eq!(values(&db)[0], (1, 10), "{place:?}");

        // Held again after the savepoint: the first hold stays
        let mut a = db.begin().unwrap();
        a.execute(SAME, ()).unwrap();
        a.execute("SAVEPOINT s", ()).unwrap();
        a.execute(SAME, ()).unwrap();
        a.execute("ROLLBACK TO SAVEPOINT s", ()).unwrap();
        assert!(
            refused(&db, "UPDATE t SET v = 11 WHERE id = 1"),
            "{place:?}"
        );
        a.rollback().unwrap();
        assert!(
            !refused(&db, "UPDATE t SET v = 11 WHERE id = 1"),
            "{place:?}"
        );
    }
}

/// `a` holds row 1 of t and writes `other`; the commit is held before it
/// becomes visible, where row 1 must still be refused
fn held_until_visible(db: &Database, others: &[&str]) -> bool {
    let refused_then = Rc::new(RefCell::new(None));
    let slot = Rc::clone(&refused_then);
    let probe = db.clone();
    let mut a = db.begin().unwrap();
    a.execute(SAME, ()).unwrap();
    for other in others {
        a.execute(other, ()).unwrap();
    }
    test_failpoints::before_commit_visible(move || {
        *slot.borrow_mut() = Some(refused(&probe, "UPDATE t SET v = 11 WHERE id = 1"));
    });
    a.commit().unwrap();
    let refused_then = refused_then.borrow_mut().take();
    refused_then.unwrap()
}

#[test]
fn a_commit_that_writes_elsewhere_keeps_a_held_row_until_it_is_visible() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in PLACES {
        let (db, _dir) = open(place);
        assert!(
            held_until_visible(&db, &["UPDATE u SET w = 1 WHERE id = 1"]),
            "{place:?}: another table"
        );
        assert!(
            held_until_visible(&db, &["UPDATE t SET v = 21 WHERE id = 2"]),
            "{place:?}: the same table"
        );
        // An undone write of the held row leaves its claim among the writes
        // the commit of the table's other rows lets go
        let undone = [
            "SAVEPOINT s",
            "UPDATE t SET v = 12 WHERE k = 1",
            "ROLLBACK TO SAVEPOINT s",
            "UPDATE t SET v = 22 WHERE id = 2",
        ];
        assert!(held_until_visible(&db, &undone), "{place:?}: undone write");
        assert!(
            !refused(&db, "UPDATE t SET v = 11 WHERE id = 1"),
            "{place:?}"
        );
        assert_eq!(values(&db), [(1, 10), (2, 22), (3, 30)], "{place:?}");
    }
}

#[test]
fn a_commit_whose_marker_fails_lets_a_held_row_go() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in [Place::Hot, Place::Sealed] {
        let (db, dir) = open(place);
        let own = dir.as_ref().unwrap().path().to_path_buf();
        let refused_then = Rc::new(RefCell::new(None));
        let slot = Rc::clone(&refused_then);
        let probe = db.clone();
        let mut a = db.begin().unwrap();
        a.execute(SAME, ()).unwrap();
        a.execute("UPDATE u SET w = 1 WHERE id = 1", ()).unwrap();
        test_failpoints::before_commit_marker(move || {
            *slot.borrow_mut() = Some(refused(&probe, "UPDATE t SET v = 11 WHERE id = 1"));
            test_failpoints::fail_wal_syncs_under(Some(&own));
        });
        let committed = a.commit();
        test_failpoints::fail_wal_syncs_under(None);
        assert!(committed.is_err(), "{place:?}: {committed:?}");
        assert_eq!(refused_then.borrow_mut().take(), Some(true), "{place:?}");
        assert!(
            !refused(&db, "UPDATE t SET v = 11 WHERE id = 1"),
            "{place:?}"
        );
    }
}

#[test]
fn a_write_committed_between_the_read_and_the_hold_conflicts() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in PLACES {
        let (db, _dir) = open(place);
        let writer = db.clone();
        let write = move || {
            writer
                .execute("UPDATE t SET v = 11 WHERE id = 1", ())
                .unwrap();
        };
        match place {
            Place::Memory | Place::Hot => test_failpoints::before_same_rows_held(write),
            Place::Sealed => test_failpoints::after_cold_round_prepared(write),
        }
        // The statement changes no row it read
        let held = db.execute(SAME, ());
        assert!(
            matches!(held, Err(Error::WriteConflict { .. })),
            "{place:?}: {held:?}"
        );
        assert_eq!(values(&db)[0], (1, 11), "{place:?}");
        assert!(
            !refused(&db, "UPDATE t SET v = 12 WHERE id = 1"),
            "{place:?}"
        );
    }
}

#[test]
fn a_held_row_the_transaction_then_changes_or_deletes_is_written() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in PLACES {
        let (db, _dir) = open(place);
        let mut a = db.begin().unwrap();
        a.execute(SAME, ()).unwrap();
        a.execute("UPDATE t SET v = 12 WHERE id = 1", ()).unwrap();
        a.execute("UPDATE t SET v = 20 WHERE id = 2", ()).unwrap();
        a.execute("DELETE FROM t WHERE id = 2", ()).unwrap();
        a.commit().unwrap();
        assert_eq!(values(&db), [(1, 12), (3, 30)], "{place:?}");
        assert!(
            !refused(&db, "UPDATE t SET v = 13 WHERE id = 1"),
            "{place:?}"
        );
    }
}

#[test]
fn a_value_stored_otherwise_is_written() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in PLACES {
        let (db, _dir) = open(place);
        db.execute("CREATE TABLE f (id INTEGER PRIMARY KEY, x FLOAT)", ())
            .unwrap();
        db.execute("INSERT INTO f VALUES (1, 0.0)", ()).unwrap();
        if matches!(place, Place::Sealed) {
            db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        }
        let mut a = db.begin().unwrap();
        // -0.0 equals 0.0, so no value changed, yet its sign is stored
        let counts = a
            .execute_counts("UPDATE f SET x = -0.0 WHERE id >= 1", ())
            .unwrap();
        assert_eq!((counts.matched, counts.changed), (1, 0), "{place:?}");
        a.commit().unwrap();
        let x: f64 = db.query_one("SELECT x FROM f WHERE id = 1", ()).unwrap();
        assert!(x == 0.0 && x.is_sign_negative(), "{place:?}: {x}");
    }
}

#[test]
fn a_checkpoint_while_a_row_is_held_keeps_the_hold_and_the_rows() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in [Place::Hot, Place::Sealed] {
        let (db, dir) = open(place);
        let mut a = db.begin().unwrap();
        a.execute(SAME, ()).unwrap();
        // Two seals of new rows; the second may merge the volumes
        for id in [4, 5] {
            db.execute(&format!("INSERT INTO t VALUES ({id}, {id}0, {id})"), ())
                .unwrap();
            db.execute("PRAGMA CHECKPOINT", ()).unwrap();
            assert!(
                refused(&db, "UPDATE t SET v = 11 WHERE id = 1"),
                "{place:?}"
            );
        }
        a.commit().unwrap();
        assert!(
            !refused(&db, "UPDATE t SET v = 11 WHERE id = 1"),
            "{place:?}"
        );
        let expected = [(1, 10), (2, 20), (3, 30), (4, 40), (5, 50)];
        assert_eq!(values(&db), expected, "{place:?}");
        db.close().unwrap();
        let db = Database::open(&dsn(dir.as_ref().unwrap().path())).unwrap();
        assert_eq!(values(&db), expected, "{place:?}: reopened");
    }
}

#[test]
fn a_commit_of_rows_left_as_they_are_adds_nothing_to_the_log() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in [Place::Hot, Place::Sealed] {
        let (db, dir) = open(place);
        let size = || dir_size(dir.as_ref().unwrap().path());
        let before = size();
        let mut a = db.begin().unwrap();
        a.execute("UPDATE t SET v = v WHERE id < 3", ()).unwrap();
        a.commit().unwrap();
        db.execute(SAME, ()).unwrap();
        assert_eq!(size(), before, "{place:?}");
    }
}

fn dir_size(dir: &Path) -> u64 {
    std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| {
            let entry = entry.unwrap();
            let meta = entry.metadata().unwrap();
            match meta.is_dir() {
                true => dir_size(&entry.path()),
                false => meta.len(),
            }
        })
        .sum()
}

#[test]
fn upsert_key_move_and_compiled_key_update_write_as_before() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in PLACES {
        let (db, _dir) = open(place);
        let upsert = |txn: &mut Transaction| {
            txn.execute(
                "INSERT INTO t VALUES (1, 10, 1) ON CONFLICT (id) DO UPDATE SET v = 10",
                (),
            )
            .unwrap();
        };
        assert!(writes_row_one(&db, upsert), "{place:?}: upsert");
        let compiled = |txn: &mut Transaction| {
            for _ in 0..3 {
                txn.execute("UPDATE t SET v = $1 WHERE id = $2", (10, 1))
                    .unwrap();
            }
        };
        assert!(
            writes_row_one(&db, compiled),
            "{place:?}: compiled key update"
        );
        // A key that moves to its own value leaves the row as it is
        let mut a = db.begin().unwrap();
        a.execute("UPDATE t SET id = 3 WHERE k = 3", ()).unwrap();
        assert!(
            refused(&db, "UPDATE t SET v = 31 WHERE id = 3"),
            "{place:?}"
        );
        a.execute("UPDATE t SET id = 9 WHERE k = 3", ()).unwrap();
        a.commit().unwrap();
        assert_eq!(values(&db), [(1, 10), (2, 20), (9, 30)], "{place:?}");
    }
}

#[test]
fn a_key_moved_to_its_own_value_holds_the_row() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in PLACES {
        let (db, _dir) = open(place);
        let kept = |txn: &mut Transaction| {
            txn.execute("UPDATE t SET id = 1 WHERE k = 1", ()).unwrap();
        };
        assert!(!writes_row_one(&db, kept), "{place:?}");
    }
}
