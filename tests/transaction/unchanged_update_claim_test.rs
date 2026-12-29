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
use std::sync::mpsc;
use std::time::Duration;

use stoolap::core::{IsolationLevel, Row, Value};
use stoolap::executor::{Deadline, DeadlineSite};
use stoolap::storage::traits::{Engine, SetRow, Table};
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

/// Leaves row 1 of t as it is. Found by its unique key, so it takes the
/// general path; `KEY_SAME` takes the compiled key path
const SAME: &str = "UPDATE t SET v = 10 WHERE k = 1";

/// `SAME` by its primary key, which an UPDATE of one row runs compiled
const KEY_SAME: &str = "UPDATE t SET v = 10 WHERE id = 1";

/// t holds (1, 10, 1), (2, 20, 2), (3, 30, 3) with `k` unique, u holds (1, 0)
/// Bind the directory first so the database closes before it is removed.
fn open(place: Place) -> (Option<tempfile::TempDir>, Database) {
    open_with(place, "")
}

/// `open` with `options` added to a file database's DSN
fn open_with(place: Place, options: &str) -> (Option<tempfile::TempDir>, Database) {
    let dir = match place {
        Place::Memory => None,
        Place::Hot | Place::Sealed => Some(tempfile::tempdir().unwrap()),
    };
    let db = match &dir {
        None => Database::open(&format!("memory://unchanged_update_claim_{}", unique())),
        Some(dir) => Database::open(&format!("{}{options}", dsn(dir.path()))),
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
    (dir, db)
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
        let (_dir, db) = open(place);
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
        let (_dir, db) = open(place);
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
        let (_dir, db) = open(place);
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
        let (_dir, db) = open(place);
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
        let (_dir, db) = open(place);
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
        let (_dir, db) = open(place);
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
        // The table holding it then publishes nothing
        let undone_elsewhere = [
            "SAVEPOINT s",
            "UPDATE t SET v = 12 WHERE k = 1",
            "ROLLBACK TO SAVEPOINT s",
            "UPDATE u SET w = 2 WHERE id = 1",
        ];
        assert!(
            held_until_visible(&db, &undone_elsewhere),
            "{place:?}: undone write, another table written"
        );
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
        let (dir, db) = open(place);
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
        let (_dir, db) = open(place);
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
        let (_dir, db) = open(place);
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
        let (_dir, db) = open(place);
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
fn a_sealed_row_stored_otherwise_in_a_new_volume_since_the_read_conflicts() {
    let _guard = test_failpoints::FailpointGuard::new();
    let (_dir, db) = open(Place::Sealed);
    db.execute("CREATE TABLE f (id INTEGER PRIMARY KEY, x FLOAT)", ())
        .unwrap();
    db.execute("INSERT INTO f VALUES (1, 0.0)", ()).unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let writer = db.clone();
    let fired = Rc::new(RefCell::new(false));
    let fired_in_hook = Rc::clone(&fired);
    // Between the read and the claim the row is written as -0.0, equal to
    // 0.0 but stored otherwise, and sealed into a new volume
    test_failpoints::after_cold_round_prepared(move || {
        writer
            .execute("UPDATE f SET x = -0.0 WHERE id >= 1", ())
            .unwrap();
        writer.execute("PRAGMA CHECKPOINT", ()).unwrap();
        *fired_in_hook.borrow_mut() = true;
    });
    let held = db.execute("UPDATE f SET x = 0.0 WHERE id >= 1", ());
    assert!(*fired.borrow());
    assert!(matches!(held, Err(Error::WriteConflict { .. })), "{held:?}");
    let x: f64 = db.query_one("SELECT x FROM f WHERE id = 1", ()).unwrap();
    assert!(x == 0.0 && x.is_sign_negative(), "{x}");
}

#[test]
fn an_assignment_is_compared_after_it_takes_the_column_type() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in PLACES {
        let (_dir, db) = open(place);
        db.execute("CREATE TABLE f (id INTEGER PRIMARY KEY, x FLOAT)", ())
            .unwrap();
        db.execute("INSERT INTO f VALUES (1, 1.0)", ()).unwrap();
        if matches!(place, Place::Sealed) {
            db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        }
        // 10.0 is stored in INTEGER v as 10 and 1 in FLOAT x as 1.0: the
        // rows are left as they are, so held
        for (sql, other) in [
            (
                "UPDATE t SET v = 10.0 WHERE k = 1",
                "UPDATE t SET v = 11 WHERE id = 1",
            ),
            (
                "UPDATE f SET x = 1 WHERE id >= 1",
                "UPDATE f SET x = 2.0 WHERE id = 1",
            ),
        ] {
            let mut a = db.begin().unwrap();
            a.execute(sql, ()).unwrap();
            assert!(refused(&db, other), "{place:?}: {sql}");
            a.commit().unwrap();
        }
        assert!(!writes_row_one(&db, |txn| {
            txn.execute("UPDATE t SET v = 10.0 WHERE k = 1", ())
                .unwrap();
        }));
        let x: f64 = db.query_one("SELECT x FROM f WHERE id = 1", ()).unwrap();
        assert_eq!(x, 1.0, "{place:?}");
    }
}

#[test]
fn checks_and_key_actions_see_a_row_left_as_it_is_as_before() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in PLACES {
        let (_dir, db) = open(place);
        for sql in [
            "CREATE TABLE p (id INTEGER PRIMARY KEY, code INTEGER UNIQUE, n INTEGER CHECK (n > 0))",
            "CREATE TABLE cc (id INTEGER PRIMARY KEY, pc INTEGER REFERENCES p(code) ON UPDATE CASCADE ON DELETE CASCADE)",
            "CREATE TABLE cn (id INTEGER PRIMARY KEY, pc INTEGER REFERENCES p(code) ON UPDATE SET NULL ON DELETE SET NULL)",
            "INSERT INTO p VALUES (1, 7, 5)",
            "INSERT INTO cc VALUES (1, 7)",
            "INSERT INTO cn VALUES (1, 7)",
        ] {
            db.execute(sql, ()).unwrap();
        }
        if matches!(place, Place::Sealed) {
            db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        }
        let mut a = db.begin().unwrap();
        // The referenced key and the checked column set to what they hold
        let counts = a
            .execute_counts("UPDATE p SET code = 7, n = 5 WHERE n > 0", ())
            .unwrap();
        assert_eq!((counts.matched, counts.changed), (1, 0), "{place:?}");
        assert!(refused(&db, "DELETE FROM p WHERE id = 1"), "{place:?}");
        // The check still judges a row the statement changes
        assert!(a.execute("UPDATE p SET n = 0 WHERE n > 0", ()).is_err());
        a.commit().unwrap();
        let children = |table: &str| -> Option<i64> {
            db.query_one(&format!("SELECT pc FROM {table} WHERE id = 1"), ())
                .unwrap()
        };
        assert_eq!(children("cc"), Some(7), "{place:?}");
        assert_eq!(children("cn"), Some(7), "{place:?}");
        // The key actions still run for a row that changes
        db.execute("UPDATE p SET code = 8 WHERE n > 0", ()).unwrap();
        assert_eq!(children("cc"), Some(8), "{place:?}");
        assert_eq!(children("cn"), None, "{place:?}");
        db.execute("DELETE FROM p WHERE id = 1", ()).unwrap();
        let left: i64 = db.query_one("SELECT COUNT(*) FROM cc", ()).unwrap();
        assert_eq!(left, 0, "{place:?}");
    }
}

#[test]
fn a_checkpoint_and_a_compaction_while_a_row_is_held_keep_the_hold_and_the_rows() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in [Place::Hot, Place::Sealed] {
        let (dir, db) = open_with(place, "&compact_threshold=2");
        let mut a = db.begin().unwrap();
        a.execute(SAME, ()).unwrap();
        let before = volumes_of_t(&db);
        // Each seal of a new row makes a second volume, which the
        // checkpoint compacts with the first
        for id in [4, 5] {
            db.execute(&format!("INSERT INTO t VALUES ({id}, {id}0, {id})"), ())
                .unwrap();
            db.execute("PRAGMA CHECKPOINT", ()).unwrap();
            assert!(
                refused(&db, "UPDATE t SET v = 11 WHERE id = 1"),
                "{place:?}"
            );
        }
        // The rows lie in one volume a compaction wrote while row 1 was
        // held: sealed row 1 with them, hot row 1 left hot by the seal
        let rows = match place {
            Place::Sealed => 5,
            _ => 4,
        };
        let after = volumes_of_t(&db);
        assert!(
            matches!(after[..], [(segment, n)] if n == rows && before.iter().all(|(old, _)| *old != segment)),
            "{place:?}: {before:?} -> {after:?}"
        );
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
        let (dir, db) = open(place);
        let size = || dir_size(dir.as_ref().unwrap().path());
        let before = size();
        let mut a = db.begin().unwrap();
        a.execute("UPDATE t SET v = v WHERE id < 3", ()).unwrap();
        a.commit().unwrap();
        db.execute(SAME, ()).unwrap();
        assert_eq!(size(), before, "{place:?}");
    }
}

/// (segment id, rows) of every volume of t
fn volumes_of_t(db: &Database) -> Vec<(i64, i64)> {
    db.query("PRAGMA VOLUME_STATS", ())
        .unwrap()
        .map(|row| row.unwrap())
        .filter(|row| row.get::<String>(0).unwrap() == "t")
        .map(|row| (row.get::<i64>(1).unwrap(), row.get::<i64>(3).unwrap()))
        .collect()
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
fn a_key_move_writes_as_before() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in PLACES {
        let (_dir, db) = open(place);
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
        let (_dir, db) = open(place);
        let kept = |txn: &mut Transaction| {
            txn.execute("UPDATE t SET id = 1 WHERE k = 1", ()).unwrap();
        };
        assert!(!writes_row_one(&db, kept), "{place:?}");
    }
}

#[test]
fn a_failed_delete_keeps_the_claim_of_a_row_held_before_it() {
    let _guard = test_failpoints::FailpointGuard::new();
    // The delete's misread writer names a hot row
    for place in [Place::Memory, Place::Hot] {
        let (_dir, db) = open(place);
        let mut a = db.begin().unwrap();
        a.execute(SAME, ()).unwrap();
        test_failpoints::misread_delete_writer(1);
        let deleted = a.execute("DELETE FROM t WHERE k = 1", ());
        assert!(
            matches!(deleted, Err(Error::WriteConflict { .. })),
            "{place:?}: {deleted:?}"
        );
        assert!(
            refused(&db, "UPDATE t SET v = 12 WHERE id = 1"),
            "{place:?}: the failed delete let the held row go"
        );
        a.rollback().unwrap();
        assert!(
            !refused(&db, "UPDATE t SET v = 12 WHERE id = 1"),
            "{place:?}"
        );
    }
}

/// Leaves every row it is given as it is
fn same(_: i64, row: Row) -> stoolap::Result<(Row, SetRow)> {
    Ok((row, SetRow::Same))
}

/// Waits for the other thread's signal, failing the test once it is long
/// overdue: a hook that never runs never sends it
fn wait(signal: &mpsc::Receiver<()>) {
    signal
        .recv_timeout(Duration::from_secs(10))
        .expect("the other thread's signal");
}

#[test]
fn a_hold_another_handle_relies_on_survives_a_refused_update() {
    let _guard = test_failpoints::FailpointGuard::new();
    let (_dir, db) = open(Place::Sealed);
    // Another transaction holds row 2, uncommitted
    let mut holder = db.begin().unwrap();
    holder
        .execute("UPDATE t SET v = 21 WHERE id = 2", ())
        .unwrap();
    let mut txn = db.engine().begin_transaction().unwrap();
    let mut first = txn.get_table("t").unwrap();
    let mut second = txn.get_table("t").unwrap();
    let (start, started) = mpsc::channel::<()>();
    let (held, has_held) = mpsc::channel::<()>();
    let (refused_first, held_second) = std::thread::scope(|scope| {
        let hold = scope.spawn(move || {
            wait(&started);
            let held_second = second.update_holding_by_row_ids(&[1], &mut same, Deadline::NONE);
            held.send(()).unwrap();
            held_second
        });
        // The first handle holds row 1 first, then row 2 refuses it
        test_failpoints::after_cold_claim_taken(move || {
            start.send(()).unwrap();
            wait(&has_held);
        });
        let refused_first = first.update_holding_by_row_ids(&[1, 2], &mut same, Deadline::NONE);
        (refused_first, hold.join().unwrap())
    });
    let taken = refused(&db, "UPDATE t SET v = 12 WHERE id = 1");
    drop(first);
    txn.rollback().unwrap();
    holder.rollback().unwrap();
    assert!(refused_first.is_err(), "row 2 is held: {refused_first:?}");
    assert_eq!(held_second.unwrap(), 1);
    assert!(
        taken,
        "another transaction wrote a row the second handle holds"
    );
}

#[test]
fn a_hold_refused_beside_a_claim_for_a_change_leaves_nothing_once_both_fail() {
    let _guard = test_failpoints::FailpointGuard::new();
    for change_first in [true, false] {
        let (_dir, db) = open(Place::Sealed);
        // Another transaction holds row 2, uncommitted
        let mut holder = db.begin().unwrap();
        holder
            .execute("UPDATE t SET v = 21 WHERE id = 2", ())
            .unwrap();
        let mut txn = db.engine().begin_transaction().unwrap();
        let mut first = txn.get_table("t").unwrap();
        let mut second = txn.get_table("t").unwrap();
        let (start, started) = mpsc::channel::<()>();
        let (took, has_taken) = mpsc::channel::<()>();
        // The first takes row 1, the second takes it too, and row 2
        // refuses both, the second first
        let (by_first, by_second) = std::thread::scope(|scope| {
            let then = scope.spawn(move || {
                wait(&started);
                let by_second = take_rows_one_and_two(second.as_mut(), !change_first);
                took.send(()).unwrap();
                by_second
            });
            test_failpoints::after_cold_claim_taken(move || {
                start.send(()).unwrap();
                wait(&has_taken);
            });
            let by_first = take_rows_one_and_two(first.as_mut(), change_first);
            (by_first, then.join().unwrap())
        });
        let taken = refused(&db, "UPDATE t SET v = 12 WHERE id = 1");
        drop(first);
        txn.rollback().unwrap();
        holder.rollback().unwrap();
        assert!(by_first.is_err(), "row 2 is held: {by_first:?}");
        assert!(by_second.is_err(), "row 2 is held: {by_second:?}");
        assert!(
            !taken,
            "change first {change_first}: no statement of the transaction holds row 1"
        );
    }
}

/// Rows 1 and 2 changed, or left as they are
fn take_rows_one_and_two(table: &mut dyn Table, change: bool) -> stoolap::Result<()> {
    match change {
        true => (table.update_by_row_ids(&[1, 2], &mut |_, row| Ok((row, true)))).map(drop),
        false => (table.update_holding_by_row_ids(&[1, 2], &mut same, Deadline::NONE)).map(drop),
    }
}

#[test]
fn holds_of_two_handles_that_both_fail_leave_nothing() {
    let _guard = test_failpoints::FailpointGuard::new();
    for second_fails_first in [true, false] {
        let (_dir, db) = open(Place::Sealed);
        // Another transaction holds row 2, uncommitted
        let mut holder = db.begin().unwrap();
        holder
            .execute("UPDATE t SET v = 21 WHERE id = 2", ())
            .unwrap();
        let mut txn = db.engine().begin_transaction().unwrap();
        let mut first = txn.get_table("t").unwrap();
        let mut second = txn.get_table("t").unwrap();
        let (start, started) = mpsc::channel::<()>();
        let (took, has_taken) = mpsc::channel::<()>();
        let (go, may_go) = mpsc::channel::<()>();
        // Both hold row 1, then row 2 refuses both, in either order
        let (by_first, by_second) = std::thread::scope(|scope| {
            let then = scope.spawn(move || {
                wait(&started);
                if !second_fails_first {
                    test_failpoints::after_cold_claim_taken(move || {
                        took.send(()).unwrap();
                        wait(&may_go);
                    });
                    return take_rows_one_and_two(second.as_mut(), false);
                }
                let by_second = take_rows_one_and_two(second.as_mut(), false);
                took.send(()).unwrap();
                by_second
            });
            test_failpoints::after_cold_claim_taken(move || {
                start.send(()).unwrap();
                wait(&has_taken);
            });
            let by_first = take_rows_one_and_two(first.as_mut(), false);
            go.send(()).ok();
            (by_first, then.join().unwrap())
        });
        let taken = refused(&db, "UPDATE t SET v = 12 WHERE id = 1");
        drop(first);
        txn.rollback().unwrap();
        holder.rollback().unwrap();
        assert!(by_first.is_err(), "row 2 is held: {by_first:?}");
        assert!(by_second.is_err(), "row 2 is held: {by_second:?}");
        assert!(
            !taken,
            "second fails first {second_fails_first}: no statement holds row 1"
        );
    }
}

#[test]
fn a_row_left_as_it_is_written_since_by_the_transaction_fails_the_statement() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in PLACES {
        // Row 1 read committed, then read from the transaction's own write
        for written_before in [false, true] {
            let (_dir, db) = open(place);
            // A hot row in every place, set after row 1
            db.execute("INSERT INTO t VALUES (4, 40, 4)", ()).unwrap();
            let mut txn = db.engine().begin_transaction().unwrap();
            let mut updater = txn.get_table("t").unwrap();
            let mut writer = txn.get_table("t").unwrap();
            let mut write = |v: i64| {
                let mut set = |_: i64, mut row: Row| {
                    row.set(1, Value::Integer(v)).unwrap();
                    Ok((row, true))
                };
                writer.update_by_row_ids(&[1], &mut set).unwrap();
            };
            if written_before {
                write(5);
            }
            // The setter call of the row after row 1 writes row 1, already
            // left as it is, through the other handle
            let (mut set_one, mut wrote) = (false, false);
            let updated = updater.update_holding_by_row_ids(
                &[1, 4],
                &mut |id, row| {
                    if id == 1 {
                        set_one = true;
                    } else if set_one && !wrote {
                        write(6);
                        wrote = true;
                    }
                    Ok((row, SetRow::Same))
                },
                Deadline::NONE,
            );
            drop(updater);
            drop(writer);
            txn.rollback().unwrap();
            assert!(wrote, "{place:?} written before {written_before}");
            assert!(
                matches!(&updated, Err(Error::WriteConflict { .. })),
                "{place:?} written before {written_before}: {updated:?}"
            );
        }
    }
}

#[test]
fn a_storage_update_refused_after_its_holds_lets_them_go() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in PLACES {
        let (_dir, db) = open(place);
        // Row 4 is hot in every place, held by another transaction
        db.execute("INSERT INTO t VALUES (4, 40, 4)", ()).unwrap();
        let mut holder = db.begin().unwrap();
        holder
            .execute("UPDATE t SET v = 41 WHERE id = 4", ())
            .unwrap();
        let mut txn = db.engine().begin_transaction().unwrap();
        let mut updater = txn.get_table("t").unwrap();
        let mut other = txn.get_table("t").unwrap();
        for relied_on in [false, true] {
            // Row 1 is left as it is, row 4 changed and refused at its claim
            let updated = updater.update_holding_by_row_ids(
                &[1, 4],
                &mut |id, mut row| {
                    if id == 1 {
                        return Ok((row, SetRow::Same));
                    }
                    if relied_on {
                        // The other handle holds row 1 too, and succeeds
                        let held = other.update_holding_by_row_ids(&[1], &mut same, Deadline::NONE);
                        assert_eq!(held.unwrap(), 1, "{place:?}");
                    }
                    row.set(1, Value::Integer(42)).unwrap();
                    Ok((row, SetRow::Changed))
                },
                Deadline::NONE,
            );
            assert!(
                matches!(&updated, Err(Error::WriteConflict { .. })),
                "{place:?} relied on {relied_on}: {updated:?}"
            );
            assert_eq!(
                refused(&db, "UPDATE t SET v = 12 WHERE id = 1"),
                relied_on,
                "{place:?}: relied on {relied_on}"
            );
        }
        drop(updater);
        drop(other);
        txn.rollback().unwrap();
        holder.rollback().unwrap();
    }
}

#[test]
fn a_hold_stopped_at_its_deadline_lets_its_rows_go() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in PLACES {
        let (_dir, db) = open(place);
        // The deadline passes at the second row's hold, once the first
        // row's claim is taken; a hot row is checked, charged once per
        // row, before its hold
        let after = |charges| {
            move || test_failpoints::pass_deadline_after_here(DeadlineSite::StorageUpdate, charges)
        };
        match place {
            Place::Memory | Place::Hot => test_failpoints::before_same_rows_held(after(4)),
            Place::Sealed => test_failpoints::after_cold_round_prepared(after(1)),
        }
        let mut txn = db.engine().begin_transaction().unwrap();
        let mut table = txn.get_table("t").unwrap();
        let deadline = test_failpoints::an_hour_away();
        let held = table.update_holding_by_row_ids(&[1, 2, 3], &mut same, deadline);
        test_failpoints::keep_deadlines();
        // Asked with the transaction open: no rollback let the rows go
        let taken = refused(&db, "UPDATE t SET v = 12 WHERE id = 1");
        drop(table);
        txn.rollback().unwrap();
        assert!(
            matches!(held, Err(Error::QueryCancelled)),
            "{place:?}: {held:?}"
        );
        assert!(!taken, "{place:?}: the stopped statement kept a hold");
    }
}

#[test]
fn a_commit_lets_its_held_rows_go_once() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in PLACES {
        for (written, undone) in [(false, false), (true, true), (true, false)] {
            let (_dir, db) = open(place);
            let mut a = db.begin().unwrap();
            a.execute("UPDATE t SET v = v WHERE id > 0", ()).unwrap();
            if written {
                // A write of the held rows; undone, the holds keep their claims
                a.execute("SAVEPOINT s", ()).unwrap();
                a.execute("UPDATE t SET v = v + 1 WHERE id > 0", ())
                    .unwrap();
            }
            if undone {
                a.execute("ROLLBACK TO SAVEPOINT s", ()).unwrap();
                assert!(
                    refused(&db, "UPDATE t SET v = 11 WHERE id = 1"),
                    "{place:?}"
                );
            }
            a.execute("UPDATE u SET w = 1 WHERE id = 1", ()).unwrap();
            let before = test_failpoints::claim_batch_releases();
            a.commit().unwrap();
            drop(a);
            assert_eq!(
                test_failpoints::claim_batch_releases() - before,
                1,
                "{place:?} written {written} undone {undone}"
            );
            assert!(
                !refused(&db, "UPDATE t SET v = 11 WHERE id = 1"),
                "{place:?} written {written} undone {undone}"
            );
        }
    }
}

#[test]
fn a_rollback_lets_its_held_and_written_rows_go_once() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in PLACES {
        // Held and written rows: all of them, or rows 1 and 2 held and rows
        // 2 and 3 written
        for (held, written) in [("id > 0", "id > 0"), ("id < 3", "id > 1")] {
            let (_dir, db) = open(place);
            let mut a = db.begin().unwrap();
            a.execute(&format!("UPDATE t SET v = v WHERE {held}"), ())
                .unwrap();
            a.execute(&format!("UPDATE t SET v = v + 1 WHERE {written}"), ())
                .unwrap();
            let batches = test_failpoints::claim_batch_releases();
            let named = test_failpoints::claim_batch_rows();
            a.rollback().unwrap();
            drop(a);
            // The rollback names each row once, the drop after it none
            assert_eq!(
                test_failpoints::claim_batch_releases() - batches,
                1,
                "{place:?} {held}"
            );
            assert_eq!(
                test_failpoints::claim_batch_rows() - named,
                3,
                "{place:?} {held}"
            );
            for id in 1..=3 {
                assert!(
                    !refused(&db, &format!("UPDATE t SET v = 11 WHERE id = {id}")),
                    "{place:?} {held} {id}"
                );
            }
        }
    }
}

#[test]
fn a_commit_refused_at_its_check_lets_its_rows_go_once() {
    let _guard = test_failpoints::FailpointGuard::new();
    // A memory database seals no row for the check to meet
    for place in [Place::Hot, Place::Sealed] {
        let (_dir, db) = open(place);
        let mut a = db.begin().unwrap();
        // Row 1 held, row 3 given the key 9
        a.execute("UPDATE t SET v = v WHERE id = 1", ()).unwrap();
        a.execute("UPDATE t SET k = 9 WHERE id = 3", ()).unwrap();
        // Key 9 committed and sealed meanwhile: the commit's recheck refuses it
        db.execute("INSERT INTO t VALUES (4, 40, 9)", ()).unwrap();
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        let named = test_failpoints::claim_batch_rows();
        let committed = a.commit();
        assert!(
            matches!(committed, Err(Error::UniqueConstraint { .. })),
            "{place:?}: {committed:?}"
        );
        let rolled_back = a.rollback();
        drop(a);
        assert_eq!(
            test_failpoints::claim_batch_rows() - named,
            2,
            "{place:?}: rows 1 and 3, each once"
        );
        assert!(rolled_back.is_err(), "{place:?}: {rolled_back:?}");
        for id in 1..=3 {
            assert!(
                !refused(&db, &format!("UPDATE t SET v = 31 WHERE id = {id}")),
                "{place:?} {id}"
            );
        }
        assert_eq!(
            values(&db),
            [(1, 10), (2, 20), (3, 30), (4, 40)],
            "{place:?}"
        );
    }
}

#[test]
fn a_table_rolled_back_in_an_open_transaction_keeps_its_conflicts() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in PLACES {
        // A column with no index, and one with a unique index
        for (column, at) in [(1, "v"), (2, "k")] {
            for closed in [false, true] {
                // What the transaction does to the row after the rollback:
                // nothing, leave it as it is, change it, delete it
                for then in ["none", "same", "changed", "deleted"] {
                    let case = format!("{place:?} {at} closed {closed} then {then}");
                    let (_dir, db) = open(place);
                    let mut txn = db.engine().begin_transaction().unwrap();
                    let mut table = txn.get_table("t").unwrap();
                    let mut set = |row_id: i64, mut row: Row| {
                        row.set(column, Value::Integer(10 + row_id)).unwrap();
                        Ok((row, true))
                    };
                    table.update_by_row_ids(&[1], &mut set).unwrap();
                    let batches = test_failpoints::claim_batch_releases();
                    match closed {
                        true => table.close().unwrap(),
                        false => table.rollback(),
                    }
                    drop(table);
                    // Its claims stay to the transaction's end
                    assert_eq!(test_failpoints::claim_batch_releases(), batches, "{case}");
                    let mut table = txn.get_table("t").unwrap();
                    match then {
                        "same" => {
                            let held =
                                table.update_holding_by_row_ids(&[1], &mut same, Deadline::NONE);
                            assert!(matches!(held, Ok(1)), "{case}: {held:?}");
                        }
                        "changed" => {
                            let mut change = |_: i64, mut row: Row| {
                                row.set(column, Value::Integer(41)).unwrap();
                                Ok((row, true))
                            };
                            table.update_by_row_ids(&[1], &mut change).unwrap();
                        }
                        "deleted" => assert_eq!(table.delete_by_row_ids(&[1]).unwrap(), 1),
                        _ => {}
                    }
                    // A row first written after the rollback
                    table.update_by_row_ids(&[2], &mut set).unwrap();
                    drop(table);
                    // The transaction still holds both rows
                    for id in [1, 2] {
                        assert!(
                            refused(&db, &format!("UPDATE t SET {at} = 22 WHERE id = {id}")),
                            "{case} {id}"
                        );
                    }
                    txn.commit().unwrap();
                    // And lets them go at its end; a deleted row's key is
                    // free to insert again
                    for id in [1, 2] {
                        assert!(
                            !refused(&db, &format!("UPDATE t SET {at} = {at} WHERE id = {id}")),
                            "{case} {id}"
                        );
                    }
                    if then == "deleted" {
                        db.execute("INSERT INTO t VALUES (1, 50, 50)", ()).unwrap();
                        assert_eq!(values(&db)[0], (1, 50), "{case}");
                    }
                    let found = |value: i64| -> Vec<i64> {
                        db.query(&format!("SELECT id FROM t WHERE {at} = {value}"), ())
                            .unwrap()
                            .map(|row| row.unwrap().get::<i64>(0).unwrap())
                            .collect()
                    };
                    let (eleven, forty_one) = match then {
                        "changed" => (vec![], vec![1]),
                        "deleted" => (vec![], vec![]),
                        _ => (vec![1], vec![]),
                    };
                    assert_eq!(found(11), eleven, "{case}");
                    assert_eq!(found(41), forty_one, "{case}");
                    assert_eq!(found(12), [2], "{case}");
                    assert_eq!(found(22), Vec::<i64>::new(), "{case}");
                }
            }
        }
    }
}

#[test]
fn every_end_of_a_transaction_whose_table_was_rolled_back_lets_its_rows_go() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in PLACES {
        for closed in [false, true] {
            for end in [
                "rollback",
                "drop",
                "commit",
                "commit failed at its check",
                "commit failed at its marker",
                "held only commit",
                "held only rollback",
                "table dropped",
            ] {
                // A memory database seals no row and writes no log to fail
                if matches!(place, Place::Memory) && end.starts_with("commit failed") {
                    continue;
                }
                let case = format!("{place:?} closed {closed} {end}");
                let (dir, db) = open(place);
                let mut txn = db.engine().begin_transaction().unwrap();
                let mut table = txn.get_table("t").unwrap();
                if !end.starts_with("held only") {
                    // Row 1 changed, row 3 given the key 9
                    let mut set = |row_id: i64, mut row: Row| {
                        match row_id {
                            1 => row.set(1, Value::Integer(11)).unwrap(),
                            _ => row.set(2, Value::Integer(9)).unwrap(),
                        }
                        Ok((row, true))
                    };
                    table.update_by_row_ids(&[1, 3], &mut set).unwrap();
                }
                let held = table.update_holding_by_row_ids(&[2], &mut same, Deadline::NONE);
                assert!(matches!(held, Ok(1)), "{case}: {held:?}");
                match closed {
                    true => table.close().unwrap(),
                    false => table.rollback(),
                }
                drop(table);
                match end {
                    "drop" => drop(txn),
                    "commit" | "held only commit" => txn.commit().unwrap(),
                    "commit failed at its check" => {
                        // Key 9 committed and sealed meanwhile: the commit's
                        // recheck refuses it before it lets a claim go
                        db.execute("INSERT INTO t VALUES (4, 40, 9)", ()).unwrap();
                        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
                        let committed = txn.commit();
                        assert!(
                            matches!(committed, Err(Error::UniqueConstraint { .. })),
                            "{case}: {committed:?}"
                        );
                    }
                    "commit failed at its marker" => {
                        let own = dir.as_ref().unwrap().path().to_path_buf();
                        test_failpoints::before_commit_marker(move || {
                            test_failpoints::fail_wal_syncs_under(Some(&own));
                        });
                        let committed = txn.commit();
                        test_failpoints::fail_wal_syncs_under(None);
                        assert!(committed.is_err(), "{case}: {committed:?}");
                    }
                    "table dropped" => {
                        // Dropped with the transaction open; a table of the
                        // name then takes the rows again
                        let dropped = db.execute("DROP TABLE t", ());
                        assert!(dropped.is_ok(), "{case}: {dropped:?}");
                        drop(txn);
                        open_table_again(&db);
                    }
                    _ => txn.rollback().unwrap(),
                }
                if end == "commit failed at its marker" {
                    // The log takes no write before a reopen; the claims
                    // are checked before it is met
                    for id in 1..=3 {
                        assert!(
                            !refused(&db, &format!("UPDATE t SET v = 31 WHERE id = {id}")),
                            "{case} {id}"
                        );
                    }
                    continue;
                }
                for id in 1..=3 {
                    let written = db.execute(&format!("UPDATE t SET v = 31 WHERE id = {id}"), ());
                    assert!(matches!(written, Ok(1)), "{case} {id}: {written:?}");
                }
                assert_eq!(
                    values(&db),
                    [(1, 31), (2, 31), (3, 31)]
                        .into_iter()
                        .chain(match end {
                            "commit failed at its check" => Some((4, 40)),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                    "{case}"
                );
            }
        }
    }
}

/// Creates t again with the rows `open` gives it
fn open_table_again(db: &Database) {
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER, k INTEGER UNIQUE)",
        "INSERT INTO t VALUES (1, 10, 1), (2, 20, 2), (3, 30, 3)",
    ] {
        db.execute(sql, ()).unwrap();
    }
}

#[test]
fn rows_left_as_they_are_bind_the_transaction_to_no_layout() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in PLACES {
        let (_dir, db) = open(place);
        let mut txn = db.engine().begin_transaction().unwrap();
        let mut table = txn.get_table("t").unwrap();
        let held = table.update_holding_by_row_ids(&[1], &mut same, Deadline::NONE);
        drop(table);
        db.execute("ALTER TABLE t ADD COLUMN w INTEGER", ())
            .unwrap();
        // No row written in the old layout: the table opens in the new one
        let opened = txn.get_table("t").map(drop);
        txn.rollback().unwrap();
        assert_eq!(held.unwrap(), 1, "{place:?}");
        assert!(opened.is_ok(), "{place:?}: {opened:?}");
    }
}

#[test]
fn a_check_of_rows_left_as_they_are_stops_at_its_deadline() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in PLACES {
        // Rows of the transaction's own, or committed ones
        for own in [false, true] {
            let (_dir, db) = open(place);
            let mut txn = db.engine().begin_transaction().unwrap();
            let mut table = txn.get_table("t").unwrap();
            if own {
                let mut set = |_: i64, mut row: Row| {
                    row.set(1, Value::Integer(5)).unwrap();
                    Ok((row, true))
                };
                table.update_by_row_ids(&[1, 2, 3], &mut set).unwrap();
            }
            // The deadline passes at the check of the second row; a sealed
            // row is checked after its hold, charged once per row
            let after = |charges| {
                move || {
                    test_failpoints::pass_deadline_after_here(DeadlineSite::StorageUpdate, charges)
                }
            };
            match (place, own) {
                (Place::Sealed, false) => test_failpoints::after_cold_round_prepared(after(4)),
                _ => test_failpoints::before_same_rows_held(after(1)),
            }
            let deadline = test_failpoints::an_hour_away();
            let checked = table.update_holding_by_row_ids(&[1, 2, 3], &mut same, deadline);
            test_failpoints::keep_deadlines();
            let taken = refused(&db, "UPDATE t SET v = 12 WHERE id = 1");
            drop(table);
            txn.rollback().unwrap();
            assert!(
                matches!(checked, Err(Error::QueryCancelled)),
                "{place:?} own {own}: {checked:?}"
            );
            // The transaction's own row stays its own
            assert_eq!(taken, own, "{place:?} own {own}");
        }
    }
}

#[test]
fn an_older_snapshot_leaving_a_changed_row_as_it_is_fails_at_the_statement() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in PLACES {
        let (_dir, db) = open(place);
        let mut old = db
            .begin_with_isolation(IsolationLevel::SnapshotIsolation)
            .unwrap();
        old.query("SELECT v FROM t", ()).unwrap().for_each(drop);
        db.execute("UPDATE t SET v = 11 WHERE id = 1", ()).unwrap();
        // The snapshot reads v = 10 and leaves it so
        let held = old.execute(SAME, ());
        let _ = old.rollback();
        assert!(
            matches!(held, Err(Error::WriteConflict { .. })),
            "{place:?}: {held:?}"
        );
    }
}

/// `run` twice, the second time by the compiled key path, which a statement
/// takes once its plan is cached
fn by_key<T>(mut run: impl FnMut() -> stoolap::Result<T>) -> stoolap::Result<T> {
    let _ = run();
    let fired = Rc::new(RefCell::new(false));
    let fired_in_hook = Rc::clone(&fired);
    test_failpoints::after_compiled_epoch_checked(move || *fired_in_hook.borrow_mut() = true);
    let second = run();
    assert!(*fired.borrow(), "the compiled key path");
    second
}

/// t's hot rows and versions, and the size of the database's files
fn footprint(db: &Database, dir: &Option<tempfile::TempDir>) -> (i64, i64, u64) {
    let (rows, versions) = db
        .query("PRAGMA MEMORY_STATS", ())
        .unwrap()
        .map(|row| row.unwrap())
        .find(|row| row.get::<String>(0).unwrap() == "t")
        .map(|row| (row.get::<i64>(1).unwrap(), row.get::<i64>(5).unwrap()))
        .unwrap();
    let size = dir.as_ref().map_or(0, |dir| dir_size(dir.path()));
    (rows, versions, size)
}

/// Updates of row 1 of t by its primary key that leave it as it is
const KEY_SAMES: [(&str, &[i64]); 4] = [
    (KEY_SAME, &[]),
    ("UPDATE t SET v = $1 WHERE id = $2", &[10, 1]),
    ("UPDATE t SET v = v WHERE id = 1", &[]),
    ("UPDATE t SET v = 10 WHERE id = 1 AND k = 1", &[]),
];

fn params(values: &[i64]) -> Vec<Value> {
    values.iter().map(|&v| Value::Integer(v)).collect()
}

#[test]
fn a_key_update_leaving_its_row_as_it_is_holds_it_and_writes_nothing() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in PLACES {
        for (sql, given) in KEY_SAMES {
            for in_txn in [false, true] {
                let at = format!("{place:?} {sql} (in a transaction: {in_txn})");
                let (dir, db) = open(place);
                let mut old = db
                    .begin_with_isolation(IsolationLevel::SnapshotIsolation)
                    .unwrap();
                old.query("SELECT v FROM t", ()).unwrap().for_each(drop);
                let before = footprint(&db, &dir);
                let counts = if in_txn {
                    let mut a = db.begin().unwrap();
                    let counts = by_key(|| a.execute_counts(sql, params(given))).unwrap();
                    assert!(refused(&db, "UPDATE t SET v = 11 WHERE id = 1"), "{at}");
                    assert!(refused(&db, "DELETE FROM t WHERE id = 1"), "{at}");
                    assert_eq!(footprint(&db, &dir), before, "{at}: before its commit");
                    a.commit().unwrap();
                    counts
                } else {
                    by_key(|| db.execute_counts(sql, params(given))).unwrap()
                };
                assert_eq!((counts.matched, counts.changed), (1, 0), "{at}");
                assert_eq!(footprint(&db, &dir), before, "{at}");
                assert!(
                    !old_write_conflicts(old, "UPDATE t SET v = v + 100 WHERE id = 1"),
                    "{at}: an older snapshot's write"
                );
                assert_eq!(values(&db), [(1, 110), (2, 20), (3, 30)], "{at}");
            }
        }
    }
}

#[test]
fn a_key_update_whose_where_fails_holds_nothing() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in PLACES {
        let (_dir, db) = open(place);
        let mut a = db.begin().unwrap();
        let counts =
            by_key(|| a.execute_counts("UPDATE t SET v = 10 WHERE id = 1 AND k = 2", ())).unwrap();
        assert_eq!((counts.matched, counts.changed), (0, 0), "{place:?}");
        assert!(
            !refused(&db, "UPDATE t SET v = 11 WHERE id = 1"),
            "{place:?}"
        );
        a.commit().unwrap();
    }
}

#[test]
fn a_key_update_fails_on_a_row_it_would_leave_as_it_is() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in PLACES {
        let (_dir, db) = open(place);
        db.execute(
            "CREATE TABLE e (id INTEGER PRIMARY KEY, v INTEGER NOT NULL, w INTEGER, \
             c INTEGER CHECK (c > 0))",
            (),
        )
        .unwrap();
        db.execute("INSERT INTO e VALUES (1, 10, 5, 5)", ())
            .unwrap();
        if matches!(place, Place::Sealed) {
            db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        }
        let free = |set: &str| {
            assert!(
                !refused(&db, "UPDATE e SET v = 11 WHERE id = 1"),
                "{place:?} {set}"
            );
        };
        // v stays 10 while the other assignment fails on the key path
        let failed = |set: &str| {
            let sql = format!("UPDATE e {set} WHERE id = 1");
            by_key(|| db.execute(&sql, ())).unwrap_err()
        };
        let set = "SET v = 10, w = 'x'";
        let error = failed(set);
        assert!(
            matches!(&error, Error::Type(message)
                if message == "cannot convert value 'x' to Integer for column 'w'"),
            "{place:?} {set}: {error:?}"
        );
        free(set);
        let set = "SET w = 5, v = NULLIF(v, 10)";
        let error = failed(set);
        assert!(
            matches!(&error, Error::NotNullConstraint { column } if column == "v"),
            "{place:?} {set}: {error:?}"
        );
        free(set);
        // A CHECK reading a column set is the general path's
        for set in ["SET v = 10, c = 0", "SET v = v, c = c - 5"] {
            let sql = format!("UPDATE e {set} WHERE id = 1");
            let _ = db.execute(&sql, ());
            let fired = Rc::new(RefCell::new(false));
            let fired_in_hook = Rc::clone(&fired);
            test_failpoints::after_compiled_epoch_checked(move || {
                *fired_in_hook.borrow_mut() = true
            });
            let error = db.execute(&sql, ()).unwrap_err();
            assert!(!*fired.borrow(), "{place:?} {set}: the general path");
            assert!(
                matches!(&error, Error::CheckConstraintViolation { column, .. } if column == "c"),
                "{place:?} {set}: {error:?}"
            );
            free(set);
        }
    }
}

#[test]
fn a_key_update_stopped_at_its_deadline_lets_its_row_go() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in PLACES {
        for in_txn in [false, true] {
            let (_dir, db) = open(place);
            // Caches the plan
            db.execute_with_timeout(KEY_SAME, (), 3_600_000).unwrap();
            if in_txn {
                db.execute("BEGIN", ()).unwrap();
            }
            let stopped = by_key(|| {
                test_failpoints::pass_deadline_after_here(DeadlineSite::Update, 0);
                let stopped = db.execute_with_timeout(KEY_SAME, (), 3_600_000);
                test_failpoints::keep_deadlines();
                stopped
            });
            assert!(
                matches!(stopped, Err(Error::QueryCancelled)),
                "{place:?} (in a transaction: {in_txn}): {stopped:?}"
            );
            assert!(
                !refused(&db, "UPDATE t SET v = 11 WHERE id = 1"),
                "{place:?} (in a transaction: {in_txn})"
            );
            if in_txn {
                db.execute("COMMIT", ()).unwrap();
            }
        }
    }
}

/// An older snapshot's compiled key UPDATE that would leave a row as it is
/// still matches the row when another transaction deleted it and committed
/// since, and conflicts at the statement. Key 1 is found by the hot store's
/// arena lookup, key 42 by its version chain
#[test]
fn an_older_snapshot_leaving_a_row_deleted_since_as_it_is_conflicts() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in PLACES {
        for id in [1i64, 42] {
            let (_dir, db) = open(place);
            db.execute("INSERT INTO t VALUES (42, 420, 42)", ())
                .unwrap();
            if matches!(place, Place::Sealed) {
                db.execute("PRAGMA CHECKPOINT", ()).unwrap();
            }
            let mut old = db
                .begin_with_isolation(IsolationLevel::SnapshotIsolation)
                .unwrap();
            old.query("SELECT v FROM t", ()).unwrap().for_each(drop);
            db.execute("DELETE FROM t WHERE id = $1", (id,)).unwrap();
            let same = by_key(|| old.execute("UPDATE t SET v = v WHERE id = $1", (id,)));
            assert!(
                matches!(same, Err(Error::WriteConflict { .. })),
                "{place:?}, row {id}: {same:?}"
            );
            let _ = old.rollback();
        }
    }
}

#[test]
fn a_key_update_hold_ends_as_the_general_one_does() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in PLACES {
        let (_dir, db) = open(place);
        let other = "UPDATE t SET v = 11 WHERE id = 1";

        // Held, then changed: written
        let changed_after = |txn: &mut Transaction| {
            by_key(|| txn.execute(KEY_SAME, ())).unwrap();
            by_key(|| txn.execute("UPDATE t SET v = 12 WHERE id = 1", ())).unwrap();
        };
        assert!(writes_row_one(&db, changed_after), "{place:?}");
        // Changed, then left as it is: written
        let same_after = |txn: &mut Transaction| {
            txn.execute("UPDATE t SET v = 10 WHERE k = 1", ()).unwrap();
            by_key(|| txn.execute(KEY_SAME, ())).unwrap();
        };
        assert!(writes_row_one(&db, same_after), "{place:?}");
        assert_eq!(values(&db)[0], (1, 10), "{place:?}");

        // A savepoint undo lets a hold after it go and keeps one before it
        let mut a = db.begin().unwrap();
        a.execute("SAVEPOINT s", ()).unwrap();
        by_key(|| a.execute(KEY_SAME, ())).unwrap();
        a.execute("ROLLBACK TO SAVEPOINT s", ()).unwrap();
        assert!(!refused(&db, other), "{place:?}: savepoint");
        by_key(|| a.execute(KEY_SAME, ())).unwrap();
        a.execute("SAVEPOINT r", ()).unwrap();
        by_key(|| a.execute("UPDATE t SET v = 12 WHERE id = 1", ())).unwrap();
        a.execute("ROLLBACK TO SAVEPOINT r", ()).unwrap();
        assert!(refused(&db, other), "{place:?}: savepoint");
        // A failed statement keeps the hold before it
        let failed = a.execute("UPDATE t SET v = 'x' WHERE id = 1", ());
        assert!(failed.is_err(), "{place:?}: {failed:?}");
        assert!(refused(&db, other), "{place:?}: failed statement");
        a.rollback().unwrap();
        assert!(!refused(&db, other), "{place:?}: rollback");

        // Held, then deleted
        let mut a = db.begin().unwrap();
        by_key(|| a.execute(KEY_SAME, ())).unwrap();
        by_key(|| a.execute("DELETE FROM t WHERE id = 1", ())).unwrap();
        a.commit().unwrap();
        assert_eq!(values(&db), [(2, 20), (3, 30)], "{place:?}");
    }
}

/// A row of t as (id, v)
type IdV = (i64, i64);

/// Upserts that leave every row of t they meet as it is, each with its
/// parameters and the (id, v) rows it counts and returns: a row met by its
/// unique key is returned with its own id, not the one proposed
const UPSERT_SAMES: [(&str, &[i64], &[IdV]); 11] = [
    (
        "INSERT INTO t VALUES (1, 10, 1) ON CONFLICT (id) DO UPDATE SET v = 10",
        &[],
        &[(1, 10)],
    ),
    (
        "INSERT INTO t VALUES (1, 10, 1) ON CONFLICT (id) DO UPDATE SET v = EXCLUDED.v, k = EXCLUDED.k",
        &[],
        &[(1, 10)],
    ),
    (
        "INSERT INTO t VALUES (9, 10, 1) ON CONFLICT (k) DO UPDATE SET v = EXCLUDED.v",
        &[],
        &[(1, 10)],
    ),
    (
        "INSERT INTO t VALUES (1, 10, 1), (2, 20, 2) ON CONFLICT (id) DO UPDATE SET v = EXCLUDED.v",
        &[],
        &[(1, 10), (2, 20)],
    ),
    (
        "INSERT INTO t SELECT id, 10, id FROM u ON CONFLICT (id) DO UPDATE SET v = EXCLUDED.v",
        &[],
        &[(1, 10)],
    ),
    (
        "INSERT INTO t SELECT id + 8, 10, id FROM u ON CONFLICT (k) DO UPDATE SET v = v",
        &[],
        &[(1, 10)],
    ),
    (
        "INSERT INTO t VALUES (1, 10, 1) ON CONFLICT DO UPDATE SET v = v",
        &[],
        &[(1, 10)],
    ),
    (
        "INSERT INTO t VALUES (1, 10, 1) ON DUPLICATE KEY UPDATE v = 10",
        &[],
        &[(1, 10)],
    ),
    (
        "INSERT INTO t VALUES (9, 10, 1) ON DUPLICATE KEY UPDATE v = v",
        &[],
        &[(1, 10)],
    ),
    (
        "INSERT INTO t VALUES ($1, $2, $3) ON CONFLICT (id) DO UPDATE SET v = $2",
        &[1, 10, 1],
        &[(1, 10)],
    ),
    // A subquery makes the statement run its prepared programs
    (
        "INSERT INTO t VALUES (1, 10, 1) ON CONFLICT (id) DO UPDATE SET v = (SELECT 10)",
        &[],
        &[(1, 10)],
    ),
];

/// Leaves row 1 of t as it is through the update of an upsert
const UPSERT_SAME: &str = "INSERT INTO t VALUES (1, 10, 1) ON CONFLICT (id) DO UPDATE SET v = 10";

#[test]
fn an_upsert_leaving_its_rows_as_they_are_holds_them_and_writes_nothing() {
    use stoolap::test_failpoints::{prepared_dml_site_runs, PreparedDmlSite};
    let _guard = test_failpoints::FailpointGuard::new();
    let prepared = prepared_dml_site_runs(PreparedDmlSite::ConflictUpdate);
    for place in PLACES {
        for (sql, given, rows) in UPSERT_SAMES {
            for in_txn in [false, true] {
                let at = format!("{place:?} {sql} (in a transaction: {in_txn})");
                let (dir, db) = open(place);
                let mut old = db
                    .begin_with_isolation(IsolationLevel::SnapshotIsolation)
                    .unwrap();
                old.query("SELECT v FROM t", ()).unwrap().for_each(drop);
                let before = footprint(&db, &dir);
                let affected = if in_txn {
                    let mut a = db.begin().unwrap();
                    let affected = a.execute(sql, params(given)).unwrap();
                    let back = returned(&mut a, &format!("{sql} RETURNING id, v"), given);
                    assert_eq!(back, rows, "{at}: RETURNING");
                    assert!(refused(&db, "UPDATE t SET v = 11 WHERE id = 1"), "{at}");
                    assert!(refused(&db, "DELETE FROM t WHERE id = 1"), "{at}");
                    assert_eq!(footprint(&db, &dir), before, "{at}: before its commit");
                    a.commit().unwrap();
                    affected
                } else {
                    db.execute(sql, params(given)).unwrap()
                };
                assert_eq!(affected, rows.len() as i64, "{at}");
                assert_eq!(footprint(&db, &dir), before, "{at}");
                assert!(
                    !old_write_conflicts(old, "UPDATE t SET v = v + 100 WHERE id = 1"),
                    "{at}: an older snapshot's write"
                );
                assert_eq!(values(&db), [(1, 110), (2, 20), (3, 30)], "{at}");
            }
        }
    }
    assert!(
        prepared_dml_site_runs(PreparedDmlSite::ConflictUpdate) > prepared,
        "the prepared upsert"
    );
}

/// Whether `run` made a commit change t's index on k: a volume row's write
/// adds its key to the hot index, a hot row's write that moves k takes its
/// old key out
fn changes_index(place: Place, db: &Database, sql: &str) -> bool {
    let fired = Rc::new(RefCell::new(false));
    let fired_in_hook = Rc::clone(&fired);
    let hook = move || *fired_in_hook.borrow_mut() = true;
    match place {
        Place::Sealed => test_failpoints::after_commit_index_added(hook),
        Place::Memory | Place::Hot => test_failpoints::after_commit_index_removed(hook),
    }
    db.execute(sql, ()).unwrap();
    *fired.borrow()
}

#[test]
fn an_upsert_leaving_its_row_as_it_is_changes_no_index() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in PLACES {
        let (_dir, db) = open(place);
        let same =
            "INSERT INTO t VALUES (1, 10, 1) ON CONFLICT (id) DO UPDATE SET v = EXCLUDED.v, \
                    k = EXCLUDED.k";
        assert!(!changes_index(place, &db, same), "{place:?}");
        // The same observation sees a write that changes the index
        let moves = match place {
            Place::Sealed => {
                "INSERT INTO t VALUES (1, 11, 1) ON CONFLICT (id) DO UPDATE SET v = 11"
            }
            Place::Memory | Place::Hot => {
                "INSERT INTO t VALUES (1, 10, 1) ON CONFLICT (id) DO UPDATE SET k = 5"
            }
        };
        assert!(changes_index(place, &db, moves), "{place:?}");
    }
}

/// The (id, v) rows `sql` returns with `given` bound
fn returned(txn: &mut Transaction, sql: &str, given: &[i64]) -> Vec<(i64, i64)> {
    txn.query(sql, params(given))
        .unwrap()
        .map(|row| {
            let row = row.unwrap();
            (row.get::<i64>(0).unwrap(), row.get::<i64>(1).unwrap())
        })
        .collect()
}

#[test]
fn an_upsert_returns_a_row_it_leaves_as_it_is_and_skips_one_its_where_refuses() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in PLACES {
        let (dir, db) = open(place);
        let before = footprint(&db, &dir);
        let mut a = db.begin().unwrap();
        let rows = returned(&mut a, &format!("{UPSERT_SAME} RETURNING id, v"), &[]);
        assert_eq!(rows, [(1, 10)], "{place:?}");
        // DO UPDATE ... WHERE refuses row 2: not counted, returned nor held
        let refuses = "INSERT INTO t VALUES (2, 20, 2) ON CONFLICT (id) DO UPDATE SET v = 20 \
                       WHERE t.v = 99";
        let rows = returned(&mut a, &format!("{refuses} RETURNING id, v"), &[]);
        assert_eq!(rows, [], "{place:?}");
        assert_eq!(a.execute(refuses, ()).unwrap(), 0, "{place:?}");
        assert!(
            refused(&db, "UPDATE t SET v = 11 WHERE id = 1"),
            "{place:?}"
        );
        // Before a write of row 2 that the probe below rolls back
        assert_eq!(footprint(&db, &dir), before, "{place:?}");
        assert!(
            !refused(&db, "UPDATE t SET v = 21 WHERE id = 2"),
            "{place:?}"
        );
        a.commit().unwrap();
    }
}

#[test]
fn an_upsert_meeting_a_row_twice_keeps_its_rule() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in PLACES {
        // A conflict target refuses the second, leaving nothing held
        let (dir, db) = open(place);
        let before = footprint(&db, &dir);
        let mut a = db.begin().unwrap();
        let twice = a.execute(
            "INSERT INTO t VALUES (1, 10, 1), (1, 10, 1) ON CONFLICT (id) DO UPDATE SET v = EXCLUDED.v",
            (),
        );
        assert!(
            matches!(&twice, Err(e) if e.to_string().contains("second time")),
            "{place:?}: {twice:?}"
        );
        assert_eq!(footprint(&db, &dir), before, "{place:?}");
        assert!(
            !refused(&db, "UPDATE t SET v = 11 WHERE id = 1"),
            "{place:?}"
        );
        a.rollback().unwrap();

        // Without one, and ON DUPLICATE KEY UPDATE, update it again
        for upsert in [
            "ON CONFLICT DO UPDATE SET v = EXCLUDED.v",
            "ON DUPLICATE KEY UPDATE v = EXCLUDED.v",
        ] {
            for (rows, v, writes) in [
                ("(1, 10, 1), (1, 12, 1)", 12, true),
                ("(1, 12, 1), (1, 12, 1)", 12, true),
                ("(1, 10, 1), (1, 10, 1)", 10, false),
            ] {
                let at = format!("{place:?} {rows} {upsert}");
                let (_dir, db) = open(place);
                let sql = format!("INSERT INTO t VALUES {rows} {upsert}");
                let mut count = 0;
                let run = |txn: &mut Transaction| count = txn.execute(&sql, ()).unwrap();
                assert_eq!(writes_row_one(&db, run), writes, "{at}");
                assert_eq!(count, 2, "{at}");
                // The older snapshot's write lands where nothing was written
                let v = if writes { v } else { v + 100 };
                assert_eq!(values(&db)[0], (1, v), "{at}");
            }
        }
    }
}

#[test]
fn an_older_snapshot_upsert_leaving_a_changed_row_as_it_is_fails_at_the_statement() {
    let _guard = test_failpoints::FailpointGuard::new();
    for place in PLACES {
        let (_dir, db) = open(place);
        let mut old = db
            .begin_with_isolation(IsolationLevel::SnapshotIsolation)
            .unwrap();
        old.query("SELECT v FROM t", ()).unwrap().for_each(drop);
        db.execute("UPDATE t SET v = 11 WHERE id = 1", ()).unwrap();
        // The snapshot reads v = 10 and leaves it so
        let held = old.execute(UPSERT_SAME, ());
        let _ = old.rollback();
        assert!(
            matches!(held, Err(Error::WriteConflict { .. })),
            "{place:?}: {held:?}"
        );
    }
}

#[test]
fn an_upsert_hold_ends_as_an_update_hold_does() {
    let _guard = test_failpoints::FailpointGuard::new();
    let other = "UPDATE t SET v = 11 WHERE id = 1";
    for place in PLACES {
        let (_dir, db) = open(place);
        // A rollback lets it go
        let mut a = db.begin().unwrap();
        a.execute(UPSERT_SAME, ()).unwrap();
        assert!(refused(&db, other), "{place:?}");
        a.rollback().unwrap();
        assert!(!refused(&db, other), "{place:?}: rollback");

        // A commit that writes elsewhere keeps it until the commit is visible
        let refused_then = Rc::new(RefCell::new(None));
        let slot = Rc::clone(&refused_then);
        let probe = db.clone();
        let mut a = db.begin().unwrap();
        a.execute(UPSERT_SAME, ()).unwrap();
        a.execute("UPDATE u SET w = 1 WHERE id = 1", ()).unwrap();
        test_failpoints::before_commit_visible(move || {
            *slot.borrow_mut() = Some(refused(&probe, other));
        });
        a.commit().unwrap();
        assert_eq!(*refused_then.borrow(), Some(true), "{place:?}");
        assert!(!refused(&db, other), "{place:?}: after the commit");
    }
}

#[test]
fn an_upsert_whose_row_gave_up_its_key_holds_nothing() {
    let _guard = test_failpoints::FailpointGuard::new();
    // The unique index read the hook follows is a hot row's
    for place in [Place::Memory, Place::Hot] {
        let (_dir, db) = open(place);
        let mut a = db.begin().unwrap();
        let mover = db.clone();
        test_failpoints::after_unique_index_found(move || {
            mover
                .execute("UPDATE t SET k = 8 WHERE id = 1", ())
                .unwrap();
        });
        let met = a.execute(
            "INSERT INTO t VALUES (9, 10, 1) ON CONFLICT (k) DO UPDATE SET v = v",
            (),
        );
        assert!(
            matches!(met, Err(Error::WriteConflict { .. })),
            "{place:?}: {met:?}"
        );
        assert!(
            !refused(&db, "UPDATE t SET v = 11 WHERE id = 1"),
            "{place:?}"
        );
        a.rollback().unwrap();
    }
}

#[test]
fn an_upsert_writing_a_value_stored_otherwise_writes_it() {
    let _guard = test_failpoints::FailpointGuard::new();
    // -0.0 equals 0.0, yet its sign is stored; y stays as it is
    let upserts = [
        "INSERT INTO f VALUES (1, 5, -0.0) ON CONFLICT (id) DO UPDATE SET x = EXCLUDED.x",
        "INSERT INTO f VALUES (1, 5, -0.0) ON CONFLICT (id) DO UPDATE SET y = EXCLUDED.y, x = EXCLUDED.x",
        "INSERT INTO f VALUES (1, 5, -0.0) ON CONFLICT (id) DO UPDATE SET x = EXCLUDED.x, y = EXCLUDED.y",
        "INSERT INTO f VALUES (1, 5, -0.0) ON DUPLICATE KEY UPDATE x = -0.0",
    ];
    for place in PLACES {
        for sql in upserts {
            let (_dir, db) = open(place);
            db.execute(
                "CREATE TABLE f (id INTEGER PRIMARY KEY, y INTEGER, x FLOAT)",
                (),
            )
            .unwrap();
            db.execute("INSERT INTO f VALUES (1, 5, 0.0)", ()).unwrap();
            if matches!(place, Place::Sealed) {
                db.execute("PRAGMA CHECKPOINT", ()).unwrap();
            }
            let mut a = db.begin().unwrap();
            assert_eq!(a.execute(sql, ()).unwrap(), 1, "{place:?} {sql}");
            a.commit().unwrap();
            let y: i64 = db.query_one("SELECT y FROM f WHERE id = 1", ()).unwrap();
            let x: f64 = db.query_one("SELECT x FROM f WHERE id = 1", ()).unwrap();
            assert!(
                y == 5 && x == 0.0 && x.is_sign_negative(),
                "{place:?} {sql}: {y} {x}"
            );
        }
    }
}
