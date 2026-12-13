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

//! A write that another transaction's write is in the way of fails at once
//! with `Error::WriteConflict`, kind `write_conflict`, retryable

use stoolap::{Database, Error};

fn setup(dsn: &str) -> Database {
    let db = Database::open(dsn).unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1, 0)", ()).unwrap();
    db
}

fn txn_id(db: &Database) -> i64 {
    db.query_one("SELECT CURRENT_TRANSACTION_ID()", ()).unwrap()
}

/// `error` is a write conflict on table t, with `row_id` and `holder`
fn assert_conflict(error: Error, row_id: Option<i64>, holder: Option<i64>, what: &str) {
    assert_eq!(error.kind(), "write_conflict", "{what}: {error}");
    assert!(error.is_retryable(), "{what}");
    assert!(!error.is_transaction_error(), "{what}");
    match error {
        Error::WriteConflict {
            table,
            row_id: got_row,
            holder: got_holder,
            ..
        } => {
            assert_eq!(table, "t", "{what}");
            assert_eq!(got_row, row_id, "{what}");
            assert_eq!(got_holder, holder, "{what}");
        }
        other => panic!("{what}: {other:?}"),
    }
}

#[test]
fn a_write_meeting_an_uncommitted_row_is_a_typed_conflict() {
    for level in ["READ COMMITTED", "SNAPSHOT"] {
        let dsn = format!(
            "memory://write_conflict_claim_{}",
            level.replace(' ', "_").to_lowercase()
        );
        let db = setup(&dsn);
        let holder = db.clone();
        holder
            .execute(&format!("BEGIN TRANSACTION ISOLATION LEVEL {level}"), ())
            .unwrap();
        holder
            .execute("UPDATE t SET v = 1 WHERE id = 1", ())
            .unwrap();
        let held_by = txn_id(&holder);

        let other = db.clone();
        let refused = other
            .execute("UPDATE t SET v = 2 WHERE id = 1", ())
            .unwrap_err();
        assert_conflict(
            refused,
            Some(1),
            Some(held_by),
            &format!("{level}, a statement"),
        );

        other
            .execute(&format!("BEGIN TRANSACTION ISOLATION LEVEL {level}"), ())
            .unwrap();
        let refused = other.execute("DELETE FROM t WHERE id = 1", ()).unwrap_err();
        assert_conflict(
            refused,
            Some(1),
            Some(held_by),
            &format!("{level}, a transaction"),
        );
        other.execute("ROLLBACK", ()).unwrap();

        holder.execute("COMMIT", ()).unwrap();
        other
            .execute("UPDATE t SET v = 2 WHERE id = 1", ())
            .unwrap();
        assert_eq!(db.query_one::<i64, _>("SELECT v FROM t", ()).unwrap(), 2);
    }
}

#[test]
fn a_snapshot_commit_over_a_row_committed_since_is_a_typed_conflict() {
    let db = setup("memory://write_conflict_snapshot_commit");
    let first = db.clone();
    let second = db.clone();
    for session in [&first, &second] {
        session
            .execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
            .unwrap();
        let _: i64 = session
            .query_one("SELECT v FROM t WHERE id = 1", ())
            .unwrap();
    }
    first
        .execute("UPDATE t SET v = 900 WHERE id = 1", ())
        .unwrap();
    let committed_by = txn_id(&first);
    first.execute("COMMIT", ()).unwrap();

    second
        .execute("UPDATE t SET v = 800 WHERE id = 1", ())
        .unwrap();
    let refused = second.execute("COMMIT", ()).unwrap_err();
    assert_conflict(refused, Some(1), Some(committed_by), "the commit");
    assert_eq!(db.query_one::<i64, _>("SELECT v FROM t", ()).unwrap(), 900);
}

#[test]
fn a_delete_of_a_parent_key_an_open_child_insert_holds_is_a_typed_conflict() {
    let db = setup("memory://write_conflict_key_hold");
    db.execute(
        "CREATE TABLE c (id INTEGER PRIMARY KEY, pid INTEGER REFERENCES t(id))",
        (),
    )
    .unwrap();
    let holder = db.clone();
    holder.execute("BEGIN", ()).unwrap();
    holder.execute("INSERT INTO c VALUES (1, 1)", ()).unwrap();
    let held_by = txn_id(&holder);

    let refused = db.execute("DELETE FROM t WHERE id = 1", ()).unwrap_err();
    assert_conflict(refused, None, Some(held_by), "a parent key");
    holder.execute("ROLLBACK", ()).unwrap();
    db.execute("DELETE FROM t WHERE id = 1", ()).unwrap();
}

#[test]
fn a_write_meeting_an_uncommitted_change_of_a_sealed_row_is_a_typed_conflict() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}?checkpoint_interval=3600", dir.path().display());
    let db = setup(&dsn);
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let holder = db.clone();
    holder.execute("BEGIN", ()).unwrap();
    holder
        .execute("UPDATE t SET v = 1 WHERE id = 1", ())
        .unwrap();
    let held_by = txn_id(&holder);

    for sql in [
        "UPDATE t SET v = 2 WHERE id = 1",
        "DELETE FROM t WHERE id = 1",
    ] {
        let refused = db.execute(sql, ()).unwrap_err();
        assert_conflict(refused, Some(1), Some(held_by), sql);
    }
    holder.execute("COMMIT", ()).unwrap();
    db.execute("UPDATE t SET v = 2 WHERE id = 1", ()).unwrap();
}

#[test]
fn a_sealed_row_write_conflicts_until_a_new_snapshot_begins() {
    for (sql, after_retry) in [
        ("UPDATE t SET v = 8 WHERE id = 3", Some((3, 8))),
        ("UPDATE t SET v = 8 WHERE w = 3", Some((3, 8))),
        ("DELETE FROM t WHERE id = 3", None),
        ("DELETE FROM t WHERE w = 3", None),
    ] {
        for (checkpoint_during_snapshot, extra_rows) in
            [(false, 0), (true, 0), (false, 100), (true, 100)]
        {
            let what = format!(
                "{sql}, checkpoint during snapshot: {checkpoint_during_snapshot}, extra rows: {extra_rows}"
            );
            let dir = tempfile::tempdir().unwrap();
            let dsn = format!("file://{}?checkpoint_interval=3600", dir.path().display());
            let db = Database::open(&dsn).unwrap();
            db.execute(
                "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER, w INTEGER)",
                (),
            )
            .unwrap();
            db.execute("INSERT INTO t VALUES (1, 0, 1), (2, 0, 2), (3, 0, 3)", ())
                .unwrap();
            db.execute("PRAGMA CHECKPOINT", ()).unwrap();
            for id in 100..100 + extra_rows {
                db.execute("INSERT INTO t VALUES ($1, 0, 0)", (id,))
                    .unwrap();
            }

            let snapshot = db.clone();
            snapshot
                .execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
                .unwrap();
            let read = |snapshot: &Database| -> i64 {
                snapshot
                    .query_one("SELECT v FROM t WHERE id = 3", ())
                    .unwrap()
            };
            assert_eq!(read(&snapshot), 0, "{what}");
            db.execute("UPDATE t SET v = 7 WHERE id = 3", ()).unwrap();
            if checkpoint_during_snapshot {
                db.execute("PRAGMA CHECKPOINT", ()).unwrap();
            }
            assert_eq!(read(&snapshot), 0, "{what}");

            // No row, or none the snapshot's row matches, is no conflict
            for none in [
                "UPDATE t SET v = 8 WHERE id = 99",
                "UPDATE t SET v = 8 WHERE w = 99",
                "UPDATE t SET v = 8 WHERE id = 3 AND v = 7",
                "DELETE FROM t WHERE w = 3 AND v = 7",
            ] {
                assert_eq!(snapshot.execute(none, ()).unwrap(), 0, "{what}: {none}");
            }
            for attempt in 1..=2 {
                let attempt = format!("{what}, attempt: {attempt}");
                let refused = snapshot.execute(sql, ()).expect_err(&attempt);
                assert_conflict(refused, Some(3), None, &attempt);
            }
            assert_eq!(
                snapshot
                    .execute("UPDATE t SET v = 5 WHERE id = 1", ())
                    .unwrap(),
                1,
                "{what}"
            );
            snapshot.execute("COMMIT", ()).unwrap();
            assert_eq!(rows(&db)[..3], [(1, 5), (2, 0), (3, 7)], "{what}");

            snapshot
                .execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
                .unwrap();
            assert_eq!(read(&snapshot), 7, "{what}");
            assert_eq!(snapshot.execute(sql, ()).unwrap(), 1, "{what}");
            snapshot.execute("COMMIT", ()).unwrap();
            let rows = rows(&db);
            assert_eq!(rows[..2], [(1, 5), (2, 0)], "{what}");
            assert_eq!(
                rows.into_iter().find(|&(id, _)| id == 3),
                after_retry,
                "{what}"
            );
        }
    }
}

/// A snapshot asking whether it sees a sealed row's newer versions walks
/// every version committed since it began; a statement with a deadline
/// stops in that walk and keeps nothing, one without meets the conflict
#[cfg(feature = "test-failpoints")]
#[test]
fn a_snapshot_write_walking_a_long_history_of_a_sealed_row_stops_at_its_deadline() {
    use stoolap::executor::DeadlineSite;
    use stoolap::test_failpoints::{keep_deadlines, pass_deadline_at_here, FailpointGuard};
    let _guard = FailpointGuard::new();
    let mut wrong = Vec::new();
    // No hot row beside row 3: the walk gathers the ids the snapshot
    // sees; 100: it asks row by row. `id = 3` asks for the one row
    for (hot_rows, statements) in [
        (
            0,
            [
                "UPDATE t SET v = 8 WHERE id = 3",
                "UPDATE t SET v = 8 WHERE w = 3",
                "DELETE FROM t WHERE w = 3",
            ],
        ),
        (
            100,
            [
                "DELETE FROM t WHERE id = 3",
                "UPDATE t SET v = 8 WHERE w = 3",
                "DELETE FROM t WHERE w = 3",
            ],
        ),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let dsn = format!("file://{}?checkpoint_interval=3600", dir.path().display());
        let db = Database::open(&dsn).unwrap();
        db.execute(
            "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER, w INTEGER)",
            (),
        )
        .unwrap();
        db.execute("INSERT INTO t VALUES (1, 0, 1), (2, 0, 2), (3, 0, 3)", ())
            .unwrap();
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        for id in 100..100 + hot_rows {
            db.execute("INSERT INTO t VALUES ($1, 0, 0)", (id,))
                .unwrap();
        }
        let snapshot = db.clone();
        snapshot
            .execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
            .unwrap();
        let v: i64 = snapshot
            .query_one("SELECT v FROM t WHERE id = 3", ())
            .unwrap();
        assert_eq!(v, 0);
        // More versions than one charge's run, all kept for the snapshot
        for v in 1..=6_000 {
            db.execute("UPDATE t SET v = $1 WHERE id = 3", (v,))
                .unwrap();
        }

        for sql in statements {
            let what = format!("{sql}, hot rows: {hot_rows}");
            snapshot
                .execute("PRAGMA query_timeout = 3600000", ())
                .unwrap();
            pass_deadline_at_here(DeadlineSite::StorageRead);
            let stopped = snapshot.execute(sql, ());
            keep_deadlines();
            if !matches!(stopped, Err(Error::QueryCancelled)) {
                wrong.push(format!("{what} past its deadline gave {stopped:?}"));
            }
            snapshot.execute("PRAGMA query_timeout = 0", ()).unwrap();
            let refused = snapshot.execute(sql, ()).expect_err(&what);
            assert_conflict(refused, Some(3), None, &what);
        }
        assert_eq!(
            snapshot
                .execute("UPDATE t SET v = 5 WHERE id = 1", ())
                .unwrap(),
            1
        );
        snapshot.execute("COMMIT", ()).unwrap();
        assert_eq!(rows(&db)[..3], [(1, 5), (2, 0), (3, 6_000)]);
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_snapshot_row_id_update_keeps_its_deadline_after_finding_the_keys() {
    for (layer, checkpoint_after) in [("hot", None), ("mixed", Some(1)), ("sealed", Some(3))] {
        let dir = tempfile::tempdir().unwrap();
        let dsn = format!("file://{}?checkpoint_interval=3600", dir.path().display());
        let db = Database::open(&dsn).unwrap();
        check_snapshot_row_id_update_deadline(&db, layer, checkpoint_after);
    }
}

#[cfg(all(feature = "test-failpoints", not(feature = "test-filedb")))]
#[test]
fn a_memory_snapshot_row_id_update_keeps_its_deadline_after_finding_the_keys() {
    let db = Database::open("memory://snapshot_row_id_update_deadline").unwrap();
    check_snapshot_row_id_update_deadline(&db, "memory", None);
}

#[cfg(feature = "test-failpoints")]
fn check_snapshot_row_id_update_deadline(
    db: &Database,
    layer: &str,
    checkpoint_after: Option<i64>,
) {
    use std::cell::Cell;
    use std::rc::Rc;
    use stoolap::executor::DeadlineSite;
    use stoolap::test_failpoints::{
        before_update_by_row_ids, keep_deadlines, pass_deadline_at_here, FailpointGuard,
    };

    let _guard = FailpointGuard::new();
    let mut wrong = Vec::new();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)", ())
        .unwrap();
    for id in [1, 3] {
        db.execute("INSERT INTO t VALUES ($1, 0)", (id,)).unwrap();
        if checkpoint_after == Some(id) {
            db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        }
    }
    let snapshots = [db.clone(), db.clone()];
    for snapshot in &snapshots {
        snapshot
            .execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
            .unwrap();
        assert_eq!(rows(snapshot), [(1, 0), (3, 0)]);
    }
    for v in 1..=6_000 {
        db.execute("UPDATE t SET v = $1 WHERE id = 3", (v,))
            .unwrap();
    }

    for (snapshot, sql) in snapshots.into_iter().zip([
        "UPDATE t SET v = 8 WHERE id IN (SELECT k FROM (VALUES (1), (3)) AS v(k))",
        "INSERT INTO t VALUES (4, 8), (3, 8) ON CONFLICT (id) DO UPDATE SET v = EXCLUDED.v",
    ]) {
        let what = format!("{sql}, layer: {layer}");
        let fired = Rc::new(Cell::new(false));
        let called = Rc::clone(&fired);
        let reader = db.clone();
        before_update_by_row_ids(move || {
            called.set(true);
            pass_deadline_at_here(DeadlineSite::StorageRead);
            std::thread::spawn(move || {
                reader.execute("BEGIN", ()).unwrap();
                let row = reader
                    .query_with_timeout("SELECT v FROM t WHERE id = $1", (3,), 3_600_000)
                    .unwrap()
                    .next()
                    .unwrap()
                    .unwrap();
                assert_eq!(row.get::<i64>(0).unwrap(), 6_000);
                reader.execute("COMMIT", ()).unwrap();
            })
            .join()
            .unwrap();
        });
        snapshot
            .execute("PRAGMA query_timeout = 3600000", ())
            .unwrap();
        let stopped = snapshot.execute(sql, ());
        keep_deadlines();
        assert!(fired.get(), "did not reach the row-ID update: {what}");
        let still_visible = rows(&snapshot);
        if !matches!(stopped, Err(Error::QueryCancelled)) || still_visible != [(1, 0), (3, 0)] {
            wrong.push(format!("{what}: {stopped:?}; snapshot: {still_visible:?}"));
        } else if layer == "sealed" {
            snapshot.execute("PRAGMA query_timeout = 0", ()).unwrap();
            let refused = snapshot.execute(sql, ()).expect_err(&what);
            assert_conflict(refused, Some(3), None, &what);
        }
        snapshot.execute("ROLLBACK", ()).unwrap();
    }
    assert_eq!(rows(db), [(1, 0), (3, 6_000)]);
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

fn rows(db: &Database) -> Vec<(i64, i64)> {
    db.query("SELECT id, v FROM t ORDER BY id", ())
        .unwrap()
        .map(|row| {
            let row = row.unwrap();
            (row.get(0).unwrap(), row.get(1).unwrap())
        })
        .collect()
}

#[test]
fn a_refused_commit_rolls_the_transaction_back_and_a_new_one_redoes_it() {
    let db = setup("memory://write_conflict_commit_redo");
    db.execute("INSERT INTO t VALUES (2, 0)", ()).unwrap();
    let (first, second) = (db.clone(), db.clone());
    for session in [&first, &second] {
        session
            .execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
            .unwrap();
    }
    first
        .execute("UPDATE t SET v = 1 WHERE id = 1", ())
        .unwrap();
    first.execute("COMMIT", ()).unwrap();
    second
        .execute("UPDATE t SET v = 2 WHERE id = 1", ())
        .unwrap();
    second
        .execute("UPDATE t SET v = 2 WHERE id = 2", ())
        .unwrap();
    assert!(second.execute("COMMIT", ()).unwrap_err().is_retryable());
    // A second COMMIT finds no transaction and writes nothing
    second.execute("COMMIT", ()).unwrap();
    assert_eq!(rows(&db), [(1, 1), (2, 0)]);
    second
        .execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
        .unwrap();
    second
        .execute("UPDATE t SET v = 2 WHERE id = 1", ())
        .unwrap();
    second
        .execute("UPDATE t SET v = 2 WHERE id = 2", ())
        .unwrap();
    second.execute("COMMIT", ()).unwrap();
    assert_eq!(rows(&db), [(1, 2), (2, 2)]);
}

#[test]
fn a_refused_statement_leaves_its_transaction_open_and_may_run_again() {
    let db = setup("memory://write_conflict_statement_again");
    db.execute("INSERT INTO t VALUES (2, 0)", ()).unwrap();
    let (holder, other) = (db.clone(), db.clone());
    holder.execute("BEGIN", ()).unwrap();
    holder
        .execute("UPDATE t SET v = 5 WHERE id = 1", ())
        .unwrap();
    other.execute("BEGIN", ()).unwrap();
    other
        .execute("UPDATE t SET v = 6 WHERE id = 2", ())
        .unwrap();
    let refused = other
        .execute("UPDATE t SET v = 6 WHERE id = 1", ())
        .unwrap_err();
    assert!(refused.is_retryable(), "{refused}");
    holder.execute("COMMIT", ()).unwrap();
    other
        .execute("UPDATE t SET v = 6 WHERE id = 1", ())
        .unwrap();
    other.execute("COMMIT", ()).unwrap();
    assert_eq!(rows(&db), [(1, 6), (2, 6)]);
}

#[test]
fn a_string_of_statements_keeps_those_before_the_refused_one() {
    let db = setup("memory://write_conflict_string");
    db.execute("INSERT INTO t VALUES (2, 0)", ()).unwrap();
    let holder = db.clone();
    holder.execute("BEGIN", ()).unwrap();
    holder
        .execute("UPDATE t SET v = 7 WHERE id = 2", ())
        .unwrap();
    let refused = db
        .execute(
            "UPDATE t SET v = v + 100 WHERE id = 1; UPDATE t SET v = 8 WHERE id = 2",
            (),
        )
        .unwrap_err();
    assert_eq!(refused.kind(), "write_conflict");
    holder.execute("ROLLBACK", ()).unwrap();
    assert_eq!(rows(&db), [(1, 100), (2, 0)]);
}

#[test]
fn a_key_another_transaction_committed_first_is_a_primary_key_violation_sealed_or_not() {
    for seal in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let dsn = format!("file://{}?checkpoint_interval=3600", dir.path().display());
        let db = setup(&dsn);
        let first = db.clone();
        first.execute("BEGIN", ()).unwrap();
        first.execute("INSERT INTO t VALUES (2, 1)", ()).unwrap();
        db.execute("INSERT INTO t VALUES (2, 2)", ()).unwrap();
        if seal {
            db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        }
        let refused = first.execute("COMMIT", ()).unwrap_err();
        assert!(
            matches!(refused, Error::PrimaryKeyConstraint { row_id: 2 }),
            "sealed {seal}: {refused:?}"
        );
        assert!(!refused.is_retryable(), "sealed {seal}");
        assert_eq!(rows(&db), [(1, 0), (2, 2)], "sealed {seal}");
    }
}

#[test]
fn a_conflict_names_the_table_as_a_rename_left_it() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}?checkpoint_interval=3600", dir.path().display());
    let db = setup(&dsn);
    db.execute("INSERT INTO t VALUES (2, 0)", ()).unwrap();
    db.execute("ALTER TABLE t RENAME TO jobs", ()).unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db.execute("INSERT INTO jobs VALUES (3, 0)", ()).unwrap();
    let holder = db.clone();
    holder.execute("BEGIN", ()).unwrap();
    // Row 1 is sealed, row 3 in memory
    for id in [1, 3] {
        holder
            .execute(&format!("UPDATE jobs SET v = 1 WHERE id = {id}"), ())
            .unwrap();
        let refused = db
            .execute(&format!("UPDATE jobs SET v = 2 WHERE id = {id}"), ())
            .unwrap_err();
        match &refused {
            Error::WriteConflict { table, .. } => assert_eq!(table, "jobs", "row {id}"),
            other => panic!("row {id}: {other:?}"),
        }
        assert!(refused.to_string().contains("table 'jobs'"), "{refused}");
    }
    holder.execute("ROLLBACK", ()).unwrap();
}

/// A DELETE refused for a row another session changed after the DELETE
/// read it names the table as a rename left it, by a scan and an index
#[cfg(feature = "test-failpoints")]
#[test]
fn a_delete_of_a_changed_row_names_the_table_as_a_rename_left_it() {
    for indexed in [false, true] {
        let db = setup(&format!("memory://write_conflict_rename_delete_{indexed}"));
        if indexed {
            db.execute("CREATE INDEX t_v ON t(v)", ()).unwrap();
        }
        db.execute("ALTER TABLE t RENAME TO jobs", ()).unwrap();
        let other = db.clone();
        stoolap::test_failpoints::after_delete_rows_passed(move || {
            other
                .execute("UPDATE jobs SET v = 1 WHERE id = 1", ())
                .unwrap();
        });
        let refused = db.execute("DELETE FROM jobs WHERE v = 0", ()).unwrap_err();
        match &refused {
            Error::WriteConflict { table, row_id, .. } => {
                assert_eq!(table, "jobs", "indexed {indexed}");
                assert_eq!(*row_id, Some(1), "indexed {indexed}");
            }
            other => panic!("indexed {indexed}: {other:?}"),
        }
        assert!(
            refused.to_string().contains("row 1 of table 'jobs'"),
            "{refused}"
        );
    }
}

#[test]
fn a_snapshot_commit_over_a_key_committed_since_it_began_is_a_primary_key_violation() {
    // The key as the transaction's first row, and as a row past its first
    // 256, which the transaction keeps apart
    for before in [0, 300] {
        let dsn = format!("memory://write_conflict_snapshot_key_{before}");
        let db = setup(&dsn);
        let first = db.clone();
        first
            .execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
            .unwrap();
        for id in 0..before {
            first
                .execute(&format!("INSERT INTO t VALUES ({}, 0)", 1000 + id), ())
                .unwrap();
        }
        first.execute("INSERT INTO t VALUES (2, 1)", ()).unwrap();
        db.execute("INSERT INTO t VALUES (2, 2)", ()).unwrap();
        let refused = first.execute("COMMIT", ()).unwrap_err();
        assert!(
            matches!(refused, Error::PrimaryKeyConstraint { row_id: 2 }),
            "after {before} rows: {refused:?}"
        );
        assert_eq!(rows(&db), [(1, 0), (2, 2)], "after {before} rows");
    }
}

#[cfg(feature = "test-failpoints")]
#[test]
fn two_commits_of_one_new_key_publish_it_once() {
    // The key as the transaction's only row, and with 300 rows before it
    for before in [0, 300] {
        let db =
            Database::open(&format!("memory://write_conflict_key_after_check_{before}")).unwrap();
        db.execute(
            "CREATE TABLE w (id INTEGER PRIMARY KEY, u INTEGER UNIQUE, v INTEGER)",
            (),
        )
        .unwrap();
        let first = db.clone();
        first.execute("BEGIN", ()).unwrap();
        for id in 0..before {
            first
                .execute(
                    &format!("INSERT INTO w VALUES ({}, NULL, 0)", 1000 + id),
                    (),
                )
                .unwrap();
        }
        first.execute("INSERT INTO w VALUES (2, 5, 1)", ()).unwrap();
        let other = db.clone();
        let second = std::sync::Arc::new(std::sync::Mutex::new(None));
        let slot = std::sync::Arc::clone(&second);
        stoolap::test_failpoints::before_commit_index_capture(move || {
            let (done, finished) = std::sync::mpsc::channel();
            let handle = std::thread::spawn(move || {
                let inserted = other.execute("INSERT INTO w VALUES (2, 5, 2)", ());
                let _ = done.send(());
                inserted
            });
            // The other commit either finishes now or waits for this one
            let _ = finished.recv_timeout(std::time::Duration::from_millis(300));
            *slot.lock().unwrap() = Some(handle);
        });
        let committed = first.execute("COMMIT", ());
        let handle = second.lock().unwrap().take().unwrap();
        let refused = handle.join().unwrap().unwrap_err();
        assert!(committed.is_ok(), "after {before} rows: {committed:?}");
        assert!(
            matches!(
                refused,
                Error::PrimaryKeyConstraint { row_id: 2 }
                    | Error::UniqueConstraint { .. }
                    | Error::WriteConflict {
                        row_id: Some(2),
                        ..
                    }
            ),
            "after {before} rows: {refused:?}"
        );
        let rows: Vec<(i64, i64)> = db
            .query("SELECT id, v FROM w WHERE id < 1000", ())
            .unwrap()
            .map(|row| {
                let row = row.unwrap();
                (row.get(0).unwrap(), row.get(1).unwrap())
            })
            .collect();
        assert_eq!(rows, [(2, 1)], "after {before} rows");
        let by_u: Vec<i64> = db
            .query("SELECT id FROM w WHERE u = 5", ())
            .unwrap()
            .map(|row| row.unwrap().get(0).unwrap())
            .collect();
        assert_eq!(by_u, [2], "after {before} rows: u's index");
    }
}

/// Runs `sql` in a transaction on another thread and holds its COMMIT after
/// its rows are published, before its commit marker: its transaction id,
/// the sender that lets it go, and the COMMIT's answer
#[cfg(feature = "test-failpoints")]
fn held_at_commit_marker(
    db: &Database,
    sql: &'static str,
) -> (
    i64,
    std::sync::mpsc::Sender<()>,
    std::thread::JoinHandle<stoolap::Result<i64>>,
) {
    held_in_commit(db, sql, |hook| {
        stoolap::test_failpoints::before_commit_marker(hook)
    })
}

/// `held_at_commit_marker`, the COMMIT held where `hold` sets its hook
#[cfg(feature = "test-failpoints")]
fn held_in_commit(
    db: &Database,
    sql: &'static str,
    hold: fn(Box<dyn FnOnce()>),
) -> (
    i64,
    std::sync::mpsc::Sender<()>,
    std::thread::JoinHandle<stoolap::Result<i64>>,
) {
    let wait = std::time::Duration::from_secs(10);
    let other = db.clone();
    let (paused_tx, paused) = std::sync::mpsc::channel();
    let (go, go_rx) = std::sync::mpsc::channel::<()>();
    let handle = std::thread::spawn(move || {
        other.execute("BEGIN", ()).unwrap();
        other.execute(sql, ()).unwrap();
        let id = txn_id(&other);
        hold(Box::new(move || {
            let _ = paused_tx.send(id);
            let _ = go_rx.recv_timeout(wait);
        }));
        other.execute("COMMIT", ())
    });
    (paused.recv_timeout(wait).unwrap(), go, handle)
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_new_key_whose_delete_is_not_committed_yet_is_a_typed_conflict() {
    let db = setup("memory://write_conflict_key_delete_undecided");
    let second = db.clone();
    second.execute("BEGIN", ()).unwrap();
    second.execute("INSERT INTO t VALUES (7, 20)", ()).unwrap();
    db.execute("INSERT INTO t VALUES (7, 10)", ()).unwrap();
    let (deleter, go, deleting) = held_at_commit_marker(&db, "DELETE FROM t WHERE id = 7");
    let refused = second.execute("COMMIT", ()).unwrap_err();
    go.send(()).unwrap();
    assert_eq!(deleting.join().unwrap().unwrap(), 0);
    assert_conflict(refused, Some(7), Some(deleter), "a delete not committed");
    second.execute("INSERT INTO t VALUES (7, 20)", ()).unwrap();
    assert_eq!(rows(&db), [(1, 0), (7, 20)]);
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_new_key_whose_insert_is_not_committed_yet_is_a_typed_conflict() {
    let db = setup("memory://write_conflict_key_insert_undecided");
    let second = db.clone();
    second.execute("BEGIN", ()).unwrap();
    second.execute("INSERT INTO t VALUES (7, 20)", ()).unwrap();
    let (inserter, go, inserting) = held_at_commit_marker(&db, "INSERT INTO t VALUES (7, 10)");
    let refused = second.execute("COMMIT", ()).unwrap_err();
    go.send(()).unwrap();
    assert_eq!(inserting.join().unwrap().unwrap(), 0);
    assert_conflict(refused, Some(7), Some(inserter), "an insert not committed");
    let taken = db.execute("INSERT INTO t VALUES (7, 20)", ()).unwrap_err();
    assert!(
        matches!(taken, Error::PrimaryKeyConstraint { row_id: 7 }),
        "{taken:?}"
    );
    assert_eq!(rows(&db), [(1, 0), (7, 10)]);
}

#[cfg(feature = "test-failpoints")]
#[test]
fn an_insert_over_a_key_committed_after_its_index_check_is_a_primary_key_violation() {
    let db = setup("memory://write_conflict_key_after_index_check");
    let other = db.clone();
    stoolap::test_failpoints::after_unique_index_found(move || {
        other.execute("INSERT INTO t VALUES (7, 10)", ()).unwrap();
    });
    let refused = db.execute("INSERT INTO t VALUES (7, 20)", ()).unwrap_err();
    assert!(
        matches!(refused, Error::PrimaryKeyConstraint { row_id: 7 }),
        "{refused:?}"
    );
    assert_eq!(rows(&db), [(1, 0), (7, 10)]);
}

#[cfg(feature = "test-failpoints")]
#[test]
fn an_insert_over_a_key_whose_delete_is_not_committed_is_refused_and_outlives_its_rollback() {
    use std::cell::RefCell;
    use std::rc::Rc;
    let _guard = stoolap::test_failpoints::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?sync_mode=full&checkpoint_on_close=off&checkpoint_interval=0",
        dir.path().display()
    ))
    .unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1, 0), (7, 10)", ())
        .unwrap();
    let second = Rc::new(db.clone());
    let inserting = Rc::clone(&second);
    let inserted = Rc::new(RefCell::new(None));
    let slot = Rc::clone(&inserted);
    let own = dir.path().to_path_buf();
    // The insert runs while the delete is published and not committed; the
    // delete's commit marker then fails and it rolls back
    stoolap::test_failpoints::before_commit_marker(move || {
        inserting.execute("BEGIN", ()).unwrap();
        *slot.borrow_mut() = Some(inserting.execute("INSERT INTO t VALUES (7, 20)", ()));
        stoolap::test_failpoints::fail_wal_syncs_under(Some(&own));
    });
    db.execute("BEGIN", ()).unwrap();
    db.execute("DELETE FROM t WHERE id = 7", ()).unwrap();
    let deleter = txn_id(&db);
    let deleted = db.execute("COMMIT", ());
    stoolap::test_failpoints::fail_wal_syncs_under(None);
    assert!(deleted.is_err(), "the delete's commit failed: {deleted:?}");
    let refused = inserted.borrow_mut().take().unwrap().unwrap_err();
    // The row is still there for the insert; its delete has not committed
    let refused_right = match &refused {
        Error::PrimaryKeyConstraint { row_id } => *row_id == 7,
        Error::WriteConflict { row_id, holder, .. } => {
            *row_id == Some(7) && *holder == Some(deleter)
        }
        _ => false,
    };
    assert!(refused_right, "{refused:?}");
    let _ = second.execute("COMMIT", ());
    assert_eq!(rows(&db), [(1, 0), (7, 10)]);
}

#[cfg(feature = "test-failpoints")]
#[test]
fn an_upsert_over_a_key_whose_insert_is_not_committed_is_a_typed_conflict() {
    let db = setup("memory://write_conflict_upsert_insert_undecided");
    let (inserter, go, inserting) = held_at_commit_marker(&db, "INSERT INTO t VALUES (7, 10)");
    let upsert = "INSERT INTO t VALUES (7, 20) ON CONFLICT (id) DO UPDATE SET v = 99 RETURNING v";
    let refused = db.query(upsert, ()).and_then(|rows| {
        rows.map(|row| row.and_then(|row| row.get::<i64>(0)))
            .collect::<stoolap::Result<Vec<i64>>>()
    });
    go.send(()).unwrap();
    assert_eq!(inserting.join().unwrap().unwrap(), 0);
    assert_conflict(
        refused.unwrap_err(),
        Some(7),
        Some(inserter),
        "an insert not committed",
    );
    let returned: Vec<i64> = db
        .query(upsert, ())
        .unwrap()
        .map(|row| row.unwrap().get(0).unwrap())
        .collect();
    assert_eq!(returned, [99]);
    assert_eq!(rows(&db), [(1, 0), (7, 99)]);
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_do_nothing_insert_refused_by_a_key_committed_meanwhile_binds_no_layout() {
    let db = Database::open("memory://write_conflict_do_nothing_layout").unwrap();
    db.execute(
        "CREATE TABLE d (id INTEGER PRIMARY KEY, v INTEGER, w INTEGER)",
        (),
    )
    .unwrap();
    let first = db.clone();
    first.execute("BEGIN", ()).unwrap();
    let other = db.clone();
    stoolap::test_failpoints::after_unique_index_found(move || {
        other
            .execute("INSERT INTO d VALUES (7, 10, 0)", ())
            .unwrap();
    });
    let skipped = first
        .execute("INSERT INTO d VALUES (7, 20, 0) ON CONFLICT DO NOTHING", ())
        .unwrap();
    assert_eq!(skipped, 0);
    db.execute("ALTER TABLE d DROP COLUMN w", ()).unwrap();
    first.execute("INSERT INTO d VALUES (8, 1)", ()).unwrap();
    first.execute("COMMIT", ()).unwrap();
    let rows: Vec<(i64, i64)> = db
        .query("SELECT id, v FROM d ORDER BY id", ())
        .unwrap()
        .map(|row| {
            let row = row.unwrap();
            (row.get(0).unwrap(), row.get(1).unwrap())
        })
        .collect();
    assert_eq!(rows, [(7, 10), (8, 1)]);
}

#[cfg(feature = "test-failpoints")]
#[test]
fn an_insert_over_a_key_whose_delete_is_not_committed_meets_the_deleter() {
    let db = setup("memory://write_conflict_insert_over_pending_delete");
    let (deleter, go, deleting) = held_at_commit_marker(&db, "DELETE FROM t WHERE id = 1");
    // In a transaction, so the statement's own answer is judged, not its commit's
    db.execute("BEGIN", ()).unwrap();
    let refused = db.execute("INSERT INTO t VALUES (1, 20)", ());
    go.send(()).unwrap();
    assert_eq!(deleting.join().unwrap().unwrap(), 0);
    assert_conflict(
        refused.unwrap_err(),
        Some(1),
        Some(deleter),
        "a delete not committed",
    );
    db.execute("INSERT INTO t VALUES (1, 20)", ()).unwrap();
    db.execute("COMMIT", ()).unwrap();
    assert_eq!(rows(&db), [(1, 20)]);
}

#[cfg(feature = "test-failpoints")]
#[test]
fn do_nothing_over_a_key_whose_insert_is_not_committed_meets_the_inserter() {
    // The key as the primary key of a table with no other unique index, and
    // as a UNIQUE column's value
    let cases = [
        ("VALUES (7, 7, 20)", "id", ""),
        ("SELECT 7, 7, 20", "id", ""),
        ("VALUES (8, 7, 20)", "u", " UNIQUE"),
        ("SELECT 8, 7, 20", "u", " UNIQUE"),
    ];
    for (at, (source, target, unique)) in cases.into_iter().enumerate() {
        let db =
            Database::open(&format!("memory://write_conflict_do_nothing_pending_{at}")).unwrap();
        db.execute(
            &format!("CREATE TABLE w (id INTEGER PRIMARY KEY, u INTEGER{unique}, v INTEGER)"),
            (),
        )
        .unwrap();
        let (inserter, go, inserting) =
            held_at_commit_marker(&db, "INSERT INTO w VALUES (7, 7, 10)");
        let refused = db
            .query(
                &format!("INSERT INTO w {source} ON CONFLICT ({target}) DO NOTHING RETURNING id"),
                (),
            )
            .and_then(|rows| rows.collect::<stoolap::Result<Vec<_>>>());
        go.send(()).unwrap();
        assert_eq!(inserting.join().unwrap().unwrap(), 0);
        match refused {
            Err(Error::WriteConflict { table, holder, .. }) => {
                assert_eq!(table, "w", "{source}");
                assert_eq!(holder, Some(inserter), "{source}");
            }
            other => panic!("{source}: {:?}", other.map(|rows| rows.len())),
        }
    }
}

#[cfg(feature = "test-failpoints")]
#[test]
fn an_upsert_does_not_update_a_row_that_gave_up_the_key_it_met() {
    let db = Database::open("memory://write_conflict_upsert_key_moved").unwrap();
    db.execute(
        "CREATE TABLE w (id INTEGER PRIMARY KEY, u INTEGER UNIQUE, v INTEGER)",
        (),
    )
    .unwrap();
    db.execute("INSERT INTO w VALUES (1, 7, 0)", ()).unwrap();
    let other = db.clone();
    stoolap::test_failpoints::after_unique_index_found(move || {
        other
            .execute("UPDATE w SET u = 8 WHERE id = 1", ())
            .unwrap();
    });
    let refused = db
        .query(
            "INSERT INTO w VALUES (2, 7, 99) ON CONFLICT (u) DO UPDATE SET v = 99 RETURNING id, u",
            (),
        )
        .and_then(|rows| rows.collect::<stoolap::Result<Vec<_>>>());
    match refused {
        Err(Error::WriteConflict { row_id, .. }) => assert_eq!(row_id, Some(1)),
        other => panic!("{:?}", other.map(|rows| rows.len())),
    }
    let rows: Vec<(i64, i64, i64)> = db
        .query("SELECT id, u, v FROM w ORDER BY id", ())
        .unwrap()
        .map(|row| {
            let row = row.unwrap();
            (
                row.get(0).unwrap(),
                row.get(1).unwrap(),
                row.get(2).unwrap(),
            )
        })
        .collect();
    assert_eq!(rows, [(1, 8, 0)]);
}

#[cfg(feature = "test-failpoints")]
#[test]
fn do_nothing_over_a_key_whose_insert_published_only_its_index_waits_for_its_row() {
    let wait = std::time::Duration::from_secs(10);
    let db = setup("memory://write_conflict_do_nothing_index_only");
    // The insert stops after its index entry, then again before its marker
    let inserter_session = db.clone();
    let (indexed_tx, indexed) = std::sync::mpsc::channel();
    let (published_tx, published) = std::sync::mpsc::channel();
    let (go_on, go_on_rx) = std::sync::mpsc::channel::<()>();
    let (finish, finish_rx) = std::sync::mpsc::channel::<()>();
    let inserting = std::thread::spawn(move || {
        inserter_session.execute("BEGIN", ()).unwrap();
        inserter_session
            .execute("INSERT INTO t VALUES (7, 10)", ())
            .unwrap();
        let id = txn_id(&inserter_session);
        stoolap::test_failpoints::after_indexes_published(move || {
            let _ = indexed_tx.send(id);
            let _ = go_on_rx.recv_timeout(wait);
        });
        stoolap::test_failpoints::before_commit_marker(move || {
            let _ = published_tx.send(());
            let _ = finish_rx.recv_timeout(wait);
        });
        inserter_session.execute("COMMIT", ())
    });
    let inserter = indexed.recv_timeout(wait).unwrap();
    let other = db.clone();
    let skipping = std::thread::spawn(move || {
        // Past its index read, the statement lets the insert publish its rows
        stoolap::test_failpoints::after_unique_index_found(move || go_on.send(()).unwrap());
        other
            .query(
                "INSERT INTO t VALUES (7, 20) ON CONFLICT (id) DO NOTHING RETURNING id",
                (),
            )
            .and_then(|rows| rows.collect::<stoolap::Result<Vec<_>>>())
            .map(|rows| rows.len())
    });
    published.recv_timeout(wait).unwrap();
    let refused = skipping.join().unwrap();
    finish.send(()).unwrap();
    assert_eq!(inserting.join().unwrap().unwrap(), 0);
    match refused {
        Err(Error::WriteConflict {
            table,
            row_id,
            holder,
            ..
        }) => {
            assert_eq!(
                (table.as_str(), row_id, holder),
                ("t", Some(7), Some(inserter))
            );
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(rows(&db), [(1, 0), (7, 10)]);
}

/// Runs `sql` on a file database whose table `t` `setup` made, while
/// `held`'s commit fails its marker and rolls back after the statement has
/// looked its first unique key up; `pinned` keeps a snapshot open over it
#[cfg(feature = "test-failpoints")]
fn across_a_failed_commit(
    setup: &[&str],
    pinned: bool,
    held: &'static str,
    sql: &str,
) -> (stoolap::Result<usize>, Database, tempfile::TempDir) {
    use std::cell::RefCell;
    use std::rc::Rc;
    let _guard = stoolap::test_failpoints::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?sync_mode=full&checkpoint_on_close=off&checkpoint_interval=0",
        dir.path().display()
    ))
    .unwrap();
    for sql in setup {
        db.execute(sql, ()).unwrap();
    }
    let snapshot = db.clone();
    if pinned {
        snapshot
            .execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
            .unwrap();
        let _: i64 = snapshot.query_one("SELECT COUNT(*) FROM t", ()).unwrap();
    }
    let (_, go, committing) = held_at_commit_marker(&db, held);
    let committed = Rc::new(RefCell::new(None));
    let slot = Rc::clone(&committed);
    let own = dir.path().to_path_buf();
    stoolap::test_failpoints::after_unique_index_found(move || {
        stoolap::test_failpoints::fail_wal_syncs_under(Some(&own));
        go.send(()).unwrap();
        *slot.borrow_mut() = Some(committing.join().unwrap());
    });
    let refused = db
        .query(sql, ())
        .and_then(|rows| rows.collect::<stoolap::Result<Vec<_>>>())
        .map(|rows| rows.len());
    stoolap::test_failpoints::fail_wal_syncs_under(None);
    let committed = committed.borrow_mut().take().unwrap();
    assert!(committed.is_err(), "the held commit failed: {committed:?}");
    drop(snapshot);
    (refused, db, dir)
}

#[cfg(feature = "test-failpoints")]
fn assert_retryable_conflict(refused: stoolap::Result<usize>) {
    match refused {
        Err(error @ Error::WriteConflict { .. }) => assert!(error.is_retryable()),
        other => panic!("{other:?}"),
    }
}

#[cfg(feature = "test-failpoints")]
#[test]
fn do_nothing_over_a_key_whose_insert_rolled_back_after_the_index_read_is_retryable() {
    let (refused, db, _dir) = across_a_failed_commit(
        &["CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)"],
        false,
        "INSERT INTO t VALUES (7, 10)",
        "INSERT INTO t VALUES (7, 20) ON CONFLICT (id) DO NOTHING RETURNING id",
    );
    assert_retryable_conflict(refused);
    // Neither wrote the key; the database refuses writes after its WAL failed
    let count: i64 = db.query_one("SELECT COUNT(*) FROM t", ()).unwrap();
    assert_eq!(count, 0);
}

#[cfg(feature = "test-failpoints")]
#[test]
fn do_nothing_over_a_key_whose_rolled_back_insert_restored_its_delete_is_retryable() {
    let (refused, db, _dir) = across_a_failed_commit(
        &[
            "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)",
            "INSERT INTO t VALUES (7, 1)",
            "DELETE FROM t WHERE id = 7",
        ],
        true,
        "INSERT INTO t VALUES (7, 10)",
        "INSERT INTO t VALUES (7, 20) ON CONFLICT (id) DO NOTHING RETURNING id",
    );
    assert_retryable_conflict(refused);
    let count: i64 = db.query_one("SELECT COUNT(*) FROM t", ()).unwrap();
    assert_eq!(count, 0);
}

#[cfg(feature = "test-failpoints")]
#[test]
fn do_nothing_over_a_value_whose_update_rolled_back_is_retryable() {
    let (refused, db, _dir) = across_a_failed_commit(
        &[
            "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER UNIQUE)",
            "INSERT INTO t VALUES (1, 10)",
        ],
        false,
        "UPDATE t SET v = 7 WHERE id = 1",
        "INSERT INTO t VALUES (2, 7) ON CONFLICT (v) DO NOTHING RETURNING id",
    );
    assert_retryable_conflict(refused);
    assert_eq!(rows(&db), [(1, 10)]);
}

#[cfg(feature = "test-failpoints")]
#[test]
fn do_nothing_over_a_value_whose_update_published_only_its_index_is_retryable() {
    let db = Database::open("memory://write_conflict_do_nothing_update_index_only").unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER UNIQUE)",
        "INSERT INTO t VALUES (1, 10)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let (_, go, updating) = held_in_commit(&db, "UPDATE t SET v = 7 WHERE id = 1", |hook| {
        stoolap::test_failpoints::after_indexes_published(hook)
    });
    let refused = db
        .query(
            "INSERT INTO t VALUES (2, 7) ON CONFLICT (v) DO NOTHING RETURNING id",
            (),
        )
        .and_then(|rows| rows.collect::<stoolap::Result<Vec<_>>>())
        .map(|rows| rows.len());
    go.send(()).unwrap();
    assert_eq!(updating.join().unwrap().unwrap(), 0);
    assert_retryable_conflict(refused);
    assert_eq!(rows(&db), [(1, 7)]);
}

#[cfg(feature = "test-failpoints")]
#[test]
fn do_nothing_over_a_value_whose_sealed_row_update_published_only_its_index_is_retryable() {
    let _guard = stoolap::test_failpoints::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!(
        "file://{}?sync_mode=full&checkpoint_on_close=off&checkpoint_interval=0",
        dir.path().display()
    );
    let skip = "INSERT INTO t VALUES (2, 7) ON CONFLICT (v) DO NOTHING RETURNING id";
    let db = Database::open(&dsn).unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER UNIQUE)",
        "INSERT INTO t VALUES (1, 10)",
        "PRAGMA CHECKPOINT",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let (_, go, updating) = held_in_commit(&db, "UPDATE t SET v = 7 WHERE id = 1", |hook| {
        stoolap::test_failpoints::after_indexes_published(hook)
    });
    // The update's marker fails once the statement has read the index
    stoolap::test_failpoints::fail_wal_syncs_under(Some(dir.path()));
    let other = db.clone();
    let skipping = std::thread::spawn(move || {
        stoolap::test_failpoints::after_unique_index_found(move || go.send(()).unwrap());
        other
            .query(skip, ())
            .and_then(|rows| rows.collect::<stoolap::Result<Vec<_>>>())
            .map(|rows| rows.len())
    });
    let refused = skipping.join().unwrap();
    let updated = updating.join().unwrap();
    stoolap::test_failpoints::fail_wal_syncs_under(None);
    assert!(updated.is_err(), "the update's commit failed: {updated:?}");
    assert_retryable_conflict(refused);
    drop(db);
    let db = Database::open(&dsn).unwrap();
    let inserted: Vec<i64> = (db.query(skip, ()).unwrap())
        .map(|row| row.unwrap().get(0).unwrap())
        .collect();
    assert_eq!(inserted, [2]);
}

/// A transaction moving row 1 of `a` onto `v = 7` whose commit fails on
/// `b`, whose key `key` another commit takes first. Its commit tells
/// whether another holds a key stripe it is about to take, and stops after
/// the indexes of `a` are published until the sender goes
#[cfg(feature = "test-failpoints")]
fn failing_writer(
    db: &Database,
    key: i64,
) -> (
    std::sync::mpsc::Receiver<bool>,
    std::sync::mpsc::Receiver<()>,
    std::sync::mpsc::Sender<()>,
    std::thread::JoinHandle<stoolap::Result<()>>,
) {
    let wait = std::time::Duration::from_secs(10);
    let (session, rival) = (db.clone(), db.clone());
    let (locking_tx, locking) = std::sync::mpsc::channel();
    let (indexed_tx, indexed) = std::sync::mpsc::channel();
    let (go, go_rx) = std::sync::mpsc::channel::<()>();
    let writing = std::thread::spawn(move || {
        session.execute("BEGIN", ())?;
        session.execute("UPDATE a SET v = 7 WHERE id = 1", ())?;
        session.execute(&format!("INSERT INTO b VALUES ({key}, {key})"), ())?;
        rival.execute(&format!("INSERT INTO b VALUES ({}, {key})", key + 1), ())?;
        stoolap::test_failpoints::before_key_stripes_locked(move |held| {
            let _ = locking_tx.send(held);
        });
        stoolap::test_failpoints::after_indexes_published(move || {
            let _ = indexed_tx.send(());
            let _ = go_rx.recv_timeout(wait);
        });
        session.execute("COMMIT", ()).map(drop)
    });
    (locking, indexed, go, writing)
}

#[cfg(feature = "test-failpoints")]
#[test]
fn do_nothing_over_a_value_two_rolled_back_updates_of_a_sealed_row_published_is_retryable() {
    let wait = std::time::Duration::from_secs(10);
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?sync_mode=full&checkpoint_on_close=off&checkpoint_interval=0",
        dir.path().display()
    ))
    .unwrap();
    let skip = "INSERT INTO a VALUES (2, 7) ON CONFLICT (v) DO NOTHING RETURNING id";
    for sql in [
        "CREATE TABLE a (id INTEGER PRIMARY KEY, v INTEGER UNIQUE)",
        "CREATE TABLE b (id INTEGER PRIMARY KEY, w INTEGER UNIQUE)",
        "INSERT INTO a VALUES (1, 10)",
        "PRAGMA CHECKPOINT",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let (_, indexed, go, first) = failing_writer(&db, 100);
    indexed.recv_timeout(wait).unwrap();
    let (second_tx, second) = std::sync::mpsc::channel();
    let (other, writers) = (db.clone(), db.clone());
    let skipping = std::thread::spawn(move || {
        // The statement read the first writer's entry; that writer rolls back
        stoolap::test_failpoints::after_unique_index_found(move || {
            go.send(()).unwrap();
            assert!(first.join().unwrap().is_err(), "the first writer failed");
        });
        // Holding the key, the statement lets a second writer try to publish:
        // it waits for the stripe, or publishes its entry
        stoolap::test_failpoints::after_key_publication_held(move || {
            let (locking, indexed, go, writing) = failing_writer(&writers, 200);
            if !locking.recv_timeout(wait).unwrap() {
                indexed.recv_timeout(wait).unwrap();
            }
            second_tx.send((go, writing)).unwrap();
        });
        other
            .query(skip, ())
            .and_then(|rows| rows.collect::<stoolap::Result<Vec<_>>>())
            .map(|rows| rows.len())
    });
    let refused = skipping.join().unwrap();
    let (go, writing) = second.recv_timeout(wait).unwrap();
    go.send(()).unwrap();
    assert!(writing.join().unwrap().is_err(), "the second writer failed");
    assert_retryable_conflict(refused);
    let inserted: Vec<i64> = (db.query(skip, ()).unwrap())
        .map(|row| row.unwrap().get(0).unwrap())
        .collect();
    assert_eq!(inserted, [2]);
}

/// Runs `sql` while `replace`, on another session, replaces index `ix` of
/// table `w` at the point `at` sets the hook of
#[cfg(feature = "test-failpoints")]
fn across_an_index_replaced(
    db: &Database,
    at: fn(Box<dyn FnOnce()>),
    replace: fn(&Database),
    sql: &str,
) -> stoolap::Result<i64> {
    let other = db.clone();
    at(Box::new(move || replace(&other)));
    db.execute(sql, ())
}

/// `ix` of `w` replaced by a unique index on `a, b`, by SQL
#[cfg(feature = "test-failpoints")]
fn replaced_by_sql(db: &Database) {
    db.execute("DROP INDEX ix ON w", ()).unwrap();
    db.execute("CREATE UNIQUE INDEX ix ON w (a, b)", ())
        .unwrap();
}

/// `ix` of `w` replaced by a unique index on `a, b`, through the table
#[cfg(feature = "test-failpoints")]
fn replaced_through_the_table(db: &Database) {
    let executor = stoolap::Executor::new(std::sync::Arc::clone(db.engine()));
    let tx = executor.begin_transaction().unwrap();
    let table = tx.get_table("w").unwrap();
    table.drop_index("ix").unwrap();
    table.create_index("ix", &["a", "b"], true).unwrap();
}

#[cfg(feature = "test-failpoints")]
#[test]
fn an_upsert_across_an_index_replaced_under_the_same_name_is_a_schema_change() {
    let db = Database::open("memory://write_conflict_upsert_index_replaced").unwrap();
    for sql in [
        "CREATE TABLE w (id INTEGER PRIMARY KEY, u INTEGER, v INTEGER)",
        "CREATE UNIQUE INDEX ix ON w (u)",
        "INSERT INTO w VALUES (1, 7, 9)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let refused = across_an_index_replaced(
        &db,
        stoolap::test_failpoints::after_unique_index_found,
        |db| {
            db.execute("DROP INDEX ix ON w", ()).unwrap();
            db.execute("CREATE INDEX ix ON w (v)", ()).unwrap();
        },
        "INSERT INTO w VALUES (2, 7, 9) ON CONFLICT (v) DO UPDATE SET v = 99",
    );
    match refused {
        Err(error @ Error::SchemaChanged { .. }) => assert!(error.is_retryable()),
        other => panic!("{other:?}"),
    }
    let v: i64 = db.query_one("SELECT v FROM w WHERE id = 1", ()).unwrap();
    assert_eq!(v, 9);
}

/// A failpoint and a replacement by the name a failure reports, the
/// setter of the failpoint's hook and the replacement
#[cfg(feature = "test-failpoints")]
type Replacement = (&'static str, fn(Box<dyn FnOnce()>), fn(&Database));

#[cfg(feature = "test-failpoints")]
#[test]
fn do_nothing_across_an_index_replaced_by_one_spelled_alike_is_a_schema_change() {
    let cases: [Replacement; 3] = [
        (
            "SQL after the unique check",
            stoolap::test_failpoints::after_unique_index_found,
            replaced_by_sql,
        ),
        (
            "SQL after the index is taken",
            stoolap::test_failpoints::after_violated_index_taken,
            replaced_by_sql,
        ),
        (
            "the table after the unique check",
            stoolap::test_failpoints::after_unique_index_found,
            replaced_through_the_table,
        ),
    ];
    for (n, (case, at, replace)) in cases.into_iter().enumerate() {
        let dsn = format!("memory://write_conflict_do_nothing_index_spelled_alike_{n}");
        let db = Database::open(&dsn).unwrap();
        for sql in [
            "CREATE TABLE w (id INTEGER PRIMARY KEY, \"a, b\" INTEGER, a INTEGER, b INTEGER)",
            "CREATE UNIQUE INDEX ix ON w (\"a, b\")",
            "INSERT INTO w VALUES (1, 7, 10, 20)",
        ] {
            db.execute(sql, ()).unwrap();
        }
        let sql = "INSERT INTO w VALUES (2, 7, 30, 40) ON CONFLICT (a, b) DO NOTHING";
        match across_an_index_replaced(&db, at, replace, sql) {
            Err(error @ Error::SchemaChanged { .. }) => assert!(error.is_retryable(), "{case}"),
            other => panic!("{case}: {other:?}"),
        }
        assert_eq!(db.execute(sql, ()).unwrap(), 1, "{case}");
    }
}

#[cfg(feature = "test-failpoints")]
#[test]
fn an_upsert_whose_commit_meets_a_key_across_a_schema_change_is_a_schema_change() {
    let db = Database::open("memory://write_conflict_upsert_commit_schema_change").unwrap();
    db.execute(
        "CREATE TABLE w (id INTEGER PRIMARY KEY, u INTEGER UNIQUE, v INTEGER)",
        (),
    )
    .unwrap();
    let other = db.clone();
    // The statement found the key free; another commit takes it, and an
    // index is added to the table
    stoolap::test_failpoints::after_unique_index_found(move || {
        other.execute("INSERT INTO w VALUES (5, 7, 0)", ()).unwrap();
        other.execute("CREATE INDEX wv ON w (v)", ()).unwrap();
    });
    let refused = db
        .query(
            "INSERT INTO w VALUES (2, 7, 0) ON CONFLICT (u) DO UPDATE SET v = 1 RETURNING id",
            (),
        )
        .and_then(|rows| rows.collect::<stoolap::Result<Vec<_>>>())
        .map(|rows| rows.len());
    match refused {
        Err(error @ Error::SchemaChanged { .. }) => assert!(error.is_retryable()),
        other => panic!("{other:?}"),
    }
    let v: i64 = db.query_one("SELECT v FROM w WHERE id = 5", ()).unwrap();
    assert_eq!(v, 0);
}

#[cfg(feature = "test-failpoints")]
#[test]
fn an_upsert_moving_a_row_onto_a_key_another_commit_is_publishing_is_a_conflict() {
    let db = Database::open("memory://write_conflict_upsert_onto_pending_key").unwrap();
    db.execute(
        "CREATE TABLE w (id INTEGER PRIMARY KEY, u INTEGER UNIQUE, v INTEGER)",
        (),
    )
    .unwrap();
    db.execute("INSERT INTO w VALUES (1, 1, 0)", ()).unwrap();
    let (inserter, go, inserting) = held_at_commit_marker(&db, "INSERT INTO w VALUES (5, 7, 0)");
    db.execute("BEGIN", ()).unwrap();
    let refused = db.execute(
        "INSERT INTO w VALUES (1, 1, 0) ON CONFLICT (id) DO UPDATE SET u = 7",
        (),
    );
    go.send(()).unwrap();
    assert_eq!(inserting.join().unwrap().unwrap(), 0);
    match refused {
        Err(Error::WriteConflict { table, holder, .. }) => {
            assert_eq!((table.as_str(), holder), ("w", Some(inserter)));
        }
        other => panic!("{other:?}"),
    }
    db.execute("ROLLBACK", ()).unwrap();
}
