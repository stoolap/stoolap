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
