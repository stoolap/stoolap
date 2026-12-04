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

//! A write meeting another transaction's row fails with a typed, retryable
//! write conflict

use stoolap::{Database, Error};

fn open(name: &str) -> Database {
    let db = Database::open(&format!("memory://write_conflict_error_{name}")).unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1, 0)", ()).unwrap();
    db
}

fn assert_write_conflict<T: std::fmt::Debug>(result: stoolap::Result<T>) {
    let error = result.unwrap_err();
    assert!(matches!(error, Error::WriteConflict { .. }), "{error:?}");
    assert_eq!(error.kind(), "write_conflict");
    assert!(error.is_retryable(), "{error}");
    assert!(error.is_transaction_error(), "{error}");
}

#[test]
fn an_update_of_a_row_another_transaction_holds_is_a_write_conflict() {
    for isolation in ["READ COMMITTED", "SNAPSHOT"] {
        let db = open(&isolation.replace(' ', "_"));
        let other = db.clone();
        let mut holder = db.begin().unwrap();
        holder
            .execute("UPDATE t SET v = 1 WHERE id = 1", ())
            .unwrap();

        assert_write_conflict(other.execute("UPDATE t SET v = 2 WHERE id = 1", ()));
        other
            .execute(
                &format!("BEGIN TRANSACTION ISOLATION LEVEL {isolation}"),
                (),
            )
            .unwrap();
        assert_write_conflict(other.execute("UPDATE t SET v = 2 WHERE id = 1", ()));
        other.execute("ROLLBACK", ()).unwrap();

        holder.commit().unwrap();
        assert_eq!(
            other
                .execute("UPDATE t SET v = 2 WHERE id = 1", ())
                .unwrap(),
            1,
            "{isolation}: the retry after the holder's commit"
        );
    }
}

#[test]
fn a_snapshot_commit_over_a_newer_commit_is_a_write_conflict() {
    let db = open("snapshot_commit");
    let other = db.clone();
    other
        .execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
        .unwrap();
    other.execute("SELECT v FROM t WHERE id = 1", ()).unwrap();
    db.execute("UPDATE t SET v = 1 WHERE id = 1", ()).unwrap();
    let written = other.execute("UPDATE t SET v = 2 WHERE id = 1", ());
    match written {
        Err(error) => assert_write_conflict::<()>(Err(error)),
        Ok(_) => assert_write_conflict(other.execute("COMMIT", ())),
    }
}

#[test]
fn other_errors_are_not_retryable() {
    let db = open("not_retryable");
    let error = db.execute("INSERT INTO t VALUES (1, 0)", ()).unwrap_err();
    assert!(!error.is_retryable(), "{error}");
    assert!(Error::TransactionAborted.is_retryable());
    assert!(!Error::internal("x").is_retryable());
}
