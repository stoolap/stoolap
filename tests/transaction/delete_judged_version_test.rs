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

#![cfg(feature = "test-failpoints")]

use stoolap::executor::DeadlineSite;
use stoolap::{test_failpoints, Database, Error};

fn setup(dsn: &str, indexed: bool) -> Database {
    let db = Database::open(dsn).unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER NOT NULL)",
        (),
    )
    .unwrap();
    if indexed {
        db.execute("CREATE INDEX t_v ON t(v)", ()).unwrap();
    }
    db.execute("INSERT INTO t VALUES (1, 1), (2, 5), (3, 1)", ())
        .unwrap();
    db
}

fn change_after_judgment(db: &Database, path: &'static str) {
    let other = db.clone();
    test_failpoints::after_hot_rows_judged(move |actual| {
        assert_eq!(actual, path);
        assert_eq!(
            std::thread::spawn(move || other.execute("UPDATE t SET v = 2 WHERE id = 1", ()))
                .join()
                .unwrap()
                .unwrap(),
            1
        );
    });
}

fn assert_conflict(db: &Database, answer: stoolap::Result<i64>) {
    assert!(
        matches!(
            answer,
            Err(Error::WriteConflict {
                row_id: Some(1),
                ..
            })
        ),
        "expected a conflict on the judged row, got {answer:?}"
    );
    assert_eq!(
        db.query_one::<i64, _>("SELECT v FROM t WHERE id = 1", ())
            .unwrap(),
        2
    );
    assert_eq!(
        db.query_one::<i64, _>("SELECT v FROM t WHERE id = 3", ())
            .unwrap(),
        1
    );
}

#[test]
fn update_refuses_a_row_changed_after_it_was_judged() {
    let _guard = test_failpoints::FailpointGuard::new();
    let db = setup("memory://delete_judged_update", false);
    change_after_judgment(&db, "update");
    assert_conflict(&db, db.execute("UPDATE t SET v = v + 10 WHERE v = 1", ()));
}

fn check_delete(dsn: &str, indexed: bool, path: &'static str) {
    let _guard = test_failpoints::FailpointGuard::new();
    let db = setup(dsn, indexed);
    change_after_judgment(&db, path);
    assert_conflict(&db, db.execute("DELETE FROM t WHERE v = 1", ()));

    db.execute("UPDATE t SET v = 1 WHERE id = 1", ()).unwrap();
    assert_eq!(db.execute("DELETE FROM t WHERE v = 1", ()).unwrap(), 2);
    assert_eq!(db.query_one::<i64, _>("SELECT id FROM t", ()).unwrap(), 2);
}

#[test]
fn scan_delete_refuses_a_row_changed_after_it_was_judged() {
    check_delete("memory://delete_judged_scan", false, "delete-scan");
}

#[test]
fn index_delete_refuses_a_row_changed_after_it_was_judged() {
    check_delete("memory://delete_judged_index", true, "delete-index");
}

#[test]
fn arena_index_delete_checks_the_judged_residual_and_releases_claims_on_rollback() {
    let _guard = test_failpoints::FailpointGuard::new();
    let db = Database::open("memory://delete_judged_arena_residual_rollback").unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER, v INTEGER)",
        (),
    )
    .unwrap();
    db.execute("CREATE INDEX t_k ON t (k)", ()).unwrap();
    db.execute("INSERT INTO t VALUES (1, 1, 1), (2, 1, 2), (3, 1, 1)", ())
        .unwrap();
    let delete = "DELETE FROM t WHERE k = 1 AND v = 1";
    change_after_judgment(&db, "delete-index");
    test_failpoints::take_read_paths();
    assert_conflict(&db, db.execute(delete, ()));
    assert!(
        test_failpoints::take_read_paths().contains(&"vs.visible_versions_for_delete.arena_batch")
    );

    db.execute("BEGIN TRANSACTION ISOLATION LEVEL READ COMMITTED", ())
        .unwrap();
    assert_eq!(db.execute(delete, ()).unwrap(), 1);
    db.execute("ROLLBACK", ()).unwrap();
    assert_eq!(db.clone().execute(delete, ()).unwrap(), 1);
    assert_eq!(
        db.query_one::<i64, _>("SELECT COUNT(*) FROM t", ())
            .unwrap(),
        2
    );
}

#[test]
fn timed_prepared_index_delete_refuses_a_row_changed_after_it_was_judged() {
    let _guard = test_failpoints::FailpointGuard::new();
    let db = setup("memory://delete_judged_prepared", true);
    db.execute("PRAGMA query_timeout = 3600000", ()).unwrap();
    let delete = db.prepare("DELETE FROM t WHERE v = $1").unwrap();
    change_after_judgment(&db, "delete-index");
    assert_conflict(&db, delete.execute((1,)));
}

#[test]
fn timed_index_delete_checks_its_deadline_after_capturing_the_hot_root() {
    let _guard = test_failpoints::FailpointGuard::new();
    let db = setup("memory://delete_judged_root_deadline", true);
    db.execute("PRAGMA query_timeout = 3600000", ()).unwrap();
    test_failpoints::after_version_root(|| {
        test_failpoints::pass_deadline_at_here(DeadlineSite::StorageRead);
    });
    let result = db.execute("DELETE FROM t WHERE v = 1", ());
    test_failpoints::keep_deadlines();
    assert!(matches!(result, Err(Error::QueryCancelled)), "{result:?}");
    assert_eq!(
        db.query_one::<i64, _>("SELECT COUNT(*) FROM t", ())
            .unwrap(),
        3
    );
}

#[test]
fn timed_index_delete_checks_the_second_batch_before_filtering() {
    let _guard = test_failpoints::FailpointGuard::new();
    let db = Database::open("memory://delete_judged_second_batch").unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)", ())
        .unwrap();
    db.execute("CREATE INDEX t_v ON t (v)", ()).unwrap();
    db.execute(
        "INSERT INTO t SELECT value, 1 FROM generate_series(1, 4097)",
        (),
    )
    .unwrap();
    db.execute("PRAGMA query_timeout = 3600000", ()).unwrap();
    test_failpoints::after_version_root(|| {
        test_failpoints::pass_deadline_after_here(DeadlineSite::StorageRead, 1);
    });
    test_failpoints::after_hot_rows_judged(|path| panic!("finished judging rows via {path}"));
    let result = db.execute("DELETE FROM t WHERE v = 1", ());
    test_failpoints::keep_deadlines();
    assert!(matches!(result, Err(Error::QueryCancelled)), "{result:?}");
    assert_eq!(
        db.query_one::<i64, _>("SELECT COUNT(*) FROM t", ())
            .unwrap(),
        4097
    );
}

#[test]
fn scan_delete_in_a_read_committed_transaction_refuses_at_commit() {
    let _guard = test_failpoints::FailpointGuard::new();
    let db = setup("memory://delete_judged_transaction", false);
    let observer = db.clone();
    db.execute("BEGIN TRANSACTION ISOLATION LEVEL READ COMMITTED", ())
        .unwrap();
    change_after_judgment(&db, "delete-scan");
    assert_eq!(db.execute("DELETE FROM t WHERE v = 1", ()).unwrap(), 2);
    assert_conflict(&observer, db.execute("COMMIT", ()));
}
