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

use std::sync::Arc;
use stoolap::core::{Row, Schema};
use stoolap::executor::{Deadline, DeadlineSite};
use stoolap::storage::mvcc::version_store::{RowVersion, VersionStore};
use stoolap::storage::mvcc::TransactionRegistry;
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
fn versioned_write_batch_capacity_follows_results_not_asks() {
    let registry = Arc::new(TransactionRegistry::new());
    let store =
        VersionStore::with_visibility_checker("t", Schema::new("t", vec![]), Arc::clone(&registry));
    let ids: Vec<i64> = (1..=8192).collect();
    let (writer, _) = registry.begin_transaction();
    let empty = store
        .get_visible_versions_for_update(&ids, writer, Deadline::NONE)
        .unwrap();
    assert_eq!(empty.capacity(), 0, "empty root");
    registry.start_commit(writer);
    store
        .add_version_single(
            1,
            RowVersion::new(writer, Row::from(vec![stoolap::Value::Integer(1)])),
            None,
        )
        .unwrap();
    registry.complete_commit(writer);
    let (reader, _) = registry.begin_transaction();
    let missing = store
        .get_visible_versions_for_update(&ids[1..], reader, Deadline::NONE)
        .unwrap();
    assert_eq!(missing.capacity(), 0, "no visible results");
    let sparse = store
        .get_visible_versions_for_update(&ids, reader, Deadline::NONE)
        .unwrap();
    assert_eq!(sparse.len(), 1);
    assert_eq!(sparse[0].2.txn_id, writer);
    assert!(
        sparse.capacity() < 16,
        "one result, capacity {}",
        sparse.capacity()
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
