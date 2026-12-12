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
use stoolap::{test_failpoints, Database, Engine, Error};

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

fn collect_original_after_judgment(db: &Database, path: &'static str) {
    let other = db.clone();
    let before_gc = db.engine().get_version_store("t").unwrap();
    test_failpoints::after_hot_rows_judged(move |actual| {
        assert_eq!(actual, path);
        assert_eq!(other.execute("DELETE FROM t WHERE id = 1", ()).unwrap(), 1);
        assert_eq!(
            other
                .engine()
                .vacuum(Some("t"), std::time::Duration::ZERO)
                .unwrap()
                .0,
            1
        );
        assert_eq!(before_gc.get_latest_version_id(1), None);
    });
}

fn check_delete_after_gc(dsn: &str, indexed: bool, path: &'static str, reinsert: bool) {
    let _guard = test_failpoints::FailpointGuard::new();
    let db = setup(dsn, indexed);
    let store = db.engine().get_version_store("t").unwrap();
    collect_original_after_judgment(&db, path);
    db.execute("BEGIN TRANSACTION ISOLATION LEVEL READ COMMITTED", ())
        .unwrap();
    assert_eq!(db.execute("DELETE FROM t WHERE v = 1", ()).unwrap(), 2);

    let other = db.clone();
    let before_reinsert = store.clone();
    let reached = std::rc::Rc::new(std::cell::Cell::new(false));
    let reached_hook = reached.clone();
    let at_missing_original = move || {
        if reached_hook.replace(true) {
            return;
        }
        assert_eq!(before_reinsert.get_latest_version_id(1), None);
        if reinsert {
            assert_eq!(other.execute("INSERT INTO t VALUES (1, 2)", ()).unwrap(), 1);
        }
    };
    let at_key_stripes = at_missing_original.clone();
    test_failpoints::before_key_stripes_locked(move |_| at_key_stripes());
    test_failpoints::after_hot_delete_original_missing(at_missing_original);
    let answer = db.execute("COMMIT", ());
    assert!(reached.get(), "commit did not observe the missing original");
    let survivor = db.query_one::<i64, _>("SELECT v FROM t WHERE id = 1", ());
    assert!(
        matches!(
            answer,
            Err(Error::WriteConflict {
                row_id: Some(1),
                ..
            })
        ),
        "expected a conflict on the collected row, got {answer:?}; new row: {survivor:?}"
    );
    if reinsert {
        assert_eq!(survivor.unwrap(), 2);
        if indexed {
            let index = store.get_index("t_v").unwrap();
            let entries = index.find(&[2i64.into()]).unwrap();
            assert_eq!(entries.len(), 1);
            assert_eq!(entries[0].row_id, 1);
        }
    } else {
        assert_eq!(store.get_latest_version_id(1), None);
    }
    assert_eq!(
        db.query_one::<i64, _>("SELECT v FROM t WHERE id = 3", ())
            .unwrap(),
        1
    );
    assert_eq!(
        db.clone()
            .execute("DELETE FROM t WHERE id = 3", ())
            .unwrap(),
        1
    );
}

#[test]
fn scan_delete_refuses_a_reinsert_after_gc_before_key_lock() {
    check_delete_after_gc("memory://delete_judged_gc_scan", false, "delete-scan", true);
}

#[test]
fn index_delete_refuses_a_reinsert_after_gc_before_key_lock() {
    check_delete_after_gc(
        "memory://delete_judged_gc_index",
        true,
        "delete-index",
        true,
    );
}

#[test]
fn scan_delete_refuses_an_original_that_gc_removed_without_reinsert() {
    check_delete_after_gc(
        "memory://delete_judged_gc_absent",
        false,
        "delete-scan",
        false,
    );
}

fn check_local_reinsert_after_gc(dsn: &str, scan: bool, batch: bool) {
    let _guard = test_failpoints::FailpointGuard::new();
    let db = Database::open(dsn).unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER NOT NULL)",
        (),
    )
    .unwrap();
    if !scan {
        db.execute("CREATE INDEX t_v ON t(v)", ()).unwrap();
    }
    db.execute("INSERT INTO t VALUES (1, 1), (2, 5)", ())
        .unwrap();
    if batch {
        db.execute("INSERT INTO t VALUES (3, 1)", ()).unwrap();
    }
    let path = if scan { "delete-scan" } else { "delete-index" };
    collect_original_after_judgment(&db, path);
    db.execute("BEGIN TRANSACTION ISOLATION LEVEL READ COMMITTED", ())
        .unwrap();
    assert_eq!(
        db.execute("DELETE FROM t WHERE v = 1", ()).unwrap(),
        if batch { 2 } else { 1 }
    );
    let store = db.engine().get_version_store("t").unwrap();
    assert_eq!(store.get_latest_version_id(1), None, "after DELETE");
    assert_eq!(db.execute("INSERT INTO t VALUES (1, 1)", ()).unwrap(), 1);
    assert_eq!(store.get_latest_version_id(1), None, "after local INSERT");
    let before_reinsert = store.clone();
    let other = db.clone();
    let reached = std::rc::Rc::new(std::cell::Cell::new(false));
    let reached_hook = reached.clone();
    let published = std::rc::Rc::new(std::cell::Cell::new(false));
    let published_hook = published.clone();
    let check = move || {
        if reached_hook.replace(true) {
            return;
        }
        assert_eq!(before_reinsert.get_latest_version_id(1), None);
        if batch {
            assert_eq!(other.execute("INSERT INTO t VALUES (1, 2)", ()).unwrap(), 1);
        }
        test_failpoints::after_indexes_published(move || published_hook.set(true));
    };
    let at_stripes = check.clone();
    test_failpoints::before_key_stripes_locked(move |_| at_stripes());
    test_failpoints::after_hot_delete_original_missing(check);
    let answer = db.execute("COMMIT", ());
    assert!(reached.get());
    assert!(
        matches!(
            answer,
            Err(Error::WriteConflict {
                row_id: Some(1),
                ..
            })
        ),
        "expected a conflict before publishing; got {answer:?} (indexes published: {})",
        published.get()
    );
    assert!(!published.get());
    if batch {
        assert_eq!(
            db.query_one::<i64, _>("SELECT v FROM t WHERE id = 1", ())
                .unwrap(),
            2
        );
        let entries = store
            .get_index("t_v")
            .unwrap()
            .find(&[2i64.into()])
            .unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].row_id, 1);
        assert_eq!(
            db.clone()
                .execute("DELETE FROM t WHERE id = 3", ())
                .unwrap(),
            1
        );
        assert_eq!(
            db.clone()
                .execute("UPDATE t SET v = 8 WHERE id = 1", ())
                .unwrap(),
            1
        );
    } else {
        assert_eq!(store.get_latest_version_id(1), None);
        let mut next = db.engine().begin_transaction().unwrap();
        store.try_claim_row(1, next.id()).unwrap();
        store.release_row_claim(1, next.id());
        next.rollback().unwrap();
    }
}

#[test]
fn scan_delete_then_local_insert_refuses_a_missing_hot_original() {
    check_local_reinsert_after_gc("memory://delete_judged_gc_local_scan", true, false);
}

#[test]
fn index_delete_then_local_insert_refuses_a_missing_hot_original() {
    check_local_reinsert_after_gc("memory://delete_judged_gc_local_index", false, true);
}

#[test]
fn raw_delete_refuses_a_reinsert_after_gc_before_key_lock() {
    use stoolap::core::{Operator, Value};
    use stoolap::executor::Deadline;
    use stoolap::storage::expression::{ComparisonExpr, Expression};
    use stoolap::storage::mvcc::{version_store::TransactionVersionStore, MVCCTable};
    use stoolap::storage::traits::{ScanAccess, Table};

    let _guard = test_failpoints::FailpointGuard::new();
    let db = setup("memory://delete_judged_gc_raw", true);
    let mut txn = db.engine().begin_transaction().unwrap();
    let store = db.engine().get_version_store("t").unwrap();
    let local = TransactionVersionStore::new(store.clone(), txn.id());
    let mut handle = MVCCTable::new(txn.id(), store.clone(), local);
    let mut filter = ComparisonExpr::new("v", Operator::Eq, Value::Integer(1));
    filter.prepare_for_schema(handle.schema());
    collect_original_after_judgment(&db, "delete-scan");
    assert_eq!(
        handle
            .delete(ScanAccess::Seq, Some(&filter), Deadline::NONE)
            .unwrap(),
        2
    );

    let other = db.clone();
    let at_stripes = store.clone();
    let published = std::rc::Rc::new(std::cell::Cell::new(false));
    let published_hook = published.clone();
    test_failpoints::before_key_stripes_locked(move |held| {
        assert!(!held);
        assert_eq!(at_stripes.get_latest_version_id(1), None);
        assert_eq!(other.execute("INSERT INTO t VALUES (1, 2)", ()).unwrap(), 1);
        assert!(at_stripes.get_latest_version_id(1).is_some());
        test_failpoints::after_indexes_published(move || published_hook.set(true));
    });
    let mut writes = handle.txn_versions().unwrap().write_store();
    let answer = writes.commit();
    assert!(
        matches!(
            answer,
            Err(Error::WriteConflict {
                row_id: Some(1),
                ..
            })
        ),
        "raw commit: {answer:?} (indexes published: {})",
        published.get()
    );
    assert!(!published.get());
    writes.rollback();
    drop(writes);
    drop(handle);
    txn.rollback().unwrap();
    assert_eq!(
        db.query_one::<i64, _>("SELECT v FROM t WHERE id = 1", ())
            .unwrap(),
        2
    );
    let entries = store
        .get_index("t_v")
        .unwrap()
        .find(&[2i64.into()])
        .unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].row_id, 1);
    assert_eq!(
        db.clone()
            .execute("DELETE FROM t WHERE id = 3", ())
            .unwrap(),
        1
    );
}

#[test]
fn raw_delete_conflict_check_accepts_an_original_moved_to_a_volume() {
    use stoolap::core::{Operator, Value};
    use stoolap::executor::Deadline;
    use stoolap::storage::expression::{ComparisonExpr, Expression};
    use stoolap::storage::mvcc::{version_store::TransactionVersionStore, MVCCTable};
    use stoolap::storage::traits::{ScanAccess, Table};

    let _guard = test_failpoints::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = setup(
        &format!(
            "file://{}?checkpoint_on_close=off&checkpoint_interval=0",
            dir.path().display()
        ),
        false,
    );
    let mut txn = db.engine().begin_transaction().unwrap();
    let store = db.engine().get_version_store("t").unwrap();
    let local = TransactionVersionStore::new(store.clone(), txn.id());
    let mut handle = MVCCTable::new(txn.id(), store.clone(), local);
    let mut filter = ComparisonExpr::new("v", Operator::Eq, Value::Integer(1));
    filter.prepare_for_schema(handle.schema());

    let other = db.clone();
    test_failpoints::after_hot_rows_judged(move |path| {
        assert_eq!(path, "delete-scan");
        other.engine().seal_for_test().unwrap();
        assert!(!other.engine().volume_stats().is_empty());
    });
    assert!(
        handle
            .delete(ScanAccess::Seq, Some(&filter), Deadline::NONE)
            .unwrap()
            > 0
    );
    assert_eq!(store.get_latest_version_id(1), None);
    let writes = handle.txn_versions().unwrap().write_store();
    writes.detect_conflicts_safe().unwrap();
    writes.rollback();
    drop(writes);
    drop(handle);
    txn.rollback().unwrap();
    assert_eq!(
        db.query_one::<i64, _>("SELECT v FROM t WHERE id = 1", ())
            .unwrap(),
        1
    );
}

#[test]
fn scan_delete_can_commit_with_an_original_read_from_a_volume() {
    let _guard = test_failpoints::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = setup(
        &format!(
            "file://{}?checkpoint_on_close=off&checkpoint_interval=0",
            dir.path().display()
        ),
        false,
    );
    let store = db.engine().get_version_store("t").unwrap();
    db.engine().seal_for_test().unwrap();
    assert_eq!(store.get_latest_version_id(1), None);
    assert!(!db.engine().volume_stats().is_empty());
    assert_eq!(db.execute("DELETE FROM t WHERE v = 1", ()).unwrap(), 2);
    assert_eq!(db.query_one::<i64, _>("SELECT id FROM t", ()).unwrap(), 2);
}

#[test]
fn scan_delete_keeps_the_sealed_original_of_a_locally_updated_row() {
    let _guard = test_failpoints::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = setup(
        &format!(
            "file://{}?checkpoint_on_close=off&checkpoint_interval=0",
            dir.path().display()
        ),
        false,
    );
    db.engine().seal_for_test().unwrap();
    let store = db.engine().get_version_store("t").unwrap();
    assert_eq!(store.get_latest_version_id(1), None);
    db.execute("BEGIN TRANSACTION ISOLATION LEVEL READ COMMITTED", ())
        .unwrap();
    assert_eq!(
        db.execute("UPDATE t SET v = 9 WHERE id = 1", ()).unwrap(),
        1
    );
    assert_eq!(db.execute("DELETE FROM t WHERE v = 9", ()).unwrap(), 1);
    db.execute("COMMIT", ()).unwrap();
    assert_eq!(
        db.query_one::<i64, _>("SELECT COUNT(*) FROM t WHERE id = 1", ())
            .unwrap(),
        0
    );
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
