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
fn raw_delete_refuses_a_reinsert_after_gc_before_validation() {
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

    assert_eq!(store.get_latest_version_id(1), None);
    assert_eq!(
        db.clone()
            .execute("INSERT INTO t VALUES (1, 2)", ())
            .unwrap(),
        1
    );
    assert!(store.get_latest_version_id(1).is_some());
    let published = watch_index_publication();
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

fn watch_index_publication() -> std::rc::Rc<std::cell::Cell<bool>> {
    let published = std::rc::Rc::new(std::cell::Cell::new(false));
    let hook = published.clone();
    test_failpoints::after_indexes_published(move || hook.set(true));
    published
}

fn assert_raw_index_holders(db: &Database, pk: i64, key: i64, expected: &[i64]) {
    let store = db.engine().get_version_store("t").unwrap();
    let indexes = store.get_all_indexes();
    assert_eq!(indexes.len(), 3);
    let mut mismatches = Vec::new();
    for index in indexes {
        let key = if index.index_type() == stoolap::core::IndexType::PrimaryKey {
            pk
        } else {
            key
        };
        let rows: Vec<_> = index
            .find(&[key.into()])
            .unwrap()
            .iter()
            .map(|entry| entry.row_id)
            .collect();
        if rows != expected {
            mismatches.push((index.name().to_owned(), key, rows));
        }
    }
    assert!(
        mismatches.is_empty(),
        "raw membership differs from {expected:?}: {mismatches:?}"
    );
}

fn check_raw_delete_after_gc(dsn: &str, batch: bool, reinsert: bool) {
    use stoolap::core::{Operator, Row, Value};
    use stoolap::executor::Deadline;
    use stoolap::storage::expression::{ComparisonExpr, Expression};
    use stoolap::storage::mvcc::{version_store::TransactionVersionStore, MVCCTable};
    use stoolap::storage::traits::{ScanAccess, Table};

    let _guard = test_failpoints::FailpointGuard::new();
    let db = Database::open(dsn).unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER, u INTEGER)",
        (),
    )
    .unwrap();
    db.execute("CREATE INDEX t_v ON t(v)", ()).unwrap();
    db.execute("CREATE UNIQUE INDEX t_u ON t(u)", ()).unwrap();
    db.execute("INSERT INTO t VALUES (1, 1, 1), (2, 5, 5)", ())
        .unwrap();
    let mut txn = db.engine().begin_transaction().unwrap();
    let store = db.engine().get_version_store("t").unwrap();
    let local = TransactionVersionStore::new(store.clone(), txn.id());
    let mut handle = MVCCTable::new(txn.id(), store.clone(), local);
    let mut filter = ComparisonExpr::new(
        "id",
        Operator::Lt,
        Value::Integer(if batch { 3 } else { 2 }),
    );
    filter.prepare_for_schema(handle.schema());
    collect_original_after_judgment(&db, "delete-scan");
    assert_eq!(
        handle
            .delete(ScanAccess::Seq, Some(&filter), Deadline::NONE)
            .unwrap(),
        if batch { 2 } else { 1 }
    );
    assert!(store.get_latest_version_id(1).is_none());
    assert_raw_index_holders(&db, 1, 1, &[]);
    assert_raw_index_holders(&db, 2, 5, &[2]);
    if reinsert {
        handle
            .insert(Row::from(vec![1i64.into(), 1i64.into(), 1i64.into()]))
            .unwrap();
    }

    let published = watch_index_publication();
    let mut writes = handle.txn_versions().unwrap().write_store();
    assert_eq!(writes.local_count(), if batch { 2 } else { 1 });
    let result = writes.commit();
    drop(writes);
    drop(handle);
    txn.rollback().unwrap();
    assert!(
        matches!(
            result,
            Err(Error::WriteConflict {
                row_id: Some(1),
                ..
            })
        ),
        "raw commit: {result:?}, indexes published: {}",
        published.get()
    );
    assert!(!published.get());
    assert!(store.get_latest_version_id(1).is_none());
    assert_raw_index_holders(&db, 1, 1, &[]);
    assert_raw_index_holders(&db, 2, 5, &[2]);
    assert_eq!(db.query_one::<i64, _>("SELECT id FROM t", ()).unwrap(), 2);
    assert_eq!(db.execute("INSERT INTO t VALUES (4, 1, 1)", ()).unwrap(), 1);
    assert_eq!(
        db.query_one::<i64, _>("SELECT id FROM t WHERE u = 1", ())
            .unwrap(),
        4
    );
    assert_raw_index_holders(&db, 4, 1, &[4]);
}

#[test]
fn raw_single_reinsert_after_gc_refuses_before_publication() {
    check_raw_delete_after_gc("memory://raw_single_reinsert_after_gc", false, true);
}

#[test]
fn raw_batch_reinsert_after_gc_refuses_before_publication() {
    check_raw_delete_after_gc("memory://raw_batch_reinsert_after_gc", true, true);
}

#[test]
fn raw_single_delete_after_gc_refuses_before_publication() {
    check_raw_delete_after_gc("memory://raw_single_delete_after_gc", false, false);
}

#[test]
fn raw_batch_delete_after_gc_refuses_before_publication() {
    check_raw_delete_after_gc("memory://raw_batch_delete_after_gc", true, false);
}

fn check_raw_delete_after_own_publication(dsn: &str, batch: bool, round_trip: bool) {
    use stoolap::core::{Operator, Row};
    use stoolap::executor::Deadline;
    use stoolap::storage::expression::{ComparisonExpr, Expression};
    use stoolap::storage::mvcc::index_plan::{IndexPlan, Read};
    use stoolap::storage::mvcc::{version_store::TransactionVersionStore, MVCCTable};
    use stoolap::storage::traits::{ScanAccess, Table};

    let _guard = test_failpoints::FailpointGuard::new();
    let db = Database::open(dsn).unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER, u INTEGER)",
        (),
    )
    .unwrap();
    db.execute("CREATE INDEX t_k ON t(k)", ()).unwrap();
    db.execute("CREATE UNIQUE INDEX t_u ON t(u)", ()).unwrap();
    if batch {
        db.execute("INSERT INTO t VALUES (2, 7, 8)", ()).unwrap();
    }
    let mut txn = db.engine().begin_transaction().unwrap();
    let id = txn.id();
    let store = db.engine().get_version_store("t").unwrap();
    let row = |key| Row::from(vec![1i64.into(), 7i64.into(), key]);
    let mut first = TransactionVersionStore::new(store.clone(), id);
    first.put(1, row(7i64.into()), false).unwrap();
    first.commit().unwrap();

    let local = TransactionVersionStore::new(store.clone(), id);
    let mut delete = MVCCTable::new(id, store.clone(), local);
    let mut filter = ComparisonExpr::new("k", Operator::Eq, 7i64.into());
    filter.prepare_for_schema(delete.schema());
    let plan = IndexPlan::Read {
        index: store.get_index("t_k").unwrap(),
        read: Read::Equal,
    };
    let writer = store.clone();
    let judged = std::rc::Rc::new(std::cell::Cell::new(false));
    let at_judgment = judged.clone();
    let winner = if round_trip { 7i64 } else { 9 };
    test_failpoints::after_hot_rows_judged(move |path| {
        assert_eq!(path, if batch { "delete-index" } else { "delete-scan" });
        at_judgment.set(true);
        for k in [9i64, 7].into_iter().take(if round_trip { 2 } else { 1 }) {
            let mut rewrite = TransactionVersionStore::new(writer.clone(), id);
            rewrite.put(1, row(k.into()), false).unwrap();
            rewrite.commit().unwrap();
            assert_eq!(writer.get_latest_version_id(1), Some(id));
        }
    });
    let access = if batch {
        ScanAccess::Index(&plan)
    } else {
        ScanAccess::Seq
    };
    assert_eq!(
        delete
            .delete(access, Some(&filter), Deadline::NONE)
            .unwrap(),
        if batch { 2 } else { 1 },
    );
    assert!(judged.get());
    let published = watch_index_publication();
    let mut writes = delete.txn_versions().unwrap().write_store();
    let preflight = writes.detect_conflicts_safe();
    let outcome = writes.commit();
    let seen = store.get_visible_version(1, id.into()).map(|v| v.data);
    let unique = store.get_index("t_u").unwrap();
    let holders = |key: i64| {
        unique
            .find(&[key.into()])
            .unwrap()
            .iter()
            .map(|e| e.row_id)
            .collect::<Vec<_>>()
    };
    assert!(
        matches!(&outcome, Err(Error::WriteConflict { row_id: Some(1), .. })),
        "raw commit: {outcome:?}; indexes published: {}; row: {seen:?}; UNIQUE 7: {:?}; UNIQUE 9: {:?}",
        published.get(), holders(7), holders(9),
    );
    assert!(matches!(
        preflight,
        Err(Error::WriteConflict {
            row_id: Some(1),
            ..
        })
    ));
    assert!(!published.get());
    assert_eq!(seen, Some(row(winner.into())));
    assert_eq!(holders(winner), [1]);
    assert!(holders(if round_trip { 9 } else { 7 }).is_empty());
    if batch {
        assert_eq!(holders(8), [2]);
    }
    drop(writes);
    drop(delete);
    txn.rollback().unwrap();
    assert!(holders(7).is_empty());
    assert!(holders(9).is_empty());
    db.execute("INSERT INTO t VALUES (3, 7, 7), (4, 7, 9)", ())
        .unwrap();
    assert_eq!(holders(7), [3]);
    assert_eq!(holders(9), [4]);
}

#[test]
fn raw_single_delete_rejects_own_newer_publication() {
    check_raw_delete_after_own_publication("memory://raw_single_delete_own_newer", false, false);
}

#[test]
fn raw_single_delete_rejects_own_equal_publication() {
    check_raw_delete_after_own_publication("memory://raw_single_delete_own_equal", false, true);
}

#[test]
fn raw_index_batch_delete_rejects_own_newer_publication() {
    check_raw_delete_after_own_publication("memory://raw_batch_delete_own_newer", true, false);
}

#[test]
fn raw_index_batch_delete_rejects_own_equal_publication() {
    check_raw_delete_after_own_publication("memory://raw_batch_delete_own_equal", true, true);
}

fn check_raw_update_original_from_scan(dsn: &str, filtered: bool) {
    use stoolap::core::{Operator, Row};
    use stoolap::executor::Deadline;
    use stoolap::storage::expression::{ComparisonExpr, Expression};
    use stoolap::storage::mvcc::version_store::TransactionVersionStore;

    let db = Database::open(dsn).unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER)", ())
        .unwrap();
    db.execute("CREATE UNIQUE INDEX t_k ON t(k)", ()).unwrap();
    let store = db.engine().get_version_store("t").unwrap();
    let mut txn = db.engine().begin_transaction().unwrap();
    let id = txn.id();
    let row = |k: i64| Row::from(vec![1i64.into(), k.into()]);
    let mut first = TransactionVersionStore::new(store.clone(), id);
    first.put(1, row(7), false).unwrap();
    first.commit().unwrap();

    let rows = if filtered {
        let mut filter = ComparisonExpr::new("k", Operator::Eq, 7i64.into());
        filter.prepare_for_schema(&store.schema());
        store.get_all_visible_rows_for_update_filtered(
            id,
            &filter,
            |_| false,
            |_| false,
            Deadline::NONE,
        )
    } else {
        store.get_all_visible_rows_for_update(id, Deadline::NONE)
    }
    .unwrap();
    let [(row_id, data, original)] = rows.try_into().ok().unwrap();
    assert_eq!((row_id, data), (1, row(7)));
    let mut second = TransactionVersionStore::new(store.clone(), id);
    second
        .put_with_original(row_id, row(9), original, false)
        .unwrap();
    second.commit().unwrap();

    let unique = store.get_index("t_k").unwrap();
    assert_eq!(
        store.get_visible_version(1, id.into()).unwrap().data,
        row(9)
    );
    assert_eq!(unique.find(&[9i64.into()]).unwrap()[0].row_id, 1);
    assert!(unique.find(&[7i64.into()]).unwrap().is_empty());
    txn.rollback().unwrap();
    assert!(store.get_latest_version_id(1).is_none());
    assert!(unique.find(&[9i64.into()]).unwrap().is_empty());
    assert!(unique.find(&[7i64.into()]).unwrap().is_empty());
    db.execute("INSERT INTO t VALUES (2, 7), (3, 9)", ())
        .unwrap();
}

#[test]
fn raw_update_accepts_a_current_original_from_a_full_scan() {
    check_raw_update_original_from_scan("memory://raw_update_current_scan_original", false);
}

#[test]
fn raw_update_accepts_a_current_original_from_a_filtered_scan() {
    check_raw_update_original_from_scan("memory://raw_update_current_filter_original", true);
}

#[test]
fn raw_same_transaction_publication_cannot_enter_after_index_publication() {
    use stoolap::core::Row;
    use stoolap::storage::mvcc::version_store::TransactionVersionStore;

    let _guard = test_failpoints::FailpointGuard::new();
    let db = Database::open("memory://raw_publication_blocks_same_txn").unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER)", ())
        .unwrap();
    db.execute("CREATE UNIQUE INDEX t_k ON t(k)", ()).unwrap();
    let store = db.engine().get_version_store("t").unwrap();
    let mut txn = db.engine().begin_transaction().unwrap();
    let id = txn.id();
    let row = |k: i64| Row::from(vec![1i64.into(), k.into()]);
    let mut first = TransactionVersionStore::new(store.clone(), id);
    first.put(1, row(7), false).unwrap();
    first.commit().unwrap();
    let mut outer = TransactionVersionStore::new(store.clone(), id);
    outer.put(1, row(9), false).unwrap();
    let mut rival = TransactionVersionStore::new(store.clone(), id);
    rival.put(1, row(11), false).unwrap();

    let reply = std::rc::Rc::new(std::cell::RefCell::new(None));
    let recorded = reply.clone();
    let at_index = store.clone();
    test_failpoints::after_indexes_published(move || {
        assert_eq!(
            at_index.get_visible_version(1, id.into()).unwrap().data,
            row(7)
        );
        let index = at_index.get_index("t_k").unwrap();
        assert_eq!(index.find(&[9i64.into()]).unwrap()[0].row_id, 1);
        *recorded.borrow_mut() = Some(rival.commit());
    });
    outer.commit().unwrap();
    let rival = reply
        .borrow_mut()
        .take()
        .expect("outer publication reached its indexes");
    assert!(
        matches!(rival, Err(Error::WriteConflict { .. })),
        "rival commit: {rival:?}"
    );
    assert_eq!(
        store.get_visible_version(1, id.into()).unwrap().data,
        row(9)
    );
    let index = store.get_index("t_k").unwrap();
    assert_eq!(index.find(&[9i64.into()]).unwrap()[0].row_id, 1);
    assert!(index.find(&[11i64.into()]).unwrap().is_empty());
    txn.rollback().unwrap();
    assert!(store.get_latest_version_id(1).is_none());
    assert!(index.find(&[9i64.into()]).unwrap().is_empty());
    db.execute("INSERT INTO t VALUES (2, 7), (3, 9), (4, 11)", ())
        .unwrap();
}

#[test]
fn raw_publications_are_seen_at_the_transaction_commit_point() {
    use stoolap::core::Row;
    use stoolap::storage::mvcc::version_store::TransactionVersionStore;

    let db = Database::open("memory://raw_publication_commit_point").unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER)", ())
        .unwrap();
    db.execute("CREATE TABLE anchor (id INTEGER PRIMARY KEY)", ())
        .unwrap();
    let store = db.engine().get_version_store("t").unwrap();
    let mut first = db.engine().begin_transaction().unwrap();
    let mut raw = TransactionVersionStore::new(store.clone(), first.id());
    raw.put(1, Row::from(vec![1i64.into(), 7i64.into()]), false)
        .unwrap();
    raw.commit().unwrap();
    first
        .get_table("anchor")
        .unwrap()
        .insert(Row::from(vec![1i64.into()]))
        .unwrap();
    first.commit().unwrap();

    let mut second = db.engine().begin_transaction().unwrap();
    for k in [8i64, 9] {
        let mut raw = TransactionVersionStore::new(store.clone(), second.id());
        raw.put(1, Row::from(vec![1i64.into(), k.into()]), false)
            .unwrap();
        raw.commit().unwrap();
    }
    second
        .get_table("anchor")
        .unwrap()
        .insert(Row::from(vec![2i64.into()]))
        .unwrap();
    second.commit().unwrap();

    for (id, k) in [(first.id(), 7i64), (second.id(), 9)] {
        assert_eq!(
            db.query_one::<i64, _>(&format!("SELECT k FROM t AS OF TRANSACTION {id}"), ())
                .unwrap(),
            k,
        );
    }
}

fn check_raw_delete_after_seal(rewrites: usize) {
    use stoolap::core::{Operator, Value};
    use stoolap::executor::Deadline;
    use stoolap::storage::expression::{ComparisonExpr, Expression};
    use stoolap::storage::index::HnswIndex;
    use stoolap::storage::mvcc::{version_store::TransactionVersionStore, MVCCTable};
    use stoolap::storage::traits::{ScanAccess, Table};

    let _guard = test_failpoints::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!(
        "file://{}?sync_mode=full&checkpoint_on_close=off&checkpoint_interval=0",
        dir.path().display()
    );
    let db = Database::open(&dsn).unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER, u INTEGER UNIQUE, v VECTOR(2))",
        (),
    )
    .unwrap();
    db.execute("CREATE INDEX t_k ON t(k)", ()).unwrap();
    db.execute("CREATE INDEX t_v ON t(v) USING HNSW", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1, 7, 9, '[1,0]')", ())
        .unwrap();

    let mut txn = db.engine().begin_transaction().unwrap();
    let store = db.engine().get_version_store("t").unwrap();
    let local = TransactionVersionStore::new(store.clone(), txn.id());
    let mut handle = MVCCTable::new(txn.id(), store.clone(), local);
    let mut filter = ComparisonExpr::new("id", Operator::Eq, Value::Integer(1));
    filter.prepare_for_schema(handle.schema());
    let other = db.clone();
    let sealing = store.clone();
    let original_txn = store.get_latest_version_id(1).unwrap();
    test_failpoints::after_hot_rows_judged(move |path| {
        assert_eq!(path, "delete-scan");
        for value in ["[0,1]", "[1,0]"].into_iter().take(rewrites) {
            assert_eq!(
                other
                    .execute("UPDATE t SET v = ? WHERE id = 1", (value,))
                    .unwrap(),
                1
            );
        }
        assert_eq!(
            sealing.get_latest_version_id(1) == Some(original_txn),
            rewrites == 0
        );
        other.engine().seal_for_test().unwrap();
        assert!(!other.engine().volume_stats().is_empty());
    });
    assert_eq!(
        handle
            .delete(ScanAccess::Seq, Some(&filter), Deadline::NONE)
            .unwrap(),
        1
    );
    assert_eq!(store.get_latest_version_id(1), None);
    let index = store.get_index("t_v").unwrap();
    let hnsw = index.as_any().downcast_ref::<HnswIndex>().unwrap();
    let a = Value::vector(vec![1.0, 0.0]);
    let b = Value::vector(vec![0.0, 1.0]);
    let (winning, other) = if rewrites == 1 { (&b, &a) } else { (&a, &b) };
    let memberships =
        || [winning, other].map(|value| hnsw.find_exact_duplicate(value, i64::MIN, None));
    assert_eq!(memberships(), [Some(1), None]);

    let published = watch_index_publication();
    let mut writes = handle.txn_versions().unwrap().write_store();
    let preflight = writes.detect_conflicts_safe();
    let result = writes.commit();
    drop(writes);
    drop(handle);
    txn.rollback().unwrap();

    assert_eq!(store.get_latest_version_id(1), None);
    assert_eq!(
        memberships(),
        [Some(1), None],
        "raw rollback must retain the winning sealed vector"
    );
    assert!(
        matches!(
            preflight,
            Err(Error::WriteConflict {
                row_id: Some(1),
                ..
            })
        ),
        "raw preflight: {preflight:?}"
    );
    assert!(
        matches!(
            result,
            Err(Error::WriteConflict {
                row_id: Some(1),
                ..
            })
        ),
        "raw commit: {result:?}"
    );
    assert!(!published.get());

    if rewrites == 0 {
        let neighbor_dir = tempfile::tempdir().unwrap();
        let neighbor = Database::open(&format!(
            "file://{}?sync_mode=full&checkpoint_on_close=off&checkpoint_interval=0",
            neighbor_dir.path().display()
        ))
        .unwrap();
        neighbor
            .execute("CREATE TABLE sibling (id INTEGER PRIMARY KEY)", ())
            .unwrap();
        let writer = neighbor.clone();
        let inserted = std::rc::Rc::new(std::cell::RefCell::new(None));
        let outcome = inserted.clone();
        let target = dir.path().to_path_buf();
        db.execute("BEGIN", ()).unwrap();
        assert_eq!(db.execute("DELETE FROM t WHERE id = 1", ()).unwrap(), 1);
        test_failpoints::before_commit_marker(move || {
            test_failpoints::fail_wal_syncs_under(Some(&target));
            *outcome.borrow_mut() = Some(
                std::thread::spawn(move || writer.execute("INSERT INTO sibling VALUES (1)", ()))
                    .join(),
            );
        });
        let failed = db.execute("COMMIT", ());
        test_failpoints::fail_wal_syncs_under(None);
        assert!(
            failed
                .as_ref()
                .is_err_and(|err| err.to_string().contains("failpoint: WAL sync")),
            "the segment-aware publication did not fail its WAL sync: {failed:?}"
        );
        let sibling = inserted
            .borrow_mut()
            .take()
            .expect("the marker hook ran")
            .unwrap();
        assert_eq!(sibling.unwrap(), 1);
        assert_eq!(
            neighbor
                .query_one::<i64, _>("SELECT id FROM sibling", ())
                .unwrap(),
            1
        );
        assert!(
            published.get(),
            "the segment-aware commit did not reach publication"
        );
        assert_eq!(memberships(), [Some(1), None]);
        assert_eq!(
            db.query_one::<i64, _>("SELECT id FROM t WHERE id = 1 AND k = 7 AND u = 9", ())
                .unwrap(),
            1
        );
        drop((index, store, db));
        let db = Database::open(&dsn).unwrap();
        assert!(matches!(
            db.execute("INSERT INTO t VALUES (2, 7, 9, '[1,0]')", ()),
            Err(Error::UniqueConstraint { .. })
        ));
        assert_eq!(db.execute("DELETE FROM t WHERE id = 1", ()).unwrap(), 1);
        let index = db
            .engine()
            .get_version_store("t")
            .unwrap()
            .get_index("t_v")
            .unwrap();
        let hnsw = index.as_any().downcast_ref::<HnswIndex>().unwrap();
        assert_eq!(hnsw.find_exact_duplicate(winning, i64::MIN, None), None);
        assert_eq!(
            db.execute("INSERT INTO t VALUES (2, 7, 9, '[1,0]')", ())
                .unwrap(),
            1
        );
    }
}

#[test]
fn raw_delete_refuses_a_newer_sealed_vector() {
    check_raw_delete_after_seal(1);
}

#[test]
fn raw_delete_refuses_a_newer_sealed_version_with_identical_values() {
    check_raw_delete_after_seal(2);
}

#[test]
fn raw_delete_refuses_the_same_sealed_version_then_segment_aware_retry_can_delete() {
    check_raw_delete_after_seal(0);
}

#[test]
fn raw_hot_delete_can_publish_and_roll_back_after_reopen() {
    use stoolap::storage::mvcc::version_store::TransactionVersionStore;

    let _guard = test_failpoints::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!(
        "file://{}?checkpoint_on_close=off&checkpoint_interval=0",
        dir.path().display()
    );
    drop(setup(&dsn, true));
    let db = Database::open(&dsn).unwrap();
    assert_eq!(db.execute("INSERT INTO t VALUES (4, 9)", ()).unwrap(), 1);
    let mut txn = db.engine().begin_transaction().unwrap();
    let store = db.engine().get_version_store("t").unwrap();
    let version = store.get_visible_version(4, txn.id().into()).unwrap();
    let index = store.get_index("t_v").unwrap();
    let key = [9i64.into()];
    assert_eq!(index.find(&key).unwrap()[0].row_id, 4);
    let mut local = TransactionVersionStore::new(store.clone(), txn.id());
    local
        .put_with_original(4, version.data.clone(), version, true)
        .unwrap();
    local.detect_conflicts_safe().unwrap();
    let published = watch_index_publication();
    local.commit().unwrap();
    assert!(published.get());
    assert!(index.find(&key).unwrap().is_empty());
    txn.rollback().unwrap();
    assert_eq!(index.find(&key).unwrap()[0].row_id, 4);
    assert_eq!(
        db.query_one::<i64, _>("SELECT v FROM t WHERE id = 4", ())
            .unwrap(),
        9
    );
}

#[test]
fn raw_publication_refuses_during_first_seal_before_the_hot_head_leaves() {
    use stoolap::storage::mvcc::version_store::TransactionVersionStore;

    let _guard = test_failpoints::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = setup(
        &format!(
            "file://{}?checkpoint_on_close=off&checkpoint_interval=0",
            dir.path().display()
        ),
        true,
    );
    let mut txn = db.engine().begin_transaction().unwrap();
    let store = db.engine().get_version_store("t").unwrap();
    let mut local = TransactionVersionStore::new(store.clone(), txn.id());
    let original = store.get_visible_version(1, txn.id().into()).unwrap();
    let at_seal = store.clone();
    let outcome = std::rc::Rc::new(std::cell::RefCell::new(None));
    let recorded = outcome.clone();
    assert!(db.engine().volume_stats().is_empty());
    test_failpoints::in_seal_after_rows_classified(move || {
        assert_eq!(at_seal.get_latest_version_id(1), Some(original.txn_id));
        local
            .put_with_original(1, original.data.clone(), original, true)
            .unwrap();
        let published = watch_index_publication();
        *recorded.borrow_mut() = Some((local.commit(), published.get()));
    });
    db.engine().seal_for_test().unwrap();
    txn.rollback().unwrap();
    let (result, published) = outcome
        .borrow_mut()
        .take()
        .expect("seal classified the original");
    assert!(
        matches!(result, Err(Error::WriteConflict { .. })),
        "raw commit: {result:?}"
    );
    assert!(!published);
    assert_eq!(store.get_latest_version_id(1), None);
    assert!(!db.engine().volume_stats().is_empty());
    assert_eq!(
        db.query_one::<i64, _>("SELECT v FROM t WHERE id = 1", ())
            .unwrap(),
        1
    );
}

#[test]
fn raw_publication_under_seal_reports_an_ended_transaction() {
    use stoolap::core::Row;
    use stoolap::storage::mvcc::version_store::TransactionVersionStore;

    let _guard = test_failpoints::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = setup(
        &format!(
            "file://{}?checkpoint_on_close=off&checkpoint_interval=0",
            dir.path().display()
        ),
        true,
    );
    let store = db.engine().get_version_store("t").unwrap();
    let mut ended = db.engine().begin_transaction().unwrap();
    let mut pending = TransactionVersionStore::new(store.clone(), ended.id());
    pending
        .put(4, Row::from(vec![4i64.into(), 9i64.into()]), false)
        .unwrap();
    ended.rollback().unwrap();

    let mut open = db.engine().begin_transaction().unwrap();
    let mut active = TransactionVersionStore::new(store.clone(), open.id());
    active
        .put(5, Row::from(vec![5i64.into(), 10i64.into()]), false)
        .unwrap();
    let places = test_failpoints::publication_places_taken();
    let observed = std::rc::Rc::new(std::cell::Cell::new(false));
    let reached = observed.clone();
    let at_seal = store.clone();
    test_failpoints::in_seal_after_rows_classified(move || {
        assert!(at_seal.get_latest_version_id(1).is_some());
        reached.set(true);
        let published = watch_index_publication();
        assert!(matches!(active.commit(), Err(Error::WriteConflict { .. })));
        let result = pending.commit();
        assert!(matches!(result, Err(Error::TransactionEnded)), "{result:?}");
        assert!(matches!(
            pending.detect_conflicts_safe(),
            Err(Error::TransactionEnded)
        ));
        assert!(!published.get());
        assert_eq!(test_failpoints::publication_places_taken(), places);
    });
    db.engine().seal_for_test().unwrap();
    assert!(observed.get());
    let kept = test_failpoints::forgotten_transactions_kept();
    open.rollback().unwrap();
    assert_eq!(test_failpoints::forgotten_transactions_kept(), kept);
    let index = store.get_index("t_v").unwrap();
    for (row_id, key) in [(4, 9i64), (5, 10)] {
        assert_eq!(store.get_latest_version_id(row_id), None);
        assert!(index.find(&[key.into()]).unwrap().is_empty());
    }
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
