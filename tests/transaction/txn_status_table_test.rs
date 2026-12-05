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

//! Visibility answered by the transaction status table: rows of a
//! transaction that never committed stay hidden, however it ended

use std::sync::Arc;

use stoolap::core::{Row, Value};
use stoolap::storage::mvcc::version_store::TransactionVersionStore;
use stoolap::storage::mvcc::MVCCTable;
use stoolap::storage::traits::{Engine, Table};
use stoolap::storage::TransactionRegistry;
use stoolap::Database;

fn table(dsn: &str) -> Database {
    let db = Database::open(dsn).unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER)", ())
        .unwrap();
    db
}

fn rows(db: &Database) -> usize {
    db.query("SELECT * FROM t", ()).unwrap().count()
}

#[test]
fn rows_published_before_a_rollback_stay_hidden() {
    let db = table("memory://txn_status_published_rollback");
    let mut txn = db.engine().begin_transaction().unwrap();
    let store = db.engine().get_version_store("t").unwrap();
    let local = TransactionVersionStore::new(Arc::clone(&store), txn.id());
    let mut handle = MVCCTable::new(txn.id(), store, local);
    handle
        .insert(Row::from(vec![Value::Integer(1), Value::Integer(7)]))
        .unwrap();
    handle
        .txn_versions()
        .unwrap()
        .write_store()
        .commit()
        .unwrap();
    drop(handle);
    txn.rollback().unwrap();
    assert_eq!(
        rows(&db),
        0,
        "a rolled back transaction's row became visible"
    );
}

/// The rolled back row's keys are free again: its primary key, and a key
/// of a unique index, whether the handle goes before the rollback or after
#[test]
fn rows_published_before_a_rollback_leave_their_keys_free() {
    for dropped_first in [true, false] {
        let db = table(&format!(
            "memory://txn_status_published_rollback_keys_{dropped_first}"
        ));
        db.execute("CREATE UNIQUE INDEX t_k ON t (k)", ()).unwrap();
        let mut txn = db.engine().begin_transaction().unwrap();
        let store = db.engine().get_version_store("t").unwrap();
        let local = TransactionVersionStore::new(Arc::clone(&store), txn.id());
        let mut handle = MVCCTable::new(txn.id(), store, local);
        handle
            .insert(Row::from(vec![Value::Integer(1), Value::Integer(7)]))
            .unwrap();
        handle
            .txn_versions()
            .unwrap()
            .write_store()
            .commit()
            .unwrap();
        if dropped_first {
            drop(handle);
            txn.rollback().unwrap();
        } else {
            txn.rollback().unwrap();
            drop(handle);
        }
        db.execute("INSERT INTO t VALUES (1, 9)", ()).unwrap();
        db.execute("INSERT INTO t VALUES (2, 7)", ()).unwrap();
        assert_eq!(rows(&db), 2, "dropped first: {dropped_first}");
    }
}

/// A handle that goes before its transaction commits leaves the
/// publication to the commit: the row stays, with its keys
#[test]
fn rows_published_before_a_commit_stay_after_their_handle_goes() {
    let db = table("memory://txn_status_published_commit_keys");
    db.execute("CREATE UNIQUE INDEX t_k ON t (k)", ()).unwrap();
    let mut txn = db.engine().begin_transaction().unwrap();
    let store = db.engine().get_version_store("t").unwrap();
    let local = TransactionVersionStore::new(Arc::clone(&store), txn.id());
    let mut handle = MVCCTable::new(txn.id(), store, local);
    handle
        .insert(Row::from(vec![Value::Integer(1), Value::Integer(7)]))
        .unwrap();
    handle
        .txn_versions()
        .unwrap()
        .write_store()
        .commit()
        .unwrap();
    drop(handle);
    txn.commit().unwrap();
    assert_eq!(rows(&db), 1);
    assert!(db.execute("INSERT INTO t VALUES (1, 9)", ()).is_err());
    assert!(db.execute("INSERT INTO t VALUES (2, 7)", ()).is_err());
    assert_eq!(rows(&db), 1);
}

/// A table dropped before the rollback of a publication parked on it: the
/// rollback takes nothing back into it, and a table of the same name is
/// new
#[test]
fn a_publication_parked_on_a_dropped_table_rolls_back_quietly() {
    let db = table("memory://txn_status_published_dropped_table");
    db.execute("CREATE UNIQUE INDEX t_k ON t (k)", ()).unwrap();
    let mut txn = db.engine().begin_transaction().unwrap();
    let store = db.engine().get_version_store("t").unwrap();
    let local = TransactionVersionStore::new(Arc::clone(&store), txn.id());
    let mut handle = MVCCTable::new(txn.id(), store, local);
    handle
        .insert(Row::from(vec![Value::Integer(1), Value::Integer(7)]))
        .unwrap();
    handle
        .txn_versions()
        .unwrap()
        .write_store()
        .commit()
        .unwrap();
    drop(handle);
    db.execute("DROP TABLE t", ()).unwrap();
    txn.rollback().unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER)", ())
        .unwrap();
    db.execute("CREATE UNIQUE INDEX t_k ON t (k)", ()).unwrap();
    db.execute("INSERT INTO t VALUES (1, 7)", ()).unwrap();
    assert_eq!(rows(&db), 1);
}

#[test]
fn a_store_held_past_its_rollback_cannot_publish() {
    let db = table("memory://txn_status_publish_after_rollback");
    let mut txn = db.engine().begin_transaction().unwrap();
    let store = db.engine().get_version_store("t").unwrap();
    let local = TransactionVersionStore::new(Arc::clone(&store), txn.id());
    let mut handle = MVCCTable::new(txn.id(), store, local);
    handle
        .insert(Row::from(vec![Value::Integer(1), Value::Integer(7)]))
        .unwrap();
    txn.rollback().unwrap();
    assert!(handle
        .txn_versions()
        .unwrap()
        .write_store()
        .commit()
        .is_err());
    assert_eq!(rows(&db), 0, "an ended transaction published a row");
}

#[test]
fn a_store_held_past_its_drop_cannot_publish() {
    let db = table("memory://txn_status_publish_after_drop");
    let txn = db.engine().begin_transaction().unwrap();
    let store = db.engine().get_version_store("t").unwrap();
    let local = TransactionVersionStore::new(Arc::clone(&store), txn.id());
    let mut handle = MVCCTable::new(txn.id(), store, local);
    handle
        .insert(Row::from(vec![Value::Integer(1), Value::Integer(7)]))
        .unwrap();
    drop(txn);
    assert!(handle
        .txn_versions()
        .unwrap()
        .write_store()
        .commit()
        .is_err());
    assert_eq!(rows(&db), 0, "an ended transaction published a row");
}

#[test]
fn rows_of_a_transaction_dropped_after_publishing_stay_hidden() {
    let db = table("memory://txn_status_published_drop");
    let txn = db.engine().begin_transaction().unwrap();
    let store = db.engine().get_version_store("t").unwrap();
    let local = TransactionVersionStore::new(Arc::clone(&store), txn.id());
    let mut handle = MVCCTable::new(txn.id(), store, local);
    handle
        .insert(Row::from(vec![Value::Integer(1), Value::Integer(7)]))
        .unwrap();
    handle
        .txn_versions()
        .unwrap()
        .write_store()
        .commit()
        .unwrap();
    drop(handle);
    drop(txn);
    assert_eq!(rows(&db), 0, "a dropped transaction's row became visible");
}

#[test]
fn many_read_only_transactions_leave_old_commits_visible() {
    let db = table("memory://txn_status_read_only_churn");
    for id in 1..=100i64 {
        db.execute("INSERT INTO t VALUES ($1, 0)", (id,)).unwrap();
    }
    for _ in 0..40_000 {
        db.query("SELECT COUNT(*) FROM t WHERE k = 1", ())
            .unwrap()
            .count();
    }
    db.execute("BEGIN", ()).unwrap();
    db.execute("INSERT INTO t VALUES (1000, 0)", ()).unwrap();
    db.execute("ROLLBACK", ()).unwrap();
    assert_eq!(rows(&db), 100);
}

#[test]
fn an_id_from_another_registry_is_not_taken_for_committed() {
    let first = TransactionRegistry::new();
    let (id, _) = first.begin_transaction();
    first.commit_transaction(id);
    let second = TransactionRegistry::new();
    let (open, _) = second.begin_transaction();
    assert_eq!(open, id);
    assert!(first.is_directly_visible(id));
    assert!(!second.is_directly_visible(open));
    second.forget_transaction(open);
}

#[cfg(feature = "test-failpoints")]
#[test]
fn old_rows_are_checked_without_the_lock_after_many_read_only_transactions() {
    let db = table("memory://txn_status_no_locked_check");
    for id in 1..=100i64 {
        db.execute("INSERT INTO t VALUES ($1, 0)", (id,)).unwrap();
    }
    for _ in 0..40_000 {
        db.query("SELECT COUNT(*) FROM t WHERE k = 1", ())
            .unwrap()
            .count();
    }
    stoolap::test_failpoints::take_read_paths();
    assert_eq!(rows(&db), 100);
    let locked = stoolap::test_failpoints::take_read_paths()
        .into_iter()
        .filter(|path| *path == "registry.check_committed.locked")
        .count();
    assert_eq!(locked, 0, "old rows were checked under the registry lock");
}

/// Transaction ids one status segment holds
#[cfg(feature = "test-failpoints")]
const SEGMENT_IDS: i64 = 16_384;

#[cfg(feature = "test-failpoints")]
#[test]
fn a_late_publication_cannot_take_the_slot_of_the_transaction_that_reused_it() {
    use std::cell::RefCell;
    use std::rc::Rc;
    use stoolap::storage::traits::Transaction;

    let db = table("memory://txn_status_slot_reuse");
    let mut txn = db.engine().begin_transaction().unwrap();
    let ended = txn.id();
    let store = db.engine().get_version_store("t").unwrap();
    let local = TransactionVersionStore::new(Arc::clone(&store), ended);
    let mut handle = MVCCTable::new(ended, store, local);
    handle
        .insert(Row::from(vec![Value::Integer(1), Value::Integer(7)]))
        .unwrap();
    txn.rollback().unwrap();

    let engine = Arc::clone(db.engine());
    let reuser: Rc<RefCell<Option<Box<dyn Transaction>>>> = Rc::new(RefCell::new(None));
    let hook_reuser = Rc::clone(&reuser);
    stoolap::test_failpoints::after_status_run_checked(move || loop {
        let next = engine.begin_transaction().unwrap();
        if next.id() == ended + SEGMENT_IDS {
            *hook_reuser.borrow_mut() = Some(next);
            break;
        }
    });
    let published = handle.txn_versions().unwrap().write_store().commit();
    let reused = reuser.borrow_mut().take();
    assert!(reused.is_some(), "the segment was handed to a later run");
    assert!(published.is_err(), "the ended transaction was let in");
    assert_eq!(rows(&db), 0, "an ended transaction published a row");
    let mut reused = reused.unwrap();
    assert!(reused.rollback().is_ok());
}

/// A rollback between a publication taking its place and the check that
/// lets it in ends the place too: nothing stays parked, so the store goes
/// with its last owner
#[cfg(feature = "test-failpoints")]
#[test]
fn a_publication_refused_after_taking_its_place_leaves_nothing_parked() {
    let db = table("memory://txn_status_refused_place");
    let txn = db.engine().begin_transaction().unwrap();
    let store = db.engine().get_version_store("t").unwrap();
    let weak = Arc::downgrade(&store);
    let local = TransactionVersionStore::new(Arc::clone(&store), txn.id());
    let mut handle = MVCCTable::new(txn.id(), store, local);
    handle
        .insert(Row::from(vec![Value::Integer(1), Value::Integer(7)]))
        .unwrap();
    let mut ending = Some(txn);
    stoolap::test_failpoints::after_status_run_checked(move || {
        ending.take().unwrap().rollback().unwrap();
    });
    let published = handle.txn_versions().unwrap().write_store().commit();
    assert!(published.is_err(), "the ended transaction was let in");
    drop(handle);
    assert_eq!(rows(&db), 0);
    drop(db);
    assert!(weak.upgrade().is_none(), "the store outlived its owners");
}

#[test]
fn a_key_a_rolled_back_transaction_inserted_and_deleted_is_free_for_the_next_insert() {
    // One row commits through the single-row path, two through the batch one
    for (n, ids) in [[1].as_slice(), &[1, 2]].into_iter().enumerate() {
        let db = table(&format!("memory://txn_status_rolled_back_key_{n}"));
        db.execute("CREATE UNIQUE INDEX t_k ON t (k)", ()).unwrap();
        let mut txn = db.engine().begin_transaction().unwrap();
        let store = db.engine().get_version_store("t").unwrap();
        let local = TransactionVersionStore::new(Arc::clone(&store), txn.id());
        let mut handle = MVCCTable::new(txn.id(), store, local);
        for &id in ids {
            handle
                .insert(Row::from(vec![Value::Integer(id), Value::Integer(id + 6)]))
                .unwrap();
        }
        handle.delete_by_row_ids(ids).unwrap();
        handle
            .txn_versions()
            .unwrap()
            .write_store()
            .commit()
            .unwrap();
        drop(handle);
        txn.rollback().unwrap();
        for &id in ids {
            db.execute("INSERT INTO t VALUES ($1, $2)", (id, id + 6))
                .unwrap();
        }
        assert_eq!(rows(&db), ids.len());
    }
}

/// Committed rows deleted before, between and after new ones in the
/// commit's order keep their keys through the undo
#[test]
fn committed_rows_a_rolled_back_transaction_deleted_keep_their_keys() {
    // In the commit's order 5, 2, 4, 1, 6, 3
    let (committed, new) = ([3i64, 4, 5], [1i64, 2, 6]);
    let db = table("memory://txn_status_rolled_back_mixed_keys");
    db.execute("CREATE UNIQUE INDEX t_k ON t (k)", ()).unwrap();
    for id in committed {
        db.execute("INSERT INTO t VALUES ($1, $2)", (id, id + 10))
            .unwrap();
    }
    let mut txn = db.engine().begin_transaction().unwrap();
    let store = db.engine().get_version_store("t").unwrap();
    let local = TransactionVersionStore::new(Arc::clone(&store), txn.id());
    let mut handle = MVCCTable::new(txn.id(), store, local);
    for id in new {
        handle
            .insert(Row::from(vec![Value::Integer(id), Value::Integer(id + 10)]))
            .unwrap();
    }
    let all: Vec<i64> = committed.iter().chain(&new).copied().collect();
    handle.delete_by_row_ids(&all).unwrap();
    handle
        .txn_versions()
        .unwrap()
        .write_store()
        .commit()
        .unwrap();
    drop(handle);
    txn.rollback().unwrap();
    for id in committed {
        let k = id + 10;
        assert!(db.execute("INSERT INTO t VALUES (100, $1)", (k,)).is_err());
        let found: i64 = db.query_one("SELECT k FROM t WHERE k = $1", (k,)).unwrap();
        assert_eq!(found, k);
    }
    for id in new {
        db.execute("INSERT INTO t VALUES ($1, $2)", (id, id + 10))
            .unwrap();
    }
    assert_eq!(rows(&db), all.len());
}

/// Two publications of one transaction over the same key, the second
/// deleting the first's row and giving its key to another: the rollback
/// takes them back newest first, whichever handle goes first
#[test]
fn publications_of_one_transaction_are_taken_back_newest_first() {
    for first_dropped_first in [true, false] {
        let db = table(&format!(
            "memory://txn_status_two_publications_{first_dropped_first}"
        ));
        db.execute("CREATE UNIQUE INDEX t_k ON t (k)", ()).unwrap();
        let mut txn = db.engine().begin_transaction().unwrap();
        let store = db.engine().get_version_store("t").unwrap();
        let open = |store: &Arc<_>| {
            let local = TransactionVersionStore::new(Arc::clone(store), txn.id());
            MVCCTable::new(txn.id(), Arc::clone(store), local)
        };
        let mut first = open(&store);
        first
            .insert(Row::from(vec![Value::Integer(1), Value::Integer(8)]))
            .unwrap();
        first
            .txn_versions()
            .unwrap()
            .write_store()
            .commit()
            .unwrap();
        let mut second = open(&store);
        assert_eq!(second.delete_by_row_ids(&[1]).unwrap(), 1);
        second
            .insert(Row::from(vec![Value::Integer(2), Value::Integer(8)]))
            .unwrap();
        second
            .txn_versions()
            .unwrap()
            .write_store()
            .commit()
            .unwrap();
        if first_dropped_first {
            drop(first);
            drop(second);
        } else {
            drop(second);
            drop(first);
        }
        txn.rollback().unwrap();
        db.execute("INSERT INTO t VALUES (1, 9)", ()).unwrap();
        db.execute("INSERT INTO t VALUES (2, 10)", ()).unwrap();
        db.execute("INSERT INTO t VALUES (3, 8)", ()).unwrap();
        assert_eq!(rows(&db), 3, "first dropped first: {first_dropped_first}");
    }
}

/// A publication's place among its transaction's publications is taken as
/// it begins: another publication of the transaction made, or the
/// rollback run, between its rows becoming visible and its records
/// parking still takes it back in the order the publications were made
#[cfg(feature = "test-failpoints")]
#[test]
fn a_publication_parks_in_the_place_it_began_in() {
    for rollback_between in [false, true] {
        let db = table(&format!(
            "memory://txn_status_publication_place_{rollback_between}"
        ));
        db.execute("CREATE UNIQUE INDEX t_k ON t (k)", ()).unwrap();
        let txn = db.engine().begin_transaction().unwrap();
        let txn_id = txn.id();
        let store = db.engine().get_version_store("t").unwrap();
        let open = move |store: &Arc<_>| {
            let local = TransactionVersionStore::new(Arc::clone(store), txn_id);
            MVCCTable::new(txn_id, Arc::clone(store), local)
        };
        let publish = |handle: &mut MVCCTable| {
            handle
                .txn_versions()
                .unwrap()
                .write_store()
                .commit()
                .unwrap()
        };
        // Published before the rollback: the newest, so taken back first
        let mut second = open(&store);
        let mut first = open(&store);
        first
            .insert(Row::from(vec![Value::Integer(1), Value::Integer(8)]))
            .unwrap();
        let mut txn = Some(txn);
        if rollback_between {
            // The row 1 the publication between deletes was published first
            publish(&mut first);
            assert_eq!(second.delete_by_row_ids(&[1]).unwrap(), 1);
            second
                .insert(Row::from(vec![Value::Integer(2), Value::Integer(8)]))
                .unwrap();
            let mut ending = txn.take();
            stoolap::test_failpoints::after_raw_publication_made(move || {
                ending.take().unwrap().rollback().unwrap();
            });
            publish(&mut second);
        } else {
            let hook_store = Arc::clone(&store);
            stoolap::test_failpoints::after_raw_publication_made(move || {
                let mut between = open(&hook_store);
                assert_eq!(between.delete_by_row_ids(&[1]).unwrap(), 1);
                between
                    .insert(Row::from(vec![Value::Integer(2), Value::Integer(8)]))
                    .unwrap();
                publish(&mut between);
            });
            publish(&mut first);
        }
        drop((first, second));
        if let Some(mut txn) = txn {
            txn.rollback().unwrap();
        }
        db.execute("INSERT INTO t VALUES (1, 9)", ()).unwrap();
        db.execute("INSERT INTO t VALUES (2, 10)", ()).unwrap();
        db.execute("INSERT INTO t VALUES (3, 8)", ()).unwrap();
        assert_eq!(rows(&db), 3, "rollback between: {rollback_between}");
    }
}
