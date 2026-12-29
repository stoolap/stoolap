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

use std::sync::atomic::Ordering;
use std::sync::{mpsc, Arc};
use std::time::Duration;

use stoolap::core::{Row, Value};
use stoolap::storage::mvcc::version_store::{TransactionVersionStore, VersionStore};
use stoolap::storage::Engine;
use stoolap::test_failpoints::{self as fp, FailpointGuard};
use stoolap::{Database, Error};

const WATCHDOG: Duration = Duration::from_secs(20);

fn run(db: &Database, sql: &str) -> i64 {
    db.execute(sql, ())
        .unwrap_or_else(|error| panic!("{sql}: {error}"))
}

fn rows(db: &Database, sql: &str) -> Vec<Vec<Value>> {
    db.query(sql, ())
        .unwrap_or_else(|error| panic!("{sql}: {error}"))
        .map(|row| {
            let row = row.unwrap();
            (0..row.len())
                .map(|at| row.get::<Value>(at).unwrap())
                .collect()
        })
        .collect()
}

fn stamp(db: &Database, sql: &str) -> Value {
    let answer = rows(db, sql);
    let [row] = answer.as_slice() else {
        panic!("{sql}: {answer:?}");
    };
    let [stamp @ Value::Timestamp(_)] = row.as_slice() else {
        panic!("{sql}: {row:?}");
    };
    stamp.clone()
}

fn each_layout(name: &str, check: impl Fn(&Database, bool)) {
    let dir = tempfile::tempdir().unwrap();
    let memory = format!("memory://{name}");
    let file = format!("file://{}?checkpoint_interval=0", dir.path().display());
    for (dsn, sealed) in [(&memory, false), (&file, true)] {
        let db = Database::open(dsn).unwrap();
        check(&db, sealed);
    }
}

#[test]
fn a_commit_closes_the_first_committed_image() {
    each_layout("versioning_commit_first_image", |db, sealed| {
        run(db, "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)");
        run(db, "INSERT INTO t VALUES (1, 10), (2, 20)");
        if sealed {
            run(db, "PRAGMA CHECKPOINT");
        }
        run(db, "ALTER TABLE t ADD SYSTEM VERSIONING");
        let e = stamp(db, "SELECT valid_from FROM t WHERE id = 1");
        let reader = db.clone();
        for (id, explicit) in [(1, false), (2, true)] {
            if explicit {
                run(db, "BEGIN");
                run(db, "UPDATE t SET n = 99 WHERE id = 2");
                run(db, "DELETE FROM t WHERE id = 2");
                run(db, "INSERT INTO t VALUES (2, 21)");
                assert_eq!(
                    rows(db, "SELECT valid_from IS NULL FROM t WHERE id = 2"),
                    [vec![Value::Boolean(true)]]
                );
                assert!(rows(&reader, "SELECT * FROM t_history WHERE id = 2").is_empty());
                run(db, "COMMIT");
            } else {
                run(db, "UPDATE t SET n = 11 WHERE id = 1");
            }
            let s = stamp(db, &format!("SELECT valid_from FROM t WHERE id = {id}"));
            assert!(s > e, "{sealed}: committed stamp did not advance");
            let old = rows(&reader, &format!("SELECT * FROM t_history WHERE id = {id}"));
            assert_eq!(
                old,
                [vec![
                    Value::Integer(id),
                    Value::Integer(id * 10),
                    e.clone(),
                    s
                ]],
                "{sealed}: archive the original, not an intermediate image"
            );
        }
    });
}

#[test]
fn an_empty_write_to_a_reused_history_name_never_archives_into_the_old_store() {
    for renamed in [true, false] {
        let name = format!("versioning_commit_reused_history_{renamed}");
        each_layout(&name, |db, sealed| {
            run(db, "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)");
            run(db, "INSERT INTO t VALUES (1, 10)");
            if sealed {
                run(db, "PRAGMA CHECKPOINT");
            }
            run(db, "CREATE TABLE t_history (id INTEGER, n INTEGER, valid_from TIMESTAMP, valid_to TIMESTAMP)");
            let ddl = db.clone();
            run(db, "BEGIN");
            assert_eq!(run(db, "UPDATE t_history SET n = 99 WHERE id = 100"), 0);
            run(
                &ddl,
                if renamed {
                    "ALTER TABLE t_history RENAME TO old"
                } else {
                    "DROP TABLE t_history"
                },
            );
            run(&ddl, "ALTER TABLE t ADD SYSTEM VERSIONING");
            assert_eq!(run(db, "UPDATE t SET n = 11 WHERE id = 1"), 1);
            if renamed {
                run(db, "COMMIT");
                assert!(rows(&ddl, "SELECT * FROM old").is_empty());
            } else {
                {
                    let _guard = FailpointGuard::new();
                    fp::after_versioned_stamp(|| panic!("stale history took a commit stamp"));
                    assert_eq!(
                        db.execute("COMMIT", ()),
                        Err(Error::SchemaChanged {
                            table: "t_history".into()
                        })
                    );
                }
                assert!(rows(&ddl, "SELECT * FROM t_history").is_empty());
                assert_eq!(rows(&ddl, "SELECT n FROM t"), [vec![Value::Integer(10)]]);
                run(&ddl, "UPDATE t SET n = 11 WHERE id = 1");
            }
            assert_eq!(rows(&ddl, "SELECT n FROM t"), [vec![Value::Integer(11)]]);
            assert_eq!(
                rows(&ddl, "SELECT n FROM t_history WHERE id = 1"),
                [vec![Value::Integer(10)]]
            );
        });
    }
}

fn commit(db: &Database, explicit: bool, write: impl FnOnce()) {
    if explicit {
        run(db, "BEGIN");
    }
    write();
    if explicit {
        run(db, "COMMIT");
    }
}

fn image(id: i64, n: i64, start: &Value, end: &Value) -> Vec<Value> {
    vec![
        Value::Integer(id),
        Value::Integer(n),
        start.clone(),
        end.clone(),
    ]
}

fn start(db: &Database, id: i64) -> Value {
    stamp(db, &format!("SELECT valid_from FROM t WHERE id = {id}"))
}

#[test]
fn inserts_upserts_prepared_writes_and_deletes_stamp_their_commits() {
    for explicit in [false, true] {
        each_layout(
            &format!("versioning_commit_dml_{explicit}"),
            |db, sealed| {
                run(
                    db,
                    "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER) WITH SYSTEM VERSIONING",
                );
                commit(db, explicit, || {
                    run(
                        db,
                        "INSERT INTO t SELECT value, value FROM generate_series(1, 600)",
                    );
                });
                assert_eq!(
                    rows(
                        db,
                        "SELECT COUNT(valid_from), COUNT(DISTINCT valid_from) FROM t"
                    ),
                    [vec![Value::Integer(600), Value::Integer(1)]]
                );
                let e = start(db, 600);
                if sealed {
                    run(db, "PRAGMA CHECKPOINT");
                }

                // Both arms of the upsert publish under one stamp.
                commit(db, explicit, || {
                    run(
                        db,
                        "INSERT INTO t VALUES (600, 9), (601, 77) \
                         ON CONFLICT (id) DO UPDATE SET n = excluded.n",
                    );
                });
                let s = start(db, 600);
                assert!(s > e);
                assert_eq!(start(db, 601), s);
                assert_eq!(
                    rows(db, "SELECT * FROM t_history"),
                    [image(600, 600, &e, &s)]
                );

                let update = db.prepare("UPDATE t SET n = $1 WHERE id = $2").unwrap();
                commit(db, explicit, || {
                    assert_eq!(update.execute((9, 600)).unwrap(), 1)
                });
                assert_eq!(start(db, 600), s);
                assert_eq!(
                    rows(db, "SELECT * FROM t_history"),
                    [image(600, 600, &e, &s)]
                );
                commit(db, explicit, || {
                    assert_eq!(update.execute((10, 600)).unwrap(), 1)
                });
                let s2 = start(db, 600);
                assert!(s2 > s);

                let delete = db
                    .prepare("DELETE FROM t WHERE id = $1 RETURNING *")
                    .unwrap();
                if sealed {
                    run(db, "PRAGMA CHECKPOINT");
                }
                commit(db, explicit, || {
                    let row = delete.query((600,)).unwrap().next().unwrap().unwrap();
                    assert_eq!((row.len(), row.get::<i64>(1).unwrap()), (2, 10));
                });
                let deleted = stamp(
                    db,
                    "SELECT valid_to FROM t_history WHERE id = 600 AND n = 10",
                );
                assert!(deleted > s2);
                assert!(rows(db, "SELECT id FROM t WHERE id = 600").is_empty());
                assert_eq!(
                    rows(
                        db,
                        "SELECT * FROM t_history WHERE id = 600 ORDER BY valid_from"
                    ),
                    [
                        image(600, 600, &e, &s),
                        image(600, 9, &s, &s2),
                        image(600, 10, &s2, &deleted)
                    ]
                );
            },
        );
    }
}

#[test]
fn rollback_and_a_transient_new_row_do_not_write_history() {
    each_layout("versioning_commit_savepoint", |db, sealed| {
        run(
            db,
            "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER) WITH SYSTEM VERSIONING",
        );
        run(db, "INSERT INTO t VALUES (1, 10), (2, 20)");
        let initial = start(db, 1);
        if sealed {
            run(db, "PRAGMA CHECKPOINT");
        }
        for sql in ["BEGIN", "DELETE FROM t", "ROLLBACK"] {
            run(db, sql);
        }
        assert_eq!(start(db, 1), initial);
        assert!(rows(db, "SELECT * FROM t_history").is_empty());
        for sql in [
            "BEGIN",
            "UPDATE t SET n = 11 WHERE id = 1",
            "SAVEPOINT keep",
            "UPDATE t SET n = -1",
            "ROLLBACK TO keep",
            "INSERT INTO t VALUES (3, 30)",
            "DELETE FROM t WHERE id = 3",
            "COMMIT",
        ] {
            run(db, sql);
        }
        let s = start(db, 1);
        assert!(s > initial);
        assert_eq!(start(db, 2), initial);
        assert_eq!(
            rows(db, "SELECT * FROM t_history"),
            [image(1, 10, &initial, &s)]
        );
        assert_eq!(
            rows(db, "SELECT * FROM t ORDER BY id"),
            [
                vec![Value::Integer(1), Value::Integer(11)],
                vec![Value::Integer(2), Value::Integer(20)]
            ]
        );
    });
}

#[test]
fn moving_keys_closes_the_old_images_under_their_original_keys() {
    for explicit in [false, true] {
        each_layout(
            &format!("versioning_commit_move_{explicit}"),
            |db, sealed| {
                run(
                    db,
                    "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER) WITH SYSTEM VERSIONING",
                );
                run(db, "INSERT INTO t VALUES (1, 10), (2, 20)");
                let e = start(db, 1);
                if sealed {
                    run(db, "PRAGMA CHECKPOINT");
                }
                commit(db, explicit, || {
                    run(db, "UPDATE t SET id = 3 - id WHERE id IN (1, 2)");
                });
                let swapped = start(db, 1);
                assert_eq!(start(db, 2), swapped);
                assert_eq!(
                    rows(db, "SELECT * FROM t_history ORDER BY id"),
                    [image(1, 10, &e, &swapped), image(2, 20, &e, &swapped)]
                );

                for sql in [
                    "UPDATE t SET id = 5 WHERE id = 1",
                    "INSERT INTO t VALUES (2, 999) ON DUPLICATE KEY UPDATE id = 6",
                ] {
                    if sealed {
                        run(db, "PRAGMA CHECKPOINT");
                    }
                    commit(db, explicit, || {
                        run(db, sql);
                    });
                }
                let moved = start(db, 5);
                let upserted = start(db, 6);
                assert!(swapped < moved && moved < upserted);
                assert_eq!(rows(db, "SELECT * FROM t_history WHERE valid_from > (SELECT MIN(valid_from) FROM t_history) ORDER BY id"),
                       [image(1, 20, &swapped, &moved), image(2, 10, &swapped, &upserted)]);
                assert_eq!(
                    rows(db, "SELECT * FROM t ORDER BY id"),
                    [
                        vec![Value::Integer(5), Value::Integer(20)],
                        vec![Value::Integer(6), Value::Integer(10)]
                    ]
                );
            },
        );
    }
}

#[test]
fn foreign_key_actions_archive_the_versioned_children() {
    for explicit in [false, true] {
        each_layout(&format!("versioning_commit_fk_{explicit}"), |db, sealed| {
            for sql in [
                "CREATE TABLE p (id INTEGER PRIMARY KEY)",
                "CREATE TABLE t (id INTEGER PRIMARY KEY REFERENCES p(id) ON DELETE CASCADE ON UPDATE CASCADE, n INTEGER) WITH SYSTEM VERSIONING",
                "CREATE TABLE child (id INTEGER PRIMARY KEY, p_id INTEGER REFERENCES p(id) ON DELETE SET NULL) WITH SYSTEM VERSIONING",
                "INSERT INTO p VALUES (1), (2)",
                "INSERT INTO t VALUES (1, 10), (2, 20)",
                "INSERT INTO child VALUES (1, 2)",
            ] {
                run(db, sql);
            }
            let e = start(db, 1);
            let c = stamp(db, "SELECT valid_from FROM child");
            if sealed {
                run(db, "PRAGMA CHECKPOINT");
            }
            commit(db, explicit, || {
                run(db, "UPDATE p SET id = 3 WHERE id = 1");
            });
            let moved = start(db, 3);
            assert_eq!(
                rows(db, "SELECT * FROM t_history"),
                [image(1, 10, &e, &moved)]
            );
            commit(db, explicit, || {
                run(db, "DELETE FROM p WHERE id = 2");
            });
            let end = stamp(db, "SELECT valid_from FROM child");
            assert!(end > moved);
            assert_eq!(
                rows(db, "SELECT * FROM t_history WHERE id = 2"),
                [image(2, 20, &e, &end)]
            );
            assert_eq!(
                rows(db, "SELECT * FROM child_history"),
                [image(1, 2, &c, &end)]
            );
            assert_eq!(
                rows(db, "SELECT p_id IS NULL FROM child"),
                [vec![Value::Boolean(true)]]
            );
            assert_eq!(rows(db, "SELECT id FROM t"), [vec![Value::Integer(3)]]);
        });
    }
}

fn setup(db: &Database, sealed: bool) {
    run(
        db,
        "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER) WITH SYSTEM VERSIONING",
    );
    run(db, "INSERT INTO t VALUES (1, 0), (2, 0)");
    if sealed {
        run(db, "PRAGMA CHECKPOINT");
    }
}

fn balances(db: &Database) -> Vec<i64> {
    db.query("SELECT n FROM t ORDER BY id", ())
        .unwrap()
        .map(|row| row.unwrap().get(0).unwrap())
        .collect()
}

fn historical_balances(db: &Database, at: Value) -> Vec<i64> {
    db.query(
        "SELECT id, n FROM t WHERE valid_from <= $1 UNION ALL \
              SELECT id, n FROM t_history WHERE valid_from <= $1 AND $1 < valid_to ORDER BY id",
        (at,),
    )
    .unwrap()
    .map(|row| row.unwrap().get(1).unwrap())
    .collect()
}

#[test]
fn a_waiting_versioned_writer_has_no_publication_for_an_index_build_to_wait_for() {
    let _guard = FailpointGuard::new();
    each_layout("versioning_commit_turn", |db, sealed| {
        setup(db, sealed);
        let e = start(db, 1);
        let (a_stopped, a_stamp) = mpsc::channel();
        let (resume_a, a_go) = mpsc::channel();
        let a = db.clone();
        let a = std::thread::spawn(move || {
            fp::after_versioned_stamp(move || {
                a_stopped.send(()).unwrap();
                a_go.recv_timeout(WATCHDOG).unwrap();
            });
            run(&a, "UPDATE t SET n = 1 WHERE id = 1");
        });
        a_stamp.recv_timeout(WATCHDOG).unwrap();

        let (b_ready, b_turn) = mpsc::channel();
        let (b_stopped, b_stamp) = mpsc::channel();
        let (resume_b, b_go) = mpsc::channel();
        let b = db.clone();
        let b = std::thread::spawn(move || {
            fp::before_versioned_turn(move || b_ready.send(()).unwrap());
            fp::after_versioned_stamp(move || {
                b_stopped.send(()).unwrap();
                b_go.recv_timeout(WATCHDOG).unwrap();
            });
            run(&b, "UPDATE t SET n = 1 WHERE id = 2");
        });
        b_turn.recv_timeout(WATCHDOG).unwrap();
        assert_eq!(balances(db), [0, 0]);
        assert!(rows(db, "SELECT * FROM t_history").is_empty());
        assert_eq!(b_stamp.try_recv(), Err(mpsc::TryRecvError::Empty));
        run(db, "CREATE INDEX by_n ON t (n)");
        assert_eq!(b_stamp.try_recv(), Err(mpsc::TryRecvError::Empty));
        resume_a.send(()).unwrap();
        b_stamp.recv_timeout(WATCHDOG).unwrap();
        assert_eq!(balances(db), [1, 0]);
        let a_at = start(db, 1);
        assert!(a_at > e);
        assert_eq!(
            rows(db, "SELECT * FROM t_history"),
            [image(1, 0, &e, &a_at)]
        );
        resume_b.send(()).unwrap();
        a.join().unwrap();
        b.join().unwrap();

        let b_at = start(db, 2);
        assert!(b_at > a_at);
        assert_eq!(balances(db), [1, 1]);
        assert_eq!(index_ids(db, "t", "by_n", 1), [1, 2]);
        for (time, values) in [(e, [0, 0]), (a_at, [1, 0]), (b_at.clone(), [1, 1])] {
            assert_eq!(historical_balances(db, time), values);
        }

        let b = db.clone();
        let mut txn = b.begin().unwrap();
        let a_value: i64 = txn.query_one("SELECT n FROM t WHERE id = 1", ()).unwrap();
        txn.execute("UPDATE t SET n = $1 + 1 WHERE id = 2", (a_value,))
            .unwrap();
        txn.commit().unwrap();
        assert_eq!(historical_balances(db, b_at), [1, 1]);
        assert_eq!(historical_balances(db, start(db, 2)), [1, 2]);
    });
}

fn index_ids(db: &Database, table: &str, index: &str, key: i64) -> Vec<i64> {
    let store = db.engine().get_version_store(table).unwrap();
    let index = store.get_index(index).unwrap();
    let mut ids = index.get_row_ids_equal(&[Value::Integer(key)]);
    ids.sort_unstable();
    ids.to_vec()
}

#[test]
fn a_failed_stage_releases_rows_keys_and_table_creations() {
    let _guard = FailpointGuard::new();
    each_layout("versioning_commit_stage_error", |db, sealed| {
        for sql in [
            "CREATE TABLE p (id INTEGER PRIMARY KEY)",
            "INSERT INTO p VALUES (1), (2)",
            "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER REFERENCES p(id)) WITH SYSTEM VERSIONING",
            "INSERT INTO t VALUES (1, 1)",
        ] { run(db, sql); }
        if sealed {
            run(db, "PRAGMA CHECKPOINT");
        }
        let e = start(db, 1);
        let observer = db.clone();
        let watch = observer.clone();
        fp::after_versioned_stage(move || {
            assert!(rows(&watch, "SELECT * FROM t_history").is_empty());
            assert!(index_ids(&watch, "t_history", "history_t_id", 1).is_empty());
            Err(Error::internal("versioning test: stage"))
        });
        for sql in [
            "BEGIN",
            "CREATE TABLE pending (id INTEGER PRIMARY KEY)",
            "UPDATE t SET n = 2 WHERE id = 1",
        ] {
            run(db, sql);
        }
        assert_eq!(
            db.execute("COMMIT", ()),
            Err(Error::internal("versioning test: stage"))
        );
        assert_eq!(start(&observer, 1), e);
        assert_eq!(balances(&observer), [1]);
        assert!(rows(&observer, "SELECT * FROM t_history").is_empty());
        run(&observer, "DELETE FROM p WHERE id = 2");
        run(&observer, "CREATE TABLE pending (id INTEGER PRIMARY KEY)");
        run(&observer, "DELETE FROM t WHERE id = 1");
        assert_eq!(
            rows(&observer, "SELECT id, n FROM t_history"),
            [vec![Value::Integer(1), Value::Integer(1)]]
        );
    });
}

#[test]
fn a_marker_error_restores_the_rows_and_indexes_of_both_tables() {
    let _guard = FailpointGuard::new();
    for sealed in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let dsn = format!(
            "file://{}?sync_mode=full&checkpoint_interval=0&checkpoint_on_close=off",
            dir.path().display()
        );
        let db = Database::open(&dsn).unwrap();
        setup(&db, sealed);
        run(&db, "CREATE INDEX by_n ON t (n)");
        let e = start(&db, 1);
        let before = index_ids(&db, "t", "by_n", 0);
        let watch = db.clone();
        fp::before_commit_marker(move || {
            assert_eq!(index_ids(&watch, "t", "by_n", 1), [1]);
            assert_eq!(index_ids(&watch, "t_history", "history_t_id", 1), [1]);
            fp::WAL_WRITE_FAIL.store(true, Ordering::Release);
        });
        let failed = db.execute("UPDATE t SET n = 1 WHERE id = 1", ());
        fp::WAL_WRITE_FAIL.store(false, Ordering::Release);
        assert!(failed.is_err(), "{failed:?}");
        assert_eq!(start(&db, 1), e);
        assert_eq!(balances(&db), [0, 0]);
        assert!(rows(&db, "SELECT * FROM t_history").is_empty());
        assert!(index_ids(&db, "t_history", "history_t_id", 1).is_empty());
        assert!(index_ids(&db, "t", "by_n", 1).is_empty());
        assert_eq!(index_ids(&db, "t", "by_n", 0), before);
        let close = db.close().unwrap_err();
        assert!(close.to_string().contains("WAL is poisoned"), "{close}");
        let db = Database::open(&dsn).unwrap();
        assert_eq!(balances(&db), [0, 0]);
        assert!(rows(&db, "SELECT * FROM t_history").is_empty());
        run(&db, "UPDATE t SET n = 2 WHERE id = 1");
        assert_eq!(
            rows(&db, "SELECT * FROM t_history"),
            [image(1, 0, &e, &start(&db, 1))]
        );
        assert_eq!(index_ids(&db, "t", "by_n", 2), [1]);
    }
}

#[test]
fn a_writer_does_not_wait_for_a_turn_while_holding_the_ddl_guard() {
    let _guard = FailpointGuard::new();
    let db = Database::open("memory://versioning_ddl_callback_commit").unwrap();
    setup(&db, false);
    run(&db, "BEGIN");
    run(&db, "UPDATE t SET n = 1 WHERE id = 1");
    fp::before_versioned_turn(|| panic!("took the turn while holding the DDL guard"));
    let ddl = db.engine().ddl_statement_guard().unwrap();
    let error = db.execute("COMMIT", ()).unwrap_err();
    drop(ddl);
    assert!(matches!(error, Error::NotSupported(_)), "{error}");
    assert_eq!(balances(&db), [0, 0]);
    assert!(rows(&db, "SELECT * FROM t_history").is_empty());
}

fn raw_write(store: &Arc<VersionStore>, txn_id: i64) -> TransactionVersionStore {
    let mut local = TransactionVersionStore::new(Arc::clone(store), txn_id);
    let row = Row::from_values(
        store
            .schema()
            .columns
            .iter()
            .map(|c| {
                if c.name == "id" {
                    Value::Integer(9)
                } else {
                    Value::null(c.data_type)
                }
            })
            .collect(),
    );
    local.put_new(9, row).unwrap();
    local
}

#[test]
fn raw_commit_cannot_publish_a_versioned_base_or_its_managed_history() {
    let _guard = FailpointGuard::new();
    let db = Database::open("memory://versioning_raw_commit_refused").unwrap();
    setup(&db, false);
    let base = db.engine().get_version_store("t").unwrap();
    let history = db.engine().get_version_store("t_history").unwrap();
    for (store, message) in [(&base, "system-versioned"), (&history, "holds the history")] {
        for sequence in [0, 42] {
            let mut txn = db.engine().begin_transaction().unwrap();
            let mut local = raw_write(store, txn.id());
            local.note_commit_seq(sequence);
            let error = local.commit().unwrap_err();
            assert!(error.to_string().contains(message), "{error}");
            txn.rollback().unwrap();
        }
    }
    assert_eq!(balances(&db), [0, 0]);
    assert!(index_ids(&db, "t_history", "history_t_id", 9).is_empty());
    run(&db, "ALTER TABLE t DROP SYSTEM VERSIONING");
    run(&db, "CREATE TABLE plain_history (id INTEGER PRIMARY KEY)");
    let plain = db.engine().get_version_store("plain_history").unwrap();
    for store in [&history, &plain] {
        let mut txn = db.engine().begin_transaction().unwrap();
        raw_write(store, txn.id()).commit().unwrap();
        txn.commit().unwrap();
    }
    assert_eq!(index_ids(&db, "t_history", "history_t_id", 9), [9]);
    assert_eq!(
        rows(&db, "SELECT id FROM plain_history"),
        [vec![Value::Integer(9)]]
    );
}

#[test]
fn a_noted_sequence_cannot_hide_an_early_publication_from_add_versioning() {
    let _guard = FailpointGuard::new();
    for reserved in [false, true] {
        let db = Database::open(&format!("memory://versioning_raw_sequence_{reserved}")).unwrap();
        run(&db, "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)");
        let store = db.engine().get_version_store("t").unwrap();
        let other = db.clone();
        let refusal = move || {
            let error = other
                .execute("ALTER TABLE t ADD SYSTEM VERSIONING", ())
                .unwrap_err();
            assert!(
                matches!(error, Error::TableHasOpenTransactionRows { .. }),
                "{error}"
            );
        };
        let mut txn = db.engine().begin_transaction().unwrap();
        let mut local = raw_write(&store, txn.id());
        local.note_commit_seq(42);
        if reserved {
            fp::after_raw_publication_reserved(refusal);
            assert!(matches!(local.commit(), Err(Error::SchemaChanged { .. })));
            // The refused DDL has closed and reopened the table at a new layout.
            txn.rollback().unwrap();
            txn = db.engine().begin_transaction().unwrap();
            local = raw_write(&store, txn.id());
            local.note_commit_seq(42);
            local.commit().unwrap();
        } else {
            local.commit().unwrap();
            refusal();
        }
        txn.commit().unwrap();
        run(&db, "ALTER TABLE t ADD SYSTEM VERSIONING");
        let e = start(&db, 9);
        run(&db, "UPDATE t SET n = 1 WHERE id = 9");
        assert_eq!(
            rows(
                &db,
                "SELECT id, n IS NULL, valid_from, valid_to FROM t_history"
            ),
            [vec![
                Value::Integer(9),
                Value::Boolean(true),
                e,
                start(&db, 9)
            ]]
        );
    }
}

#[test]
fn a_full_history_store_counts_toward_admission_before_the_turn() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=0&hot_max_rows=0",
        dir.path().display()
    ))
    .unwrap();
    setup(&db, true);
    run(&db, "UPDATE t SET n = 1 WHERE id = 1");
    let stat = |db: &Database, table| {
        db.engine()
            .memory_stats()
            .into_iter()
            .find(|stat| stat.table_name == table)
            .unwrap()
    };
    let limit = stat(&db, "t_history").hot_bytes;
    assert!(limit > stat(&db, "t").hot_bytes);
    run(&db, &format!("PRAGMA HOT_MAX_BYTES = {limit}"));
    let current_waits = stat(&db, "*").admission_waits;
    let probe = db.clone();
    fp::before_versioned_turn(move || {
        assert_eq!(stat(&probe, "*").admission_waits, current_waits + 1);
        assert_eq!(stat(&probe, "t_history").hot_rows, 0);
    });
    run(&db, "UPDATE t SET n = 2 WHERE id = 1");
    assert_eq!(
        rows(&db, "SELECT COUNT(*) FROM t_history"),
        [vec![Value::Integer(2)]]
    );
}

#[test]
fn crossing_the_history_row_limit_requests_a_seal_after_visibility() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=0&hot_max_rows=0",
        dir.path().display()
    ))
    .unwrap();
    setup(&db, true);
    run(&db, "PRAGMA HOT_MAX_ROWS = 2");
    run(&db, "UPDATE t SET n = 1 WHERE id = 1");
    run(&db, "UPDATE t SET n = 2 WHERE id = 1");
    let start = std::time::Instant::now();
    while !db
        .engine()
        .volume_stats()
        .iter()
        .any(|(name, _, _, count, ..)| name == "t_history" && *count == 2)
    {
        assert!(
            start.elapsed() < WATCHDOG,
            "the history seal was never requested"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(
        rows(
            &db,
            "SELECT n FROM t_history WHERE id = 1 ORDER BY valid_to"
        ),
        [vec![Value::Integer(0)], vec![Value::Integer(1)]]
    );
}
