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

//! A history begins after every commit its rows came from: ALTER TABLE ADD
//! SYSTEM VERSIONING waits for the ones begun on the table, takes its time
//! only then, and changes nothing when it cannot wait them out

use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::time::Duration;

use stoolap::core::Value;
use stoolap::test_failpoints::{self as fp, FailpointGuard};
use stoolap::{Database, Error};

const WATCHDOG: Duration = Duration::from_secs(30);
const HOUR: i64 = 3_600_000_000_000;
const ADD: &str = "ALTER TABLE t ADD SYSTEM VERSIONING";

/// Row 1 sealed, row 2 hot
fn open(dir: &Path) -> Database {
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=3600",
        dir.display()
    ))
    .unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)",
        "INSERT INTO t VALUES (1, 10)",
        "PRAGMA CHECKPOINT",
        "INSERT INTO t VALUES (2, 20)",
    ] {
        db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
    db
}

fn rows(db: &Database, sql: &str) -> Vec<(i64, i64)> {
    db.query(sql, ())
        .unwrap_or_else(|e| panic!("{sql}: {e}"))
        .map(|row| {
            let row = row.unwrap();
            (row.get(0).unwrap(), row.get(1).unwrap())
        })
        .collect()
}

/// Arms the hook of one place a commit passes
type Arm = fn(Box<dyn FnOnce()>);

/// A commit of `write` in a thread of its own, held where `stop` arms its
/// hook until the sender sends
fn held_commit(
    db: &Database,
    write: &'static str,
    stop: Arm,
) -> (mpsc::Sender<()>, std::thread::JoinHandle<Result<(), Error>>) {
    let (held, reached) = mpsc::channel();
    let (go, going) = mpsc::channel::<()>();
    let db = db.clone();
    let commit = std::thread::spawn(move || {
        let mut tx = db.begin().unwrap();
        tx.execute(write, ()).unwrap();
        stop(Box::new(move || {
            held.send(()).unwrap();
            going.recv_timeout(WATCHDOG).unwrap();
        }));
        tx.commit()
    });
    reached.recv_timeout(WATCHDOG).unwrap();
    (go, commit)
}

/// The writes, one of them of a sealed row alone, whose commit publishes
/// nothing but the row's removal
const WRITES: [(&str, &[(i64, i64)]); 4] = [
    ("UPDATE t SET v = 11 WHERE id = 1", &[(1, 11), (2, 20)]),
    ("UPDATE t SET v = 21 WHERE id = 2", &[(1, 10), (2, 21)]),
    ("DELETE FROM t WHERE id = 1", &[(2, 20)]),
    ("INSERT INTO t VALUES (3, 30)", &[(1, 10), (2, 20), (3, 30)]),
];

const STOPS: [(&str, Arm); 2] = [
    ("before its marker", |hook| fp::before_commit_marker(hook)),
    ("before it is visible", |hook| {
        fp::before_commit_visible(hook)
    }),
];

/// The held commit completes an hour ahead of the clock the statement reads:
/// only a time taken after it is above its own
#[test]
fn a_commit_begun_on_the_table_ends_before_the_history_begins() {
    let _guard = FailpointGuard::new();
    for (write, expected) in WRITES {
        for (stop, arm) in STOPS {
            let what = format!("{write} held {stop}");
            let dir = tempfile::tempdir().unwrap();
            let db = open(dir.path());
            let (go, commit) = held_commit(&db, write, arm);
            fp::on_column_change_waiting(move || {
                fp::COMMIT_CLOCK_SHIFT.store(HOUR, Ordering::Release);
                go.send(()).unwrap();
            });
            fp::before_versioning_stamp(|| fp::COMMIT_CLOCK_SHIFT.store(0, Ordering::Release));
            db.execute(ADD, ())
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            commit.join().unwrap().unwrap();
            assert_eq!(rows(&db, "SELECT * FROM t ORDER BY id"), expected, "{what}");
            let above = "SELECT id, v FROM t WHERE valid_from > NOW() + INTERVAL '30 minutes' \
                         ORDER BY id";
            assert_eq!(rows(&db, above), expected, "{what}");
        }
    }
}

#[test]
fn a_commit_that_does_not_end_leaves_the_table_as_it_was() {
    let _guard = FailpointGuard::new();
    for (write, expected) in [WRITES[0], WRITES[2]] {
        let dir = tempfile::tempdir().unwrap();
        let db = open(dir.path());
        let (go, commit) = held_commit(&db, write, STOPS[0].1);
        let error = db.execute(ADD, ()).expect_err(write);
        assert!(
            matches!(error, Error::TableHasOpenTransactionRows { .. }),
            "{write}: {error}"
        );
        assert!(db.query("SELECT valid_from FROM t", ()).is_err(), "{write}");
        assert!(db.query("SELECT * FROM t_history", ()).is_err(), "{write}");
        go.send(()).unwrap();
        commit.join().unwrap().unwrap();
        assert_eq!(
            rows(&db, "SELECT * FROM t ORDER BY id"),
            expected,
            "{write}"
        );
        db.execute(ADD, ()).unwrap();
        assert!(db.query("SELECT * FROM t_history", ()).is_ok(), "{write}");
    }
}

/// `check`, which begins the history of a table `t` with two rows, in memory
/// and in files, where a reopen finds that history too
fn each_database(name: &str, check: impl Fn(&Database, &str)) {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    check(&db, "file");
    db.close().unwrap();
    let db = Database::open(&format!("file://{}", dir.path().display())).unwrap();
    assert_history_whole(&db, &format!("{name}, reopened"));
    let db = Database::open(&format!("memory://versioning_{name}")).unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)",
        "INSERT INTO t VALUES (1, 10), (2, 20)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    check(&db, "memory");
}

/// Table `t` keeps a history nothing has written to, and still can
fn assert_history_whole(db: &Database, what: &str) {
    let versioned = "SELECT id, v FROM t WHERE valid_from IS NOT NULL ORDER BY id";
    assert_eq!(rows(db, versioned), [(1, 10), (2, 20)], "{what}");
    let kept: i64 = db.query_one("SELECT COUNT(*) FROM t_history", ()).unwrap();
    assert_eq!(kept, 0, "{what}");
    // The ids its rows will take are all still there
    let history = db.engine().get_version_store("t_history").unwrap();
    let raised = db.engine().set_auto_increment("t_history", i64::MAX);
    let error = raised.expect_err(what).to_string();
    assert!(error.contains("history of"), "{what}: {error}");
    assert_eq!(history.get_auto_increment_counter(), 0, "{what}");
    for sql in [
        "INSERT INTO t_history (id) VALUES (1)",
        "DROP TABLE t_history",
    ] {
        let error = db.execute(sql, ()).expect_err(what).to_string();
        assert!(error.contains("history of"), "{what}: {error}");
    }
}

/// Another connection that writes to the history table, or takes a handle
/// to write with, while the statement has published one table of the two
#[test]
fn the_history_table_is_never_in_reach_as_an_ordinary_one() {
    use stoolap::storage::Engine;
    let _guard = FailpointGuard::new();
    each_database("reach", |db, layout| {
        let other = db.clone();
        let (send, taken) = mpsc::channel();
        fp::between_versioning_publications(move || {
            let found = std::thread::spawn(move || {
                let written = other.execute("INSERT INTO t_history (id) VALUES (7)", ());
                let txn = other.engine().begin_transaction().unwrap();
                let handle = txn.get_table("t_history");
                (written.map_err(|e| e.to_string()), txn, handle)
            });
            send.send(found.join().unwrap()).unwrap();
        });
        db.execute(ADD, ()).unwrap();
        let (written, mut txn, handle) = taken.recv_timeout(WATCHDOG).unwrap();
        assert!(written.is_err(), "{layout}: {written:?}");
        if let Ok(mut handle) = handle {
            let null = || Value::null(stoolap::core::DataType::Integer);
            let row = vec![Value::Integer(8), null(), null(), null()];
            assert!(handle.insert(row.into()).is_err(), "{layout}");
        }
        txn.rollback().unwrap();
        assert_history_whole(db, layout);
    });
}

/// A change to the catalog made past the SQL path
type RawChange = fn(&Database) -> Result<(), Error>;

fn schema(name: &str) -> stoolap::core::Schema {
    use stoolap::core::{DataType, SchemaBuilder};
    SchemaBuilder::new(name)
        .column("id", DataType::Integer, false, true)
        .build()
}

fn created_by_a_transaction(db: &Database, name: &str) -> Result<(), Error> {
    use stoolap::storage::Engine;
    let mut txn = db.engine().begin_transaction()?;
    txn.create_table(name, schema(name))?;
    txn.commit()
}

/// `change`, made in a thread of its own once the statement `sql` is in the
/// log, and still waiting then for the statement to end
fn change_during(db: &Database, sql: &str, change: RawChange) -> Result<(), Error> {
    let other = db.clone();
    let (send, changed) = mpsc::channel();
    fp::after_versioning_recorded(move || {
        let (reached, waits) = mpsc::channel();
        let ended = reached.clone();
        let change = std::thread::spawn(move || {
            fp::on_ddl_guard_waiting(move || reached.send(()).unwrap());
            let changed = change(&other);
            let _ = ended.send(());
            changed
        });
        waits.recv_timeout(WATCHDOG).unwrap();
        send.send(change).unwrap();
    });
    db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
    changed.recv_timeout(WATCHDOG).unwrap().join().unwrap()
}

/// The names a history takes are its own from the statement's first look at
/// them on, against a change made past the SQL path too
#[test]
fn a_raw_change_of_the_catalog_waits_for_the_history_to_begin() {
    use stoolap::storage::Engine;
    let _guard = FailpointGuard::new();
    let changes: [(&str, RawChange); 10] = [
        ("id counter", |db| {
            db.engine().set_auto_increment("t_history", i64::MAX)
        }),
        ("add column", |db| {
            let integer = stoolap::core::DataType::Integer;
            let none = (None, None, None);
            (db.engine()).create_column_with_default("t", "w", integer, true, none, 0)
        }),
        ("drop column", |db| db.engine().drop_column("t", "v")),
        ("modify column", |db| {
            let text = stoolap::core::DataType::Text;
            db.engine().modify_column("t", "v", text, true)
        }),
        ("engine create", |db| {
            db.engine().create_table(schema("t_history")).map(|_| ())
        }),
        ("transaction create", |db| {
            created_by_a_transaction(db, "t_history")
        }),
        ("view", |db| {
            let query = "SELECT 1 AS one".to_string();
            db.engine().create_view("t_history", query, None, false)
        }),
        ("rename", |db| db.engine().rename_table("u", "t_history")),
        ("engine drop", |db| db.engine().drop_table_internal("t")),
        ("transaction drop", |db| {
            let mut txn = db.engine().begin_transaction()?;
            txn.drop_table("t")
        }),
    ];
    for (at, (what, change)) in changes.into_iter().enumerate() {
        each_database(&format!("raw_{at}"), |db, layout| {
            let what = format!("{what}, {layout}");
            db.execute("CREATE TABLE u (id INTEGER PRIMARY KEY)", ())
                .unwrap();
            let changed = change_during(db, ADD, change);
            assert!(changed.is_err(), "{what}: {changed:?}");
            assert_history_whole(db, &what);
        });
    }
    // An order of the volumes, which a versioned table may have, takes the
    // schema that begins the history and not the one before it
    each_database("raw_cluster", |db, layout| {
        change_during(db, ADD, |db| db.engine().set_cluster_key("t", vec![1])).unwrap();
        let kept = db.engine().get_table_schema("t").unwrap();
        assert_eq!(kept.cluster_key, [1], "{layout}");
        assert_history_whole(db, layout);
    });
    for name in ["made", "made_history"] {
        let db = Database::open(&format!("memory://versioning_raw_{name}")).unwrap();
        let create = "CREATE TABLE made (id INTEGER PRIMARY KEY, v INTEGER) \
                      WITH SYSTEM VERSIONING";
        let changed = match name {
            "made" => change_during(&db, create, |db| created_by_a_transaction(db, "made")),
            _ => change_during(&db, create, |db| {
                created_by_a_transaction(db, "made_history")
            }),
        };
        assert!(
            matches!(changed, Err(Error::TableAlreadyExists(_))),
            "{name}: {changed:?}"
        );
        let shown = "SELECT COUNT(v), COUNT(valid_to) FROM made_history";
        assert_eq!(rows(&db, shown), [(0, 0)], "{name}");
    }
}

/// A transaction's drop that waits while the history ends drops the table
/// it finds then: its rollback brings back that one, which keeps no history
#[test]
fn a_raw_drop_undone_brings_back_the_table_it_dropped() {
    use stoolap::storage::Engine;
    let _guard = FailpointGuard::new();
    each_database("raw_drop_undone", |db, layout| {
        db.execute(ADD, ()).unwrap();
        let other = db.clone();
        let (reached, waits) = mpsc::channel();
        let (go, going) = mpsc::channel::<()>();
        let held = db.engine().ddl_guard();
        let dropped = std::thread::spawn(move || {
            fp::on_ddl_guard_waiting(move || {
                reached.send(()).unwrap();
                going.recv_timeout(WATCHDOG).unwrap();
            });
            let mut txn = other.engine().begin_transaction().unwrap();
            txn.drop_table("t").unwrap();
            assert!(!other.table_exists("t").unwrap());
            txn.rollback().unwrap();
        });
        waits.recv_timeout(WATCHDOG).unwrap();
        drop(held);
        for sql in [
            "ALTER TABLE t DROP SYSTEM VERSIONING",
            "DROP TABLE t_history",
        ] {
            db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
        }
        go.send(()).unwrap();
        dropped.join().unwrap();
        assert!(
            db.query("SELECT valid_from FROM t", ()).is_err(),
            "{layout}"
        );
        // A table of no history, which can begin one
        for sql in ["INSERT INTO t VALUES (1, 10), (2, 20)", ADD] {
            db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
        }
        assert_history_whole(db, layout);
    });
}

/// A transaction may create a table under another name than its schema's:
/// the history table would be named after a table that is not there
#[test]
fn a_table_its_schema_names_otherwise_begins_no_history() {
    use stoolap::storage::Engine;
    let db = Database::open("memory://versioning_two_names").unwrap();
    for (name, named) in [("y", "x"), ("Mixed", "mIxed")] {
        let mut txn = db.engine().begin_transaction().unwrap();
        txn.create_table(name, schema(named)).unwrap();
        txn.commit().unwrap();
    }
    let error = db
        .execute("ALTER TABLE y ADD SYSTEM VERSIONING", ())
        .unwrap_err()
        .to_string();
    assert!(error.contains("its schema names it 'x'"), "{error}");
    assert!(!db.table_exists("x_history").unwrap());
    assert!(!db.table_exists("y_history").unwrap());
    // Renamed, it has one name; one that differs in case is the same
    for (sql, history) in [
        ("ALTER TABLE y RENAME TO z", None),
        ("ALTER TABLE z ADD SYSTEM VERSIONING", Some("z_history")),
        (
            "ALTER TABLE mixed ADD SYSTEM VERSIONING",
            Some("mixed_history"),
        ),
    ] {
        db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
        if let Some(history) = history {
            let write = format!("INSERT INTO {history} (id) VALUES (1)");
            let error = db.execute(&write, ()).unwrap_err().to_string();
            assert!(error.contains("history of"), "{write}: {error}");
        }
    }
}

/// A RENAME takes an empty name, which CREATE does not: its history table
/// would have nothing before the suffix to be known by
#[test]
fn a_table_renamed_to_no_name_begins_no_history() {
    use stoolap::storage::Engine;
    let db = Database::open("memory://versioning_empty_name").unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "ALTER TABLE t RENAME TO \"\"",
    ] {
        db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
    let added = db.execute("ALTER TABLE \"\" ADD SYSTEM VERSIONING", ());
    let error = added.unwrap_err().to_string();
    assert!(error.contains("an empty name"), "{error}");
    assert!(!db.table_exists("_history").unwrap());
    assert!(!db.engine().get_table_schema("").unwrap().is_versioned());
    // Named again, it can
    for sql in [
        "ALTER TABLE \"\" RENAME TO t",
        "ALTER TABLE t ADD SYSTEM VERSIONING",
    ] {
        db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
}

/// What a table handle changes at once, without a statement
type HandleChange = fn(&mut dyn stoolap::storage::Table) -> Result<(), Error>;

const HANDLE_CHANGES: [(&str, HandleChange); 4] = [
    ("truncate", |t| t.truncate().map(|_| ())),
    ("drop column", |t| t.drop_column("v")),
    ("rename column", |t| t.rename_column("v", "w")),
    ("add column", |t| {
        t.create_column("w", stoolap::core::DataType::Integer, true)
    }),
];

/// A handle opened before the history began knows of none
#[test]
fn a_handle_from_before_the_history_cannot_change_the_table() {
    use stoolap::storage::Engine;
    for (at, (what, change)) in HANDLE_CHANGES.into_iter().enumerate() {
        each_database(&format!("handle_{at}"), |db, layout| {
            let what = format!("{what}, {layout}");
            let mut txn = db.engine().begin_transaction().unwrap();
            let mut handle = txn.get_table("t").unwrap();
            db.execute(ADD, ()).unwrap();
            assert!(change(&mut *handle).is_err(), "{what}");
            drop(handle);
            txn.rollback().unwrap();
            let described = db.query("DESCRIBE t", ()).unwrap();
            let names = described.map(|row| row.unwrap().get::<String>(0).unwrap());
            assert_eq!(names.collect::<Vec<_>>(), ["id", "v"], "{what}");
            assert_history_whole(db, &what);
        });
    }
}

/// While the statement runs, such a handle waits, and gives up before it
/// changes anything
#[test]
fn a_handle_cannot_change_the_table_while_its_history_begins() {
    use stoolap::storage::Engine;
    let _guard = FailpointGuard::new();
    each_database("handle_during", |db, layout| {
        let handles = HANDLE_CHANGES.map(|(what, change)| {
            let txn = db.engine().begin_transaction().unwrap();
            let handle = txn.get_table("t").unwrap();
            (what, change, txn, handle)
        });
        let (send, changed) = mpsc::channel();
        fp::before_versioning_stamp(move || {
            let changes = handles.map(|(what, change, txn, mut handle)| {
                std::thread::spawn(move || {
                    let changed = change(&mut *handle);
                    drop((handle, txn));
                    (what, changed)
                })
            });
            send.send(changes.map(|change| change.join().unwrap()))
                .unwrap();
        });
        db.execute(ADD, ()).unwrap();
        for (what, changed) in changed.recv_timeout(WATCHDOG).unwrap() {
            assert!(
                matches!(changed, Err(Error::WriteConflict { .. })),
                "{what}, {layout}: {changed:?}"
            );
        }
        assert_history_whole(db, layout);
    });
}

/// Rows a transaction published before its commit, as a raw table handle
/// does, would begin after the history they are in: refused once they are
/// there, and from the moment the publication begins
#[test]
fn rows_published_before_their_commit_refuse_the_history() {
    use stoolap::storage::mvcc::version_store::TransactionVersionStore;
    use stoolap::storage::{Engine, Table};
    let _guard = FailpointGuard::new();
    for published in [true, false] {
        let db = Database::open(&format!("memory://versioning_early_{published}")).unwrap();
        db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)", ())
            .unwrap();
        let mut txn = db.engine().begin_transaction().unwrap();
        let store = db.engine().get_version_store("t").unwrap();
        let local = TransactionVersionStore::new(std::sync::Arc::clone(&store), txn.id());
        let mut raw = stoolap::storage::mvcc::MVCCTable::new(txn.id(), store, local);
        let row = vec![Value::Integer(1), Value::Integer(10)];
        raw.insert(stoolap::core::Row::from(row)).unwrap();
        let other = db.clone();
        let refused = move || {
            let added = std::thread::spawn(move || other.execute(ADD, ()));
            let added = added.join().unwrap();
            assert!(
                matches!(added, Err(Error::TableHasOpenTransactionRows { .. })),
                "published: {published}: {added:?}"
            );
        };
        let publish = || raw.txn_versions().unwrap().write_store().commit();
        let expected: &[(i64, i64)] = if published {
            publish().unwrap();
            refused();
            &[(1, 10)]
        } else {
            // The statement closed the table under it, refused or not
            fp::before_commit_index_capture(refused);
            let ended = publish();
            assert!(matches!(ended, Err(Error::SchemaChanged { .. })));
            &[]
        };
        drop(raw);
        txn.commit().unwrap();
        db.execute(ADD, ()).unwrap();
        let begun = "SELECT id, v FROM t WHERE valid_from IS NOT NULL";
        assert_eq!(rows(&db, begun), expected, "published: {published}");
    }
}
