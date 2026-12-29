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

//! A transaction's open writes stay with the table they were made to when it
//! is renamed or its name goes to another table, in memory and in the log

use std::sync::Arc;
use stoolap::core::{Row, Value};
use stoolap::storage::mvcc::version_store::TransactionVersionStore;
use stoolap::storage::mvcc::MVCCTable;
use stoolap::{Database, Engine, Table};

type Rows = Vec<(i64, i64)>;

/// The rows of `table` by id, or the error reading it gives
fn rows(db: &Database, table: &str) -> Result<Rows, String> {
    let found = db
        .query(&format!("SELECT id, n FROM {table} ORDER BY id"), ())
        .map_err(|e| e.to_string())?;
    found
        .map(|row| {
            let row = row.map_err(|e| e.to_string())?;
            Ok((
                row.get(0).map_err(|e| e.to_string())?,
                row.get(1).map_err(|e| e.to_string())?,
            ))
        })
        .collect()
}

fn run(db: &Database, statements: &[&str]) {
    for sql in statements {
        db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
}

/// A database whose reopen reads the log: nothing is sealed unless asked
fn dsn(dir: &tempfile::TempDir) -> String {
    format!(
        "file://{}?checkpoint_interval=0&checkpoint_on_close=off",
        dir.path().display()
    )
}

/// A write of the transaction and the rows (1,1), (2,2), (3,3) with it
const WRITES: &[(&str, &[(i64, i64)])] = &[
    (
        "INSERT INTO a VALUES (10, 99)",
        &[(1, 1), (2, 2), (3, 3), (10, 99)],
    ),
    (
        "UPDATE a SET n = 20 WHERE id = 2",
        &[(1, 1), (2, 20), (3, 3)],
    ),
    ("DELETE FROM a WHERE id = 3", &[(1, 1), (2, 2)]),
    (
        "UPDATE a SET id = 4 WHERE id = 3",
        &[(1, 1), (2, 2), (4, 3)],
    ),
];

const BEFORE: &[(i64, i64)] = &[(1, 1), (2, 2), (3, 3)];

/// The rows a table must hold, None where no table has the name
type Holds = Option<&'static [(i64, i64)]>;

/// What the transaction does after its write and the rename, with the rows
/// the table made again under the name `a` holds after COMMIT
const THEN: &[(&[&str], Holds)] = &[
    (&[], None),
    (&["CREATE TABLE a (id INTEGER, n INTEGER)"], Some(&[])),
    (
        &[
            "CREATE TABLE a (id INTEGER, n INTEGER)",
            "INSERT INTO a VALUES (7, 7)",
        ],
        Some(&[(7, 7)]),
    ),
];

#[test]
fn a_write_before_a_rename_goes_to_the_renamed_table() {
    let mut failed = Vec::new();
    let mut check = |what: String, got: Result<Rows, String>, want: Option<&[(i64, i64)]>| {
        let right = match (&got, want) {
            (Ok(got), Some(want)) => got == want,
            (Err(e), None) => e.contains("not found"),
            _ => false,
        };
        if !right {
            failed.push(format!("{what}: {got:?}, want {want:?}"));
        }
    };
    for (key, sealed) in [
        ("INTEGER PRIMARY KEY", true),
        ("INTEGER PRIMARY KEY", false),
        ("INTEGER", true),
        ("INTEGER", false),
    ] {
        for (write, written) in WRITES {
            for (then, made_again) in THEN {
                for end in ["COMMIT", "ROLLBACK", "ROLLBACK TO SAVEPOINT s; COMMIT"] {
                    let what = format!("id {key}, sealed {sealed}, {write}, {then:?}, {end}");
                    let dir = tempfile::tempdir().unwrap();
                    let db = Database::open(&dsn(&dir)).unwrap();
                    run(
                        &db,
                        &[
                            &format!("CREATE TABLE a (id {key}, n INTEGER)"),
                            "INSERT INTO a VALUES (1, 1), (2, 2), (3, 3)",
                        ],
                    );
                    if sealed {
                        run(&db, &["PRAGMA CHECKPOINT"]);
                        let volumes = db.query("PRAGMA VOLUME_STATS", ()).unwrap().count();
                        assert_eq!(volumes, 1, "{what}: volumes");
                    }
                    run(
                        &db,
                        &["BEGIN", "SAVEPOINT s", write, "ALTER TABLE a RENAME TO old"],
                    );
                    check(
                        format!("{what}: old in the transaction"),
                        rows(&db, "old"),
                        Some(written),
                    );
                    run(&db, then);
                    let commits = end == "COMMIT";
                    run(&db, &end.split("; ").collect::<Vec<_>>());
                    let old = if commits { written } else { BEFORE };
                    // The table made in the transaction goes with it
                    let again = made_again.filter(|_| commits);
                    check(format!("{what}: old"), rows(&db, "old"), Some(old));
                    check(format!("{what}: a"), rows(&db, "a"), again);
                    db.close().unwrap();
                    drop(db);
                    let db = match Database::open(&dsn(&dir)) {
                        Ok(db) => db,
                        Err(e) => {
                            check(format!("{what}: reopened"), Err(e.to_string()), Some(old));
                            continue;
                        }
                    };
                    check(format!("{what}: old reopened"), rows(&db, "old"), Some(old));
                    check(format!("{what}: a reopened"), rows(&db, "a"), again);
                }
            }
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// What another session does between a transaction's INSERT INTO a and its
/// COMMIT, with the rows of `a` and of `old` then
type Elsewhere = (&'static [&'static str], Holds, Holds);

const ELSEWHERE: &[Elsewhere] = &[
    (&["ALTER TABLE a RENAME TO old"], None, Some(&[(10, 99)])),
    (
        &[
            "ALTER TABLE a RENAME TO old",
            "CREATE TABLE a (id INTEGER PRIMARY KEY, n INTEGER)",
        ],
        Some(&[]),
        Some(&[(10, 99)]),
    ),
    (
        &["ALTER TABLE a RENAME TO old", "ALTER TABLE b RENAME TO a"],
        Some(&[(5, 5)]),
        Some(&[(10, 99)]),
    ),
    // The row goes with the table dropped
    (&["DROP TABLE a"], None, None),
    (
        &[
            "DROP TABLE a",
            "CREATE TABLE a (id INTEGER PRIMARY KEY, n INTEGER)",
        ],
        Some(&[]),
        None,
    ),
    (
        &["DROP TABLE a", "ALTER TABLE b RENAME TO a"],
        Some(&[(5, 5)]),
        None,
    ),
];

fn check_both(db: &Database, a: Option<&[(i64, i64)]>, old: Option<&[(i64, i64)]>, what: &str) {
    for (table, want) in [("a", a), ("old", old)] {
        match (rows(db, table), want) {
            (Ok(got), Some(want)) if got == want => {}
            (Err(e), None) if e.contains("not found") => {}
            (got, want) => panic!("{what}: {table} holds {got:?}, want {want:?}"),
        }
    }
}

#[test]
fn a_write_goes_with_its_table_whatever_another_session_makes_of_the_name() {
    for (statements, a, old) in ELSEWHERE {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(&dsn(&dir)).unwrap();
        run(
            &db,
            &[
                "CREATE TABLE a (id INTEGER PRIMARY KEY, n INTEGER)",
                "CREATE TABLE b (id INTEGER PRIMARY KEY, n INTEGER)",
                "INSERT INTO b VALUES (5, 5)",
            ],
        );
        let other = db.clone();
        run(&db, &["BEGIN", "INSERT INTO a VALUES (10, 99)"]);
        run(&other, statements);
        run(&db, &["COMMIT"]);
        check_both(&db, *a, *old, &format!("{statements:?}, live"));
        drop(other);
        db.close().unwrap();
        drop(db);
        let db = Database::open(&dsn(&dir)).unwrap();
        check_both(&db, *a, *old, &format!("{statements:?}, reopened"));
    }
}

/// Later statements of a transaction, and the rows `old` holds with them
type Then = (&'static [&'static str], &'static [(i64, i64)]);

/// Another session drops `old` and gives its name to `a`, both written by
/// the open transaction, which then lists two tables of the name `old`
#[test]
fn a_write_to_a_dropped_table_stays_out_of_the_one_renamed_to_its_name() {
    let (to_a, to_old) = (
        "INSERT INTO a VALUES (10, 99)",
        "INSERT INTO old VALUES (20, 77)",
    );
    let more: &[Then] = &[
        (&[], &[(10, 99)]),
        (&["INSERT INTO old VALUES (11, 11)"], &[(10, 99), (11, 11)]),
        (&["UPDATE old SET n = 98 WHERE id = 10"], &[(10, 98)]),
        (&["DELETE FROM old"], &[]),
    ];
    for writes in [[to_a, to_old], [to_old, to_a]] {
        for (then, left) in more {
            let what = format!("{writes:?}, {then:?}");
            let dir = tempfile::tempdir().unwrap();
            let db = Database::open(&dsn(&dir)).unwrap();
            run(
                &db,
                &[
                    "CREATE TABLE a (id INTEGER PRIMARY KEY, n INTEGER)",
                    "CREATE TABLE old (id INTEGER PRIMARY KEY, n INTEGER)",
                    "BEGIN",
                ],
            );
            run(&db, &writes);
            let other = db.clone();
            run(&other, &["DROP TABLE old", "ALTER TABLE a RENAME TO old"]);
            check_both(&db, None, Some(&[(10, 99)]), &format!("{what}, open"));
            run(&db, then);
            run(&db, &["COMMIT"]);
            check_both(&other, None, Some(left), &format!("{what}, live"));
            drop(other);
            db.close().unwrap();
            drop(db);
            let db = Database::open(&dsn(&dir)).unwrap();
            check_both(&db, None, Some(left), &format!("{what}, reopened"));
        }
    }
}

/// A table handle of transaction `txn_id` on `a` over a store of its own,
/// whose commit publishes its rows before the transaction's commit does
fn raw_handle(db: &Database, txn_id: i64) -> MVCCTable {
    let store = db.engine().get_version_store("a").unwrap();
    let local = TransactionVersionStore::new(Arc::clone(&store), txn_id);
    MVCCTable::new(txn_id, store, local)
}

fn row(id: i64, n: i64) -> Row {
    Row::from(vec![Value::Integer(id), Value::Integer(n)])
}

/// Rows published before their commit hold off neither a rename nor a
/// drop, the transaction's own or another session's. The log takes the
/// transaction's other rows under the table's name at its commit, and
/// never those, renamed or not
#[test]
fn a_table_with_rows_published_early_is_renamed_and_dropped_at_once() {
    for own in [true, false] {
        for rename in [true, false] {
            let what = format!("own {own}, rename {rename}");
            let dir = tempfile::tempdir().unwrap();
            let db = Database::open(&dsn(&dir)).unwrap();
            run(&db, &["CREATE TABLE a (id INTEGER PRIMARY KEY, n INTEGER)"]);
            let mut txn = db.engine().begin_transaction().unwrap();
            let mut listed = txn.get_table("a").unwrap();
            listed.insert(row(11, 11)).unwrap();
            drop(listed);
            let mut raw = raw_handle(&db, txn.id());
            raw.insert(row(10, 99)).unwrap();
            (raw.txn_versions().unwrap().write_store().commit()).unwrap();
            drop(raw);
            match (own, rename) {
                (true, true) => txn.rename_table("a", "old").unwrap(),
                (true, false) => txn.drop_table("a").unwrap(),
                (false, true) => run(&db, &["ALTER TABLE a RENAME TO old"]),
                (false, false) => run(&db, &["DROP TABLE a"]),
            }
            txn.commit().unwrap();
            drop(txn);
            let live: Holds = rename.then_some(&[(10, 99), (11, 11)]);
            check_both(&db, None, live, &format!("{what}, live"));
            db.close().unwrap();
            drop(db);
            let logged: Holds = rename.then_some(&[(11, 11)]);
            let db = Database::open(&dsn(&dir)).unwrap();
            check_both(&db, None, logged, &format!("{what}, reopened"));
        }
    }
}

#[cfg(feature = "test-failpoints")]
mod while_a_commit_runs {
    use super::*;
    use std::sync::mpsc::channel;
    use std::sync::Mutex;
    use std::thread::{spawn, JoinHandle};
    use std::time::Duration;
    use stoolap::test_failpoints::{on_commit_waiting_for_index, on_waiting_for_commits};

    /// Runs `statements` on another thread and returns once the first of
    /// them waits for the caller's own step, as `waits` reports it
    fn beside(
        db: Database,
        statements: &'static [&'static str],
        waits: fn(Box<dyn FnOnce()>),
    ) -> JoinHandle<()> {
        let (sent, waiting) = channel();
        let thread = spawn(move || {
            waits(Box::new(move || sent.send(()).unwrap()));
            run(&db, statements);
        });
        (waiting.recv_timeout(Duration::from_secs(10)))
            .unwrap_or_else(|e| panic!("{statements:?} did not wait: {e}"));
        thread
    }

    /// The name goes to another table between the parts of a table's open:
    /// the handle holds the hot and the sealed rows of one table
    #[test]
    fn a_handle_opened_while_its_name_moves_holds_one_table() {
        for (statements, a, old) in ELSEWHERE {
            let what = format!("{statements:?}");
            let dir = tempfile::tempdir().unwrap();
            let db = Database::open(&dsn(&dir)).unwrap();
            run(
                &db,
                &[
                    "CREATE TABLE a (id INTEGER PRIMARY KEY, n INTEGER)",
                    "CREATE TABLE b (id INTEGER PRIMARY KEY, n INTEGER)",
                    "INSERT INTO a VALUES (1, 1)",
                    "INSERT INTO b VALUES (5, 5)",
                    "PRAGMA CHECKPOINT",
                ],
            );
            let mut txn = db.engine().begin_transaction().unwrap();
            let other = db.clone();
            stoolap::test_failpoints::after_txn_store_published(move || run(&other, statements));
            let mut table = txn.get_table("a").unwrap();
            let gone = old.is_none();
            if !gone {
                let read = table.collect_all_rows(None).unwrap();
                let ids: Vec<i64> = read.iter().map(|(id, _)| *id).collect();
                assert_eq!(ids, [1], "{what}: rows of the handle");
            }
            // No row of this table: the one of `b` must stay
            let deleted = table.delete_by_row_ids(&[5]);
            if !gone {
                deleted.unwrap();
                table.insert(row(10, 99)).unwrap();
            }
            drop(table);
            txn.commit().unwrap();
            drop(txn);
            let old: Holds = (!gone).then_some(&[(1, 1), (10, 99)]);
            check_both(&db, *a, old, &format!("{what}, live"));
            db.close().unwrap();
            drop(db);
            let db = Database::open(&dsn(&dir)).unwrap();
            check_both(&db, *a, old, &format!("{what}, reopened"));
        }
    }

    /// The name goes once the open found the table by it and before the
    /// transaction lists its store: the open is refused and lists nothing,
    /// so the next one writes to the table that has the name then. Another
    /// table's name going refuses nothing
    #[test]
    fn an_open_whose_name_goes_before_its_store_is_listed_is_refused() {
        const OTHERS: &[Elsewhere] = &[
            (&["ALTER TABLE b RENAME TO c"], Some(&[(10, 99)]), None),
            (&["DROP TABLE b"], Some(&[(10, 99)]), None),
        ];
        for (statements, a, old) in ELSEWHERE.iter().chain(OTHERS) {
            let what = format!("{statements:?}");
            let dir = tempfile::tempdir().unwrap();
            let db = Database::open(&dsn(&dir)).unwrap();
            run(
                &db,
                &[
                    "CREATE TABLE a (id INTEGER PRIMARY KEY, n INTEGER)",
                    "CREATE TABLE b (id INTEGER PRIMARY KEY, n INTEGER)",
                    "INSERT INTO b VALUES (5, 5)",
                ],
            );
            let mut txn = db.engine().begin_transaction().unwrap();
            let other = db.clone();
            stoolap::test_failpoints::before_txn_store_listed(move || run(&other, statements));
            let opened = txn.get_table("a");
            let stays = statements.iter().all(|sql| !sql.contains("TABLE a"));
            if stays {
                let mut table = opened.unwrap_or_else(|e| panic!("{what}: {e}"));
                table.insert(row(10, 99)).unwrap();
            } else {
                let refused = opened.err().unwrap_or_else(|| panic!("{what}: opened"));
                assert!(
                    matches!(refused, stoolap::Error::SchemaChanged { .. }),
                    "{what}: {refused}"
                );
                if a.is_some() {
                    txn.get_table("a").unwrap().insert(row(11, 11)).unwrap();
                }
            }
            txn.commit().unwrap();
            drop(txn);
            // The rows `a` had by its new table, and the one written to it
            let with_new = a.map(|rows| [rows, if stays { &[] } else { &[(11, 11)] }].concat());
            let old: Holds = old.map(|_| &[] as &[_]);
            check_both(&db, with_new.as_deref(), old, &format!("{what}, live"));
            db.close().unwrap();
            drop(db);
            let db = Database::open(&dsn(&dir)).unwrap();
            check_both(&db, with_new.as_deref(), old, &format!("{what}, reopened"));
        }
    }

    /// A write to the sealed row (3,3) of `a`, and the rows it leaves
    const SEALED_WRITES: &[(&str, &[(i64, i64)])] = &[
        ("INSERT INTO a VALUES (10, 99)", &[(3, 3), (10, 99)]),
        ("UPDATE a SET n = 30 WHERE id = 3", &[(3, 30)]),
        ("DELETE FROM a WHERE id = 3", &[]),
    ];

    /// The other session's statements run while the COMMIT logs its rows:
    /// it wrote `b` first, so `a` is logged after they began
    #[test]
    fn a_name_changed_while_a_commit_logs_its_rows_changes_after_it() {
        for key in ["INTEGER PRIMARY KEY", "INTEGER"] {
            for (write, left) in SEALED_WRITES {
                for (statements, a, old) in ELSEWHERE {
                    let what = format!("id {key}, {write}, {statements:?}");
                    let dir = tempfile::tempdir().unwrap();
                    let db = Database::open(&dsn(&dir)).unwrap();
                    run(
                        &db,
                        &[
                            &format!("CREATE TABLE a (id {key}, n INTEGER)"),
                            "CREATE TABLE b (id INTEGER PRIMARY KEY, n INTEGER)",
                            "INSERT INTO a VALUES (3, 3)",
                            "PRAGMA CHECKPOINT",
                            "BEGIN",
                            "INSERT INTO b VALUES (5, 5)",
                            write,
                        ],
                    );
                    let changer = Arc::new(Mutex::new(None));
                    let (other, started) = (db.clone(), Arc::clone(&changer));
                    stoolap::test_failpoints::after_table_wal_recorded(move || {
                        let thread = beside(other, statements, on_waiting_for_commits);
                        *started.lock().unwrap() = Some(thread);
                    });
                    run(&db, &["COMMIT"]);
                    let changer = changer.lock().unwrap().take();
                    changer.expect("the hook ran").join().unwrap();
                    let old = old.map(|_| *left);
                    check_both(&db, *a, old, &format!("{what}, live"));
                    db.close().unwrap();
                    drop(db);
                    let db = Database::open(&dsn(&dir)).unwrap_or_else(|e| panic!("{what}: {e}"));
                    check_both(&db, *a, old, &format!("{what}, reopened"));
                }
            }
        }
    }

    /// A write to `a`, one to `b`, and the rows `b` holds with it
    type WriteBoth = (&'static str, &'static str, &'static [(i64, i64)]);

    /// A COMMIT that begins during a drop logs none of the table's rows: it
    /// waits for a drop that has yet to take the table's rows away, and goes
    /// on beside one that has logged itself and still holds the volumes
    #[test]
    fn a_commit_that_begins_during_a_drop_logs_nothing_of_the_table() {
        const IN_TRANSACTION: &[&str] = &["BEGIN", "DROP TABLE a", "COMMIT"];
        const DROPS: &[(&[&str], bool)] = &[
            (&["DROP TABLE a"], false),
            (IN_TRANSACTION, false),
            (IN_TRANSACTION, true),
        ];
        const WRITES: &[WriteBoth] = &[
            (
                "UPDATE a SET n = 2 WHERE id = 1",
                "UPDATE b SET n = 50 WHERE id = 5",
                &[(5, 50), (6, 6)],
            ),
            (
                "DELETE FROM a WHERE id = 1",
                "DELETE FROM b WHERE id = 5",
                &[(6, 6)],
            ),
        ];
        for (drop_a, waits) in DROPS {
            for (to_a, to_b, b) in WRITES {
                let what = format!("{drop_a:?}, waits {waits}, {to_a}");
                let dir = tempfile::tempdir().unwrap();
                let db = Database::open(&dsn(&dir)).unwrap();
                run(
                    &db,
                    &[
                        "CREATE TABLE a (id INTEGER PRIMARY KEY, n INTEGER)",
                        "CREATE TABLE b (id INTEGER PRIMARY KEY, n INTEGER)",
                        "INSERT INTO a VALUES (1, 1)",
                        "INSERT INTO b VALUES (5, 5), (6, 6)",
                        "PRAGMA CHECKPOINT",
                    ],
                );
                let writer = db.clone();
                run(&writer, &["BEGIN", to_a, to_b]);
                let commit = Arc::new(Mutex::new(None));
                let started = Arc::clone(&commit);
                if *waits {
                    stoolap::test_failpoints::after_table_unlisted(move || {
                        let thread = beside(writer, &["COMMIT"], on_commit_waiting_for_index);
                        *started.lock().unwrap() = Some(thread);
                    });
                } else {
                    stoolap::test_failpoints::before_clear_generation_moves(move || {
                        // Ends here, so the drop goes on after it
                        run(&writer, &["COMMIT"]);
                        *started.lock().unwrap() = Some(spawn(|| ()));
                    });
                }
                run(&db, drop_a);
                let commit = commit.lock().unwrap().take();
                commit.expect("the hook ran").join().unwrap();
                let check = |db: &Database, when: &str| {
                    check_both(db, None, None, &format!("{what}, {when}"));
                    assert_eq!(rows(db, "b").unwrap(), *b, "{what}, {when}: b");
                };
                check(&db, "live");
                db.close().unwrap();
                drop(db);
                let db = Database::open(&dsn(&dir)).unwrap_or_else(|e| panic!("{what}: {e}"));
                check(&db, "reopened");
            }
        }
    }

    /// The commit cannot end while it runs the change itself
    #[test]
    fn a_change_of_name_that_cannot_wait_for_a_commit_changes_nothing() {
        for (statement, named) in [
            ("DROP TABLE a", "DROP TABLE 'a'"),
            ("ALTER TABLE a RENAME TO old", "RENAME TABLE 'a'"),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let db = Database::open(&dsn(&dir)).unwrap();
            run(
                &db,
                &[
                    "CREATE TABLE a (id INTEGER PRIMARY KEY, n INTEGER)",
                    "INSERT INTO a VALUES (3, 3)",
                    "PRAGMA CHECKPOINT",
                    "BEGIN",
                    "INSERT INTO a VALUES (10, 99)",
                ],
            );
            let refused = Arc::new(Mutex::new(None));
            let (other, seen) = (db.clone(), Arc::clone(&refused));
            stoolap::test_failpoints::after_commit_counted(move || {
                *seen.lock().unwrap() = Some(other.execute(statement, ()));
            });
            run(&db, &["COMMIT"]);
            let refused = refused.lock().unwrap().take().expect("the hook ran");
            let error = refused.expect_err(statement);
            assert!(error.is_retryable(), "{statement}: {error}");
            assert!(error.to_string().contains(named), "{statement}: {error}");
            let kept: Holds = Some(&[(3, 3), (10, 99)]);
            check_both(&db, kept, None, &format!("{statement}, live"));
            db.close().unwrap();
            drop(db);
            let db = Database::open(&dsn(&dir)).unwrap();
            check_both(&db, kept, None, &format!("{statement}, reopened"));
            run(&db, &[statement]);
        }
    }

    /// Refused at once, as it would be during an index build, and told of
    /// the rename; made again after it, the rows are the renamed table's
    #[test]
    fn rows_published_early_into_a_rename_are_refused_until_it_is_made() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(&dsn(&dir)).unwrap();
        run(&db, &["CREATE TABLE a (id INTEGER PRIMARY KEY, n INTEGER)"]);
        let mut txn = db.engine().begin_transaction().unwrap();
        let mut raw = raw_handle(&db, txn.id());
        raw.insert(row(10, 99)).unwrap();
        let store = Arc::clone(raw.txn_versions().unwrap());
        let refused = Arc::new(Mutex::new(None));
        let (seen, during) = (Arc::clone(&refused), Arc::clone(&store));
        stoolap::test_failpoints::in_rename_after_the_move(move || {
            *seen.lock().unwrap() = Some(during.write_store().commit());
        });
        run(&db, &["ALTER TABLE a RENAME TO old"]);
        let refused = refused.lock().unwrap().take().expect("the hook ran");
        let error = refused.expect_err("published during the rename");
        assert!(error.is_retryable(), "{error}");
        assert!(error.to_string().contains("a rename"), "{error}");
        store.write_store().commit().unwrap();
        drop((store, raw));
        txn.commit().unwrap();
        check_both(&db, None, Some(&[(10, 99)]), "after the COMMIT");
    }

    /// A commit to the table under its new name, before the log has it
    #[test]
    fn a_commit_to_the_new_name_waits_for_the_rename_to_be_logged() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(&dsn(&dir)).unwrap();
        run(&db, &["CREATE TABLE a (id INTEGER PRIMARY KEY, n INTEGER)"]);
        let writer = Arc::new(Mutex::new(None));
        let (other, started) = (db.clone(), Arc::clone(&writer));
        stoolap::test_failpoints::in_rename_after_the_move(move || {
            let write = &["INSERT INTO old VALUES (10, 99)"];
            let thread = beside(other, write, on_commit_waiting_for_index);
            *started.lock().unwrap() = Some(thread);
        });
        run(&db, &["ALTER TABLE a RENAME TO old"]);
        let writer = writer.lock().unwrap().take();
        writer.expect("the hook ran").join().unwrap();
        let old: Option<&[(i64, i64)]> = Some(&[(10, 99)]);
        check_both(&db, None, old, "live");
        db.close().unwrap();
        drop(db);
        check_both(&Database::open(&dsn(&dir)).unwrap(), None, old, "reopened");
    }
}
