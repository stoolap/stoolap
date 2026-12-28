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

use stoolap::Database;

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

#[cfg(feature = "test-failpoints")]
mod while_a_commit_runs {
    use super::*;
    use std::sync::mpsc::{channel, Receiver};
    use std::sync::{Arc, Mutex};
    use std::thread::{spawn, JoinHandle};
    use std::time::Duration;

    /// Runs `statements` on another thread and gives it `wait` to finish:
    /// one that waits for the caller's own step is let go on after it
    fn beside(db: Database, statements: &'static [&'static str], wait: Duration) -> JoinHandle<()> {
        let (done, finished): (_, Receiver<()>) = channel();
        let thread = spawn(move || {
            run(&db, statements);
            let _ = done.send(());
        });
        let _ = finished.recv_timeout(wait);
        thread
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
                        let thread = beside(other, statements, Duration::from_millis(50));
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

    /// The commit cannot end while it runs the DROP itself
    #[test]
    fn a_drop_that_cannot_wait_for_a_commit_changes_nothing() {
        let db = Database::open("memory://rename_open_writes_drop_refused").unwrap();
        run(
            &db,
            &[
                "CREATE TABLE a (id INTEGER PRIMARY KEY, n INTEGER)",
                "BEGIN",
                "INSERT INTO a VALUES (10, 99)",
            ],
        );
        let refused = Arc::new(Mutex::new(None));
        let (other, seen) = (db.clone(), Arc::clone(&refused));
        stoolap::test_failpoints::after_commit_counted(move || {
            let dropped = other
                .execute("DROP TABLE a", ())
                .map_err(|e| e.is_retryable());
            *seen.lock().unwrap() = Some(dropped);
        });
        run(&db, &["COMMIT"]);
        assert_eq!(
            *refused.lock().unwrap(),
            Some(Err(true)),
            "the DROP's error"
        );
        check_both(&db, Some(&[(10, 99)]), None, "after the COMMIT");
        run(&db, &["DROP TABLE a"]);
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
            let thread = beside(other, write, Duration::from_millis(50));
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
