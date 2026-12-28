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

//! A TRUNCATE lands before or after a commit to its table, never inside
//! it: the rows of the running database are those a reopen finds

use std::path::Path;
use std::sync::mpsc::channel;
use std::sync::{Arc, Mutex};
use std::thread::{spawn, JoinHandle};
use std::time::Duration;

use stoolap::test_failpoints as fp;
use stoolap::Database;

type Rows = Vec<(i64, i64)>;

/// Sets a hook that runs once on the calling thread
type Hook = fn(Box<dyn FnOnce()>);

/// A database whose reopen reads the log
fn open(dir: &Path) -> Database {
    let dsn = format!(
        "file://{}?checkpoint_interval=0&checkpoint_on_close=off",
        dir.display()
    );
    Database::open(&dsn).unwrap()
}

fn run(db: &Database, statements: &[&str]) {
    for sql in statements {
        db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
}

fn rows(db: &Database, table: &str) -> Rows {
    db.query(&format!("SELECT id, n FROM {table} ORDER BY id"), ())
        .unwrap()
        .map(|row| {
            let row = row.unwrap();
            (row.get(0).unwrap(), row.get(1).unwrap())
        })
        .collect()
}

/// The rows of `a` and `b` in the running database, then reopened
fn live_and_reopened(db: Database, dir: &Path) -> [(Rows, Rows); 2] {
    let live = (rows(&db, "a"), rows(&db, "b"));
    db.close().unwrap();
    drop(db);
    let db = open(dir);
    [live, (rows(&db, "a"), rows(&db, "b"))]
}

/// `a` holds (3,3), sealed or hot, and `b` nothing
fn setup(dir: &Path, sealed: bool) -> Database {
    let db = open(dir);
    run(
        &db,
        &[
            "CREATE TABLE a (id INTEGER PRIMARY KEY, n INTEGER)",
            "CREATE TABLE b (id INTEGER PRIMARY KEY, n INTEGER)",
            "INSERT INTO a VALUES (3, 3)",
        ],
    );
    if sealed {
        run(&db, &["PRAGMA CHECKPOINT"]);
    }
    db
}

/// `statement` on another thread, and whether it waited, as `waits`
/// reports it, or ended instead
type Beside = (JoinHandle<Result<i64, stoolap::Error>>, bool);

/// Runs `statement` on another thread and returns once it waits for the
/// caller's own step, or has ended without it
fn beside(db: Database, statement: &'static str, waits: Hook) -> Beside {
    let (sent, reached) = channel();
    let thread = spawn(move || {
        let ended = sent.clone();
        waits(Box::new(move || sent.send(true).unwrap()));
        let result = db.execute(statement, ());
        // No one listens once the wait was reported
        let _ = ended.send(false);
        result
    });
    let waited = reached.recv_timeout(Duration::from_secs(10)).unwrap();
    (thread, waited)
}

const WRITES: &[&str] = &[
    "INSERT INTO a VALUES (10, 99)",
    "UPDATE a SET n = 30 WHERE id = 3",
    "DELETE FROM a WHERE id = 3",
];

/// The commit has logged its rows and not yet published them: the
/// truncate takes them away once it has
#[test]
fn a_truncate_waits_for_the_commit_that_runs() {
    for sealed in [false, true] {
        for write in WRITES {
            let what = format!("sealed {sealed}, {write}");
            let dir = tempfile::tempdir().unwrap();
            let db = setup(dir.path(), sealed);
            run(&db, &["BEGIN", "INSERT INTO b VALUES (5, 5)", write]);
            let truncate = Arc::new(Mutex::new(None));
            let (other, started) = (db.clone(), Arc::clone(&truncate));
            fp::after_table_wal_recorded(move || {
                let begun = beside(other, "TRUNCATE TABLE a", fp::on_waiting_for_commits);
                *started.lock().unwrap() = Some(begun);
            });
            run(&db, &["COMMIT"]);
            let begun = truncate.lock().unwrap().take();
            let (thread, waited) = begun.expect("the hook ran");
            let truncated = thread.join().unwrap();
            let want = (vec![], vec![(5, 5)]);
            let [live, reopened] = live_and_reopened(db, dir.path());
            assert_eq!(live, reopened, "{what}: live, then reopened");
            truncated.unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(live, want, "{what}");
            assert!(waited, "{what}: the truncate waited");
        }
    }
}

/// A commit that begins inside a truncate lands after it, in the log too:
/// once the rows went and the log has no record yet, and before they go
#[test]
fn a_commit_waits_for_the_truncate_that_runs() {
    let moments: [(&str, Hook); 2] = [
        ("before its record", fp::before_truncate_recorded),
        ("before the rows go", fp::after_truncate_marked),
    ];
    for sealed in [false, true] {
        for (moment, at) in moments {
            let what = format!("sealed {sealed}, {moment}");
            let dir = tempfile::tempdir().unwrap();
            let db = setup(dir.path(), sealed);
            let writer = db.clone();
            run(
                &writer,
                &[
                    "BEGIN",
                    "INSERT INTO b VALUES (5, 5)",
                    "INSERT INTO a VALUES (10, 99)",
                ],
            );
            let commit = Arc::new(Mutex::new(None));
            let started = Arc::clone(&commit);
            at(Box::new(move || {
                let begun = beside(writer, "COMMIT", fp::on_commit_waiting_for_index);
                *started.lock().unwrap() = Some(begun);
            }));
            run(&db, &["TRUNCATE TABLE a"]);
            let begun = commit.lock().unwrap().take();
            let (thread, waited) = begun.expect("the hook ran");
            thread.join().unwrap().unwrap();
            let want = (vec![(10, 99)], vec![(5, 5)]);
            let [live, reopened] = live_and_reopened(db, dir.path());
            assert_eq!(live, reopened, "{what}: live, then reopened");
            assert_eq!(live, want, "{what}");
            assert!(waited, "{what}: the commit waited");
        }
    }
}

/// The commit a truncate waits for gives a child table its first row: the
/// truncate judges the foreign key by what the commit left, also where it
/// reads as of its own begin
#[test]
fn a_truncate_that_waited_sees_the_rows_that_reference_it() {
    for isolation in ["READ COMMITTED", "SNAPSHOT"] {
        for sealed in [false, true] {
            let what = format!("{isolation}, sealed {sealed}");
            let dir = tempfile::tempdir().unwrap();
            let db = open(dir.path());
            run(
                &db,
                &[
                    "CREATE TABLE a (id INTEGER PRIMARY KEY, n INTEGER)",
                    "CREATE TABLE b (id INTEGER PRIMARY KEY, n INTEGER REFERENCES a(id))",
                    "INSERT INTO a VALUES (1, 1)",
                ],
            );
            if sealed {
                run(&db, &["PRAGMA CHECKPOINT"]);
            }
            let other = db.clone();
            run(&other, &[&format!("SET ISOLATION_LEVEL ='{isolation}'")]);
            run(
                &db,
                &[
                    "BEGIN",
                    "UPDATE a SET n = 2 WHERE id = 1",
                    "INSERT INTO b VALUES (7, 1)",
                ],
            );
            let truncate = Arc::new(Mutex::new(None));
            let started = Arc::clone(&truncate);
            fp::after_commit_counted(move || {
                let begun = beside(other, "TRUNCATE TABLE a", fp::on_waiting_for_commits);
                *started.lock().unwrap() = Some(begun);
            });
            run(&db, &["COMMIT"]);
            let begun = truncate.lock().unwrap().take();
            let (thread, waited) = begun.expect("the hook ran");
            let refused = thread.join().unwrap();
            let want = (vec![(1, 2)], vec![(7, 1)]);
            assert_eq!(
                live_and_reopened(db, dir.path()),
                [want.clone(), want],
                "{what}: live, then reopened"
            );
            assert!(
                matches!(refused, Err(stoolap::Error::ForeignKeyViolation { .. })),
                "{what}: {refused:?}"
            );
            assert!(waited, "{what}: the truncate waited");
        }
    }
}

/// The commit cannot end while it runs the TRUNCATE itself
#[test]
fn a_truncate_that_cannot_wait_for_a_commit_changes_nothing() {
    for sealed in [false, true] {
        let what = format!("sealed {sealed}");
        let dir = tempfile::tempdir().unwrap();
        let db = setup(dir.path(), sealed);
        run(
            &db,
            &[
                "INSERT INTO a VALUES (4, 4)",
                "BEGIN",
                "INSERT INTO a VALUES (10, 99)",
                "DELETE FROM a WHERE id = 3",
            ],
        );
        let refused = Arc::new(Mutex::new(None));
        let (other, seen) = (db.clone(), Arc::clone(&refused));
        fp::after_commit_counted(move || {
            *seen.lock().unwrap() = Some(other.execute("TRUNCATE TABLE a", ()));
        });
        run(&db, &["COMMIT"]);
        let refused = refused.lock().unwrap().take().expect("the hook ran");
        let error = refused.expect_err(&what);
        assert!(error.is_retryable(), "{what}: {error}");
        assert!(
            error.to_string().contains("TRUNCATE TABLE 'a'"),
            "{what}: {error}"
        );
        let want = (vec![(4, 4), (10, 99)], vec![]);
        assert_eq!(
            live_and_reopened(db, dir.path()),
            [want.clone(), want],
            "{what}"
        );
        let db = open(dir.path());
        run(&db, &["TRUNCATE TABLE a"]);
        assert_eq!(rows(&db, "a"), [], "{what}: made again");
    }
}
