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

//! ADD COLUMN on a system-versioned table beside the commits and the open
//! transactions that write the table

use std::sync::mpsc;
use std::time::Duration;

use stoolap::test_failpoints::{self as fp, FailpointGuard};
use stoolap::{Database, Error};

const WATCHDOG: Duration = Duration::from_secs(20);
/// Long enough for a statement that waits for nothing to end
const UNHELD: Duration = Duration::from_millis(300);

const ADD: &str = "ALTER TABLE t ADD COLUMN c INTEGER DEFAULT 5";

fn run(db: &Database, sql: &str) {
    db.execute(sql, ())
        .unwrap_or_else(|error| panic!("{sql}: {error}"));
}

fn rows(db: &Database, sql: &str) -> Vec<String> {
    db.query(sql, ())
        .unwrap_or_else(|error| panic!("{sql}: {error}"))
        .map(|row| {
            let row = row.unwrap();
            let cells = (0..row.len()).map(|at| row.get_value(at).unwrap().to_string());
            cells.collect::<Vec<_>>().join("|")
        })
        .collect()
}

/// Table `t` with two rows, versioned unless `later`, and `other` versioned
fn tables(db: &Database, later: bool, sealed: bool) {
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)",
        "INSERT INTO t VALUES (1, 10), (2, 20)",
        "CREATE TABLE other (id INTEGER PRIMARY KEY) WITH SYSTEM VERSIONING",
    ] {
        run(db, sql);
    }
    if sealed {
        run(db, "PRAGMA CHECKPOINT");
    }
    if !later {
        run(db, "ALTER TABLE t ADD SYSTEM VERSIONING");
    }
}

fn each_layout(name: &str, check: impl Fn(&Database, &str)) {
    let dir = tempfile::tempdir().unwrap();
    let memory = format!("memory://{name}");
    let file = format!("file://{}?checkpoint_interval=0", dir.path().display());
    for (dsn, layout) in [(&memory, "hot"), (&file, "sealed")] {
        check(&Database::open(dsn).unwrap(), layout);
    }
}

const IMAGES: &str = "SELECT id, n, c FROM t_history ORDER BY id, valid_to";

#[test]
fn the_column_waits_for_a_commit_that_writes_the_history() {
    let _guard = FailpointGuard::new();
    each_layout("versioning_add_column_waits", |db, layout| {
        tables(db, false, layout == "sealed");
        let (held, reached) = mpsc::channel();
        let (go, going) = mpsc::channel();
        let writer = db.clone();
        let commit = std::thread::spawn(move || {
            fp::after_versioned_stamp(move || {
                held.send(()).unwrap();
                going.recv_timeout(WATCHDOG).unwrap();
            });
            writer.execute("UPDATE t SET n = 11 WHERE id = 1", ())
        });
        reached.recv_timeout(WATCHDOG).unwrap();
        let (done, added) = mpsc::channel();
        let (asks, asked) = mpsc::channel();
        let changer = db.clone();
        let change = std::thread::spawn(move || {
            fp::before_versioned_turn(move || asks.send(()).unwrap());
            done.send(changer.execute(ADD, ()).map(|_| ())).unwrap();
        });
        asked.recv_timeout(WATCHDOG).unwrap();
        assert!(added.recv_timeout(UNHELD).is_err(), "{layout}: no wait");
        go.send(()).unwrap();
        added.recv_timeout(WATCHDOG).unwrap().unwrap();
        change.join().unwrap();
        assert_eq!(commit.join().unwrap().unwrap(), 1, "{layout}");
        assert_eq!(
            rows(db, "SELECT * FROM t ORDER BY id"),
            ["1|11|5", "2|20|5"],
            "{layout}"
        );
        assert_eq!(rows(db, IMAGES), ["1|10|5"], "{layout}");
        run(db, "UPDATE t SET c = 6 WHERE id = 1");
        assert_eq!(rows(db, IMAGES), ["1|10|5", "1|11|5"], "{layout}");
    });
}

/// The same when the table takes its history between the statement's first
/// look at it and the DDL guard: without the turn, a commit to another
/// versioned table would end while the column is added
#[test]
fn a_versioned_commit_waits_for_the_column() {
    let _guard = FailpointGuard::new();
    for later in [false, true] {
        let name = format!("versioning_add_column_turn_{later}");
        each_layout(&name, |db, layout| {
            tables(db, later, layout == "sealed");
            let (step, steps) = mpsc::channel();
            let (between, guard) = (db.clone(), step.clone());
            fp::before_alter_ddl_guard(move || {
                guard.send("guard").unwrap();
                if later {
                    let begin = move || run(&between, "ALTER TABLE t ADD SYSTEM VERSIONING");
                    std::thread::spawn(begin).join().unwrap();
                }
            });
            fp::before_versioned_turn(move || step.send("turn").unwrap());
            let writer = db.clone();
            let (send, answers) = mpsc::channel();
            fp::after_add_column_published(move || {
                let (done, ended) = mpsc::channel();
                let (asks, asked) = mpsc::channel();
                let commit = std::thread::spawn(move || {
                    fp::before_versioned_turn(move || asks.send(()).unwrap());
                    let written = writer.execute("INSERT INTO other VALUES (1)", ());
                    let _ = done.send(());
                    written
                });
                asked.recv_timeout(WATCHDOG).unwrap();
                let waited = ended.recv_timeout(UNHELD).is_err();
                send.send((waited, commit)).unwrap();
            });
            run(db, ADD);
            let (waited, commit) = answers.recv_timeout(WATCHDOG).unwrap();
            assert_eq!(commit.join().unwrap().unwrap(), 1);
            assert!(waited, "{layout}, versioned later: {later}");
            // The table that took its history at the guard is asked again
            let order = match later {
                true => ["guard", "turn"],
                false => ["turn", "guard"],
            };
            assert_eq!(steps.try_iter().collect::<Vec<_>>(), order, "{layout}");
            run(db, "UPDATE t SET c = 6 WHERE id = 1");
            assert_eq!(rows(db, IMAGES), ["1|10|5"], "{layout}");
        });
    }
}

/// A write made before the column belongs to the table as it was: its
/// commit fails and leaves no image, and the same write is taken again
#[test]
fn a_write_open_across_the_column_does_not_commit() {
    each_layout("versioning_add_column_open", |db, layout| {
        tables(db, false, layout == "sealed");
        for (at, write) in [
            "INSERT INTO t (id, n) VALUES (3, 30)",
            "UPDATE t SET n = 0 WHERE id = 2",
            "DELETE FROM t WHERE id = 2",
        ]
        .into_iter()
        .enumerate()
        {
            let what = format!("{layout}: {write}");
            let mut open = db.clone().begin().unwrap();
            open.execute(write, ()).unwrap();
            run(db, &format!("ALTER TABLE t ADD COLUMN c{at} INTEGER"));
            let error = open.commit().expect_err(&what);
            assert!(
                matches!(error, Error::SchemaChanged { .. }),
                "{what}: {error}"
            );
            assert_eq!(
                rows(db, "SELECT id, n FROM t ORDER BY id"),
                ["1|10", "2|20"],
                "{what}"
            );
            assert!(rows(db, "SELECT * FROM t_history").is_empty(), "{what}");
        }
        for write in [
            "INSERT INTO t (id, n) VALUES (3, 30)",
            "UPDATE t SET n = 0 WHERE id = 2",
            "DELETE FROM t WHERE id = 2",
        ] {
            run(db, write);
        }
        assert_eq!(
            rows(db, "SELECT * FROM t ORDER BY id"),
            ["1|10|NULL|NULL|NULL", "3|30|NULL|NULL|NULL"],
            "{layout}"
        );
        assert_eq!(
            rows(db, "SELECT id, n FROM t_history ORDER BY valid_to"),
            ["2|20", "2|0"],
            "{layout}"
        );
    });
}

#[test]
fn prepared_statements_follow_the_column() {
    each_layout("versioning_add_column_prepared", |db, layout| {
        tables(db, false, layout == "sealed");
        let update = db.prepare("UPDATE t SET n = n + 1 WHERE id = $1").unwrap();
        let shown = db.prepare("SELECT * FROM t WHERE id = $1").unwrap();
        let images = db
            .prepare("SELECT * FROM t_history WHERE id = $1 ORDER BY valid_to DESC LIMIT 1")
            .unwrap();
        for (when, widths) in [("before", (2, 4)), ("after", (3, 5))] {
            for _ in 0..2 {
                assert_eq!(update.execute((1i64,)).unwrap(), 1, "{layout}, {when}");
                let row = shown.query((1i64,)).unwrap().next().unwrap().unwrap();
                let image = images.query((1i64,)).unwrap().next().unwrap().unwrap();
                assert_eq!((row.len(), image.len()), widths, "{layout}, {when}");
                let (now, was): (i64, i64) = (row.get(1).unwrap(), image.get(1).unwrap());
                assert_eq!(now, was + 1, "{layout}, {when}");
            }
            if when == "before" {
                run(db, ADD);
            }
        }
        assert_eq!(rows(db, "SELECT n FROM t WHERE id = 1"), ["14"]);
        assert_eq!(
            rows(db, IMAGES),
            ["1|10|5", "1|11|5", "1|12|5", "1|13|5"],
            "{layout}"
        );
    });
}
