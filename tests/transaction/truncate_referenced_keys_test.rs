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

//! A TRUNCATE of a table a foreign key references never leaves a child row
//! without its parent, whichever transaction wrote the child and whenever

use std::path::Path;
use std::sync::{Arc, Mutex};

use stoolap::test_failpoints as fp;
use stoolap::{Database, Error};

type Rows = Vec<(i64, i64)>;

const BEGINS: [&str; 2] = [
    "BEGIN TRANSACTION ISOLATION LEVEL READ COMMITTED",
    "BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT",
];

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

/// `b` references `a`, which holds (1,1) and (2,2), sealed or hot
fn setup(dir: &Path, sealed: bool) -> Database {
    let db = open(dir);
    run(
        &db,
        &[
            "CREATE TABLE a (id INTEGER PRIMARY KEY, n INTEGER)",
            "CREATE TABLE b (id INTEGER PRIMARY KEY, n INTEGER REFERENCES a(id))",
            "INSERT INTO a VALUES (1, 1), (2, 2)",
        ],
    );
    if sealed {
        run(&db, &["PRAGMA CHECKPOINT"]);
    }
    db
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

/// Asserts the rows of `a` and `b` in the running database, then reopened
fn assert_rows(db: Database, dir: &Path, a: &[(i64, i64)], b: &[(i64, i64)], what: &str) {
    assert_eq!(rows(&db, "a"), a, "{what}: a, live");
    assert_eq!(rows(&db, "b"), b, "{what}: b, live");
    db.close().unwrap();
    drop(db);
    let db = open(dir);
    assert_eq!(rows(&db, "a"), a, "{what}: a, reopened");
    assert_eq!(rows(&db, "b"), b, "{what}: b, reopened");
}

/// The error of a statement refused by a key another transaction holds,
/// without that transaction's id
fn held_key(result: Result<i64, Error>, what: &str) -> String {
    let error = result.expect_err(what);
    assert!(error.is_retryable(), "{what}: {error}");
    let text = error.to_string();
    let (key, _) = text
        .split_once(" is held by transaction ")
        .unwrap_or_else(|| panic!("{what}: {text}"));
    key.to_string()
}

fn assert_no_parent(result: Result<i64, Error>, what: &str) {
    match result {
        Err(Error::ForeignKeyViolation { .. }) => {}
        other => panic!("{what}: {other:?}"),
    }
}

/// An open transaction wrote a child row: the TRUNCATE gets the conflict a
/// DELETE of the parent gets, and passes once that transaction rolled back
#[test]
fn an_open_child_row_refuses_the_truncate() {
    for sealed in [false, true] {
        for begin in BEGINS {
            for end in ["COMMIT", "ROLLBACK"] {
                let what = format!("sealed {sealed}, {begin}, {end}");
                let dir = tempfile::tempdir().unwrap();
                let db = setup(dir.path(), sealed);
                let child = db.clone();
                run(&child, &[begin, "INSERT INTO b VALUES (7, 1)"]);
                let truncated = held_key(db.execute("TRUNCATE TABLE a", ()), &what);
                let deleted = held_key(db.execute("DELETE FROM a WHERE id = 1", ()), &what);
                assert_eq!(truncated, deleted, "{what}");
                assert!(
                    truncated.ends_with("key id = 1 of table 'a'"),
                    "{truncated}"
                );
                assert_eq!(rows(&db, "a"), [(1, 1), (2, 2)], "{what}");
                run(&child, &[end]);
                if end == "COMMIT" {
                    assert_no_parent(db.execute("TRUNCATE TABLE a", ()), &what);
                    assert_rows(db, dir.path(), &[(1, 1), (2, 2)], &[(7, 1)], &what);
                } else {
                    run(&db, &["TRUNCATE TABLE a"]);
                    assert_rows(db, dir.path(), &[], &[], &what);
                }
            }
        }
    }
}

/// The TRUNCATE found no child row and has not taken the rows yet: a child
/// written now fails as beside a DELETE, and after it for want of a parent
#[test]
fn a_child_row_written_inside_the_truncate_is_refused() {
    for sealed in [false, true] {
        for begin in BEGINS {
            let what = format!("sealed {sealed}, {begin}");
            let dir = tempfile::tempdir().unwrap();
            let db = setup(dir.path(), sealed);
            let child = db.clone();
            run(&child, &[begin]);
            // The hook hands the session that has begun back
            let inside = Arc::new(Mutex::new(None));
            let seen = Arc::clone(&inside);
            fp::after_truncate_checked(move || {
                let written = child.execute("INSERT INTO b VALUES (7, 1)", ());
                *seen.lock().unwrap() = Some((written, child));
            });
            let truncated = db.execute("TRUNCATE TABLE a", ());
            let (refused, child) = inside.lock().unwrap().take().expect("the hook ran");
            let key = held_key(refused, &what);
            assert!(key.ends_with("key id = 1 of table 'a'"), "{what}: {key}");
            truncated.unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_no_parent(child.execute("INSERT INTO b VALUES (7, 1)", ()), &what);
            run(&child, &["COMMIT"]);
            drop(child);
            assert_rows(db, dir.path(), &[], &[], &what);
        }
    }
}

/// The whole TRUNCATE runs between a child's look at the parent table and
/// its hold of the key: the child finds no parent
#[test]
fn a_truncate_before_the_childs_hold_leaves_it_no_parent() {
    for sealed in [false, true] {
        for begin in BEGINS {
            let what = format!("sealed {sealed}, {begin}");
            let dir = tempfile::tempdir().unwrap();
            let db = setup(dir.path(), sealed);
            let child = db.clone();
            run(&child, &[begin]);
            let truncated = Arc::new(Mutex::new(None));
            let (other, seen) = (db.clone(), Arc::clone(&truncated));
            fp::before_fk_parent_hold(move || {
                *seen.lock().unwrap() = Some(other.execute("TRUNCATE TABLE a", ()));
            });
            let refused = child.execute("INSERT INTO b VALUES (7, 1)", ());
            let truncated = truncated.lock().unwrap().take().expect("the hook ran");
            truncated.unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_no_parent(refused, &what);
            run(&child, &["COMMIT"]);
            drop(child);
            assert_rows(db, dir.path(), &[], &[], &what);
        }
    }
}

/// A transaction that read the parent before the TRUNCATE writes its child
/// after it: the check goes by the newest commits, not by its own view
#[test]
fn an_older_view_finds_no_parent_after_the_truncate() {
    for sealed in [false, true] {
        for begin in BEGINS {
            let what = format!("sealed {sealed}, {begin}");
            let dir = tempfile::tempdir().unwrap();
            let db = setup(dir.path(), sealed);
            let child = db.clone();
            run(&child, &[begin]);
            assert_eq!(rows(&child, "a"), [(1, 1), (2, 2)], "{what}");
            run(&db, &["TRUNCATE TABLE a"]);
            assert_no_parent(child.execute("INSERT INTO b VALUES (7, 1)", ()), &what);
            run(&child, &["COMMIT"]);
            drop(child);
            assert_rows(db, dir.path(), &[], &[], &what);
        }
    }
}

/// A refused TRUNCATE lets go of the keys: child rows and deletes of the
/// parents go on
#[test]
fn a_refused_truncate_holds_no_key() {
    for sealed in [false, true] {
        let what = format!("sealed {sealed}, a child row");
        let dir = tempfile::tempdir().unwrap();
        let db = setup(dir.path(), sealed);
        run(&db, &["INSERT INTO b VALUES (7, 1)"]);
        assert_no_parent(db.execute("TRUNCATE TABLE a", ()), &what);
        let other = db.clone();
        run(
            &other,
            &["INSERT INTO b VALUES (8, 1)", "DELETE FROM a WHERE id = 2"],
        );
        drop(other);
        assert_rows(db, dir.path(), &[(1, 1)], &[(7, 1), (8, 1)], &what);

        // The commit cannot end while it runs the TRUNCATE itself
        let what = format!("sealed {sealed}, a commit that runs");
        let dir = tempfile::tempdir().unwrap();
        let db = setup(dir.path(), sealed);
        run(&db, &["BEGIN", "INSERT INTO a VALUES (3, 3)"]);
        let refused = Arc::new(Mutex::new(None));
        let (other, seen) = (db.clone(), Arc::clone(&refused));
        fp::after_commit_counted(move || {
            *seen.lock().unwrap() = Some(other.execute("TRUNCATE TABLE a", ()));
        });
        run(&db, &["COMMIT"]);
        let refused = refused.lock().unwrap().take().expect("the hook ran");
        let error = refused.expect_err(&what);
        assert!(error.is_retryable(), "{what}: {error}");
        let other = db.clone();
        run(
            &other,
            &["INSERT INTO b VALUES (8, 1)", "DELETE FROM a WHERE id = 2"],
        );
        drop(other);
        assert_rows(db, dir.path(), &[(1, 1), (3, 3)], &[(8, 1)], &what);
    }
}

/// A table that references itself: its own committed rows go with it, and
/// an open transaction's row that names one of them refuses it
#[test]
fn an_open_row_of_a_table_that_references_itself_refuses_the_truncate() {
    for sealed in [false, true] {
        let what = format!("sealed {sealed}");
        let dir = tempfile::tempdir().unwrap();
        let db = open(dir.path());
        run(
            &db,
            &[
                "CREATE TABLE a (id INTEGER PRIMARY KEY, n INTEGER REFERENCES a(id))",
                "CREATE TABLE b (id INTEGER PRIMARY KEY, n INTEGER)",
                "INSERT INTO a VALUES (1, 1), (2, 1)",
            ],
        );
        if sealed {
            run(&db, &["PRAGMA CHECKPOINT"]);
        }
        let child = db.clone();
        run(&child, &["BEGIN", "INSERT INTO a VALUES (3, 2)"]);
        let key = held_key(db.execute("TRUNCATE TABLE a", ()), &what);
        assert!(key.ends_with("key id = 2 of table 'a'"), "{what}: {key}");
        assert_eq!(rows(&db, "a"), [(1, 1), (2, 1)], "{what}");
        run(&child, &["ROLLBACK"]);
        drop(child);
        run(&db, &["TRUNCATE TABLE a"]);
        assert_rows(db, dir.path(), &[], &[], &what);
    }
}
