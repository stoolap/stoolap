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

//! An autocommit upsert whose commit meets a key committed first, with no
//! function registered: DO UPDATE and ON DUPLICATE KEY UPDATE run once
//! more, DO NOTHING returns the commit's error. Registration is the
//! process's, so no test here registers one; a failpoint lands the
//! competing commit

#![cfg(feature = "test-failpoints")]

use std::cell::Cell;
use std::rc::Rc;

use stoolap::core::{Error, Result};
use stoolap::functions::global_registry;
use stoolap::test_failpoints::{before_insert_autocommit, FailpointGuard};
use stoolap::Database;

/// Opens `name` with `t` and `src`, and a transaction holding row 1 of
/// `t` and a new value of `src` row 2, committed once the next autocommit
/// upsert of this thread has written its rows
fn racing(name: &str) -> Database {
    assert!(
        !global_registry().has_registered_functions(),
        "no test of this target registers a function"
    );
    let db = Database::open(&format!("memory://{name}")).unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, u INTEGER UNIQUE, v INTEGER)",
        (),
    )
    .unwrap();
    db.execute("CREATE TABLE src (id INTEGER PRIMARY KEY, v INTEGER)", ())
        .unwrap();
    db.execute("INSERT INTO src VALUES (1, 10), (2, 20)", ())
        .unwrap();
    let mut competing = db.begin().unwrap();
    competing
        .execute("INSERT INTO t VALUES (1, 7, 50)", ())
        .unwrap();
    competing
        .execute("UPDATE src SET v = 99 WHERE id = 2", ())
        .unwrap();
    before_insert_autocommit(move || competing.commit().unwrap());
    db
}

fn ids(db: &Database, sql: &str) -> Result<Vec<i64>> {
    db.query(sql, ())?
        .map(|row| row.and_then(|row| row.get::<i64>(0)))
        .collect()
}

fn values(db: &Database) -> Vec<(i64, i64)> {
    db.query("SELECT id, v FROM t ORDER BY id", ())
        .unwrap()
        .map(|row| {
            let row = row.unwrap();
            (row.get(0).unwrap(), row.get(1).unwrap())
        })
        .collect()
}

/// The run again reads its source as the refusing commit left it: row 1
/// takes the competing row's key, row 2 the value committed beside it.
/// Each source, each way of writing the upsert, and after another
/// statement of the same call
#[test]
fn an_upsert_refused_at_commit_runs_again_over_the_committed_key() {
    let sources = [
        "VALUES (1, 101, 10), (2, 102, 99)",
        "SELECT id, id + 100, v FROM src",
        "SELECT id, id + 100, (SELECT s.v FROM src s WHERE s.id = src.id) FROM src",
    ];
    let actions = [
        "ON CONFLICT (id) DO UPDATE SET v = EXCLUDED.v",
        "ON DUPLICATE KEY UPDATE v = EXCLUDED.v",
    ];
    let cases = ["", "SELECT 1; "].into_iter().flat_map(|before| {
        sources
            .into_iter()
            .flat_map(move |source| actions.map(move |action| (before, source, action)))
    });
    for (at, (before, source, action)) in cases.enumerate() {
        let db = racing(&format!(
            "an_upsert_refused_at_commit_runs_again_over_the_committed_key_{at}"
        ));
        let case = format!("{before}{source} {action}");
        // The run again's rows are returned: the first run's are 101, 102
        let returned = ids(
            &db,
            &format!("{before}INSERT INTO t {source} {action} RETURNING u"),
        );
        assert_eq!(returned.unwrap(), [7, 102], "{case}");
        assert_eq!(values(&db), [(1, 10), (2, 99)], "{case}");
        // Row 1 is the competing row, updated: its key, not the statement's
        let key = db.query_one::<i64, _>("SELECT u FROM t WHERE id = 1", ());
        assert_eq!(key.unwrap(), 7, "{case}");
    }
}

#[test]
fn do_nothing_refused_at_commit_returns_the_commit_error() {
    for (at, source) in [
        "VALUES (1, 101, 10), (2, 102, 20)",
        "SELECT id, id + 100, v FROM src",
    ]
    .into_iter()
    .enumerate()
    {
        let db = racing(&format!(
            "do_nothing_refused_at_commit_returns_the_commit_error_{at}"
        ));
        let returned = ids(
            &db,
            &format!("INSERT INTO t {source} ON CONFLICT (id) DO NOTHING RETURNING id"),
        );
        assert!(
            matches!(returned, Err(Error::PrimaryKeyConstraint { row_id: 1 })),
            "{source}: {returned:?}"
        );
        assert_eq!(values(&db), [(1, 50)], "{source}");
    }
}

/// The competing commit takes the primary key the statement's row was
/// given, a key the target `(u)` does not name: the commit's error, not a
/// run again under a new id
#[test]
fn an_upsert_refused_at_commit_on_a_key_its_target_does_not_name_is_not_run_again() {
    for (at, source) in ["VALUES (8, 10)", "SELECT 8, 10"].into_iter().enumerate() {
        assert!(!global_registry().has_registered_functions());
        let db = Database::open(&format!(
            "memory://an_upsert_refused_at_commit_on_a_key_its_target_does_not_name_{at}"
        ))
        .unwrap();
        db.execute(
            "CREATE TABLE t (id INTEGER PRIMARY KEY AUTO_INCREMENT, u INTEGER UNIQUE, v INTEGER)",
            (),
        )
        .unwrap();
        let mut competing = db.begin().unwrap();
        before_insert_autocommit(move || {
            competing
                .execute("INSERT INTO t VALUES (1, 7, 50)", ())
                .unwrap();
            competing.commit().unwrap();
        });
        let returned = ids(
            &db,
            &format!(
                "INSERT INTO t (u, v) {source} ON CONFLICT (u) DO UPDATE SET v = 99 RETURNING id"
            ),
        );
        assert!(
            matches!(returned, Err(Error::PrimaryKeyConstraint { row_id: 1 })),
            "{source}: {returned:?}"
        );
        assert_eq!(values(&db), [(1, 50)], "{source}");
    }
}

/// A hook an upsert left, failing before its commit, is gone once the
/// failpoints are reset: the next upsert does not run it
#[test]
fn a_hook_an_upsert_left_before_its_commit_is_cleared_by_reset_all() {
    let db = Database::open("memory://a_hook_an_upsert_left_before_its_commit").unwrap();
    db.execute(
        "CREATE TABLE h (id INTEGER PRIMARY KEY, u INTEGER UNIQUE)",
        (),
    )
    .unwrap();
    db.execute("INSERT INTO h VALUES (1, 1)", ()).unwrap();
    let ran = Rc::new(Cell::new(false));
    {
        let _guard = FailpointGuard::new();
        let hook_ran = Rc::clone(&ran);
        before_insert_autocommit(move || hook_ran.set(true));
        // Refused on `u`, a key the target does not name, as it writes
        let refused = db.execute(
            "INSERT INTO h VALUES (2, 1) ON CONFLICT (id) DO NOTHING",
            (),
        );
        assert!(
            matches!(refused, Err(Error::UniqueConstraint { .. })),
            "{refused:?}"
        );
        assert!(!ran.get());
    }
    let sql = "INSERT INTO h VALUES (3, 3) ON CONFLICT (id) DO NOTHING";
    assert_eq!(db.execute(sql, ()).unwrap(), 1);
    assert!(!ran.get());
}

/// A plain INSERT a call's earlier statement sends down the upsert's
/// path, from either source, leaves the hook to the next upsert, which
/// runs it once
#[test]
fn a_plain_insert_leaves_the_hook_to_the_next_upsert() {
    for (at, source) in ["VALUES (2, 2)", "SELECT 2, 2"].into_iter().enumerate() {
        let db = Database::open(&format!(
            "memory://a_plain_insert_leaves_the_hook_to_the_next_upsert_{at}"
        ))
        .unwrap();
        db.execute(
            "CREATE TABLE h (id INTEGER PRIMARY KEY, u INTEGER UNIQUE)",
            (),
        )
        .unwrap();
        let runs = Rc::new(Cell::new(0));
        let hook_runs = Rc::clone(&runs);
        before_insert_autocommit(move || hook_runs.set(hook_runs.get() + 1));
        let plain = format!("SELECT 1; INSERT INTO h {source}");
        assert_eq!(db.execute(&plain, ()).unwrap(), 1, "{source}");
        assert_eq!(runs.get(), 0, "{source}");
        let upsert = "INSERT INTO h VALUES (3, 3) ON CONFLICT (id) DO NOTHING";
        assert_eq!(db.execute(upsert, ()).unwrap(), 1, "{source}");
        assert_eq!(runs.get(), 1, "{source}");
        let upsert = "INSERT INTO h VALUES (4, 4) ON CONFLICT (id) DO NOTHING";
        assert_eq!(db.execute(upsert, ()).unwrap(), 1, "{source}");
        assert_eq!(runs.get(), 1, "{source}");
    }
}
