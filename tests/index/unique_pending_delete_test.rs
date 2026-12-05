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

//! A row's key in a unique index stays the row's while the commit that
//! deletes it, or moves it to another key, is not decided: another
//! transaction meets that commit as the key's holder

#![cfg(feature = "test-failpoints")]

use std::cell::RefCell;
use std::rc::Rc;

use stoolap::test_failpoints::{before_commit_marker, fail_wal_syncs_under, FailpointGuard};
use stoolap::{Database, Error};

/// Statements whose commit gives up row 1's key `u = 7`: one row's, by the
/// single-row commit, and two rows', by the batch one
const GIVING_UP: [&str; 4] = [
    "DELETE FROM q WHERE id = 1",
    "UPDATE q SET u = 8 WHERE id = 1",
    "DELETE FROM q",
    "UPDATE q SET u = u + 100",
];

/// `q(id, u)` with `u` unique, holding `(1, 7)` and `(3, 9)`
fn table(dsn: &str) -> Database {
    let db = Database::open(dsn).unwrap();
    for sql in [
        "CREATE TABLE q (id INTEGER PRIMARY KEY, u INTEGER NOT NULL)",
        "CREATE UNIQUE INDEX q_u ON q (u)",
        "INSERT INTO q VALUES (1, 7), (3, 9)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    db
}

/// The ids holding `u = 7`, read by the index and by a scan
fn holders(db: &Database) -> (Vec<i64>, Vec<i64>) {
    let ids = |sql: &str| -> Vec<i64> {
        db.query(sql, ())
            .unwrap()
            .map(|row| row.unwrap().get::<i64>(0).unwrap())
            .collect()
    };
    (
        ids("SELECT id FROM q WHERE u = 7 ORDER BY id"),
        ids("SELECT id FROM q WHERE u + 0 = 7 ORDER BY id"),
    )
}

/// What another transaction's INSERT of `(2, 7)` gave, run on its own
/// thread while the commit on this one waits for its marker; `then` runs
/// after it, before the marker
fn insert_beside(
    db: &Database,
    then: impl FnOnce() + 'static,
) -> Rc<RefCell<Option<Result<(), Error>>>> {
    let tried = Rc::new(RefCell::new(None));
    let slot = Rc::clone(&tried);
    let other = db.clone();
    before_commit_marker(move || {
        let inserted =
            std::thread::spawn(move || other.execute("INSERT INTO q VALUES (2, 7)", ()).map(drop))
                .join()
                .unwrap();
        *slot.borrow_mut() = Some(inserted);
        then();
    });
    tried
}

/// The INSERT beside the commit was refused, the commit named its holder
fn refused(tried: &Rc<RefCell<Option<Result<(), Error>>>>) -> Result<(), String> {
    match tried.borrow_mut().take() {
        Some(Err(Error::WriteConflict {
            row_id: Some(1),
            holder: Some(_),
            ..
        })) => Ok(()),
        other => Err(format!("the INSERT beside the commit gave {other:?}")),
    }
}

#[test]
fn a_key_a_deleting_commit_gives_up_is_held_until_its_marker() {
    let _guard = FailpointGuard::new();
    let mut wrong = Vec::new();
    for statement in GIVING_UP {
        let db = table("memory://unique_pending_delete");
        let tried = insert_beside(&db, || {});
        db.execute(statement, ()).unwrap();
        if let Err(why) = refused(&tried) {
            wrong.push(format!("{statement}: {why}"));
        }
        // Decided, the key is free
        let after = db.execute("INSERT INTO q VALUES (2, 7)", ());
        if after.is_err() || holders(&db) != (vec![2], vec![2]) {
            wrong.push(format!("{statement}: {after:?}, {:?}", holders(&db)));
        }
        db.close().unwrap();
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn a_commit_failing_on_its_marker_keeps_the_key_its_row_held() {
    let _guard = FailpointGuard::new();
    let mut wrong = Vec::new();
    for statement in GIVING_UP {
        let dir = tempfile::tempdir().unwrap();
        let dsn = format!(
            "file://{}?sync_mode=full&checkpoint_on_close=off&checkpoint_interval=0",
            dir.path().display()
        );
        let db = table(&dsn);
        // Only this database's WAL fails its sync, once the insert ran
        let own = dir.path().to_path_buf();
        let tried = insert_beside(&db, move || fail_wal_syncs_under(Some(&own)));
        let failed = db.execute(statement, ());
        fail_wal_syncs_under(None);
        assert!(failed.is_err(), "{statement}: the commit failed");
        if let Err(why) = refused(&tried) {
            wrong.push(format!("{statement}: {why}"));
        }
        let again = db.execute("INSERT INTO q VALUES (2, 7)", ());
        if holders(&db) != (vec![1], vec![1])
            || !matches!(again, Err(Error::UniqueConstraint { .. }))
        {
            wrong.push(format!("{statement}: {again:?}, {:?}", holders(&db)));
        }
        // The failed sync poisoned the log: the close reports it
        let _ = db.close();
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A commit failing on a later table after it published `q` keeps the
/// key its row of `q` held, in memory as on a file
#[test]
fn a_commit_failing_on_another_table_keeps_the_key_its_row_held() {
    let _guard = FailpointGuard::new();
    let db = table("memory://unique_pending_other_table");
    for sql in [
        "CREATE TABLE r (id INTEGER PRIMARY KEY, u INTEGER NOT NULL)",
        "CREATE UNIQUE INDEX r_u ON r (u)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let mut tx = db.begin().unwrap();
    tx.execute("DELETE FROM q WHERE id = 1", ()).unwrap();
    tx.execute("INSERT INTO r VALUES (1, 5)", ()).unwrap();
    // Committed first, the key refuses the transaction's row of `r`
    db.execute("INSERT INTO r VALUES (2, 5)", ()).unwrap();
    let tried: Rc<RefCell<Option<Result<(), Error>>>> = Default::default();
    {
        let (tried, other) = (Rc::clone(&tried), db.clone());
        stoolap::test_failpoints::after_indexes_published(move || {
            let inserted = std::thread::spawn(move || {
                other.execute("INSERT INTO q VALUES (2, 7)", ()).map(drop)
            })
            .join()
            .unwrap();
            *tried.borrow_mut() = Some(inserted);
        });
    }
    let failed = tx.commit();
    assert!(failed.is_err(), "{failed:?}");
    // Its indexes published and its rows not yet, the row holds the key
    let tried = tried.borrow_mut().take();
    assert!(
        matches!(tried, Some(Err(Error::UniqueConstraint { row_id: 1, .. }))),
        "{tried:?}"
    );
    assert_eq!(holders(&db), (vec![1], vec![1]));
    let again = db.execute("INSERT INTO q VALUES (2, 7)", ());
    assert!(
        matches!(again, Err(Error::UniqueConstraint { .. })),
        "{again:?}"
    );
}

/// A key the commit gives up and takes again for another row moves with
/// the commit
#[test]
fn a_key_a_commit_moves_to_another_row_moves() {
    let _guard = FailpointGuard::new();
    let db = table("memory://unique_pending_move");
    let mut tx = db.begin().unwrap();
    tx.execute("DELETE FROM q WHERE id = 1", ()).unwrap();
    tx.execute("INSERT INTO q VALUES (4, 7)", ()).unwrap();
    tx.execute("UPDATE q SET u = 10 WHERE id = 3", ()).unwrap();
    tx.execute("INSERT INTO q VALUES (5, 9)", ()).unwrap();
    tx.commit().unwrap();
    assert_eq!(holders(&db), (vec![4], vec![4]));
    let nine = |db: &Database| -> Vec<i64> {
        db.query("SELECT id FROM q WHERE u = 9", ())
            .unwrap()
            .map(|row| row.unwrap().get::<i64>(0).unwrap())
            .collect()
    };
    assert_eq!(nine(&db), [5]);
    for (id, u) in [(6, 7), (6, 9)] {
        let again = db.execute("INSERT INTO q VALUES ($1, $2)", (id, u));
        assert!(
            matches!(again, Err(Error::UniqueConstraint { .. })),
            "{again:?}"
        );
    }
    db.execute("INSERT INTO q VALUES (6, 1)", ()).unwrap();
}
