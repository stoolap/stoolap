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

use stoolap::test_failpoints::{
    before_commit_marker, before_commit_visible, fail_wal_syncs_under, FailpointGuard,
};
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

/// Where a commit on this thread stops for a hook: before its marker, and
/// after it, before its change is visible
type Stop = fn(Box<dyn FnOnce()>);

fn at_marker(hook: Box<dyn FnOnce()>) {
    before_commit_marker(hook);
}

fn at_visible(hook: Box<dyn FnOnce()>) {
    before_commit_visible(hook);
}

/// What another transaction's INSERT of `(2, 7)` gave, run on its own
/// thread while the commit on this one waits at `at`, on its own and then
/// inside a transaction, which judges the key as the statement ends: the
/// first that was not refused, else the last; `then` runs after it
fn insert_beside(
    db: &Database,
    at: Stop,
    then: impl FnOnce() + 'static,
) -> Rc<RefCell<Option<Result<(), Error>>>> {
    let tried = Rc::new(RefCell::new(None));
    let slot = Rc::clone(&tried);
    let other = db.clone();
    at(Box::new(move || {
        let inserted = std::thread::spawn(move || {
            let sql = "INSERT INTO q VALUES (2, 7)";
            let alone = other.execute(sql, ()).map(drop);
            if !is_refusal(&alone) {
                return alone;
            }
            let mut tx = other.begin().unwrap();
            let in_transaction = tx.execute(sql, ()).map(drop);
            tx.rollback().unwrap();
            in_transaction
        })
        .join()
        .unwrap();
        *slot.borrow_mut() = Some(inserted);
        then();
    }));
    tried
}

/// A write conflict on row 1 that names its holder
fn is_refusal(got: &Result<(), Error>) -> bool {
    matches!(
        got,
        Err(Error::WriteConflict {
            row_id: Some(1),
            holder: Some(_),
            ..
        })
    )
}

/// The INSERT beside the commit was refused, the commit named its holder
fn refused(tried: &Rc<RefCell<Option<Result<(), Error>>>>) -> Result<(), String> {
    match tried.borrow_mut().take() {
        Some(got) if is_refusal(&got) => Ok(()),
        other => Err(format!("the INSERT beside the commit gave {other:?}")),
    }
}

/// Held until the row's change is visible: a key free before would let
/// another commit take it and a view see two rows holding it
#[test]
fn a_key_a_deleting_commit_gives_up_is_held_until_its_change_is_visible() {
    let _guard = FailpointGuard::new();
    let mut wrong = Vec::new();
    for (stop, at) in [("marker", at_marker as Stop), ("visible", at_visible)] {
        for (statement, keys) in GIVING_UP.into_iter().zip([1, 2, 0, 2]) {
            let db = table("memory://unique_pending_delete");
            let tried = insert_beside(&db, at, || {});
            db.execute(statement, ()).unwrap();
            if let Err(why) = refused(&tried) {
                wrong.push(format!("{stop}, {statement}: {why}"));
            }
            // The distinct keys the change leaves, by the column and by an
            // expression no index answers
            let counted = ["COUNT(DISTINCT u)", "COUNT(DISTINCT u + 0)"].map(|count| {
                db.query_one::<i64, _>(&format!("SELECT {count} FROM q"), ())
                    .unwrap()
            });
            if counted != [keys, keys] {
                wrong.push(format!("{stop}, {statement}: distinct keys {counted:?}"));
            }
            // Decided, the key is free
            let after = db.execute("INSERT INTO q VALUES (2, 7)", ());
            if after.is_err() || holders(&db) != (vec![2], vec![2]) {
                wrong.push(format!(
                    "{stop}, {statement}: {after:?}, {:?}",
                    holders(&db)
                ));
            }
            db.close().unwrap();
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A sealed row's key stays the row's until the change that deletes or
/// moves the row is visible: the row is live before the commit's marker,
/// and its tombstone, published after it, frees the key once it is visible
#[test]
fn a_key_a_sealed_row_gives_up_is_held_until_its_change_is_visible() {
    let _guard = FailpointGuard::new();
    let mut wrong = Vec::new();
    for (stop, at) in [("marker", at_marker as Stop), ("visible", at_visible)] {
        for statement in GIVING_UP {
            let _serial = crate::serial();
            let dir = tempfile::tempdir().unwrap();
            let db = table(&format!("file://{}", dir.path().display()));
            db.execute("PRAGMA CHECKPOINT", ()).unwrap();
            // Another transaction takes the key by an insert and by an
            // update, and reads it, while the commit waits
            let seen: Rc<RefCell<Vec<String>>> = Default::default();
            let (slot, other) = (Rc::clone(&seen), db.clone());
            at(Box::new(move || {
                let seen = std::thread::spawn(move || {
                    let mut seen = Vec::new();
                    // A row of its own, which the commit does not hold
                    other.execute("INSERT INTO q VALUES (5, 50)", ()).unwrap();
                    // On its own and in a transaction, whose statements'
                    // keys are judged as each ends
                    for (taking, in_transaction) in [
                        ("INSERT INTO q VALUES (2, 7)", false),
                        ("UPDATE q SET u = 7 WHERE id = 5", false),
                        ("INSERT INTO q VALUES (2, 7)", true),
                        ("UPDATE q SET u = 7 WHERE id = 5", true),
                    ] {
                        let got = match in_transaction {
                            false => other.execute(taking, ()),
                            true => {
                                let mut tx = other.begin().unwrap();
                                let got = tx.execute(taking, ());
                                tx.rollback().unwrap();
                                got
                            }
                        };
                        let held = match stop {
                            "marker" => {
                                matches!(got, Err(Error::UniqueConstraint { row_id: 1, .. }))
                            }
                            _ => matches!(
                                got,
                                Err(Error::WriteConflict {
                                    row_id: Some(1),
                                    holder: Some(_),
                                    ..
                                })
                            ),
                        };
                        if !held {
                            seen.push(format!("{taking}: {got:?}"));
                        }
                    }
                    if holders(&other) != (vec![1], vec![1]) {
                        seen.push(format!("read: {:?}", holders(&other)));
                    }
                    seen
                })
                .join()
                .unwrap();
                slot.borrow_mut().extend(seen);
            }));
            db.execute(statement, ()).unwrap();
            for why in seen.borrow().iter() {
                wrong.push(format!("{stop}, {statement}: {why}"));
            }
            let after = db.execute("INSERT INTO q VALUES (2, 7)", ());
            if after.is_err() || holders(&db) != (vec![2], vec![2]) {
                wrong.push(format!(
                    "{stop}, {statement}: {after:?}, {:?}",
                    holders(&db)
                ));
            }
            db.close().unwrap();
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn a_commit_failing_on_its_marker_keeps_the_key_its_row_held() {
    let _guard = FailpointGuard::new();
    let mut wrong = Vec::new();
    for statement in GIVING_UP {
        let _serial = crate::serial();
        let dir = tempfile::tempdir().unwrap();
        let dsn = format!(
            "file://{}?sync_mode=full&checkpoint_on_close=off&checkpoint_interval=0",
            dir.path().display()
        );
        let db = table(&dsn);
        // Only this database's WAL fails its sync, once the insert ran
        let own = dir.path().to_path_buf();
        let tried = insert_beside(&db, at_marker, move || fail_wal_syncs_under(Some(&own)));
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

/// A transaction that took a key while it was free does not commit it
/// while another commit, not yet visible, takes the key out of a row that
/// held it since: that row keeps the key if the other commit fails
#[test]
fn a_key_taken_while_free_is_refused_at_commit_while_another_commit_takes_it_out() {
    let _guard = FailpointGuard::new();
    let db = table("memory://unique_pending_commit_check");
    failing_table(&db);
    let mut taker = db.begin().unwrap();
    taker.execute("INSERT INTO q VALUES (2, 70)", ()).unwrap();
    // Row 3 takes 70 after the taker's statement, then a failing commit
    // takes it out
    db.execute("UPDATE q SET u = 70 WHERE id = 3", ()).unwrap();
    let mut tx = db.begin().unwrap();
    tx.execute("DELETE FROM q WHERE id = 3", ()).unwrap();
    tx.execute("INSERT INTO r VALUES (1, 5)", ()).unwrap();
    db.execute("INSERT INTO r VALUES (2, 5)", ()).unwrap();
    let tried: Rc<RefCell<Option<Result<(), Error>>>> = Default::default();
    {
        let tried = Rc::clone(&tried);
        stoolap::test_failpoints::after_indexes_published(move || {
            let committed = std::thread::spawn(move || taker.commit()).join().unwrap();
            *tried.borrow_mut() = Some(committed);
        });
    }
    assert!(tx.commit().is_err());
    let tried = tried.borrow_mut().take();
    assert!(
        matches!(tried, Some(Err(Error::UniqueConstraint { row_id: 3, .. }))),
        "{tried:?}"
    );
    let ids = |sql: &str| -> Vec<i64> {
        db.query(sql, ())
            .unwrap()
            .map(|row| row.unwrap().get::<i64>(0).unwrap())
            .collect()
    };
    assert_eq!(
        (
            ids("SELECT id FROM q WHERE u = 70 ORDER BY id"),
            ids("SELECT id FROM q WHERE u + 0 = 70 ORDER BY id"),
        ),
        (vec![3], vec![3])
    );
}

/// A commit that added a key while a failing commit took it out, stopped
/// before its check, holds up that commit's put-back of the key until the
/// check refuses it and takes its entry out: the row gets the key back,
/// after one row's undo and after a batch's
#[test]
fn a_key_added_while_a_failing_commit_took_it_out_goes_back_to_its_row() {
    let _guard = FailpointGuard::new();
    for (case, giving_up) in [
        &["DELETE FROM q WHERE id = 3"][..],
        &["DELETE FROM q"],
        // A row the transaction gave 70 and deleted again, named under
        // 70 beside row 3 by the batch
        &[
            "DELETE FROM q WHERE id = 3",
            "INSERT INTO q VALUES (0, 70)",
            "DELETE FROM q WHERE id = 0",
        ],
    ]
    .into_iter()
    .enumerate()
    {
        let db = table(&format!("memory://unique_pending_put_back_{case}"));
        failing_table(&db);
        let mut taker = db.begin().unwrap();
        taker.execute("INSERT INTO q VALUES (2, 70)", ()).unwrap();
        db.execute("UPDATE q SET u = 70 WHERE id = 3", ()).unwrap();
        let mut tx = db.begin().unwrap();
        for sql in giving_up {
            tx.execute(sql, ()).unwrap();
        }
        tx.execute("INSERT INTO r VALUES (1, 5)", ()).unwrap();
        db.execute("INSERT INTO r VALUES (2, 5)", ()).unwrap();
        let (added, wait_added) = std::sync::mpsc::channel();
        let (go, wait_go) = std::sync::mpsc::channel::<()>();
        let committed = Rc::new(RefCell::new(None));
        {
            let committed = Rc::clone(&committed);
            stoolap::test_failpoints::after_indexes_published(move || {
                // The taker adds 70 while row 3 has it out, and stops
                *committed.borrow_mut() = Some(std::thread::spawn(move || {
                    stoolap::test_failpoints::after_commit_index_added(move || {
                        added.send(()).unwrap();
                        wait_go.recv().unwrap();
                    });
                    taker.commit()
                }));
                wait_added.recv().unwrap();
            });
        }
        // The put-back, refused by the taker's entry, lets the taker check
        let taken = Rc::new(RefCell::new(None));
        {
            let (committed, taken) = (Rc::clone(&committed), Rc::clone(&taken));
            stoolap::test_failpoints::after_restore_add_refused(move || {
                go.send(()).unwrap();
                let handle = committed.borrow_mut().take().unwrap();
                *taken.borrow_mut() = Some(handle.join().unwrap());
            });
        }
        assert!(tx.commit().is_err(), "{giving_up:?}");
        let taken = taken.borrow_mut().take();
        assert!(
            matches!(taken, Some(Err(Error::UniqueConstraint { row_id: 3, .. }))),
            "{giving_up:?}: {taken:?}"
        );
        let ids = |sql: &str| -> Vec<i64> {
            db.query(sql, ())
                .unwrap()
                .map(|row| row.unwrap().get::<i64>(0).unwrap())
                .collect()
        };
        assert_eq!(
            (
                ids("SELECT id FROM q WHERE u = 70 ORDER BY id"),
                ids("SELECT id FROM q WHERE u + 0 = 70 ORDER BY id"),
            ),
            (vec![3], vec![3]),
            "{giving_up:?}"
        );
        // The index and the rows agree on 70 once row 3 lets it go
        db.execute("DELETE FROM q WHERE id = 3", ()).unwrap();
        db.execute("INSERT INTO q VALUES (4, 70)", ()).unwrap();
        assert_eq!(
            (
                ids("SELECT id FROM q WHERE u = 70 ORDER BY id"),
                ids("SELECT id FROM q WHERE u + 0 = 70 ORDER BY id"),
            ),
            (vec![4], vec![4]),
            "{giving_up:?}"
        );
    }
}

/// A statement that read the index while a failing commit had a key out,
/// and reads that commit's removals only after it put the key back and
/// ended them, reads the index again and is refused by the row: on its own
/// and inside a transaction
#[test]
fn a_check_straddling_a_failing_commits_put_back_reads_the_index_again() {
    let _guard = FailpointGuard::new();
    for (case, in_transaction) in [false, true].into_iter().enumerate() {
        let db = table(&format!("memory://unique_pending_straddle_{case}"));
        failing_table(&db);
        db.execute("UPDATE q SET u = 70 WHERE id = 3", ()).unwrap();
        let mut tx = db.begin().unwrap();
        tx.execute("DELETE FROM q WHERE id = 3", ()).unwrap();
        tx.execute("INSERT INTO r VALUES (1, 5)", ()).unwrap();
        db.execute("INSERT INTO r VALUES (2, 5)", ()).unwrap();
        let (found, wait_found) = std::sync::mpsc::channel();
        let (go, wait_go) = std::sync::mpsc::channel::<()>();
        let written = Rc::new(RefCell::new(None));
        {
            let (written, other) = (Rc::clone(&written), db.clone());
            stoolap::test_failpoints::after_indexes_published(move || {
                // The writer finds 70 out of the index and stops before it
                // reads the removals
                *written.borrow_mut() = Some(std::thread::spawn(move || {
                    let stop = move || {
                        found.send(()).unwrap();
                        wait_go.recv().unwrap();
                    };
                    // The insert looks the primary key up first: the stop is
                    // at `q_u`. Inside a transaction an update of row 1 is
                    // checked at the statement's end
                    if in_transaction {
                        stoolap::test_failpoints::after_unique_index_found(stop);
                        let mut tx = other.begin().unwrap();
                        let wrote = tx.execute("UPDATE q SET u = 70 WHERE id = 1", ()).map(drop);
                        tx.rollback().unwrap();
                        wrote
                    } else {
                        stoolap::test_failpoints::after_unique_index_found(move || {
                            stoolap::test_failpoints::after_unique_index_found(stop)
                        });
                        other.execute("INSERT INTO q VALUES (4, 70)", ()).map(drop)
                    }
                }));
                wait_found.recv().unwrap();
            });
        }
        assert!(tx.commit().is_err());
        go.send(()).unwrap();
        let wrote = written.borrow_mut().take().unwrap().join().unwrap();
        assert!(
            matches!(wrote, Err(Error::UniqueConstraint { row_id: 3, .. })),
            "in a transaction: {in_transaction}: {wrote:?}"
        );
    }
}

/// A commit whose only row it inserted and deleted again gives up no key:
/// another row takes it while that commit runs
#[test]
fn a_row_a_commit_inserted_and_deleted_holds_no_key_while_it_runs() {
    let _guard = FailpointGuard::new();
    let db = table("memory://unique_pending_never_held");
    let mut tx = db.begin().unwrap();
    tx.execute("INSERT INTO q VALUES (5, 70)", ()).unwrap();
    tx.execute("DELETE FROM q WHERE id = 5", ()).unwrap();
    let tried: Rc<RefCell<Option<Result<(), Error>>>> = Default::default();
    let (sent, inserted) = std::sync::mpsc::channel();
    {
        let (tried, other) = (Rc::clone(&tried), db.clone());
        stoolap::test_failpoints::after_indexes_published(move || {
            std::thread::spawn(move || {
                sent.send(other.execute("INSERT INTO q VALUES (6, 70)", ()).map(drop))
            });
            // A writer that waits for this commit, as for a row's holder,
            // has no answer while it runs
            let answer = inserted.recv_timeout(std::time::Duration::from_secs(5));
            *tried.borrow_mut() = answer.ok();
        });
    }
    tx.commit().unwrap();
    let tried = tried.borrow_mut().take();
    assert!(matches!(tried, Some(Ok(()))), "{tried:?}");
    let ids = |sql: &str| -> Vec<i64> {
        db.query(sql, ())
            .unwrap()
            .map(|row| row.unwrap().get::<i64>(0).unwrap())
            .collect()
    };
    assert_eq!(
        (
            ids("SELECT id FROM q WHERE u = 70 ORDER BY id"),
            ids("SELECT id FROM q WHERE u + 0 = 70 ORDER BY id"),
        ),
        (vec![6], vec![6])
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

/// Adds `r(id, u)` with `u` unique and a committed `(2, 5)`: a transaction
/// that inserts `(1, 5)` into it fails its commit there
fn failing_table(db: &Database) {
    for sql in [
        "CREATE TABLE r (id INTEGER PRIMARY KEY, u INTEGER NOT NULL)",
        "CREATE UNIQUE INDEX r_u ON r (u)",
    ] {
        db.execute(sql, ()).unwrap();
    }
}

/// A commit that moves a key to another row and then fails gives it back
/// to its row
#[test]
fn a_key_a_failing_commit_moved_to_another_row_comes_back() {
    let _guard = FailpointGuard::new();
    let db = table("memory://unique_pending_move_back");
    failing_table(&db);
    let mut tx = db.begin().unwrap();
    tx.execute("DELETE FROM q WHERE id = 1", ()).unwrap();
    tx.execute("INSERT INTO q VALUES (4, 7)", ()).unwrap();
    tx.execute("INSERT INTO r VALUES (1, 5)", ()).unwrap();
    db.execute("INSERT INTO r VALUES (2, 5)", ()).unwrap();
    assert!(tx.commit().is_err());
    assert_eq!(holders(&db), (vec![1], vec![1]));
    let again = db.execute("INSERT INTO q VALUES (2, 7)", ());
    assert!(
        matches!(again, Err(Error::UniqueConstraint { .. })),
        "{again:?}"
    );
}

/// `c(id, a, b, d)` with `(a, b)` unique and then `d`, holding
/// `(1, 7, 10)`, `(2, 7, 11)` and `(3, 8, 1)` with no `d`, the prefix `a`
/// of `c_ab` built by a read
fn composite(dsn: &str) -> Database {
    let db = Database::open(dsn).unwrap();
    for sql in [
        "CREATE TABLE c (id INTEGER PRIMARY KEY, a INTEGER NOT NULL, b INTEGER NOT NULL, d INTEGER)",
        "CREATE UNIQUE INDEX c_ab ON c (a, b)",
        "CREATE UNIQUE INDEX c_d ON c (d)",
        "INSERT INTO c (id, a, b) VALUES (1, 7, 10), (2, 7, 11), (3, 8, 1)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    assert_eq!(sevens(&db), (vec![1, 2], vec![1, 2]));
    db
}

/// The ids with `a = 7`, read by the prefix of `c_ab` and by a scan
fn sevens(db: &Database) -> (Vec<i64>, Vec<i64>) {
    let ids = |sql: &str| -> Vec<i64> {
        db.query(sql, ())
            .unwrap()
            .map(|row| row.unwrap().get::<i64>(0).unwrap())
            .collect()
    };
    let plan: Vec<String> = db
        .query("EXPLAIN SELECT id FROM c WHERE a = 7", ())
        .unwrap()
        .map(|row| row.unwrap().get::<String>(0).unwrap())
        .collect();
    assert!(plan.iter().any(|line| line.contains("c_ab")), "{plan:#?}");
    (
        ids("SELECT id FROM c WHERE a = 7 ORDER BY id"),
        ids("SELECT id FROM c WHERE a + 0 = 7 ORDER BY id"),
    )
}

/// A row whose composite key moves to another key with the same prefix
/// stays in the prefix, whether the commit goes through or fails
#[test]
fn a_row_whose_composite_key_moves_within_its_prefix_stays_in_the_prefix() {
    let _guard = FailpointGuard::new();
    let mut wrong = Vec::new();
    // One row's commit, and two rows'
    for statement in [
        "UPDATE c SET b = 20 WHERE id = 1",
        "UPDATE c SET b = b + 100 WHERE a = 7",
    ] {
        let db = composite("memory://unique_pending_composite");
        db.execute(statement, ()).unwrap();
        if sevens(&db) != (vec![1, 2], vec![1, 2]) {
            wrong.push(format!("committed, {statement}: {:?}", sevens(&db)));
        }
        db.close().unwrap();

        let db = composite("memory://unique_pending_composite");
        failing_table(&db);
        let mut tx = db.begin().unwrap();
        tx.execute(statement, ()).unwrap();
        tx.execute("INSERT INTO r VALUES (1, 5)", ()).unwrap();
        db.execute("INSERT INTO r VALUES (2, 5)", ()).unwrap();
        assert!(tx.commit().is_err());
        if sevens(&db) != (vec![1, 2], vec![1, 2]) {
            wrong.push(format!("failed, {statement}: {:?}", sevens(&db)));
        }
        db.close().unwrap();
    }
    // The commit fails on a later index of the same table, `c_d`, once it
    // moved the row's key in `c_ab`
    for statement in [
        "UPDATE c SET b = 20, d = 5 WHERE id = 1",
        "UPDATE c SET b = b + 100, d = id + 4 WHERE a = 7",
    ] {
        let db = composite("memory://unique_pending_composite");
        let mut tx = db.begin().unwrap();
        tx.execute(statement, ()).unwrap();
        db.execute("INSERT INTO c VALUES (9, 9, 9, 5)", ()).unwrap();
        assert!(tx.commit().is_err());
        if sevens(&db) != (vec![1, 2], vec![1, 2]) {
            wrong.push(format!("failed on c_d, {statement}: {:?}", sevens(&db)));
        }
        db.close().unwrap();
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
