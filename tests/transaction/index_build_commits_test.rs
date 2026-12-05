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

//! An index holds every row committed before it stands, and a commit
//! after it is judged by it: on memory tables, on hot rows of a file
//! table and on sealed ones, made by SQL or through a table handle

use stoolap::core::{Error, IsolationLevel, Value};
use stoolap::storage::traits::Engine;
use stoolap::Database;

#[derive(Clone, Copy, Debug)]
enum Kind {
    Memory,
    Hot,
    Sealed,
}

const KINDS: [Kind; 3] = [Kind::Memory, Kind::Hot, Kind::Sealed];

/// `q(id, u)` holding `(1, 7)` and `(3, 8)`: in memory, hot in a file
/// database, or sealed in one
fn table(kind: Kind, dir: &std::path::Path, name: &str) -> Database {
    let dsn = match kind {
        Kind::Memory => format!("memory://index_build_commits_{name}"),
        _ => format!(
            "file://{}?checkpoint_interval=3600&checkpoint_on_close=off",
            dir.display()
        ),
    };
    let db = Database::open(&dsn).unwrap();
    db.execute("CREATE TABLE q (id INTEGER PRIMARY KEY, u INTEGER)", ())
        .unwrap();
    db.execute("INSERT INTO q VALUES (1, 7), (3, 8)", ())
        .unwrap();
    if let Kind::Sealed = kind {
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    db
}

fn count(db: &Database, u: i64) -> i64 {
    db.query_one("SELECT COUNT(*) FROM q WHERE u = $1", (u,))
        .unwrap()
}

fn is_unique_error<T: std::fmt::Debug>(result: &Result<T, Error>) -> bool {
    matches!(result, Err(Error::UniqueConstraint { .. }))
}

/// The rows the index on `u` holds for `u`, through a table handle
fn indexed(db: &Database, u: i64) -> Vec<i64> {
    let txn = db.engine().begin_transaction().unwrap();
    let table = txn.get_table("q").unwrap();
    let index = table.get_index_on_column("u").expect("an index on u");
    let mut ids: Vec<i64> = index
        .get_row_ids_equal(&[Value::Integer(u)])
        .into_iter()
        .collect();
    ids.sort_unstable();
    ids
}

/// How a unique index on `u` is made
#[derive(Clone, Copy, Debug)]
enum Build {
    Sql,
    Handle,
    Btree,
}

const BUILDS: [Build; 3] = [Build::Sql, Build::Handle, Build::Btree];

fn build_unique(db: &Database, build: Build) -> Result<(), Error> {
    match build {
        Build::Sql => db.execute("CREATE UNIQUE INDEX uq ON q(u)", ()).map(drop),
        Build::Handle | Build::Btree => {
            let txn = db.engine().begin_transaction().unwrap();
            let table = txn.get_table("q").unwrap();
            match build {
                Build::Handle => table.create_index("uq", &["u"], true),
                _ => table.create_btree_index("u", true, Some("uq")),
            }
        }
    }
}

#[test]
fn an_open_transaction_cannot_commit_a_value_a_unique_index_made_since_holds() {
    for kind in KINDS {
        for (at, write) in [
            "INSERT INTO q VALUES (2, 7)",
            "UPDATE q SET u = 7 WHERE id = 3",
        ]
        .into_iter()
        .enumerate()
        {
            let dir = tempfile::tempdir().unwrap();
            let db = table(kind, dir.path(), &format!("open_{kind:?}_{at}"));
            let mut txn = db.begin().unwrap();
            txn.execute(write, ()).unwrap();
            db.execute("CREATE UNIQUE INDEX uq ON q(u)", ()).unwrap();
            let committed = txn.commit();
            assert!(
                is_unique_error(&committed),
                "{kind:?} {write}: {committed:?}"
            );
            assert_eq!(count(&db, 7), 1, "{kind:?} {write}");
        }
    }
}

#[test]
fn a_committed_row_holding_a_value_refuses_a_unique_index() {
    for kind in KINDS {
        for build in BUILDS {
            for (at, write) in [
                "INSERT INTO q VALUES (2, 7)",
                "UPDATE q SET u = 7 WHERE id = 3",
            ]
            .into_iter()
            .enumerate()
            {
                let case = format!("{kind:?} {build:?} {write}");
                let dir = tempfile::tempdir().unwrap();
                let db = table(kind, dir.path(), &format!("held_{kind:?}_{build:?}_{at}"));
                db.execute(write, ()).unwrap();
                let created = build_unique(&db, build);
                assert!(is_unique_error(&created), "{case}: {created:?}");
                // The refused index is gone: it stands once the values differ
                db.execute("DELETE FROM q WHERE u = 7 AND id <> 1", ())
                    .unwrap();
                build_unique(&db, build).unwrap();
                let again = db.execute("INSERT INTO q VALUES (5, 7)", ());
                assert!(is_unique_error(&again), "{case}: {again:?}");
            }
        }
    }
}

#[test]
fn an_index_made_in_a_snapshot_transaction_holds_the_rows_committed_since_it_began() {
    for kind in KINDS {
        for unique in [true, false] {
            let case = format!("{kind:?} unique {unique}");
            let dir = tempfile::tempdir().unwrap();
            let db = table(kind, dir.path(), &format!("snapshot_{kind:?}_{unique}"));
            let txn = db
                .engine()
                .begin_transaction_with_level(IsolationLevel::SnapshotIsolation)
                .unwrap();
            let handle = txn.get_table("q").unwrap();
            let u = if unique { 7 } else { 9 };
            db.execute("INSERT INTO q VALUES (2, $1)", (u,)).unwrap();
            let created = handle.create_index("ix", &["u"], unique);
            drop((handle, txn));
            if unique {
                assert!(is_unique_error(&created), "{case}: {created:?}");
                assert_eq!(count(&db, 7), 2, "{case}");
            } else {
                created.unwrap();
                assert_eq!(indexed(&db, 9), vec![2], "{case}");
            }
        }
    }
}

/// A delete not yet committed may be rolled back: its sealed row still
/// holds its key against the hot rows
#[test]
fn a_sealed_row_an_open_transaction_deletes_still_refuses_a_unique_index() {
    let dir = tempfile::tempdir().unwrap();
    let db = table(Kind::Sealed, dir.path(), "open_delete");
    let mut deleting = db.begin().unwrap();
    deleting.execute("DELETE FROM q WHERE id = 1", ()).unwrap();
    db.execute("INSERT INTO q VALUES (2, 7)", ()).unwrap();
    let created = db.execute("CREATE UNIQUE INDEX uq ON q(u)", ());
    assert!(is_unique_error(&created), "{created:?}");
    deleting.rollback().unwrap();
    assert_eq!(count(&db, 7), 2);
}

#[cfg(feature = "test-failpoints")]
mod windows {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;
    use stoolap::test_failpoints::{
        on_commit_waiting_for_index, on_index_filled, on_index_sealed_keys_read, FailpointGuard,
    };

    enum Commit {
        Waiting,
        Done(Result<(), Error>),
    }

    type Slot<T> = std::rc::Rc<std::cell::Cell<Option<T>>>;

    /// Commits `write` in another session from inside the index build's
    /// window `arm` opens; whether the commit waited for the index, and
    /// its result once the build is over
    fn commit_in_window(
        db: &Database,
        arm: fn(Box<dyn FnOnce()>),
        write: &'static str,
        build: impl FnOnce() -> Result<(), Error>,
    ) -> (Result<(), Error>, bool, Result<(), Error>) {
        let writer = db.clone();
        let slot: Slot<(bool, mpsc::Receiver<Commit>)> = Default::default();
        let first = std::rc::Rc::clone(&slot);
        arm(Box::new(move || {
            let (sent, commit) = mpsc::channel();
            std::thread::spawn(move || {
                let waiting = sent.clone();
                on_commit_waiting_for_index(move || {
                    let _ = waiting.send(Commit::Waiting);
                });
                let _ = sent.send(Commit::Done(writer.execute(write, ()).map(drop)));
            });
            match commit.recv_timeout(Duration::from_secs(10)).unwrap() {
                Commit::Waiting => first.set(Some((true, commit))),
                Commit::Done(done) => {
                    let (sent, rest) = mpsc::channel();
                    sent.send(Commit::Done(done)).unwrap();
                    first.set(Some((false, rest)));
                }
            }
        }));
        let built = build();
        let (waited, commit) = slot.take().expect("the window opened");
        let committed = match commit.recv_timeout(Duration::from_secs(10)).unwrap() {
            Commit::Done(done) => done,
            Commit::Waiting => unreachable!("the commit waits once"),
        };
        (built, waited, committed)
    }

    fn filled(hook: Box<dyn FnOnce()>) {
        on_index_filled(hook);
    }

    fn sealed_keys_read(hook: Box<dyn FnOnce()>) {
        on_index_sealed_keys_read(hook);
    }

    #[test]
    fn a_commit_reaching_a_table_while_a_unique_index_is_filled_waits_and_is_judged_by_it() {
        for kind in KINDS {
            for build in BUILDS {
                let case = format!("{kind:?} {build:?}");
                let _guard = FailpointGuard::new();
                let dir = tempfile::tempdir().unwrap();
                let db = table(kind, dir.path(), &format!("fill_{kind:?}_{build:?}"));
                let (built, waited, committed) =
                    commit_in_window(&db, filled, "INSERT INTO q VALUES (2, 7)", || {
                        build_unique(&db, build)
                    });
                built.unwrap();
                assert!(waited, "{case}");
                assert!(is_unique_error(&committed), "{case}: {committed:?}");
                assert_eq!(count(&db, 7), 1, "{case}");
            }
        }
    }

    #[test]
    fn a_commit_reaching_a_table_while_an_index_is_filled_is_found_by_it() {
        for kind in KINDS {
            let _guard = FailpointGuard::new();
            let dir = tempfile::tempdir().unwrap();
            let db = table(kind, dir.path(), &format!("fill_plain_{kind:?}"));
            let (built, waited, committed) =
                commit_in_window(&db, filled, "INSERT INTO q VALUES (2, 9)", || {
                    db.execute("CREATE INDEX ix ON q(u)", ()).map(drop)
                });
            built.unwrap();
            committed.unwrap();
            assert!(waited, "{kind:?}");
            assert_eq!(indexed(&db, 9), vec![2], "{kind:?}");
        }
    }

    #[test]
    fn a_commit_after_the_sealed_keys_are_read_is_judged_by_the_hot_rows() {
        // A hot row taking a sealed row's key refuses the index; the key
        // moving to another row with its sealed row deleted, or staying
        // with the same row, does not
        for (write, refused) in [
            ("INSERT INTO q VALUES (2, 7)", true),
            ("UPDATE q SET u = 7 WHERE id = 3", true),
            ("UPDATE q SET id = 2 WHERE id = 1", false),
            ("UPDATE q SET u = 7 WHERE id = 1", false),
        ] {
            let _guard = FailpointGuard::new();
            let dir = tempfile::tempdir().unwrap();
            let db = table(Kind::Sealed, dir.path(), "sealed_keys");
            let (built, waited, committed) = commit_in_window(&db, sealed_keys_read, write, || {
                db.execute("CREATE UNIQUE INDEX uq ON q(u)", ()).map(drop)
            });
            committed.unwrap();
            assert!(!waited, "{write}");
            if refused {
                assert!(is_unique_error(&built), "{write}: {built:?}");
            } else {
                built.unwrap();
                let again = db.execute("INSERT INTO q VALUES (4, 7)", ());
                assert!(is_unique_error(&again), "{write}: {again:?}");
            }
        }
    }

    /// A seal moving a hot row into a volume after the sealed keys were
    /// read would take it out of both passes: the seal waits for the build
    #[test]
    fn a_seal_while_a_unique_index_reads_the_volumes_waits_for_the_index() {
        let _guard = FailpointGuard::new();
        let dir = tempfile::tempdir().unwrap();
        let db = table(Kind::Sealed, dir.path(), "seal");
        let beside = db.clone();
        let sealing: Slot<std::thread::JoinHandle<()>> = Default::default();
        let started = std::rc::Rc::clone(&sealing);
        on_index_sealed_keys_read(move || {
            beside.execute("INSERT INTO q VALUES (2, 7)", ()).unwrap();
            started.set(Some(std::thread::spawn(move || {
                beside.execute("PRAGMA CHECKPOINT", ()).unwrap();
            })));
            // Long enough for the seal to finish when nothing holds it
            std::thread::sleep(Duration::from_millis(200));
        });
        let created = build_unique(&db, Build::Handle);
        sealing.take().unwrap().join().unwrap();
        assert!(is_unique_error(&created), "{created:?}");
        assert_eq!(count(&db, 7), 2);
    }

    #[test]
    fn a_read_while_an_index_is_filled_does_not_wait_for_it() {
        for kind in KINDS {
            let _guard = FailpointGuard::new();
            let dir = tempfile::tempdir().unwrap();
            let db = table(kind, dir.path(), &format!("read_{kind:?}"));
            let reader = db.clone();
            let read: Slot<Result<i64, mpsc::RecvTimeoutError>> = Default::default();
            let answer = std::rc::Rc::clone(&read);
            on_index_filled(move || {
                let (sent, rows) = mpsc::channel();
                std::thread::spawn(move || {
                    let rows: Result<i64, Error> = reader.query_one("SELECT COUNT(*) FROM q", ());
                    let _ = sent.send(rows);
                });
                answer.set(Some(
                    rows.recv_timeout(Duration::from_secs(10))
                        .map(Result::unwrap),
                ));
            });
            db.execute("CREATE UNIQUE INDEX uq ON q(u)", ()).unwrap();
            assert_eq!(read.take(), Some(Ok(2)), "{kind:?}");
        }
    }

    #[test]
    fn a_second_index_of_the_same_name_made_while_the_first_is_filled_is_refused() {
        let _guard = FailpointGuard::new();
        let db = table(Kind::Memory, std::path::Path::new(""), "same_name");
        let beside = db.clone();
        let second: Slot<std::thread::JoinHandle<Result<(), Error>>> = Default::default();
        let started = std::rc::Rc::clone(&second);
        on_index_filled(move || {
            started.set(Some(std::thread::spawn(move || {
                let txn = beside.engine().begin_transaction().unwrap();
                let table = txn.get_table("q").unwrap();
                table.create_index("ix", &["id"], false)
            })));
            // Long enough for the second build to reach the table
            std::thread::sleep(Duration::from_millis(100));
        });
        let txn = db.engine().begin_transaction().unwrap();
        let table = txn.get_table("q").unwrap();
        table.create_index("ix", &["u"], false).unwrap();
        let second = second.take().unwrap().join().unwrap();
        assert!(
            matches!(second, Err(Error::IndexAlreadyExists(_))),
            "{second:?}"
        );
        assert_eq!(indexed(&db, 7), vec![1]);
    }
}
