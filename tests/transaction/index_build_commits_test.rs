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
use stoolap::storage::traits::{Engine, Table};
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

/// The index stands whether the building transaction commits or not: its
/// own delete does not take the sealed row out of the judge either
#[test]
fn a_sealed_row_the_building_transaction_deletes_still_refuses_its_unique_index() {
    let dir = tempfile::tempdir().unwrap();
    let db = table(Kind::Sealed, dir.path(), "own_delete");
    db.execute("INSERT INTO q VALUES (2, 7)", ()).unwrap();
    let mut txn = db.engine().begin_transaction().unwrap();
    let mut handle = txn.get_table("q").unwrap();
    assert_eq!(handle.delete_by_row_ids(&[1]).unwrap(), 1);
    let created = handle.create_index("uq", &["u"], true);
    assert!(is_unique_error(&created), "{created:?}");
    drop(handle);
    txn.rollback().unwrap();
    assert_eq!(count(&db, 7), 2);
    let again = db.execute("INSERT INTO q VALUES (4, 7)", ());
    assert!(again.is_ok(), "{again:?}");
}

/// A handle that read the table before a column was renamed builds no
/// index over the new name: the sealed rows would be judged by the old
/// schema
#[test]
fn a_handle_older_than_a_column_rename_builds_no_unique_index() {
    let dir = tempfile::tempdir().unwrap();
    let db = table(Kind::Sealed, dir.path(), "renamed");
    db.execute("UPDATE q SET u = 7 WHERE id = 3", ()).unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let txn = db.engine().begin_transaction().unwrap();
    let handle = txn.get_table("q").unwrap();
    db.execute("ALTER TABLE q RENAME COLUMN u TO v", ())
        .unwrap();
    let created = handle.create_index("uq", &["v"], true);
    assert!(
        matches!(created, Err(Error::SchemaChanged { .. })),
        "{created:?}"
    );
    drop((handle, txn));
    let again = db.execute("CREATE UNIQUE INDEX uq ON q(v)", ());
    assert!(is_unique_error(&again), "{again:?}");
}

/// The vector of `h` nearest the origin, through the HNSW index on `v`
fn nearest(db: &Database) -> i64 {
    let sql = "SELECT id FROM h ORDER BY VEC_DISTANCE_L2(v, '[0, 0]') LIMIT 1";
    db.query_one(sql, ()).unwrap()
}

/// `h` with four vectors away from the origin, in memory or sealed in a
/// file database; [`MOVE_NEAREST`] makes row 4 the nearest
fn vectors(kind: Kind, dir: &std::path::Path, name: &str) -> Database {
    let dsn = match kind {
        Kind::Memory => format!("memory://index_build_commits_{name}"),
        _ => format!(
            "file://{}?checkpoint_interval=3600&checkpoint_on_close=off",
            dir.display()
        ),
    };
    let db = Database::open(&dsn).unwrap();
    db.execute("CREATE TABLE h (id INTEGER PRIMARY KEY, v VECTOR(2))", ())
        .unwrap();
    for id in 1..=4 {
        let sql = format!("INSERT INTO h VALUES ({id}, '[{id}, {id}]')");
        db.execute(&sql, ()).unwrap();
    }
    if let Kind::Sealed = kind {
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    db
}

const MOVE_NEAREST: &str = "UPDATE h SET v = '[0.5, 0.5]' WHERE id = 4";

#[test]
fn an_hnsw_index_with_options_made_in_a_snapshot_transaction_holds_rows_committed_since() {
    for kind in [Kind::Memory, Kind::Sealed] {
        let dir = tempfile::tempdir().unwrap();
        let db = vectors(kind, dir.path(), "hnsw_snapshot");
        let txn = db
            .engine()
            .begin_transaction_with_level(IsolationLevel::SnapshotIsolation)
            .unwrap();
        let handle = txn.get_table("h").unwrap();
        db.execute(MOVE_NEAREST, ()).unwrap();
        let metric = stoolap::storage::index::HnswDistanceMetric::L2;
        handle
            .create_hnsw_index("hx", "v", false, 16, 64, 64, metric)
            .unwrap();
        drop((handle, txn));
        assert_eq!(nearest(&db), 4, "{kind:?}");
    }
}

/// A transaction that published its rows to the table before its commit,
/// as a raw table handle does, cannot build an index there: filled from
/// the committed rows, the index would miss them once it commits
#[test]
fn a_transaction_that_published_rows_early_builds_no_index_on_their_table() {
    // Through the raw handle that published, and through the transaction's
    // own handle of the table
    for through_raw in [true, false] {
        let name = format!("published_early_{through_raw}");
        let db = table(Kind::Memory, std::path::Path::new(""), &name);
        let mut txn = db.engine().begin_transaction().unwrap();
        let mut raw = raw_handle(&db, txn.id());
        raw.insert(row(2, 7)).unwrap();
        (raw.txn_versions().unwrap().write_store().commit()).unwrap();
        let created = match through_raw {
            true => raw.create_index("uq", &["u"], true),
            false => txn.get_table("q").unwrap().create_index("uq", &["u"], true),
        };
        assert!(
            matches!(created, Err(Error::NotSupported(_))),
            "{through_raw}: {created:?}"
        );
        drop(raw);
        txn.commit().unwrap();
        assert_eq!(count(&db, 7), 2, "{through_raw}");
        let again = db.execute("CREATE UNIQUE INDEX uq ON q(u)", ());
        assert!(is_unique_error(&again), "{through_raw}: {again:?}");
    }
}

/// Rows another open transaction published to the table before its
/// commit refuse an index, unique or not, as one filled from the committed
/// rows would miss them once that transaction commits; the build that
/// follows the commit holds them
#[test]
fn rows_another_transaction_published_early_refuse_an_index_until_it_commits() {
    for kind in KINDS {
        for build in [
            Some(Build::Sql),
            Some(Build::Handle),
            Some(Build::Btree),
            None,
        ] {
            let dir = tempfile::tempdir().unwrap();
            let name = format!("other_early_{kind:?}_{build:?}");
            let db = table(kind, dir.path(), &name);
            let mut txn = db.engine().begin_transaction().unwrap();
            let mut raw = raw_handle(&db, txn.id());
            raw.insert(row(2, 9)).unwrap();
            (raw.txn_versions().unwrap().write_store().commit()).unwrap();
            drop(raw);
            let create = || match build {
                Some(build) => build_unique(&db, build),
                None => db.execute("CREATE INDEX uq ON q(u)", ()).map(drop),
            };
            let refused = create();
            assert!(
                matches!(refused, Err(Error::WriteConflict { .. })),
                "{kind:?} {build:?}: {refused:?}"
            );
            txn.commit().unwrap();
            create().unwrap();
            assert_eq!(indexed(&db, 9), [2], "{kind:?} {build:?}");
            if build.is_some() {
                let again = db.execute("INSERT INTO q VALUES (5, 9)", ());
                assert!(is_unique_error(&again), "{kind:?} {build:?}: {again:?}");
            }
        }
    }
}

/// A raw commit refused before it published anything leaves nothing an
/// index would miss: the transaction still builds one
#[test]
fn a_transaction_whose_early_publication_was_refused_still_builds_an_index() {
    let db = table(Kind::Memory, std::path::Path::new(""), "refused_early");
    let txn = db.engine().begin_transaction().unwrap();
    let mut raw = raw_handle(&db, txn.id());
    raw.insert(row(2, 7)).unwrap();
    db.execute("CREATE UNIQUE INDEX uq ON q(u)", ()).unwrap();
    let published = raw.txn_versions().unwrap().write_store().commit();
    assert!(is_unique_error(&published), "{published:?}");
    raw.create_index("ix", &["u", "id"], false).unwrap();
}

/// A raw table handle of transaction `txn_id` on `q`, which publishes its
/// rows to the table before the transaction commits
fn raw_handle(db: &Database, txn_id: i64) -> stoolap::storage::mvcc::MVCCTable {
    use stoolap::storage::mvcc::version_store::TransactionVersionStore;
    let store = db.engine().get_version_store("q").unwrap();
    let local = TransactionVersionStore::new(std::sync::Arc::clone(&store), txn_id);
    stoolap::storage::mvcc::MVCCTable::new(txn_id, store, local)
}

fn row(id: i64, u: i64) -> stoolap::core::Row {
    stoolap::core::Row::from(vec![Value::Integer(id), Value::Integer(u)])
}

#[cfg(feature = "test-failpoints")]
mod windows {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;
    use stoolap::test_failpoints::{
        after_side_files_compared, on_commit_waiting_for_index, on_ddl_guard_waiting,
        on_index_filled, on_index_sealed_fill, on_index_sealed_keys_read, FailpointGuard,
    };

    enum Commit {
        Waiting,
        Done(Result<(), Error>),
    }

    type Slot<T> = std::rc::Rc<std::cell::Cell<Option<T>>>;

    /// Runs `work` in another thread from inside the index build's window
    /// `arm` opens, until it ends or reaches the wait `waits` reports;
    /// the build's result, whether the work waited, and the work's result
    /// once the build is over
    fn in_window(
        arm: fn(Box<dyn FnOnce()>),
        waits: fn(Box<dyn FnOnce()>),
        work: impl FnOnce() -> Result<(), Error> + Send + 'static,
        build: impl FnOnce() -> Result<(), Error>,
    ) -> (Result<(), Error>, bool, Result<(), Error>) {
        let slot: Slot<(bool, mpsc::Receiver<Commit>)> = Default::default();
        let first = std::rc::Rc::clone(&slot);
        arm(Box::new(move || {
            let (sent, commit) = mpsc::channel();
            std::thread::spawn(move || {
                let waiting = sent.clone();
                waits(Box::new(move || {
                    let _ = waiting.send(Commit::Waiting);
                }));
                let _ = sent.send(Commit::Done(work()));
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

    /// Commits `write` in another session from inside the window `arm`
    /// opens; see [`in_window`]
    fn commit_in_window(
        db: &Database,
        arm: fn(Box<dyn FnOnce()>),
        write: &'static str,
        build: impl FnOnce() -> Result<(), Error>,
    ) -> (Result<(), Error>, bool, Result<(), Error>) {
        let writer = db.clone();
        let work = move || writer.execute(write, ()).map(drop);
        in_window(arm, commit_waits, work, build)
    }

    fn commit_waits(hook: Box<dyn FnOnce()>) {
        on_commit_waiting_for_index(hook);
    }

    fn ddl_waits(hook: Box<dyn FnOnce()>) {
        on_ddl_guard_waiting(hook);
    }

    #[cfg(not(feature = "test-filedb"))]
    fn build_waits(hook: Box<dyn FnOnce()>) {
        stoolap::test_failpoints::on_index_build_waiting(hook);
    }

    fn filled(hook: Box<dyn FnOnce()>) {
        on_index_filled(hook);
    }

    fn sealed_keys_read(hook: Box<dyn FnOnce()>) {
        on_index_sealed_keys_read(hook);
    }

    fn sealed_fill(hook: Box<dyn FnOnce()>) {
        on_index_sealed_fill(hook);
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

    /// A raw publication of the building transaction that begins once the
    /// build looked for one is refused, publishing nothing, and publishes
    /// once the index stands: from the store the build reads, which it
    /// holds as it is refused, or from another
    #[test]
    fn a_raw_publication_reaching_a_table_while_its_transaction_fills_an_index_is_refused() {
        for same_store in [true, false] {
            let _guard = FailpointGuard::new();
            let name = format!("raw_window_{same_store}");
            let db = table(Kind::Memory, std::path::Path::new(""), &name);
            let mut txn = db.engine().begin_transaction().unwrap();
            let mut raw = raw_handle(&db, txn.id());
            raw.insert(row(2, 9)).unwrap();
            let store = std::sync::Arc::clone(raw.txn_versions().unwrap());
            // Refused as it begins, it takes no place to keep until the end:
            // counted on the thread that publishes
            let taken = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(usize::MAX));
            let places = std::sync::Arc::clone(&taken);
            let publish = move || {
                let before = stoolap::test_failpoints::publication_places_taken();
                let published = store.write_store().commit();
                let after = stoolap::test_failpoints::publication_places_taken();
                places.store(after - before, std::sync::atomic::Ordering::SeqCst);
                published
            };
            let build = || match same_store {
                true => raw.create_index("ix", &["u"], true),
                false => (txn.get_table("q").unwrap()).create_index("ix", &["u"], false),
            };
            let (built, waited, published) = in_window(filled, commit_waits, publish, build);
            built.unwrap();
            assert!(!waited, "{same_store}");
            assert!(
                matches!(published, Err(Error::WriteConflict { .. })),
                "{same_store}: {published:?}"
            );
            let taken = taken.load(std::sync::atomic::Ordering::SeqCst);
            assert_eq!(taken, 0, "{same_store}");
            (raw.txn_versions().unwrap().write_store().commit()).unwrap();
            drop(raw);
            txn.commit().unwrap();
            assert_eq!(indexed(&db, 9), vec![2], "{same_store}");
        }
    }

    /// A raw publication of a transaction that ended gets that error while
    /// an index is built on the table, not a conflict to try again
    #[test]
    fn a_raw_publication_of_an_ended_transaction_while_an_index_is_filled_is_told_so() {
        let _guard = FailpointGuard::new();
        let db = table(Kind::Memory, std::path::Path::new(""), "raw_ended");
        let mut txn = db.engine().begin_transaction().unwrap();
        let mut raw = raw_handle(&db, txn.id());
        raw.insert(row(2, 9)).unwrap();
        txn.rollback().unwrap();
        let store = std::sync::Arc::clone(raw.txn_versions().unwrap());
        let publish = move || store.write_store().commit();
        let (built, _, published) = in_window(filled, commit_waits, publish, || {
            db.execute("CREATE INDEX ix ON q(u)", ()).map(drop)
        });
        built.unwrap();
        assert!(
            matches!(published, Err(Error::TransactionEnded)),
            "{published:?}"
        );
    }

    /// A raw publication refused during a build leaves its transaction as
    /// it was: rolled back, it is forgotten, as one that published nothing
    #[test]
    fn a_raw_publication_refused_during_a_build_leaves_no_record_of_its_transaction() {
        let _guard = FailpointGuard::new();
        let db = table(
            Kind::Memory,
            std::path::Path::new(""),
            "raw_refused_forgotten",
        );
        let mut txn = db.engine().begin_transaction().unwrap();
        let mut raw = raw_handle(&db, txn.id());
        raw.insert(row(2, 9)).unwrap();
        let store = std::sync::Arc::clone(raw.txn_versions().unwrap());
        let publish = move || store.write_store().commit();
        let (built, _, published) = in_window(filled, commit_waits, publish, || {
            db.execute("CREATE INDEX ix ON q(u)", ()).map(drop)
        });
        built.unwrap();
        assert!(
            matches!(published, Err(Error::WriteConflict { .. })),
            "{published:?}"
        );
        drop(raw);
        let kept = stoolap::test_failpoints::forgotten_transactions_kept();
        txn.rollback().unwrap();
        assert_eq!(
            stoolap::test_failpoints::forgotten_transactions_kept(),
            kept
        );
    }

    /// A rollback taking back a row deleted before its commit refuses an
    /// index until its undo is done: one filled before would miss the row
    #[test]
    fn a_rollback_taking_back_an_early_publication_refuses_an_index_until_undone() {
        let _guard = FailpointGuard::new();
        let db = table(Kind::Memory, std::path::Path::new(""), "undoing_early");
        let mut txn = db.engine().begin_transaction().unwrap();
        let mut raw = raw_handle(&db, txn.id());
        raw.delete_by_row_ids(&[1]).unwrap();
        (raw.txn_versions().unwrap().write_store().commit()).unwrap();
        drop(raw);
        let built: Slot<Result<(), Error>> = Default::default();
        let result = std::rc::Rc::clone(&built);
        let builder = db.clone();
        let txn_id = txn.id();
        stoolap::test_failpoints::before_parked_undo(move || {
            // Ending the transaction again leaves the rollback's mark
            builder.engine().registry().abort_transaction(txn_id);
            let created = builder.execute("CREATE UNIQUE INDEX uq ON q(u)", ());
            result.set(Some(created.map(drop)));
        });
        txn.rollback().unwrap();
        let built = built.take().expect("the rollback undid a publication");
        assert!(
            matches!(built, Err(Error::WriteConflict { .. })),
            "{built:?}"
        );
        db.execute("CREATE UNIQUE INDEX uq ON q(u)", ()).unwrap();
        assert_eq!(indexed(&db, 7), [1]);
        let again = db.execute("INSERT INTO q VALUES (5, 7)", ());
        assert!(is_unique_error(&again), "{again:?}");
    }

    /// A sealed row another transaction deleted before its commit keeps
    /// its key in a unique index's judgement: that transaction rolling back
    /// after the sealed keys are read brings the row back
    #[test]
    fn a_sealed_row_an_early_publication_hides_still_refuses_a_unique_index() {
        let _guard = FailpointGuard::new();
        let dir = tempfile::tempdir().unwrap();
        let db = table(Kind::Sealed, dir.path(), "early_sealed");
        db.execute("INSERT INTO q VALUES (2, 7)", ()).unwrap();
        let mut txn = db.engine().begin_transaction().unwrap();
        let mut raw = raw_handle(&db, txn.id());
        raw.delete_by_row_ids(&[1]).unwrap();
        (raw.txn_versions().unwrap().write_store().commit()).unwrap();
        drop(raw);
        on_index_sealed_keys_read(move || txn.rollback().unwrap());
        let built = build_unique(&db, Build::Handle);
        assert!(is_unique_error(&built), "{built:?}");
        assert_eq!(count(&db, 7), 2);
    }

    /// A committed transaction's publication to one table refuses no index
    /// on it while the transaction still parks one to another table
    #[test]
    fn a_committed_early_publication_refuses_no_index_while_another_table_parks() {
        let _guard = FailpointGuard::new();
        let db = table(Kind::Memory, std::path::Path::new(""), "committed_early");
        db.execute("CREATE TABLE b (id INTEGER PRIMARY KEY, u INTEGER)", ())
            .unwrap();
        let mut txn = db.engine().begin_transaction().unwrap();
        let mut raw = raw_handle(&db, txn.id());
        raw.insert(row(2, 9)).unwrap();
        (raw.txn_versions().unwrap().write_store().commit()).unwrap();
        drop(raw);
        let mut other = {
            use stoolap::storage::mvcc::version_store::TransactionVersionStore;
            let store = db.engine().get_version_store("b").unwrap();
            let local = TransactionVersionStore::new(std::sync::Arc::clone(&store), txn.id());
            stoolap::storage::mvcc::MVCCTable::new(txn.id(), store, local)
        };
        let built: Slot<Result<(), Error>> = Default::default();
        let result = std::rc::Rc::clone(&built);
        let builder = db.clone();
        stoolap::test_failpoints::after_raw_publication_made(move || {
            txn.commit().unwrap();
            let created = builder.execute("CREATE INDEX ix ON q(u)", ());
            result.set(Some(created.map(drop)));
        });
        other.insert(row(1, 1)).unwrap();
        let _ = other.txn_versions().unwrap().write_store().commit();
        let built = built.take().expect("the publication was made");
        assert!(built.is_ok(), "{built:?}");
        assert_eq!(indexed(&db, 9), [2]);
    }

    /// A raw publication to one table, still parking, refuses no index
    /// its transaction builds on another
    #[test]
    fn a_raw_publication_to_one_table_refuses_no_index_on_another() {
        let _guard = FailpointGuard::new();
        let db = table(Kind::Memory, std::path::Path::new(""), "raw_two_tables");
        db.execute("CREATE TABLE b (id INTEGER PRIMARY KEY, u INTEGER)", ())
            .unwrap();
        let txn = db.engine().begin_transaction().unwrap();
        let other = {
            use stoolap::storage::mvcc::version_store::TransactionVersionStore;
            let store = db.engine().get_version_store("b").unwrap();
            let local = TransactionVersionStore::new(std::sync::Arc::clone(&store), txn.id());
            stoolap::storage::mvcc::MVCCTable::new(txn.id(), store, local)
        };
        let built: Slot<Result<(), Error>> = Default::default();
        let result = std::rc::Rc::clone(&built);
        stoolap::test_failpoints::after_raw_publication_made(move || {
            result.set(Some(other.create_index("bx", &["u"], false)));
        });
        let mut raw = raw_handle(&db, txn.id());
        raw.insert(row(2, 9)).unwrap();
        (raw.txn_versions().unwrap().write_store().commit()).unwrap();
        let built = built.take().expect("the publication was made");
        assert!(built.is_ok(), "{built:?}");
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
        let seal = move || {
            beside.execute("INSERT INTO q VALUES (2, 7)", ())?;
            beside.execute("PRAGMA CHECKPOINT", ()).map(drop)
        };
        let (created, waited, sealed) = in_window(sealed_keys_read, ddl_waits, seal, || {
            build_unique(&db, Build::Handle)
        });
        sealed.unwrap();
        assert!(waited);
        assert!(is_unique_error(&created), "{created:?}");
        assert_eq!(count(&db, 7), 2);
    }

    /// A volume load publishing after the sealed keys were read would add
    /// rows neither pass sees: it waits for the build, and then finds the
    /// unique index standing
    #[test]
    fn a_volume_load_while_a_unique_index_reads_the_volumes_waits_for_the_index() {
        let _guard = FailpointGuard::new();
        let dir = tempfile::tempdir().unwrap();
        let db = table(Kind::Sealed, dir.path(), "copy");
        let csv = dir.path().join("rows.csv");
        // Enough rows past the volume's ids to go to a volume of their own,
        // one of them holding the sealed row's key
        let mut text = String::from("id,u\n10,7\n");
        for id in 11..=65_546 {
            text.push_str(&format!("{id},{}\n", id + 100));
        }
        std::fs::write(&csv, text).unwrap();
        let beside = db.clone();
        let copy = move || {
            let sql = format!("COPY q FROM '{}'", csv.display());
            beside.execute(&sql, ()).map(drop)
        };
        let (created, waited, copied) = in_window(sealed_keys_read, ddl_waits, copy, || {
            build_unique(&db, Build::Handle)
        });
        created.unwrap();
        assert!(waited);
        assert!(is_unique_error(&copied), "{copied:?}");
        assert_eq!(count(&db, 7), 1);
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

    // A file table's builds meet first at the DDL guard, which the seal
    // and setter tests cover; this one needs both builds at the build flag
    #[cfg(not(feature = "test-filedb"))]
    #[test]
    fn a_second_index_of_the_same_name_made_while_the_first_is_filled_is_refused() {
        let _guard = FailpointGuard::new();
        let db = table(Kind::Memory, std::path::Path::new(""), "same_name");
        let beside = db.clone();
        let second = move || {
            let txn = beside.engine().begin_transaction().unwrap();
            let table = txn.get_table("q").unwrap();
            table.create_index("ix", &["id"], false)
        };
        let (first, waited, second) = in_window(filled, build_waits, second, || {
            let txn = db.engine().begin_transaction().unwrap();
            let table = txn.get_table("q").unwrap();
            table.create_index("ix", &["u"], false)
        });
        first.unwrap();
        assert!(waited);
        assert!(
            matches!(second, Err(Error::IndexAlreadyExists(_))),
            "{second:?}"
        );
        assert_eq!(indexed(&db, 7), vec![1]);
    }

    #[test]
    fn a_commit_reaching_a_table_while_an_hnsw_index_with_options_is_filled_is_found_by_it() {
        // On sealed rows, also while the sealed vectors are added
        for (kind, arm) in [
            (Kind::Memory, filled as fn(Box<dyn FnOnce()>)),
            (Kind::Sealed, filled),
            (Kind::Sealed, sealed_fill),
        ] {
            let _guard = FailpointGuard::new();
            let dir = tempfile::tempdir().unwrap();
            let db = vectors(kind, dir.path(), "hnsw_window");
            let build = || {
                let sql = "CREATE INDEX hx ON h(v) USING HNSW WITH (m = 16)";
                db.execute(sql, ()).map(drop)
            };
            let (built, waited, committed) = commit_in_window(&db, arm, MOVE_NEAREST, build);
            built.unwrap();
            committed.unwrap();
            assert!(waited, "{kind:?}");
            assert_eq!(nearest(&db), 4, "{kind:?}");
        }
    }

    thread_local! {
        static IN_SETTER: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
            const { std::cell::RefCell::new(None) };
    }

    /// Runs the armed callback once, then answers its argument
    #[derive(Default)]
    struct InSetter;

    impl stoolap::functions::ScalarFunction for InSetter {
        fn name(&self) -> &str {
            "INDEX_BUILD_IN_SETTER"
        }
        fn info(&self) -> stoolap::functions::FunctionInfo {
            use stoolap::functions::{
                FunctionDataType, FunctionInfo, FunctionSignature, FunctionType,
            };
            FunctionInfo::new(
                "INDEX_BUILD_IN_SETTER",
                FunctionType::Scalar,
                "runs the armed callback once",
                FunctionSignature::new(FunctionDataType::Any, vec![FunctionDataType::Any], 1, 1),
            )
            .non_deterministic()
        }
        fn evaluate(&self, args: &[Value]) -> stoolap::core::Result<Value> {
            if let Some(run) = IN_SETTER.with(|slot| slot.borrow_mut().take()) {
                run();
            }
            Ok(args[0].clone())
        }
        fn clone_box(&self) -> Box<dyn stoolap::functions::ScalarFunction> {
            Box::new(InSetter)
        }
    }

    /// What a setter runs once a seal holds the DDL guard
    type Step = Box<dyn FnOnce() -> Result<(), Error>>;

    /// A change a setter makes to the schema: what it does before the seal
    /// begins, and the step it runs once the seal holds the DDL guard
    type Ddl = fn(&Database) -> Step;

    fn handle_index(db: &Database) -> Step {
        let db = db.clone();
        Box::new(move || {
            let txn = db.engine().begin_transaction().unwrap();
            let table = txn.get_table("q").unwrap();
            table.create_index("ix", &["u"], false)
        })
    }

    fn sql_index(db: &Database) -> Step {
        let db = db.clone();
        Box::new(move || db.execute("CREATE INDEX ix ON q(u)", ()).map(drop))
    }

    fn sql_table(db: &Database) -> Step {
        let db = db.clone();
        Box::new(move || {
            db.execute("CREATE TABLE z (id INTEGER PRIMARY KEY)", ())
                .map(drop)
        })
    }

    /// A storage transaction that created a table before the seal began
    /// rolls back: the undo takes the DDL guard, and cannot refuse
    fn rolled_back_table(db: &Database) -> Step {
        let mut txn = db.engine().begin_transaction().unwrap();
        let schema = stoolap::core::SchemaBuilder::new("z")
            .column("id", stoolap::core::DataType::Integer, false, true)
            .build();
        txn.create_table("z", schema).unwrap();
        Box::new(move || txn.rollback())
    }

    /// A view over a sealed row by its key: its body is read, taking the
    /// fence for reading again, before the DDL guard
    fn sql_view(db: &Database) -> Step {
        let db = db.clone();
        Box::new(move || {
            db.execute("CREATE VIEW v AS SELECT u FROM q WHERE id = 1", ())
                .map(drop)
        })
    }

    /// An `UPDATE` setter holds its table's seal fence for reading; a seal
    /// holding the DDL guard waits for it. A schema change the setter makes
    /// waits for that guard: the seal gives the table up, its rows staying
    /// hot, and the change goes on. An index built through a table handle
    /// may instead give up its own bounded wait for the guard first
    #[test]
    fn a_schema_change_by_a_setter_while_a_seal_waits_for_it_is_not_left_waiting() {
        let _guard = FailpointGuard::new();
        stoolap::functions::registry::global_registry()
            .register_scalar::<InSetter>()
            .unwrap();
        let ddls: [(&str, Ddl); 5] = [
            ("handle index", handle_index),
            ("CREATE INDEX", sql_index),
            ("CREATE TABLE", sql_table),
            ("rolled back table", rolled_back_table),
            ("CREATE VIEW", sql_view),
        ];
        for (what, ddl) in ddls {
            let (updated, changed, sealed, rows) = in_setter_during_seal(ddl)
                .unwrap_or_else(|_| panic!("{what}: still waiting after 20 s"));
            assert_eq!((updated, sealed, rows), (Some(1), true, 3), "{what}");
            match what {
                "handle index" => assert!(
                    matches!(changed, Ok(()) | Err(Error::WriteConflict { .. })),
                    "{what}: {changed:?}"
                ),
                _ => assert!(changed.is_ok(), "{what}: {changed:?}"),
            }
        }
    }

    /// Runs `ddl` from an `UPDATE` setter once a seal holds the DDL guard:
    /// the rows updated, what `ddl` returned, whether the seal finished,
    /// and the rows `q` holds after; Err when they did not end within 20 s
    #[allow(clippy::type_complexity)]
    fn in_setter_during_seal(
        ddl: Ddl,
    ) -> Result<(Option<i64>, Result<(), Error>, bool, i64), mpsc::RecvTimeoutError> {
        let (done, finished) = mpsc::channel();
        std::thread::spawn(move || {
            let dir = tempfile::tempdir().unwrap();
            let db = table(Kind::Sealed, dir.path(), "setter");
            db.execute("INSERT INTO q VALUES (4, 9)", ()).unwrap();
            let beside = db.clone();
            let created = std::rc::Rc::new(std::cell::Cell::new(None));
            let slot = std::rc::Rc::clone(&created);
            let sealing = std::rc::Rc::new(std::cell::Cell::new(None));
            let started = std::rc::Rc::clone(&sealing);
            IN_SETTER.with(|setter| {
                *setter.borrow_mut() = Some(Box::new(move || {
                    let step = ddl(&beside);
                    let (held, holding) = mpsc::channel();
                    let sealer = beside.clone();
                    started.set(Some(std::thread::spawn(move || {
                        after_side_files_compared(move || {
                            let _ = held.send(());
                        });
                        sealer.execute("PRAGMA CHECKPOINT", ()).map(drop)
                    })));
                    // The seal holds the DDL guard and goes on to the fence
                    holding.recv_timeout(Duration::from_secs(10)).unwrap();
                    slot.set(Some(step()));
                }))
            });
            let updated = db.execute("UPDATE q SET u = INDEX_BUILD_IN_SETTER(u) WHERE id = 4", ());
            let sealed = sealing.take().unwrap().join().unwrap();
            let changed = created.take().expect("the setter ran");
            let rows = db.query_one("SELECT COUNT(*) FROM q", ()).unwrap();
            drop(db);
            drop(dir);
            let _ = done.send((updated.ok(), changed, sealed.is_ok(), rows));
        });
        finished.recv_timeout(Duration::from_secs(20))
    }

    /// A checkpoint an `UPDATE` setter runs seals the setter's table, whose
    /// fence the setter's own thread holds for reading: the seal gives the
    /// table up instead of waiting for its own thread
    #[test]
    fn a_checkpoint_a_setter_runs_does_not_wait_for_its_own_statement() {
        let _guard = FailpointGuard::new();
        stoolap::functions::registry::global_registry()
            .register_scalar::<InSetter>()
            .unwrap();
        // The row updated hot in a table with no volume yet, and hot beside
        // sealed rows
        for kind in [Kind::Hot, Kind::Sealed] {
            let (done, finished) = mpsc::channel();
            std::thread::spawn(move || {
                let dir = tempfile::tempdir().unwrap();
                let db = table(kind, dir.path(), "setter_checkpoint");
                db.execute("INSERT INTO q VALUES (4, 9)", ()).unwrap();
                let beside = db.clone();
                let checkpoint = std::rc::Rc::new(std::cell::Cell::new(None));
                let slot = std::rc::Rc::clone(&checkpoint);
                IN_SETTER.with(|setter| {
                    *setter.borrow_mut() = Some(Box::new(move || {
                        slot.set(Some(beside.execute("PRAGMA CHECKPOINT", ()).is_ok()));
                    }))
                });
                let updated =
                    db.execute("UPDATE q SET u = INDEX_BUILD_IN_SETTER(u) WHERE id = 4", ());
                let after = db.execute("PRAGMA CHECKPOINT", ()).is_ok();
                let rows: i64 = db.query_one("SELECT COUNT(*) FROM q", ()).unwrap();
                IN_SETTER.with(|slot| drop(slot.borrow_mut().take()));
                drop(db);
                drop(dir);
                let _ = done.send((updated.ok(), checkpoint.take(), after, rows));
            });
            let finished = finished.recv_timeout(Duration::from_secs(20));
            assert_eq!(finished, Ok((Some(1), Some(true), true, 3)), "{kind:?}");
        }
    }

    /// Counts into `built` every seal on this thread that builds volumes
    fn count_seals(built: std::rc::Rc<std::cell::Cell<usize>>) {
        stoolap::test_failpoints::after_seal_volumes_built(move || {
            built.set(built.get() + 1);
            count_seals(built);
        });
    }

    /// A background checkpoint whose seal of a table past its threshold gave
    /// up waiting for the fence leaves the table to the next cycle: its
    /// second pass, which seals the tables under their thresholds, does not
    /// build the table's volumes again
    #[test]
    fn a_seal_given_up_is_not_built_again_by_the_same_checkpoint() {
        let _guard = FailpointGuard::new();
        stoolap::functions::registry::global_registry()
            .register_scalar::<InSetter>()
            .unwrap();
        let (done, finished) = mpsc::channel();
        std::thread::spawn(move || {
            let dir = tempfile::tempdir().unwrap();
            let db = table(Kind::Sealed, dir.path(), "seal_given_up");
            // Past the threshold of a table with volumes
            db.execute(
                "INSERT INTO q SELECT value, value FROM generate_series(10, 10009)",
                (),
            )
            .unwrap();
            let engine = db.engine().clone();
            let outcome = std::rc::Rc::new(std::cell::Cell::new(None));
            let slot = std::rc::Rc::clone(&outcome);
            IN_SETTER.with(|setter| {
                *setter.borrow_mut() = Some(Box::new(move || {
                    let built = std::rc::Rc::new(std::cell::Cell::new(0));
                    count_seals(std::rc::Rc::clone(&built));
                    let checkpoint = engine.background_checkpoint_for_test().is_ok();
                    stoolap::test_failpoints::after_seal_volumes_built(|| {});
                    slot.set(Some((checkpoint, built.get())));
                }))
            });
            let updated = db.execute(
                "UPDATE q SET u = INDEX_BUILD_IN_SETTER(u) WHERE id = 10",
                (),
            );
            IN_SETTER.with(|slot| drop(slot.borrow_mut().take()));
            drop(db);
            drop(dir);
            let _ = done.send((updated.ok(), outcome.take()));
        });
        let finished = finished.recv_timeout(Duration::from_secs(30));
        assert_eq!(finished, Ok((Some(1), Some((true, 1)))));
    }
}
