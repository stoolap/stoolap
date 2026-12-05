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

//! A unique index made on a table with sealed rows holds against the rows
//! written before it: committed hot rows refuse the index, and a
//! transaction's pending rows refuse its commit

use stoolap::core::Error;
use stoolap::Database;

/// `q(id, u)` with `(1, 7)` and `(3, 8)` sealed
fn sealed(dir: &std::path::Path) -> Database {
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=3600&checkpoint_on_close=off",
        dir.display()
    ))
    .unwrap();
    db.execute("CREATE TABLE q (id INTEGER PRIMARY KEY, u INTEGER)", ())
        .unwrap();
    db.execute("INSERT INTO q VALUES (1, 7), (3, 8)", ())
        .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db
}

fn sevens(db: &Database) -> i64 {
    db.query_one("SELECT COUNT(*) FROM q WHERE u = 7", ())
        .unwrap()
}

fn is_unique_error<T: std::fmt::Debug>(result: &Result<T, Error>) -> bool {
    matches!(result, Err(Error::UniqueConstraint { .. }))
}

#[test]
fn a_transaction_holding_a_sealed_value_cannot_commit_it_under_a_unique_index_made_since() {
    for write in [
        "INSERT INTO q VALUES (2, 7)",
        "UPDATE q SET u = 7 WHERE id = 3",
    ] {
        let dir = tempfile::tempdir().unwrap();
        let db = sealed(dir.path());
        let mut txn = db.begin().unwrap();
        txn.execute(write, ()).unwrap();
        db.execute("CREATE UNIQUE INDEX uq ON q(u)", ()).unwrap();
        let committed = txn.commit();
        assert!(is_unique_error(&committed), "{write}: {committed:?}");
        assert_eq!(sevens(&db), 1, "{write}");
    }
}

#[test]
fn a_hot_row_holding_a_sealed_value_refuses_a_unique_index() {
    for write in [
        "INSERT INTO q VALUES (2, 7)",
        "UPDATE q SET u = 7 WHERE id = 3",
    ] {
        let dir = tempfile::tempdir().unwrap();
        let db = sealed(dir.path());
        db.execute(write, ()).unwrap();
        let created = db.execute("CREATE UNIQUE INDEX uq ON q(u)", ());
        assert!(is_unique_error(&created), "{write}: {created:?}");
        // The refused index is gone: the same value is taken again, and the
        // index stands once the values differ
        db.execute("INSERT INTO q VALUES (4, 7)", ()).unwrap();
        db.execute("DELETE FROM q WHERE u = 7 AND id <> 1", ())
            .unwrap();
        db.execute("CREATE UNIQUE INDEX uq ON q(u)", ()).unwrap();
        let again = db.execute("INSERT INTO q VALUES (5, 7)", ());
        assert!(is_unique_error(&again), "{write}: {again:?}");
    }
}

#[test]
fn a_unique_btree_index_made_through_the_table_is_judged_the_same() {
    use stoolap::storage::traits::Engine;
    let dir = tempfile::tempdir().unwrap();
    let db = sealed(dir.path());
    db.execute("INSERT INTO q VALUES (2, 7)", ()).unwrap();
    let txn = db.engine().begin_transaction().unwrap();
    let table = txn.get_table("q").unwrap();
    let created = table.create_btree_index("u", true, None);
    assert!(is_unique_error(&created), "{created:?}");
    // The refused index is gone from the column
    assert!(table.get_index_on_column("u").is_none());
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
        "UNIQUE_INDEX_IN_SETTER"
    }
    fn info(&self) -> stoolap::functions::FunctionInfo {
        use stoolap::functions::{FunctionDataType, FunctionInfo, FunctionSignature, FunctionType};
        FunctionInfo::new(
            "UNIQUE_INDEX_IN_SETTER",
            FunctionType::Scalar,
            "runs the armed callback once",
            FunctionSignature::new(FunctionDataType::Any, vec![FunctionDataType::Any], 1, 1),
        )
        .non_deterministic()
    }
    fn evaluate(
        &self,
        args: &[stoolap::core::Value],
    ) -> stoolap::core::Result<stoolap::core::Value> {
        if let Some(run) = IN_SETTER.with(|slot| slot.borrow_mut().take()) {
            run();
        }
        Ok(args[0].clone())
    }
    fn clone_box(&self) -> Box<dyn stoolap::functions::ScalarFunction> {
        Box::new(InSetter)
    }
}

#[test]
fn a_unique_index_made_by_a_setter_of_the_same_table_is_refused_not_left_waiting_on_itself() {
    use std::time::Duration;
    stoolap::functions::registry::global_registry()
        .register_scalar::<InSetter>()
        .unwrap();
    let (done, finished) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let dir = tempfile::tempdir().unwrap();
        let db = sealed(dir.path());
        db.execute("INSERT INTO q VALUES (4, 9)", ()).unwrap();
        let beside = db.clone();
        let created = std::rc::Rc::new(std::cell::RefCell::new(None));
        let slot = std::rc::Rc::clone(&created);
        IN_SETTER.with(|setter| {
            *setter.borrow_mut() = Some(Box::new(move || {
                *slot.borrow_mut() = Some(beside.execute("CREATE UNIQUE INDEX uq ON q(u)", ()));
            }))
        });
        let updated = db.execute(
            "UPDATE q SET u = UNIQUE_INDEX_IN_SETTER(u) WHERE id = 4",
            (),
        );
        let created = created.borrow_mut().take();
        let refused = matches!(created, Some(Err(Error::WriteConflict { .. })));
        let _ = done.send((updated.ok(), refused));
    });
    // The setter holds the table's seal fence for reading, which the index
    // waits for until its deadline
    let finished = finished.recv_timeout(Duration::from_secs(10));
    assert_eq!(finished, Ok((Some(1), true)));
}

#[cfg(feature = "test-failpoints")]
mod windows {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;
    use stoolap::test_failpoints::{
        before_commit_marker, on_commit_fence, on_unique_index_judging, FailpointGuard,
    };

    /// What `answer` gives within half a second, with the channel for an
    /// answer that comes later. The answer is judged whenever it comes:
    /// one that waits for the index to stand is as right as one that does not
    type Early<T> = std::rc::Rc<std::cell::Cell<Option<(Option<T>, mpsc::Receiver<T>)>>>;

    fn early<T>(slot: &Early<T>, answer: mpsc::Receiver<T>) {
        let given = answer.recv_timeout(Duration::from_millis(500)).ok();
        slot.set(Some((given, answer)));
    }

    fn answer<T>(slot: &Early<T>) -> T {
        let (given, answer) = slot.take().expect("the index was judged");
        given.unwrap_or_else(|| answer.recv_timeout(Duration::from_secs(10)).unwrap())
    }

    #[test]
    fn a_commit_reaching_its_fence_while_the_index_is_built_is_judged_by_it() {
        let _guard = FailpointGuard::new();
        let dir = tempfile::tempdir().unwrap();
        let db = sealed(dir.path());
        let mut txn = db.begin().unwrap();
        txn.execute("INSERT INTO q VALUES (2, 7)", ()).unwrap();
        let (go, start) = mpsc::channel::<()>();
        let (at_fence, reached) = mpsc::channel();
        let (done, committed) = mpsc::channel();
        std::thread::spawn(move || {
            on_commit_fence(move || {
                let _ = at_fence.send(());
            });
            start.recv().unwrap();
            let _ = done.send(txn.commit());
        });
        let slot: Early<_> = Default::default();
        let judging = std::rc::Rc::clone(&slot);
        on_unique_index_judging(move || {
            go.send(()).unwrap();
            // The commit is about to take its fence
            reached.recv_timeout(Duration::from_secs(10)).unwrap();
            early(&judging, committed);
        });
        db.execute("CREATE UNIQUE INDEX uq ON q(u)", ()).unwrap();
        let committed = answer(&slot);
        assert!(is_unique_error(&committed), "{committed:?}");
        assert_eq!(sevens(&db), 1);
    }

    #[test]
    fn a_unique_index_waits_for_a_commit_published_and_not_yet_visible() {
        let _guard = FailpointGuard::new();
        let dir = tempfile::tempdir().unwrap();
        let db = sealed(dir.path());
        let mut txn = db.begin().unwrap();
        txn.execute("INSERT INTO q VALUES (2, 7)", ()).unwrap();
        let beside = db.clone();
        let slot: Early<_> = Default::default();
        let published = std::rc::Rc::clone(&slot);
        before_commit_marker(move || {
            let (done, created) = mpsc::channel();
            std::thread::spawn(move || {
                let _ = done.send(beside.execute("CREATE UNIQUE INDEX uq ON q(u)", ()));
            });
            early(&published, created);
        });
        txn.commit().unwrap();
        let created = answer(&slot);
        assert!(is_unique_error(&created), "{created:?}");
        assert_eq!(sevens(&db), 2);
    }

    #[test]
    fn a_read_while_a_unique_index_is_judged_finds_every_row() {
        let _guard = FailpointGuard::new();
        let dir = tempfile::tempdir().unwrap();
        let db = sealed(dir.path());
        db.execute("INSERT INTO q VALUES (2, 7)", ()).unwrap();
        // Prepared before the index stands, in another session
        let reader = db.clone();
        let select = reader.prepare("SELECT id FROM q WHERE u = $1").unwrap();
        let slot: Early<_> = Default::default();
        let judging = std::rc::Rc::clone(&slot);
        on_unique_index_judging(move || {
            let (done, ids) = mpsc::channel();
            std::thread::spawn(move || {
                let _session = reader;
                let mut ids: Vec<i64> = select
                    .query((7,))
                    .unwrap()
                    .map(|row| row.unwrap().get(0).unwrap())
                    .collect();
                ids.sort_unstable();
                let _ = done.send(ids);
            });
            early(&judging, ids);
        });
        let created = db.execute("CREATE UNIQUE INDEX uq ON q(u)", ());
        assert!(is_unique_error(&created), "{created:?}");
        assert_eq!(answer(&slot), vec![1, 2]);
    }
}
