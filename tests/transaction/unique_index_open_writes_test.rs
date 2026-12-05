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

#[cfg(feature = "test-failpoints")]
mod windows {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;
    use stoolap::test_failpoints::{after_commit_fence_decided, on_cold_recheck, FailpointGuard};

    /// Runs `CREATE UNIQUE INDEX uq ON q(u)` on another thread; its result
    /// comes on the channel
    fn create_beside(db: &Database) -> mpsc::Receiver<Result<(), Error>> {
        let db = db.clone();
        let (done, created) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = done.send(db.execute("CREATE UNIQUE INDEX uq ON q(u)", ()).map(drop));
        });
        created
    }

    #[test]
    fn a_unique_index_made_during_the_commits_recheck_round_is_judged_by_the_next_round() {
        let _guard = FailpointGuard::new();
        let dir = tempfile::tempdir().unwrap();
        let db = sealed(dir.path());
        let mut txn = db.begin().unwrap();
        txn.execute("INSERT INTO q VALUES (2, 7)", ()).unwrap();
        // A volume sealed since the insert sends the commit to its rounds
        db.execute("INSERT INTO q VALUES (5, 50)", ()).unwrap();
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        let beside = db.clone();
        on_cold_recheck(move || {
            let created = create_beside(&beside).recv_timeout(Duration::from_secs(10));
            assert!(matches!(created, Ok(Ok(()))), "{created:?}");
        });
        let committed = txn.commit();
        assert!(is_unique_error(&committed), "{committed:?}");
        assert_eq!(sevens(&db), 1);
    }

    #[test]
    fn a_unique_index_waits_for_a_commit_that_decided_before_it_stood() {
        let _guard = FailpointGuard::new();
        let dir = tempfile::tempdir().unwrap();
        let db = sealed(dir.path());
        let mut txn = db.begin().unwrap();
        txn.execute("INSERT INTO q VALUES (2, 7)", ()).unwrap();
        let beside = db.clone();
        let created = std::rc::Rc::new(std::cell::RefCell::new(None));
        let slot = std::rc::Rc::clone(&created);
        after_commit_fence_decided(move || {
            let receiver = create_beside(&beside);
            // Time for the index to stand and judge the rows, were it not
            // to wait for this commit
            std::thread::sleep(Duration::from_millis(300));
            *slot.borrow_mut() = Some(receiver);
        });
        txn.commit().unwrap();
        let receiver = created.borrow_mut().take().expect("the commit decided");
        let created = receiver.recv_timeout(Duration::from_secs(10));
        assert!(
            matches!(&created, Ok(result) if is_unique_error(result)),
            "{created:?}"
        );
        assert_eq!(sevens(&db), 2);
        let again = db.execute("INSERT INTO q VALUES (6, 7)", ());
        assert!(again.is_ok(), "the refused index stayed: {again:?}");
    }
}
