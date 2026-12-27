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

//! A history begins after every commit its rows came from: ALTER TABLE ADD
//! SYSTEM VERSIONING waits for the ones begun on the table, takes its time
//! only then, and changes nothing when it cannot wait them out

use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::time::Duration;

use stoolap::core::Value;
use stoolap::test_failpoints::{self as fp, FailpointGuard};
use stoolap::{Database, Error};

const WATCHDOG: Duration = Duration::from_secs(30);
const HOUR: i64 = 3_600_000_000_000;
const ADD: &str = "ALTER TABLE t ADD SYSTEM VERSIONING";

/// Row 1 sealed, row 2 hot
fn open(dir: &Path) -> Database {
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=3600",
        dir.display()
    ))
    .unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)",
        "INSERT INTO t VALUES (1, 10)",
        "PRAGMA CHECKPOINT",
        "INSERT INTO t VALUES (2, 20)",
    ] {
        db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
    db
}

fn rows(db: &Database, sql: &str) -> Vec<(i64, i64)> {
    db.query(sql, ())
        .unwrap_or_else(|e| panic!("{sql}: {e}"))
        .map(|row| {
            let row = row.unwrap();
            (row.get(0).unwrap(), row.get(1).unwrap())
        })
        .collect()
}

/// Arms the hook of one place a commit passes
type Arm = fn(Box<dyn FnOnce()>);

/// A commit of `write` in a thread of its own, held where `stop` arms its
/// hook until the sender sends
fn held_commit(
    db: &Database,
    write: &'static str,
    stop: Arm,
) -> (mpsc::Sender<()>, std::thread::JoinHandle<Result<(), Error>>) {
    let (held, reached) = mpsc::channel();
    let (go, going) = mpsc::channel::<()>();
    let db = db.clone();
    let commit = std::thread::spawn(move || {
        let mut tx = db.begin().unwrap();
        tx.execute(write, ()).unwrap();
        stop(Box::new(move || {
            held.send(()).unwrap();
            going.recv_timeout(WATCHDOG).unwrap();
        }));
        tx.commit()
    });
    reached.recv_timeout(WATCHDOG).unwrap();
    (go, commit)
}

/// The writes, one of them of a sealed row alone, whose commit publishes
/// nothing but the row's removal
const WRITES: [(&str, &[(i64, i64)]); 4] = [
    ("UPDATE t SET v = 11 WHERE id = 1", &[(1, 11), (2, 20)]),
    ("UPDATE t SET v = 21 WHERE id = 2", &[(1, 10), (2, 21)]),
    ("DELETE FROM t WHERE id = 1", &[(2, 20)]),
    ("INSERT INTO t VALUES (3, 30)", &[(1, 10), (2, 20), (3, 30)]),
];

const STOPS: [(&str, Arm); 2] = [
    ("before its marker", |hook| fp::before_commit_marker(hook)),
    ("before it is visible", |hook| {
        fp::before_commit_visible(hook)
    }),
];

/// The held commit completes an hour ahead of the clock the statement reads:
/// only a time taken after it is above its own
#[test]
fn a_commit_begun_on_the_table_ends_before_the_history_begins() {
    let _guard = FailpointGuard::new();
    for (write, expected) in WRITES {
        for (stop, arm) in STOPS {
            let what = format!("{write} held {stop}");
            let dir = tempfile::tempdir().unwrap();
            let db = open(dir.path());
            let (go, commit) = held_commit(&db, write, arm);
            fp::on_column_change_waiting(move || {
                fp::COMMIT_CLOCK_SHIFT.store(HOUR, Ordering::Release);
                go.send(()).unwrap();
            });
            fp::before_versioning_stamp(|| fp::COMMIT_CLOCK_SHIFT.store(0, Ordering::Release));
            db.execute(ADD, ())
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            commit.join().unwrap().unwrap();
            assert_eq!(rows(&db, "SELECT * FROM t ORDER BY id"), expected, "{what}");
            let above = "SELECT id, v FROM t WHERE valid_from > NOW() + INTERVAL '30 minutes' \
                         ORDER BY id";
            assert_eq!(rows(&db, above), expected, "{what}");
        }
    }
}

#[test]
fn a_commit_that_does_not_end_leaves_the_table_as_it_was() {
    let _guard = FailpointGuard::new();
    for (write, expected) in [WRITES[0], WRITES[2]] {
        let dir = tempfile::tempdir().unwrap();
        let db = open(dir.path());
        let (go, commit) = held_commit(&db, write, STOPS[0].1);
        let error = db.execute(ADD, ()).expect_err(write);
        assert!(
            matches!(error, Error::TableHasOpenTransactionRows { .. }),
            "{write}: {error}"
        );
        assert!(db.query("SELECT valid_from FROM t", ()).is_err(), "{write}");
        assert!(db.query("SELECT * FROM t_history", ()).is_err(), "{write}");
        go.send(()).unwrap();
        commit.join().unwrap().unwrap();
        assert_eq!(
            rows(&db, "SELECT * FROM t ORDER BY id"),
            expected,
            "{write}"
        );
        db.execute(ADD, ()).unwrap();
        assert!(db.query("SELECT * FROM t_history", ()).is_ok(), "{write}");
    }
}

/// Rows a transaction published before its commit, as a raw table handle
/// does, would begin after the history they are in: refused once they are
/// there, and from the moment the publication begins
#[test]
fn rows_published_before_their_commit_refuse_the_history() {
    use stoolap::storage::mvcc::version_store::TransactionVersionStore;
    use stoolap::storage::{Engine, Table};
    let _guard = FailpointGuard::new();
    for published in [true, false] {
        let db = Database::open(&format!("memory://versioning_early_{published}")).unwrap();
        db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)", ())
            .unwrap();
        let mut txn = db.engine().begin_transaction().unwrap();
        let store = db.engine().get_version_store("t").unwrap();
        let local = TransactionVersionStore::new(std::sync::Arc::clone(&store), txn.id());
        let mut raw = stoolap::storage::mvcc::MVCCTable::new(txn.id(), store, local);
        let row = vec![Value::Integer(1), Value::Integer(10)];
        raw.insert(stoolap::core::Row::from(row)).unwrap();
        let other = db.clone();
        let refused = move || {
            let added = std::thread::spawn(move || other.execute(ADD, ()));
            let added = added.join().unwrap();
            assert!(
                matches!(added, Err(Error::TableHasOpenTransactionRows { .. })),
                "published: {published}: {added:?}"
            );
        };
        let publish = || raw.txn_versions().unwrap().write_store().commit();
        let expected: &[(i64, i64)] = if published {
            publish().unwrap();
            refused();
            &[(1, 10)]
        } else {
            // The statement closed the table under it, refused or not
            fp::before_commit_index_capture(refused);
            let ended = publish();
            assert!(matches!(ended, Err(Error::SchemaChanged { .. })));
            &[]
        };
        drop(raw);
        txn.commit().unwrap();
        db.execute(ADD, ()).unwrap();
        let begun = "SELECT id, v FROM t WHERE valid_from IS NOT NULL";
        assert_eq!(rows(&db, begun), expected, "published: {published}");
    }
}
