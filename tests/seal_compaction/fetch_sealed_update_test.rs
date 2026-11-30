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

//! A fetch of rows by id answers one committed state of them while a commit
//! or a seal lands between its hot read and its volume read

#![cfg(feature = "test-failpoints")]

use std::path::Path;

use stoolap::core::Value;
use stoolap::storage::traits::Engine;
use stoolap::test_failpoints as fp;
use stoolap::Database;

fn hot(dir: &Path) -> Database {
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=3600",
        dir.display()
    ))
    .unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1, 10), (2, 20), (3, 30)", ())
        .unwrap();
    db
}

fn sealed(dir: &Path) -> Database {
    let db = hot(dir);
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db
}

/// Sealed, the engine's transactions snapshot isolated by default
fn sealed_snapshot_by_default(dir: &Path) -> Database {
    let db = sealed(dir);
    db.engine()
        .registry()
        .set_global_isolation_level(stoolap::IsolationLevel::SnapshotIsolation);
    db
}

/// The rows a fetch of `ids` returns while another session runs `across`
/// between its hot read and its volume read, as (id, v)
fn fetched_across(
    setup: fn(&Path) -> Database,
    across: &'static [&'static str],
    ids: &[i64],
) -> Vec<(i64, Value)> {
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = setup(dir.path());
    let engine = db.engine();
    let (_, token) = engine.get_version_store("t").unwrap().schema_and_token();
    let other = db.clone();
    let ran = std::rc::Rc::new(std::cell::Cell::new(false));
    let noted = std::rc::Rc::clone(&ran);
    fp::after_pk_hot_rows_fetched(move || {
        noted.set(true);
        for sql in across {
            other
                .execute(sql, ())
                .unwrap_or_else(|e| panic!("{sql}: {e}"));
        }
    });
    let rows = engine.fetch_rows_by_ids("t", ids, token).unwrap();
    assert!(ran.get(), "the fetch went on to the volumes");
    let mut rows: Vec<(i64, Value)> = rows
        .iter()
        .map(|(id, row)| (*id, row.get(1).unwrap().clone()))
        .collect();
    rows.sort_by_key(|(id, _)| *id);
    rows
}

#[test]
fn a_sealed_row_updated_across_the_fetch_is_found() {
    let rows = fetched_across(sealed, &["UPDATE t SET v = 21 WHERE id = 2"], &[2]);
    assert!(
        rows == [(2, Value::Integer(20))] || rows == [(2, Value::Integer(21))],
        "{rows:?}: row 2 before or after the update"
    );
}

#[test]
fn sealed_rows_one_updated_across_the_fetch_are_all_found() {
    let rows = fetched_across(sealed, &["UPDATE t SET v = 31 WHERE id = 3"], &[1, 3]);
    assert_eq!(rows.len(), 2, "{rows:?}: rows 1 and 3");
    assert_eq!(rows[0], (1, Value::Integer(10)));
    assert!(
        rows[1] == (3, Value::Integer(30)) || rows[1] == (3, Value::Integer(31)),
        "{rows:?}: row 3 before or after the update"
    );
}

#[test]
fn sealed_rows_one_updated_across_the_fetch_are_found_under_snapshot_isolation_by_default() {
    let rows = fetched_across(
        sealed_snapshot_by_default,
        &["UPDATE t SET v = 31 WHERE id = 3"],
        &[1, 3],
    );
    assert_eq!(rows.len(), 2, "{rows:?}: rows 1 and 3");
    assert_eq!(rows[0], (1, Value::Integer(10)));
    assert!(
        rows[1] == (3, Value::Integer(30)) || rows[1] == (3, Value::Integer(31)),
        "{rows:?}: row 3 before or after the update"
    );
}

#[test]
fn a_sealed_row_deleted_across_the_fetch_is_found_whole_or_not_at_all() {
    let rows = fetched_across(sealed, &["DELETE FROM t WHERE id = 2"], &[2]);
    assert!(
        rows.is_empty() || rows == [(2, Value::Integer(20))],
        "{rows:?}: row 2 before the delete or none"
    );
}

#[test]
fn a_commit_changing_two_sealed_rows_across_the_fetch_is_seen_whole_or_not_at_all() {
    let rows = fetched_across(
        sealed,
        &[
            "BEGIN",
            "DELETE FROM t WHERE id = 1",
            "UPDATE t SET v = 21 WHERE id = 2",
            "COMMIT",
        ],
        &[1, 2],
    );
    let before = [(1, Value::Integer(10)), (2, Value::Integer(20))];
    assert!(
        rows == before || rows == [(2, Value::Integer(21))],
        "{rows:?}: both rows before the commit, or row 2 after it"
    );
}

#[test]
fn a_hot_row_the_first_seal_moves_across_the_fetch_is_found() {
    let rows = fetched_across(hot, &["PRAGMA CHECKPOINT"], &[1, 999]);
    assert_eq!(
        rows,
        [(1, Value::Integer(10))],
        "row 1, before or after the seal"
    );
}

#[test]
fn a_commit_completing_inside_the_fallback_read_is_seen_whole_or_not_at_all() {
    use std::sync::mpsc;
    use std::time::Duration;

    const WATCHDOG: Duration = Duration::from_secs(60);
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=3600",
        dir.path().display()
    ))
    .unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1, 10)", ()).unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let (published_tx, published_rx) = mpsc::channel();
    let (finish_tx, finish_rx) = mpsc::channel::<()>();
    let (done_tx, done_rx) = mpsc::channel::<()>();
    let writer = db.clone();
    let commit = std::thread::spawn(move || {
        let mut tx = writer.begin().unwrap();
        tx.execute("DELETE FROM t WHERE id = 1", ()).unwrap();
        tx.execute("INSERT INTO t VALUES (2, 20)", ()).unwrap();
        fp::before_commit_visible(move || {
            published_tx.send(()).unwrap();
            finish_rx.recv_timeout(WATCHDOG).unwrap();
        });
        tx.commit().unwrap();
        done_tx.send(()).unwrap();
    });
    published_rx.recv_timeout(WATCHDOG).unwrap();
    // The fetch meets the commit published and not visible, reads through
    // a view, and the commit completes once the sealed ids are classified
    let completed = std::rc::Rc::new(std::cell::Cell::new(false));
    let noted = std::rc::Rc::clone(&completed);
    fp::after_row_ids_classified(move || {
        finish_tx.send(()).unwrap();
        done_rx.recv_timeout(WATCHDOG).unwrap();
        noted.set(true);
    });
    let engine = db.engine();
    let (_, token) = engine.get_version_store("t").unwrap().schema_and_token();
    let rows = engine.fetch_rows_by_ids("t", &[1, 2], token).unwrap();
    assert!(completed.get(), "the commit completed inside the read");
    commit.join().unwrap();
    let mut rows: Vec<(i64, Value)> = rows
        .iter()
        .map(|(id, row)| (*id, row.get(1).unwrap().clone()))
        .collect();
    rows.sort_by_key(|(id, _)| *id);
    assert!(
        rows == [(1, Value::Integer(10))] || rows == [(2, Value::Integer(20))],
        "{rows:?}: row 1 before the commit, or row 2 after it"
    );
}
