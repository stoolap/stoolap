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

//! A fetch of rows by id finds a sealed row that an update committed while
//! the fetch went from the hot store to the volumes

#![cfg(feature = "test-failpoints")]

use std::path::Path;

use stoolap::core::Value;
use stoolap::storage::traits::Engine;
use stoolap::test_failpoints as fp;
use stoolap::Database;

fn sealed(dir: &Path) -> Database {
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=3600",
        dir.display()
    ))
    .unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1, 10), (2, 20), (3, 30)", ())
        .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db
}

/// The rows a fetch of `ids` returns while `statement` commits from another
/// session between its hot read and its volume read, as (id, v)
fn fetched_across(statement: &'static str, ids: &[i64]) -> Vec<(i64, Value)> {
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = sealed(dir.path());
    let engine = db.engine();
    let (_, token) = engine.get_version_store("t").unwrap().schema_and_token();
    let other = db.clone();
    let ran = std::rc::Rc::new(std::cell::Cell::new(false));
    let noted = std::rc::Rc::clone(&ran);
    fp::after_pk_hot_rows_fetched(move || {
        noted.set(true);
        other.execute(statement, ()).unwrap();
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
    let rows = fetched_across("UPDATE t SET v = 21 WHERE id = 2", &[2]);
    assert!(
        rows == [(2, Value::Integer(20))] || rows == [(2, Value::Integer(21))],
        "{rows:?}: row 2 before or after the update"
    );
}

#[test]
fn sealed_rows_one_updated_across_the_fetch_are_all_found() {
    let rows = fetched_across("UPDATE t SET v = 31 WHERE id = 3", &[1, 3]);
    assert_eq!(rows.len(), 2, "{rows:?}: rows 1 and 3");
    assert_eq!(rows[0], (1, Value::Integer(10)));
    assert!(
        rows[1] == (3, Value::Integer(30)) || rows[1] == (3, Value::Integer(31)),
        "{rows:?}: row 3 before or after the update"
    );
}

#[test]
fn a_sealed_row_deleted_across_the_fetch_is_found_whole_or_not_at_all() {
    let rows = fetched_across("DELETE FROM t WHERE id = 2", &[2]);
    assert!(
        rows.is_empty() || rows == [(2, Value::Integer(20))],
        "{rows:?}: row 2 before the delete or none"
    );
}
