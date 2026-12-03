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

//! A key a volume holds is answered as a hot key is: the conflicting row is
//! admitted first, the rows after it are not, and a stale handle still
//! hears that its schema changed

use std::path::Path;

use stoolap::core::{DataType, Error, Row, Value};
use stoolap::storage::traits::Engine;
use stoolap::Database;

fn open(dir: &Path) -> Database {
    let db = Database::open(&format!("file://{}?checkpoint_on_close=off", dir.display())).unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY AUTO_INCREMENT, v TEXT NOT NULL, w TEXT)",
        (),
    )
    .unwrap();
    db.execute("INSERT INTO t (v, w) VALUES ('a', 'a')", ())
        .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db
}

fn row(id: i64) -> Row {
    Row::from_values(vec![Value::Integer(id), Value::text("b"), Value::text("b")])
}

#[test]
fn a_refused_batch_moves_no_counter_for_the_rows_after_its_refusal() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let mut txn = db.engine().begin_transaction().unwrap();
    let inserted = txn
        .get_table("t")
        .unwrap()
        .insert_batch(vec![row(1), row(i64::MAX)]);
    assert!(
        matches!(inserted, Err(Error::PrimaryKeyConstraint { row_id: 1 })),
        "{inserted:?}"
    );
    txn.rollback().unwrap();
    db.execute("INSERT INTO t (v) VALUES ('c')", ()).unwrap();
    let id: i64 = db.query_one("SELECT MAX(id) FROM t", ()).unwrap();
    assert_eq!(id, 2);
}

#[test]
fn a_batch_answers_its_first_conflict_before_a_later_row_is_judged() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let refused = Row::from_values(vec![
        Value::Integer(9),
        Value::null(DataType::Text),
        Value::text("b"),
    ]);
    let mut txn = db.engine().begin_transaction().unwrap();
    let inserted = txn
        .get_table("t")
        .unwrap()
        .insert_batch(vec![row(1), refused]);
    assert!(
        matches!(inserted, Err(Error::PrimaryKeyConstraint { row_id: 1 })),
        "{inserted:?}"
    );
    txn.rollback().unwrap();
}

#[test]
fn a_stale_handle_hears_its_schema_changed_before_its_row_is_judged() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let mut txn = db.engine().begin_transaction().unwrap();
    let mut table = txn.get_table("t").unwrap();
    db.execute("ALTER TABLE t DROP COLUMN w", ()).unwrap();
    let narrow = Row::from_values(vec![Value::Integer(5), Value::text("b")]);
    let inserted = table.insert_discard(narrow);
    assert!(
        matches!(inserted, Err(Error::SchemaChanged { .. })),
        "{inserted:?}"
    );
    drop(table);
    txn.rollback().unwrap();
}
