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
    let narrow = || Row::from_values(vec![Value::Integer(5), Value::text("b")]);
    for inserted in [
        table.insert_discard(narrow()).map(drop),
        table.insert_batch(vec![narrow()]),
        table.insert_batch(Vec::new()),
    ] {
        assert!(
            matches!(inserted, Err(Error::SchemaChanged { .. })),
            "{inserted:?}"
        );
    }
    drop(table);
    txn.rollback().unwrap();
}

#[test]
fn a_batch_conflict_after_its_first_row_moves_no_counter() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?checkpoint_on_close=off",
        dir.path().display()
    ))
    .unwrap();
    db.execute(
        "CREATE TABLE s (id INTEGER PRIMARY KEY AUTO_INCREMENT, u TEXT UNIQUE)",
        (),
    )
    .unwrap();
    db.execute("INSERT INTO s VALUES (1, 'cold')", ()).unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db.execute("INSERT INTO s VALUES (2, 'hot')", ()).unwrap();
    let row = |id: i64, u: &str| Row::from_values(vec![Value::Integer(id), Value::text(u)]);
    let mut txn = db.engine().begin_transaction().unwrap();
    let inserted = txn
        .get_table("s")
        .unwrap()
        .insert_batch(vec![row(2, "new"), row(i64::MAX, "cold")]);
    assert!(inserted.is_err(), "{inserted:?}");
    txn.rollback().unwrap();
    db.execute("INSERT INTO s (u) VALUES ('next')", ()).unwrap();
    let id: i64 = db
        .query_one("SELECT id FROM s WHERE u = 'next'", ())
        .unwrap();
    assert_eq!(id, 3);
}

#[test]
fn a_batch_answers_its_first_rows_refusal_before_its_sealed_key() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let refused = Row::from_values(vec![
        Value::Integer(1),
        Value::null(DataType::Text),
        Value::text("b"),
    ]);
    let mut txn = db.engine().begin_transaction().unwrap();
    let inserted = txn
        .get_table("t")
        .unwrap()
        .insert_batch(vec![refused, row(9)]);
    assert!(
        matches!(&inserted, Err(Error::NotNullConstraint { column }) if column == "v"),
        "{inserted:?}"
    );
    txn.rollback().unwrap();
}

fn keyed(dir: &Path) -> Database {
    let db = Database::open(&format!("file://{}?checkpoint_on_close=off", dir.display())).unwrap();
    db.execute(
        "CREATE TABLE c (id INTEGER PRIMARY KEY AUTO_INCREMENT, u TEXT UNIQUE)",
        (),
    )
    .unwrap();
    db
}

fn ids_and_keys(db: &Database) -> Vec<(i64, String)> {
    let rows = db.query("SELECT id, u FROM c ORDER BY id", ()).unwrap();
    let mut out = Vec::new();
    for row in rows {
        let row = row.unwrap();
        out.push((row.get(0).unwrap(), row.get(1).unwrap()));
    }
    out
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_sealed_key_is_judged_after_the_id_is_taken() {
    let dir = tempfile::tempdir().unwrap();
    let db = keyed(dir.path());
    db.execute("INSERT INTO c VALUES (1, 'a')", ()).unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let other = db.clone();
    stoolap::test_failpoints::after_insert_cold_snapshot(move || {
        other.execute("DELETE FROM c WHERE id = 1", ()).unwrap();
        other.execute("INSERT INTO c (u) VALUES ('b')", ()).unwrap();
    });
    let upsert = db
        .execute(
            "INSERT INTO c (u) VALUES ('a') ON CONFLICT (u) DO NOTHING",
            (),
        )
        .unwrap();
    let expected: Vec<(i64, String)> = match upsert {
        0 => vec![(3, "b".into())],
        _ => vec![(2, "a".into()), (3, "b".into())],
    };
    assert_eq!(ids_and_keys(&db), expected, "the upsert changed {upsert}");
}

#[test]
fn an_empty_batch_leaves_a_truncate_free_to_lower_the_counter() {
    let dir = tempfile::tempdir().unwrap();
    let db = keyed(dir.path());
    db.execute("INSERT INTO c VALUES (7, 'a')", ()).unwrap();
    let mut txn = db.engine().begin_transaction().unwrap();
    txn.get_table("c")
        .unwrap()
        .insert_batch(Vec::new())
        .unwrap();
    db.execute("TRUNCATE TABLE c", ()).unwrap();
    db.execute("INSERT INTO c (u) VALUES ('b')", ()).unwrap();
    txn.rollback().unwrap();
    assert_eq!(ids_and_keys(&db), [(1, "b".to_string())]);
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_generated_key_sealed_after_its_admission_is_a_conflict() {
    let dir = tempfile::tempdir().unwrap();
    let db = keyed(dir.path());
    db.execute("INSERT INTO c VALUES (1, 'a')", ()).unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let other = db.clone();
    stoolap::test_failpoints::after_insert_cold_snapshot(move || {
        other.execute("INSERT INTO c VALUES (2, 'b')", ()).unwrap();
        other.execute("PRAGMA CHECKPOINT", ()).unwrap();
    });
    let inserted = db.execute("INSERT INTO c (u) VALUES ('x')", ());
    assert!(
        matches!(&inserted, Err(Error::PrimaryKeyConstraint { row_id: 2 })),
        "{inserted:?}"
    );
    assert_eq!(
        ids_and_keys(&db),
        [(1, "a".to_string()), (2, "b".to_string())]
    );
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_generated_key_with_a_null_unique_key_reads_no_volume() {
    let _guard = stoolap::test_failpoints::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = keyed(dir.path());
    db.execute("INSERT INTO c VALUES (1, 'a')", ()).unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let read = std::rc::Rc::new(std::cell::Cell::new(false));
    let seen = std::rc::Rc::clone(&read);
    stoolap::test_failpoints::after_insert_cold_snapshot(move || seen.set(true));
    db.execute("INSERT INTO c (u) VALUES (NULL)", ()).unwrap();
    assert!(!read.get(), "the insert took a cold snapshot");
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_unique_index_created_after_a_row_found_nothing_to_look_up_is_checked() {
    let _guard = stoolap::test_failpoints::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?checkpoint_on_close=off",
        dir.path().display()
    ))
    .unwrap();
    db.execute(
        "CREATE TABLE w (id INTEGER PRIMARY KEY AUTO_INCREMENT, a INTEGER UNIQUE, b INTEGER)",
        (),
    )
    .unwrap();
    db.execute("INSERT INTO w (a, b) VALUES (1, 7)", ())
        .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let other = db.clone();
    stoolap::test_failpoints::after_insert_row_classified(move || {
        other
            .execute("CREATE UNIQUE INDEX uq_b ON w (b)", ())
            .unwrap();
    });
    let inserted = db.execute("INSERT INTO w (a, b) VALUES (NULL, 7)", ());
    assert!(
        matches!(&inserted, Err(Error::UniqueConstraint { .. })),
        "{inserted:?}"
    );
    let sevens: i64 = db
        .query_one("SELECT COUNT(*) FROM w WHERE b = 7", ())
        .unwrap();
    assert_eq!(sevens, 1);
}
