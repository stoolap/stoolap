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

//! DDL from another session while a compaction writes its outputs: the
//! compaction publishes only over the table, columns and inputs it read

#![cfg(feature = "test-failpoints")]

use std::cell::Cell;
use std::rc::Rc;

use stoolap::test_failpoints as fp;
use stoolap::Database;

fn opened(dir: &tempfile::TempDir) -> (Database, String) {
    let dsn = format!(
        "file://{}/db?checkpoint_interval=3600&compact_threshold=2",
        dir.path().display()
    );
    (Database::open(&dsn).unwrap(), dsn)
}

/// Two volumes of `t (id, v)`, rows 1 to 6, row 2 deleted
fn two_volumes(db: &Database) {
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)",
        "INSERT INTO t VALUES (1, 1), (2, 2), (3, 3)",
        "PRAGMA CHECKPOINT",
        "INSERT INTO t VALUES (4, 4), (5, 5), (6, 6)",
        "DELETE FROM t WHERE id = 2",
    ] {
        db.execute(sql, ()).unwrap();
    }
}

/// Runs a checkpoint whose compaction runs `ddl` from another session once
/// its outputs are built; whether the hook ran and the compaction published
fn checkpoint_with_ddl_at_outputs(db: &Database, ddl: &'static [&'static str]) -> (bool, bool) {
    let (other, ran, published) = (
        db.clone(),
        Rc::new(Cell::new(false)),
        Rc::new(Cell::new(false)),
    );
    let (r, p) = (Rc::clone(&ran), Rc::clone(&published));
    fp::after_compaction_outputs_built(move || {
        std::thread::spawn(move || {
            for sql in ddl {
                other.execute(sql, ()).unwrap();
            }
        })
        .join()
        .unwrap();
        r.set(true);
    });
    fp::after_compaction_published(move || p.set(true));
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    fp::after_compaction_outputs_built(|| {});
    fp::after_compaction_published(|| {});
    (ran.get(), published.get())
}

fn rows(db: &Database, sql: &str) -> Vec<String> {
    db.query(sql, ())
        .unwrap()
        .map(|row| {
            let row = row.unwrap();
            (0..row.len())
                .map(|i| row.get::<stoolap::Value>(i).unwrap().to_string())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect()
}

#[test]
fn a_truncate_while_the_outputs_are_written_leaves_the_table_empty() {
    let dir = tempfile::tempdir().unwrap();
    let (db, dsn) = opened(&dir);
    two_volumes(&db);
    let (ran, published) = checkpoint_with_ddl_at_outputs(&db, &["TRUNCATE TABLE t"]);
    assert_eq!(
        (ran, published),
        (true, false),
        "(outputs built, published)"
    );
    assert_eq!(rows(&db, "SELECT COUNT(*) FROM t"), ["0"], "rows came back");
    db.close().unwrap();
    let db = Database::open(&dsn).unwrap();
    assert_eq!(
        rows(&db, "SELECT COUNT(*) FROM t"),
        ["0"],
        "rows came back, reopened"
    );
}

#[test]
fn a_rename_and_a_new_table_of_the_name_take_none_of_the_outputs() {
    let dir = tempfile::tempdir().unwrap();
    let (db, dsn) = opened(&dir);
    two_volumes(&db);
    let (ran, published) = checkpoint_with_ddl_at_outputs(
        &db,
        &[
            "ALTER TABLE t RENAME TO u",
            "CREATE TABLE t (id INTEGER PRIMARY KEY, w TEXT DEFAULT 'new')",
        ],
    );
    assert_eq!(
        (ran, published),
        (true, false),
        "(outputs built, published)"
    );
    let expected = ["1 1", "3 3", "4 4", "5 5", "6 6"];
    assert_eq!(rows(&db, "SELECT id, v FROM u ORDER BY id"), expected);
    assert!(
        rows(&db, "SELECT * FROM t").is_empty(),
        "the new table holds rows"
    );
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    assert_eq!(rows(&db, "SELECT id, v FROM u ORDER BY id"), expected);
    db.close().unwrap();
    let db = Database::open(&dsn).unwrap();
    assert_eq!(
        rows(&db, "SELECT id, v FROM u ORDER BY id"),
        expected,
        "reopened"
    );
    assert!(
        rows(&db, "SELECT * FROM t").is_empty(),
        "the new table holds rows, reopened"
    );
}

#[test]
fn a_column_change_while_deleted_rows_are_removed_keeps_them_deleted() {
    let dir = tempfile::tempdir().unwrap();
    let (db, dsn) = opened(&dir);
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)",
        "INSERT INTO t VALUES (1, 1), (2, 2)",
        "PRAGMA CHECKPOINT",
        "INSERT INTO t VALUES (3, 3), (4, 4)",
        "PRAGMA CHECKPOINT",
        "DELETE FROM t",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let (other, ran) = (db.clone(), Rc::new(Cell::new(false)));
    let r = Rc::clone(&ran);
    fp::after_compaction_dedup(move |_| {
        std::thread::spawn(move || {
            other
                .execute("ALTER TABLE t MODIFY COLUMN v FLOAT", ())
                .unwrap()
        })
        .join()
        .unwrap();
        r.set(true);
    });
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    fp::after_compaction_dedup(|_| {});
    assert!(ran.get(), "no compaction decided its rows");
    assert_eq!(
        rows(&db, "SELECT COUNT(*) FROM t"),
        ["0"],
        "deleted rows came back"
    );
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    assert_eq!(
        rows(&db, "SELECT COUNT(*) FROM t"),
        ["0"],
        "deleted rows came back later"
    );
    db.close().unwrap();
    let db = Database::open(&dsn).unwrap();
    assert_eq!(
        rows(&db, "SELECT COUNT(*) FROM t"),
        ["0"],
        "deleted rows came back, reopened"
    );
}

#[test]
fn a_refused_publication_keeps_the_table_history() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!(
        "file://{}/db?checkpoint_interval=3600&compact_threshold=1000",
        dir.path().display()
    );
    let db = Database::open(&dsn).unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)",
        "CREATE TABLE o (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (1, 1), (2, 2), (3, 3)",
        "PRAGMA CHECKPOINT",
        "INSERT INTO t VALUES (4, 4), (5, 5), (6, 6)",
        "PRAGMA CHECKPOINT",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let before = {
        let mut tx = db.begin().unwrap();
        let id = tx.id();
        tx.execute("INSERT INTO o VALUES (1)", ()).unwrap();
        tx.commit().unwrap();
        id
    };
    db.execute("DELETE FROM t WHERE id = 5", ()).unwrap();
    let (ran, published) = checkpoint_with_ddl_at_outputs(&db, &["ALTER TABLE t RENAME TO u"]);
    assert_eq!(
        (ran, published),
        (true, false),
        "(outputs built, published)"
    );
    assert_eq!(
        rows(
            &db,
            &format!("SELECT COUNT(*) FROM u AS OF TRANSACTION {before}")
        ),
        ["6"],
        "the point before the delete"
    );
}

#[test]
fn a_column_added_or_added_again_maps_the_outputs_by_the_schema_at_publication() {
    let dir = tempfile::tempdir().unwrap();
    let (db, dsn) = opened(&dir);
    two_volumes(&db);
    let (ran, published) = checkpoint_with_ddl_at_outputs(
        &db,
        &[
            "ALTER TABLE t ADD COLUMN a TEXT DEFAULT 'a'",
            "ALTER TABLE t DROP COLUMN v",
            "ALTER TABLE t ADD COLUMN v TEXT DEFAULT 'again'",
        ],
    );
    assert_eq!((ran, published), (true, true), "(outputs built, published)");
    let expected = [
        "1 a again",
        "3 a again",
        "4 a again",
        "5 a again",
        "6 a again",
    ];
    assert_eq!(rows(&db, "SELECT id, a, v FROM t ORDER BY id"), expected);
    db.close().unwrap();
    let db = Database::open(&dsn).unwrap();
    assert_eq!(
        rows(&db, "SELECT id, a, v FROM t ORDER BY id"),
        expected,
        "reopened"
    );
}

#[test]
fn an_index_created_while_the_outputs_are_written_finds_their_rows() {
    let dir = tempfile::tempdir().unwrap();
    let (db, dsn) = opened(&dir);
    two_volumes(&db);
    let (ran, published) = checkpoint_with_ddl_at_outputs(&db, &["CREATE INDEX t_v ON t (v)"]);
    assert_eq!((ran, published), (true, true), "(outputs built, published)");
    assert_eq!(rows(&db, "SELECT id FROM t WHERE v = 4"), ["4"]);
    assert!(rows(&db, "SELECT id FROM t WHERE v = 2").is_empty());
    db.close().unwrap();
    let db = Database::open(&dsn).unwrap();
    assert_eq!(rows(&db, "SELECT id FROM t WHERE v = 4"), ["4"], "reopened");
}

#[test]
fn ddl_that_leaves_the_table_alone_does_not_stop_the_publication() {
    let dir = tempfile::tempdir().unwrap();
    let (db, _dsn) = opened(&dir);
    two_volumes(&db);
    let (ran, published) = checkpoint_with_ddl_at_outputs(
        &db,
        &[
            "CREATE TABLE other (id INTEGER PRIMARY KEY)",
            "CREATE VIEW tv AS SELECT id FROM t",
            "DROP VIEW tv",
            "ALTER TABLE other RENAME TO other2",
            "DROP TABLE other2",
        ],
    );
    assert_eq!((ran, published), (true, true), "(outputs built, published)");
    assert_eq!(rows(&db, "SELECT COUNT(*) FROM t"), ["5"]);
}
