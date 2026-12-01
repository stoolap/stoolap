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

//! A table's files belong to the table, not to its name: a rename or a name
//! taken again finds them after a crash, and a table whose files are gone
//! refuses the open instead of opening empty

use std::path::{Path, PathBuf};

use stoolap::Database;

fn dsn(dir: &Path) -> String {
    format!("file://{}?checkpoint_interval=3600", dir.display())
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

fn count(db: &Database, table: &str) -> i64 {
    db.query_one(&format!("SELECT COUNT(*) FROM {table}"), ())
        .unwrap_or_else(|e| panic!("count of {table}: {e}"))
}

/// The database files as they stand, as a crash would leave them
fn crash_image(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            crash_image(&entry.path(), &target);
        } else if entry.file_name() != "db.lock" {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

/// The one table directory under `volumes/`
fn only_table_dir(db_dir: &Path) -> PathBuf {
    let dirs: Vec<PathBuf> = std::fs::read_dir(db_dir.join("volumes"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|path| path.is_dir())
        .collect();
    assert_eq!(dirs.len(), 1, "table directories: {dirs:?}");
    dirs.into_iter().next().unwrap()
}

#[test]
fn a_name_a_rename_gave_away_and_a_new_table_took_keeps_both_tables_rows() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let image = dir.path().join("image");
    let db = Database::open(&dsn(&db_dir)).unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)",
        "INSERT INTO t VALUES (1, 1), (2, 2)",
        "PRAGMA CHECKPOINT",
        "ALTER TABLE t RENAME TO u",
        "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)",
        "INSERT INTO t SELECT value, value FROM generate_series(101, 150)",
    ] {
        db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
    let reader = db.clone();
    reader
        .execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
        .unwrap();
    assert_eq!(count(&reader, "t"), 50);
    db.execute("INSERT INTO u VALUES (3, 3)", ()).unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    crash_image(&db_dir, &image);
    reader.execute("ROLLBACK", ()).unwrap();
    drop(reader);
    db.close().unwrap();

    let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("the open failed: {e}"));
    assert_eq!(
        rows(&db, "SELECT id, n FROM u ORDER BY id"),
        vec![(1, 1), (2, 2), (3, 3)]
    );
    assert_eq!(
        rows(&db, "SELECT id, n FROM t ORDER BY id"),
        (101..=150).map(|v| (v, v)).collect::<Vec<_>>()
    );
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_rename_that_crashed_before_its_record_keeps_the_rows_across_two_opens() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let image = dir.path().join("image");
    let db = Database::open(&dsn(&db_dir)).unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)",
        "INSERT INTO t SELECT value, value FROM generate_series(1, 100)",
        "PRAGMA CHECKPOINT",
    ] {
        db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
    let (from, to) = (db_dir.clone(), image.clone());
    stoolap::test_failpoints::in_rename_after_the_move(move || crash_image(&from, &to));
    db.execute("ALTER TABLE t RENAME TO u", ()).unwrap();
    db.close().unwrap();
    assert!(image.exists(), "the rename took no crash image");

    let expected: Vec<(i64, i64)> = (1..=100).map(|v| (v, v)).collect();
    let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("the open failed: {e}"));
    assert_eq!(rows(&db, "SELECT id, n FROM t ORDER BY id"), expected);
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db.close().unwrap();

    let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("the reopen failed: {e}"));
    assert_eq!(rows(&db, "SELECT id, n FROM t ORDER BY id"), expected);
}

/// A table of 1001 rows, sealed and checkpointed, its log cut
fn sealed_table(db_dir: &Path) {
    let db = Database::open(&dsn(db_dir)).unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)",
        "INSERT INTO t SELECT value, value FROM generate_series(1, 1000)",
        "INSERT INTO t VALUES (1001, 1001)",
        "PRAGMA CHECKPOINT",
    ] {
        db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
    db.close().unwrap();
}

fn refused(db_dir: &Path) -> String {
    match Database::open(&dsn(db_dir)) {
        Ok(db) => panic!("the open succeeded with {} rows in t", count(&db, "t")),
        Err(e) => e.to_string(),
    }
}

#[test]
fn a_table_whose_manifest_is_gone_refuses_the_open() {
    let dir = tempfile::tempdir().unwrap();
    sealed_table(dir.path());
    let table_dir = only_table_dir(dir.path());
    std::fs::remove_file(table_dir.join("manifest.bin")).unwrap();

    let error = refused(dir.path());
    assert!(
        error.contains("'t'") && error.contains("manifest"),
        "the error names neither the table nor its manifest: {error}"
    );
    assert!(
        std::fs::read_dir(&table_dir).unwrap().count() > 0,
        "the refused open removed the table's volumes"
    );
}

#[test]
fn a_table_whose_directory_is_gone_refuses_the_open() {
    let dir = tempfile::tempdir().unwrap();
    sealed_table(dir.path());
    std::fs::remove_dir_all(only_table_dir(dir.path())).unwrap();

    let error = refused(dir.path());
    assert!(
        error.contains("'t'") && error.contains("manifest"),
        "the error names neither the table nor its manifest: {error}"
    );
}
