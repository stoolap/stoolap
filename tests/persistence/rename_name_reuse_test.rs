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

//! A replayed rename finds each table's volumes under the name its
//! directory has, also when a table was created again under a name a rename
//! in the log gave away

use std::path::Path;

use stoolap::Database;

const TABLE: &str = "(id INTEGER PRIMARY KEY, n INTEGER)";

fn dsn(dir: &Path) -> String {
    format!("file://{}?checkpoint_interval=3600", dir.display())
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

fn sum(db: &Database, table: &str) -> (i64, i64) {
    let sql = format!("SELECT COUNT(*), COALESCE(SUM(n), 0) FROM {table}");
    let row = db.query(&sql, ()).unwrap().next().unwrap().unwrap();
    (row.get(0).unwrap(), row.get(1).unwrap())
}

/// Runs `statements`, then a checkpoint that seals every table but cannot
/// cut the log, as a reader holds one more row hot, then opens a crash image
fn reopened_after(statements: &[&str], hot_table: &str) -> (tempfile::TempDir, Database) {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let db = Database::open(&dsn(&db_dir)).unwrap();
    for sql in statements {
        db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
    let reader = db.clone();
    reader
        .execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
        .unwrap();
    let _ = sum(&reader, hot_table);
    db.execute(&format!("INSERT INTO {hot_table} VALUES (-9, 0)"), ())
        .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let image = dir.path().join("image");
    crash_image(&db_dir, &image);
    drop((db, reader));
    let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("the open failed: {e}"));
    (dir, db)
}

#[test]
fn a_table_created_again_under_a_renamed_name_keeps_both_after_a_crash() {
    let (_dir, db) = reopened_after(
        &[
            &format!("CREATE TABLE t {TABLE}"),
            "INSERT INTO t VALUES (1, 1), (2, 2)",
            "PRAGMA CHECKPOINT",
            "ALTER TABLE t RENAME TO u",
            &format!("CREATE TABLE t {TABLE}"),
            "INSERT INTO t SELECT value, value FROM generate_series(10, 59)",
        ],
        "u",
    );
    assert_eq!(sum(&db, "t"), (50, 1725));
    assert_eq!(sum(&db, "u"), (3, 3));
}

#[test]
fn a_name_two_renames_passed_keeps_every_table_apart_after_a_crash() {
    let (_dir, db) = reopened_after(
        &[
            &format!("CREATE TABLE t {TABLE}"),
            "INSERT INTO t VALUES (1, 1), (2, 2)",
            "PRAGMA CHECKPOINT",
            "ALTER TABLE t RENAME TO u",
            &format!("CREATE TABLE t {TABLE}"),
            "INSERT INTO t SELECT value, value FROM generate_series(10, 59)",
            "ALTER TABLE u RENAME TO v",
        ],
        "v",
    );
    assert_eq!(sum(&db, "t"), (50, 1725));
    assert_eq!(sum(&db, "v"), (3, 3));
    db.execute(&format!("CREATE TABLE u {TABLE}"), ()).unwrap();
    assert_eq!(sum(&db, "u"), (0, 0), "a new table read another's rows");
}

#[test]
fn a_table_renamed_and_renamed_back_keeps_its_rows_after_a_crash() {
    let (_dir, db) = reopened_after(
        &[
            &format!("CREATE TABLE t {TABLE}"),
            "INSERT INTO t VALUES (1, 1), (2, 2)",
            "PRAGMA CHECKPOINT",
            "ALTER TABLE t RENAME TO u",
            "INSERT INTO u VALUES (3, 3)",
            "ALTER TABLE u RENAME TO t",
        ],
        "t",
    );
    assert_eq!(sum(&db, "t"), (4, 6));
}
