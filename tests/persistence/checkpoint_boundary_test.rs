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

//! A checkpoint publishes its log boundary only after every manifest is
//! written, so a crash between them keeps the rows the checkpoint sealed

#![cfg(feature = "test-failpoints")]

use std::path::Path;

use stoolap::storage::volume::manifest::{table_dir_named, TableManifest};
use stoolap::Database;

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

fn count(db: &Database) -> i64 {
    db.query_one("SELECT COUNT(*) FROM t", ()).unwrap()
}

#[test]
fn a_crash_before_the_manifests_of_a_cutting_checkpoint_keeps_its_sealed_rows() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let image = dir.path().join("image");
    let db = Database::open(&dsn(&db_dir)).unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)", ())
        .unwrap();
    db.execute(
        "INSERT INTO t SELECT value, value FROM generate_series(1, 100)",
        (),
    )
    .unwrap();
    // A reader keeps a later row hot, so this checkpoint writes the manifest
    // without cutting the log, its log position left at 0
    let reader = db.clone();
    reader
        .execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
        .unwrap();
    assert_eq!(count(&reader), 100);
    db.execute("INSERT INTO t VALUES (1000, 1000)", ()).unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    reader.execute("COMMIT", ()).unwrap();
    db.execute(
        "INSERT INTO t SELECT value, value FROM generate_series(2001, 2100)",
        (),
    )
    .unwrap();
    let (from, to) = (db_dir.clone(), image.clone());
    stoolap::test_failpoints::after_checkpoint_managers_taken(move || crash_image(&from, &to));
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    drop((db, reader));
    let db = Database::open(&dsn(&image)).unwrap();
    assert_eq!(count(&db), 201);
}

#[test]
fn a_crash_between_two_tables_manifests_of_a_cutting_checkpoint_keeps_both_tables_rows() {
    let _guard = stoolap::test_failpoints::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let before = dir.path().join("before");
    let image = dir.path().join("image");
    let db = Database::open(&dsn(&db_dir)).unwrap();
    for table in ["a", "b"] {
        db.execute(
            &format!("CREATE TABLE {table} (id INTEGER PRIMARY KEY, n INTEGER)"),
            (),
        )
        .unwrap();
        db.execute(
            &format!("INSERT INTO {table} SELECT value, value FROM generate_series(1, 100)"),
            (),
        )
        .unwrap();
    }
    // A reader keeps a later row hot, so this checkpoint writes both
    // manifests without cutting the log, their log positions left at 0
    let reader = db.clone();
    reader
        .execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
        .unwrap();
    let _ = reader.query_one::<i64, _>("SELECT COUNT(*) FROM b", ());
    db.execute("INSERT INTO b VALUES (1000, 1000)", ()).unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    reader.execute("COMMIT", ()).unwrap();
    db.execute(
        "INSERT INTO b SELECT value, value FROM generate_series(2001, 2100)",
        (),
    )
    .unwrap();
    let (from, to) = (db_dir.clone(), before.clone());
    stoolap::test_failpoints::after_checkpoint_managers_taken(move || crash_image(&from, &to));
    let (from, to) = (db_dir.clone(), image.clone());
    stoolap::test_failpoints::after_checkpoint_manifests_persisted(move || crash_image(&from, &to));
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    drop((db, reader));
    // The crash came after a's manifest and before b's
    let b = table_dir_named(&before.join("volumes"), "b").unwrap();
    let b = b.file_name().unwrap();
    let manifest = |root: &Path| root.join("volumes").join(b).join("manifest.bin");
    std::fs::copy(manifest(&before), manifest(&image)).unwrap();
    let db = Database::open(&dsn(&image)).unwrap();
    let rows = |table: &str| -> i64 {
        db.query_one(&format!("SELECT COUNT(*) FROM {table}"), ())
            .unwrap()
    };
    assert_eq!((rows("a"), rows("b")), (100, 201));
}

#[test]
fn a_lost_checkpoint_meta_leaves_the_replay_at_the_manifests_boundary() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let db = Database::open(&dsn(&db_dir)).unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1, 1), (2, 2)", ())
        .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    // In the log file the first cut left, before the next cut's catalog copies
    db.execute("UPDATE t SET n = 20 WHERE id = 2", ()).unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    drop(db);
    std::fs::remove_file(db_dir.join("wal").join("checkpoint.meta")).unwrap();
    let db = Database::open(&dsn(&db_dir)).unwrap_or_else(|e| panic!("the open failed: {e}"));
    let n: i64 = db.query_one("SELECT n FROM t WHERE id = 2", ()).unwrap();
    assert_eq!(n, 20);
}

#[test]
fn a_lost_checkpoint_meta_beside_a_table_without_a_boundary_keeps_every_table() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let image = dir.path().join("image");
    let csv = dir.path().join("rows.csv");
    let mut text = String::from("id,n\n");
    for id in 1..=65_536 {
        text.push_str(&format!("{id},{id}\n"));
    }
    std::fs::write(&csv, text).unwrap();
    let db = Database::open(&dsn(&db_dir)).unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1, 1), (2, 2)", ())
        .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db.execute("UPDATE t SET n = 20 WHERE id = 2", ()).unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    // A COPY into a new table leaves its manifest without a log boundary
    db.execute("CREATE TABLE u (id INTEGER PRIMARY KEY, n INTEGER)", ())
        .unwrap();
    db.execute(&format!("COPY u FROM '{}'", csv.display()), ())
        .unwrap();
    assert!(image_has_no_boundary(&db_dir, "u"));
    crash_image(&db_dir, &image);
    drop(db);
    std::fs::remove_file(image.join("wal").join("checkpoint.meta")).unwrap();
    let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("the open failed: {e}"));
    let n: i64 = db.query_one("SELECT n FROM t WHERE id = 2", ()).unwrap();
    let rows: i64 = db.query_one("SELECT COUNT(*) FROM u", ()).unwrap();
    assert_eq!((n, rows), (20, 65_536));
}

fn image_has_no_boundary(db_dir: &Path, table: &str) -> bool {
    let table_dir = table_dir_named(&db_dir.join("volumes"), table).unwrap();
    let stored = TableManifest::read_from_disk(&table_dir.join("manifest.bin")).unwrap();
    stored.manifest.checkpoint_lsn == 0
}
