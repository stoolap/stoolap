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
