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

//! A clean close leaves no WAL file its checkpoint covered

use std::path::Path;

use stoolap::Database;

fn wal_dir_entries(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir.join("wal"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

fn assert_one_log(dir: &Path, when: &str) {
    let names = wal_dir_entries(dir);
    let logs = names.iter().filter(|n| n.ends_with(".log")).count();
    assert_eq!(
        (
            names.len(),
            logs,
            names.iter().any(|n| n == "checkpoint.meta")
        ),
        (2, 1, true),
        "{when}, the WAL directory holds checkpoint.meta and the current file only: {names:?}"
    );
}

fn write(db: &Database) {
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)", ())
        .unwrap();
    db.execute(
        "INSERT INTO t SELECT value, value FROM generate_series(1, 5000)",
        (),
    )
    .unwrap();
    db.execute("UPDATE t SET v = v + 1 WHERE id <= 1000", ())
        .unwrap();
}

fn check(db: &Database) {
    assert_eq!(
        db.query_one::<i64, _>("SELECT COUNT(*) FROM t", ())
            .unwrap(),
        5000
    );
    assert_eq!(
        db.query_one::<i64, _>("SELECT SUM(v) FROM t", ()).unwrap(),
        12_503_500
    );
}

#[test]
fn a_clean_close_leaves_only_the_current_wal_file() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}", dir.path().display());

    let db = Database::open(&dsn).unwrap();
    write(&db);
    db.close().unwrap();
    assert_one_log(dir.path(), "after the writing session");

    let db = Database::open(&dsn).unwrap();
    check(&db);
    db.execute("DELETE FROM t WHERE id > 5000", ()).unwrap();
    db.close().unwrap();
    assert_one_log(dir.path(), "after the next session");

    let db = Database::open(&dsn).unwrap();
    check(&db);
    db.close().unwrap();
}

#[test]
fn a_close_without_its_checkpoint_still_replays_the_wal() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!(
        "file://{}?checkpoint_on_close=off&checkpoint_interval=0",
        dir.path().display()
    );

    let db = Database::open(&dsn).unwrap();
    write(&db);
    db.close().unwrap();

    let db = Database::open(&dsn).unwrap();
    check(&db);
    db.close().unwrap();
}
