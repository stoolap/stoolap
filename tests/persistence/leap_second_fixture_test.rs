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

//! A log replays as the build that wrote it committed it. A build from
//! before a TIMESTAMP held no leap second kept one, so its records are
//! replayed with a text of second 60 read as one; this build's records are
//! replayed with it read as the next minute. The fixtures and how they were
//! written are in tests/fixtures/leap_second

use std::path::Path;

use stoolap::Database;

/// Copies a database's files, without its lock, as a crash would leave them
fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_tree(&entry.path(), &target);
        } else if entry.file_name() != "db.lock" {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

/// A copy of the fixture `name` in a directory of its own, and its DSN
fn copied(name: &str) -> (tempfile::TempDir, String) {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/leap_second")
        .join(name);
    let dir = tempfile::tempdir().unwrap();
    copy_tree(&fixture, dir.path());
    let dsn = format!("file://{}", dir.path().display());
    (dir, dsn)
}

fn texts(db: &Database, sql: &str) -> Vec<String> {
    db.query(sql, ())
        .unwrap_or_else(|e| panic!("{sql}: {e}"))
        .map(|row| row.unwrap().get::<String>(0).unwrap())
        .collect()
}

const LEAP_TEXT: &str = "2016-12-31T23:59:60.500+00:00";
const NEXT_TEXT: &str = "2017-01-01T00:00:00.500+00:00";

/// Opens the fixture twice, a checkpoint between, and reads `sql` each time
fn reads_across_a_reopen(fixture: &str, sql: &str, want: &[&str]) {
    let (_dir, dsn) = copied(fixture);
    let db = Database::open(&dsn).unwrap_or_else(|e| panic!("{fixture}: {e}"));
    assert_eq!(texts(&db, sql), want, "{fixture} opened");
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db.close().unwrap();
    let db = Database::open(&dsn).unwrap_or_else(|e| panic!("{fixture} reopened: {e}"));
    assert_eq!(texts(&db, sql), want, "{fixture} reopened");
}

#[test]
fn a_leap_second_an_older_build_logged_replays_as_it_was_committed() {
    reads_across_a_reopen("logged_leap", "SELECT ts FROM a", &[LEAP_TEXT]);
    let both = "SELECT CAST(id AS TEXT) FROM b ORDER BY id";
    reads_across_a_reopen("logged_leap", both, &["1", "2"]);
}

#[test]
fn a_column_an_older_build_made_a_timestamp_is_cast_as_that_build_cast_it() {
    reads_across_a_reopen("text_timestamp_text", "SELECT s FROM a", &[LEAP_TEXT]);
    // That build took the two keys as distinct, so the change replays
    let both = "SELECT CAST(id AS TEXT) FROM b ORDER BY id";
    reads_across_a_reopen("unique_text_timestamp", both, &["1", "2"]);
    // A row sealed before the column was added reads the column's default,
    // which a change that keeps the type leaves as that build had it
    reads_across_a_reopen("sealed_row_default", "SELECT ts FROM t", &[LEAP_TEXT]);
}

#[test]
fn a_column_this_build_made_a_timestamp_is_cast_again_without_a_leap_second() {
    let dir = tempfile::tempdir().unwrap();
    let live = dir.path().join("live");
    let db = Database::open(&format!("file://{}", live.display())).unwrap();
    // The checkpoint seals row 1 of t; every change after it is in the log
    // alone, so the copy casts a's column again
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (1)",
        "PRAGMA CHECKPOINT",
        "CREATE TABLE a (id INTEGER PRIMARY KEY, s TEXT)",
        "INSERT INTO a VALUES (1, '2016-12-31 23:59:60.5')",
        "ALTER TABLE a MODIFY COLUMN s TIMESTAMP",
        "ALTER TABLE a MODIFY COLUMN s TEXT",
        "ALTER TABLE t ADD COLUMN ts TIMESTAMP DEFAULT '2016-12-31 23:59:60.5'",
        "ALTER TABLE t MODIFY COLUMN ts TIMESTAMP NOT NULL",
        "ALTER TABLE t MODIFY COLUMN ts TEXT",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let crashed = dir.path().join("crashed");
    copy_tree(&live, &crashed);
    let replayed = Database::open(&format!("file://{}", crashed.display())).unwrap();
    for db in [&db, &replayed] {
        assert_eq!(texts(db, "SELECT s FROM a"), [NEXT_TEXT]);
        assert_eq!(texts(db, "SELECT ts FROM t"), [NEXT_TEXT]);
    }
}
