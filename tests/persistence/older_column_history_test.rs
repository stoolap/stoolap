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

//! Columns an older release renamed keep the values their rows were
//! written with

use std::path::Path;

use stoolap::Database;

fn fixture(name: &str, to: &Path) {
    fn copy(from: &Path, to: &Path) {
        std::fs::create_dir_all(to).unwrap();
        for entry in std::fs::read_dir(from).unwrap() {
            let entry = entry.unwrap();
            let target = to.join(entry.file_name());
            if entry.file_type().unwrap().is_dir() {
                copy(&entry.path(), &target);
            } else {
                std::fs::copy(entry.path(), target).unwrap();
            }
        }
    }
    let from = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/column_history")
        .join(name);
    copy(&from, to);
}

fn rows(db: &Database, sql: &str) -> Vec<(i64, Option<String>, Option<i64>)> {
    db.query(sql, ())
        .unwrap()
        .map(|row| {
            let row = row.unwrap();
            (
                row.get(0).unwrap(),
                row.get(1).unwrap(),
                row.get(2).unwrap(),
            )
        })
        .collect()
}

#[test]
fn a_column_renamed_again_keeps_the_values_a_volume_of_v0_4_0_holds() {
    let dir = tempfile::tempdir().unwrap();
    fixture("renamed_by_v0_4_0", dir.path());
    let dsn = format!(
        "file://{}?checkpoint_interval=3600&compact_threshold=1",
        dir.path().display()
    );
    let written = [(1, Some("2024-01-01T00:00:00+00:00".to_string()), Some(5))];

    let db = Database::open(&dsn).unwrap();
    assert_eq!(
        rows(&db, "SELECT id, CAST(b AS TEXT), y FROM t ORDER BY id"),
        written,
        "renamed once, by the release that wrote it"
    );
    for sql in [
        "ALTER TABLE t RENAME COLUMN b TO c",
        "ALTER TABLE t RENAME COLUMN y TO z",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let read = "SELECT id, CAST(c AS TEXT), z FROM t WHERE id = 1";
    assert_eq!(rows(&db, read), written, "renamed again");
    for id in [2, 3] {
        db.execute(
            &format!("INSERT INTO t VALUES ({id}, '2025-01-01', {id})"),
            (),
        )
        .unwrap();
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    assert_eq!(rows(&db, read), written, "after two checkpoints");
    db.close().unwrap();

    let db = Database::open(&dsn).unwrap();
    assert_eq!(rows(&db, read), written, "after a reopen");
}

/// Runs `statements` on the fixture and holds `read` to `expected`: at
/// once, after a checkpoint and after a reopen
fn reads_after(statements: &[&str], read: &str, expected: (i64, Option<String>, Option<i64>)) {
    let dir = tempfile::tempdir().unwrap();
    fixture("renamed_by_v0_4_0", dir.path());
    let dsn = format!(
        "file://{}?checkpoint_interval=3600&compact_threshold=1",
        dir.path().display()
    );
    let expected = [expected];
    let db = Database::open(&dsn).unwrap();
    for sql in statements {
        db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
    assert_eq!(rows(&db, read), expected, "{statements:?}");
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    assert_eq!(rows(&db, read), expected, "{statements:?}, checkpointed");
    db.close().unwrap();

    let db = Database::open(&dsn).unwrap();
    assert_eq!(rows(&db, read), expected, "{statements:?}, reopened");
}

#[test]
fn a_column_added_under_a_dropped_name_and_renamed_reads_its_own_default() {
    reads_after(
        &[
            "ALTER TABLE t DROP COLUMN y",
            "ALTER TABLE t ADD COLUMN y INTEGER DEFAULT 9",
            "ALTER TABLE t RENAME COLUMN y TO z",
        ],
        "SELECT id, NULL, z FROM t",
        (1, None, Some(9)),
    );
}

#[test]
fn a_column_renamed_under_another_spelling_keeps_its_values() {
    reads_after(
        &["ALTER TABLE t RENAME COLUMN \"Y\" TO z"],
        "SELECT id, NULL, z FROM t",
        (1, None, Some(5)),
    );
}

#[test]
fn a_column_renamed_through_a_name_another_column_had_keeps_its_own_values() {
    reads_after(
        &[
            "ALTER TABLE u RENAME COLUMN a TO x",
            "ALTER TABLE u RENAME COLUMN x TO p",
            "ALTER TABLE u RENAME COLUMN p TO q",
        ],
        "SELECT q, NULL, y FROM u",
        (11, None, Some(22)),
    );
}

#[test]
fn a_drop_of_a_column_added_under_an_old_name_hides_no_value_of_the_renamed_one() {
    reads_after(
        &[
            "ALTER TABLE u RENAME COLUMN a TO p",
            "ALTER TABLE u ADD COLUMN a INTEGER",
            "ALTER TABLE u DROP COLUMN a",
        ],
        "SELECT p, NULL, y FROM u",
        (11, None, Some(22)),
    );
}

#[test]
fn a_volume_sealed_between_two_renames_is_read_under_the_names_it_was_sealed_with() {
    let dir = tempfile::tempdir().unwrap();
    fixture("renamed_by_v0_4_0", dir.path());
    let dsn = format!("file://{}?checkpoint_interval=3600", dir.path().display());
    let expected = [(11, None, Some(22)), (33, None, Some(44))];
    let read = "SELECT x, NULL, z FROM u ORDER BY id";

    let db = Database::open(&dsn).unwrap();
    for sql in [
        "ALTER TABLE u RENAME COLUMN a TO x",
        "INSERT INTO u VALUES (2, 33, 44)",
        "PRAGMA CHECKPOINT",
        "ALTER TABLE u RENAME COLUMN y TO z",
    ] {
        db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
    assert_eq!(
        rows(&db, read),
        expected,
        "the row sealed between the renames"
    );
    db.close().unwrap();

    let db = Database::open(&dsn).unwrap();
    assert_eq!(rows(&db, read), expected, "after a reopen");
}

#[test]
fn a_table_v0_4_0_renamed_through_another_spelling_opens_as_before() {
    let dir = tempfile::tempdir().unwrap();
    fixture("renamed_by_v0_4_0", dir.path());
    let dsn = format!("file://{}?checkpoint_interval=3600", dir.path().display());
    for open in ["first", "second"] {
        let db = Database::open(&dsn).unwrap();
        assert_eq!(
            rows(&db, "SELECT a, NULL, tmp FROM w"),
            [(11, None, Some(22))],
            "{open} open"
        );
        db.close().unwrap();
    }
}
