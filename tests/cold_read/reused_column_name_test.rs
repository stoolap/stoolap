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

//! A column that takes a name another column had reads its own values for
//! the rows sealed before it took the name, never the other column's

use stoolap::Database;

type Row = Vec<Option<i64>>;

fn rows(db: &Database, sql: &str) -> Vec<Row> {
    db.query(sql, ())
        .unwrap()
        .map(|row| {
            let row = row.unwrap();
            (0..row.len()).map(|i| row.get(i).unwrap()).collect()
        })
        .collect()
}

/// A table holding `(1, 11, 22)` in a volume, then `statements`; `read` is
/// held to `expected` at once, after a checkpoint and after a reopen
fn reads_after(statements: &[&str], read: &str, expected: &[&[Option<i64>]]) {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!(
        "file://{}?checkpoint_interval=3600&compact_threshold=1",
        dir.path().display()
    );
    let db = Database::open(&dsn).unwrap();
    let setup = [
        "CREATE TABLE u (id INTEGER PRIMARY KEY, a INTEGER, y INTEGER)",
        "INSERT INTO u VALUES (1, 11, 22)",
        "PRAGMA CHECKPOINT",
    ];
    for sql in setup.iter().chain(statements) {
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
fn a_column_added_under_the_name_of_a_renamed_and_dropped_one_reads_null() {
    reads_after(
        &[
            "ALTER TABLE u RENAME COLUMN a TO p",
            "ALTER TABLE u DROP COLUMN p",
            "ALTER TABLE u ADD COLUMN a INTEGER",
        ],
        "SELECT id, a FROM u",
        &[&[Some(1), None]],
    );
}

#[test]
fn a_column_added_under_the_name_a_column_was_renamed_from_reads_its_default() {
    reads_after(
        &[
            "ALTER TABLE u RENAME COLUMN y TO q",
            "ALTER TABLE u ADD COLUMN y INTEGER DEFAULT 9",
        ],
        "SELECT id, q, y FROM u",
        &[&[Some(1), Some(22), Some(9)]],
    );
}

#[test]
fn a_column_renamed_from_a_name_dropped_before_and_after_reads_its_own_rows() {
    reads_after(
        &[
            "ALTER TABLE u DROP COLUMN y",
            "ALTER TABLE u ADD COLUMN y INTEGER",
            "INSERT INTO u VALUES (2, 33, 44)",
            "PRAGMA CHECKPOINT",
            "ALTER TABLE u RENAME COLUMN y TO q",
            "ALTER TABLE u ADD COLUMN y INTEGER",
            "ALTER TABLE u DROP COLUMN y",
        ],
        "SELECT id, a, q FROM u ORDER BY id",
        &[&[Some(1), Some(11), None], &[Some(2), Some(33), Some(44)]],
    );
}

#[test]
fn columns_that_trade_names_keep_their_values() {
    reads_after(
        &[
            "ALTER TABLE u RENAME COLUMN a TO t",
            "ALTER TABLE u RENAME COLUMN y TO a",
            "ALTER TABLE u RENAME COLUMN t TO y",
        ],
        "SELECT id, a, y FROM u",
        &[&[Some(1), Some(22), Some(11)]],
    );
    reads_after(
        &[
            "ALTER TABLE u RENAME COLUMN a TO b",
            "ALTER TABLE u RENAME COLUMN b TO a",
        ],
        "SELECT id, a, y FROM u",
        &[&[Some(1), Some(11), Some(22)]],
    );
}

fn volume_files(dir: &std::path::Path) -> usize {
    let mut count = 0;
    for table in std::fs::read_dir(dir.join("volumes")).unwrap() {
        for file in std::fs::read_dir(table.unwrap().path()).unwrap() {
            count += usize::from(file.unwrap().path().extension().is_some_and(|e| e == "vol"));
        }
    }
    count
}

#[test]
fn a_compaction_writes_the_added_column_its_own_values() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!(
        "file://{}?checkpoint_interval=3600&compact_threshold=2",
        dir.path().display()
    );
    let db = Database::open(&dsn).unwrap();
    for sql in [
        "CREATE TABLE u (id INTEGER PRIMARY KEY, a INTEGER, y INTEGER)",
        "INSERT INTO u VALUES (1, 11, 22)",
        "PRAGMA CHECKPOINT",
        "ALTER TABLE u RENAME COLUMN a TO p",
        "ALTER TABLE u DROP COLUMN p",
        "ALTER TABLE u ADD COLUMN a INTEGER",
        "INSERT INTO u VALUES (2, 44, 33)",
        "PRAGMA CHECKPOINT",
    ] {
        db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
    let mut volumes = volume_files(dir.path());
    assert_eq!(
        volumes, 2,
        "one volume from before the change, one from after"
    );
    for id in 3..12 {
        db.execute(&format!("INSERT INTO u VALUES ({id}, {id}, {id})"), ())
            .unwrap();
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        let now = volume_files(dir.path());
        if now < volumes {
            volumes = 0;
            break;
        }
        volumes = now;
    }
    assert_eq!(volumes, 0, "no checkpoint merged the volumes");
    let read = "SELECT id, y, a FROM u WHERE id < 3 ORDER BY id";
    let expected: [&[Option<i64>]; 2] =
        [&[Some(1), Some(22), None], &[Some(2), Some(44), Some(33)]];
    assert_eq!(rows(&db, read), expected, "after the merge");
    db.close().unwrap();

    let db = Database::open(&dsn).unwrap();
    assert_eq!(rows(&db, read), expected, "after a reopen");
}

fn fixture(name: &str, to: &std::path::Path) {
    fn copy(from: &std::path::Path, to: &std::path::Path) {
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
    let from = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/reused_column_name")
        .join(name);
    copy(&from, to);
}

#[test]
fn a_unique_index_an_earlier_build_made_over_another_columns_values_refuses_the_open() {
    let dir = tempfile::tempdir().unwrap();
    fixture("unique_index", dir.path());
    let error = Database::open(&format!("file://{}", dir.path().display()))
        .err()
        .expect("the open reads two rows under one unique key")
        .to_string();
    assert!(
        error.contains("unique index 'u_a' of table 'u'") && error.contains("rows 1 and 2"),
        "{error}"
    );
}

#[test]
fn an_index_an_earlier_build_made_over_another_columns_values_finds_the_default() {
    let dir = tempfile::tempdir().unwrap();
    fixture("plain_index", dir.path());
    let dsn = format!("file://{}?checkpoint_interval=3600", dir.path().display());
    for open in ["first", "second"] {
        let db = Database::open(&dsn).unwrap();
        let both: [&[Option<i64>]; 2] = [&[Some(1), Some(9)], &[Some(2), Some(9)]];
        assert_eq!(rows(&db, "SELECT id, a FROM u ORDER BY id"), both, "{open}");
        assert_eq!(
            rows(&db, "SELECT id, a FROM u WHERE a = 9 ORDER BY id"),
            both,
            "{open} open, by the index"
        );
        assert!(
            rows(&db, "SELECT id FROM u WHERE a = 11").is_empty(),
            "{open}"
        );
        db.close().unwrap();
    }
}
