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
