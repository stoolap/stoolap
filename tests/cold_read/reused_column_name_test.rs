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

//! A column added under a name another column had reads its own values for
//! the rows sealed before it was added. A database an earlier build wrote
//! reads as that build read it

use std::path::Path;

use stoolap::storage::volume::manifest::TableManifest;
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

fn run(db: &Database, statements: &[&str]) {
    for sql in statements {
        db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
}

const SEALED_ROW: [&str; 3] = [
    "CREATE TABLE u (id INTEGER PRIMARY KEY, a INTEGER, y INTEGER)",
    "INSERT INTO u VALUES (1, 11, 22)",
    "PRAGMA CHECKPOINT",
];

/// A table holding `(1, 11, 22)` in a volume, then `statements`; `read` is
/// held to `expected` at once, after a checkpoint and after a reopen
fn reads_after(statements: &[&str], read: &str, expected: &[&[Option<i64>]]) {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}?checkpoint_interval=3600", dir.path().display());
    let db = Database::open(&dsn).unwrap();
    run(&db, &SEALED_ROW);
    run(&db, statements);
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
fn a_second_column_added_under_a_name_leaves_the_first_where_it_began() {
    reads_after(
        &[
            "ALTER TABLE u RENAME COLUMN a TO p",
            "ALTER TABLE u DROP COLUMN p",
            "ALTER TABLE u ADD COLUMN a INTEGER",
            "INSERT INTO u VALUES (2, 44, 5)",
            "PRAGMA CHECKPOINT",
            "ALTER TABLE u RENAME COLUMN a TO b",
            "ALTER TABLE u ADD COLUMN a INTEGER",
        ],
        "SELECT id, b, a FROM u ORDER BY id",
        &[&[Some(1), None, None], &[Some(2), Some(5), None]],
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

/// Every file under `dir`
fn files(dir: &Path) -> Vec<std::path::PathBuf> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            found.extend(files(&path));
        } else {
            found.push(path);
        }
    }
    found.sort();
    found
}

fn volume_files(dir: &Path) -> usize {
    (files(&dir.join("volumes")).iter())
        .filter(|path| path.extension().is_some_and(|e| e == "vol"))
        .count()
}

#[test]
fn a_compaction_writes_the_added_column_its_own_values() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!(
        "file://{}?checkpoint_interval=3600&compact_threshold=2",
        dir.path().display()
    );
    let db = Database::open(&dsn).unwrap();
    run(&db, &SEALED_ROW);
    run(
        &db,
        &[
            "ALTER TABLE u RENAME COLUMN a TO p",
            "ALTER TABLE u DROP COLUMN p",
            "ALTER TABLE u ADD COLUMN a INTEGER",
            "INSERT INTO u VALUES (2, 44, 33)",
            "PRAGMA CHECKPOINT",
        ],
    );
    let mut volumes = volume_files(dir.path());
    assert_eq!(volumes, 2, "one volume from before the add, one from after");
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

#[test]
fn an_added_column_the_log_alone_holds_begins_where_it_was_added() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!(
        "file://{}?checkpoint_interval=3600&checkpoint_on_close=off",
        dir.path().display()
    );
    let db = Database::open(&dsn).unwrap();
    run(&db, &SEALED_ROW);
    run(
        &db,
        &[
            "ALTER TABLE u RENAME COLUMN a TO p",
            "ALTER TABLE u DROP COLUMN p",
            "ALTER TABLE u ADD COLUMN a INTEGER DEFAULT 9",
        ],
    );
    let expected: [&[Option<i64>]; 1] = [&[Some(1), Some(9)]];
    assert_eq!(rows(&db, "SELECT id, a FROM u"), expected);
    db.close().unwrap();

    for open in ["first", "second"] {
        let db = Database::open(&dsn).unwrap();
        assert_eq!(rows(&db, "SELECT id, a FROM u"), expected, "{open} reopen");
        db.close().unwrap();
    }
}

#[test]
fn the_check_of_an_added_column_reads_the_rows_with_the_column_begun_there() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}?checkpoint_interval=3600", dir.path().display());
    let db = Database::open(&dsn).unwrap();
    run(&db, &SEALED_ROW);
    run(
        &db,
        &[
            "ALTER TABLE u RENAME COLUMN a TO p",
            "ALTER TABLE u DROP COLUMN p",
        ],
    );
    let refused = db.execute(
        "ALTER TABLE u ADD COLUMN a INTEGER DEFAULT 9 CHECK (a > 10)",
        (),
    );
    assert!(refused.is_err(), "the row takes 9, not the volume's 11");
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let manifest = (files(&dir.path().join("volumes")).into_iter())
        .find(|path| path.file_name().is_some_and(|name| name == "manifest.bin"))
        .unwrap();
    let kept = TableManifest::read_from_disk(&manifest).unwrap().manifest;
    assert!(
        !(kept.dropped_columns.iter()).any(|(name, _)| name.as_str() == "\0+a"),
        "the refused column left its beginning in the manifest: {:?}",
        kept.dropped_columns
    );

    db.execute(
        "ALTER TABLE u ADD COLUMN a INTEGER DEFAULT 9 CHECK (a = 9)",
        (),
    )
    .unwrap();
    let expected: [&[Option<i64>]; 1] = [&[Some(1), Some(9)]];
    assert_eq!(rows(&db, "SELECT id, a FROM u"), expected);
}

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
        .join("tests/fixtures/reused_column_name")
        .join(name);
    copy(&from, to);
}

/// The answers of the commit this change is based on, 0cf41200, read from
/// each database: the scan, then the rows found with `a` equal to 9, 11, 22
type BaseAnswers = (&'static str, [&'static [(i64, i64)]; 4]);

const AS_BEFORE: [BaseAnswers; 4] = [
    (
        "unique_index",
        [&[(1, 11), (2, 22)], &[], &[(1, 11)], &[(2, 22)]],
    ),
    (
        "plain_index",
        [&[(1, 11), (2, 22)], &[], &[(1, 11)], &[(2, 22)]],
    ),
    (
        "unique_index_and_a_row_in_the_log",
        [&[(1, 11), (2, 9)], &[(2, 9)], &[(1, 11)], &[]],
    ),
    (
        "unique_index_and_a_retyped_column",
        [&[(1, 11), (2, 22)], &[], &[(1, 11)], &[(2, 22)]],
    ),
];

#[test]
fn a_database_an_earlier_build_wrote_reads_as_that_build_read_it() {
    for (name, answers) in AS_BEFORE {
        let dir = tempfile::tempdir().unwrap();
        fixture(name, dir.path());
        let dsn = format!("file://{}?checkpoint_interval=3600", dir.path().display());
        let reads = [
            "SELECT id, a FROM u ORDER BY id",
            "SELECT id, a FROM u WHERE a = 9 ORDER BY id",
            "SELECT id, a FROM u WHERE a = 11 ORDER BY id",
            "SELECT id, a FROM u WHERE a = 22 ORDER BY id",
        ];
        for open in ["first", "second"] {
            let db = Database::open(&dsn).unwrap();
            for (read, expected) in reads.iter().zip(answers) {
                let expected: Vec<Row> = (expected.iter())
                    .map(|&(id, a)| vec![Some(id), Some(a)])
                    .collect();
                assert_eq!(rows(&db, read), expected, "{name}, {open} open: {read}");
            }
            db.close().unwrap();
        }
    }
}

#[test]
fn a_column_added_after_the_upgrade_begins_there_in_an_older_table() {
    let dir = tempfile::tempdir().unwrap();
    fixture("plain_index", dir.path());
    let dsn = format!("file://{}?checkpoint_interval=3600", dir.path().display());
    let db = Database::open(&dsn).unwrap();
    run(
        &db,
        &[
            "DROP INDEX u_a ON u",
            "ALTER TABLE u RENAME COLUMN a TO b",
            "ALTER TABLE u DROP COLUMN b",
            "ALTER TABLE u ADD COLUMN a INTEGER DEFAULT 7",
        ],
    );
    let read = "SELECT id, a FROM u ORDER BY id";
    let expected: [&[Option<i64>]; 2] = [&[Some(1), Some(7)], &[Some(2), Some(7)]];
    assert_eq!(rows(&db, read), expected);
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db.close().unwrap();

    let db = Database::open(&dsn).unwrap();
    assert_eq!(rows(&db, read), expected, "after a reopen");
}

#[test]
fn an_added_column_name_the_history_cannot_keep_whole_is_refused() {
    for (len, fits) in [(65_533, true), (65_534, false), (65_535, false)] {
        let dir = tempfile::tempdir().unwrap();
        let dsn = format!("file://{}?checkpoint_interval=3600", dir.path().display());
        let name = "c".repeat(len);
        let db = Database::open(&dsn).unwrap();
        run(&db, &SEALED_ROW);
        let added = db.execute(
            &format!("ALTER TABLE u ADD COLUMN {name} INTEGER DEFAULT 9"),
            (),
        );
        assert_eq!(added.is_ok(), fits, "a name of {len} bytes");
        let expected: Vec<Row> = if fits {
            vec![vec![Some(1), Some(11), Some(22), Some(9)]]
        } else {
            vec![vec![Some(1), Some(11), Some(22)]]
        };
        assert_eq!(rows(&db, "SELECT * FROM u"), expected, "{len} bytes");
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        db.close().unwrap();

        let db = Database::open(&dsn).unwrap();
        assert_eq!(rows(&db, "SELECT * FROM u"), expected, "{len}, reopened");
        db.execute("ALTER TABLE u ADD COLUMN z INTEGER", ())
            .unwrap();
    }
}
