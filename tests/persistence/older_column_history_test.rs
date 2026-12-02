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

//! Columns an older release renamed or added keep the values their rows
//! were written with, and the DEFAULT their rows were given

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

#[test]
fn a_row_from_before_a_column_of_v0_3_5_reads_the_default_its_text_gives() {
    for name in [
        "defaults_of_v0_3_5_in_the_log",
        "defaults_of_v0_3_5_in_a_snapshot",
    ] {
        let dir = tempfile::tempdir().unwrap();
        fixture(name, dir.path());
        let dsn = format!("file://{}?checkpoint_interval=3600", dir.path().display());
        for open in ["first", "second"] {
            let db = Database::open(&dsn).unwrap();
            let defaults = |id| (id, Some("2200-01-01T00:00:00+00:00".to_string()), Some(5));
            assert_eq!(
                rows(&db, "SELECT id, CAST(c AS TEXT), k FROM t ORDER BY id"),
                [defaults(1), defaults(2)],
                "{name}, {open} open: the defaults that are no plain literal"
            );
            assert_eq!(
                rows(&db, "SELECT id, NULL, m FROM t ORDER BY id"),
                [(1, None, Some(7)), (2, None, Some(7))],
                "{name}, {open} open: the literal default"
            );
            db.close().unwrap();
        }
    }
}
