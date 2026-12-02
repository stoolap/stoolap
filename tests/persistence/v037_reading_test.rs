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

//! A database of v0.3.7 whose first snapshot a crash cut short opens with
//! the rows v0.3.7 itself reads from it: the answers below are recorded from
//! its binary

use std::path::Path;

use stoolap::Database;

fn dsn(dir: &Path) -> String {
    format!("file://{}?checkpoint_interval=3600", dir.display())
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

/// The rows of `table`, None when the database has no such table
fn rows(db: &Database, table: &str) -> Option<Vec<(i64, i64)>> {
    let rows = db
        .query(&format!("SELECT id, n FROM {table} ORDER BY id"), ())
        .ok()?;
    Some(
        rows.map(|row| {
            let row = row.unwrap();
            (row.get(0).unwrap(), row.get(1).unwrap())
        })
        .collect(),
    )
}

type Answers = &'static [(&'static str, Option<&'static [(i64, i64)]>)];

/// Opens fixture `name` twice, with the snapshot file of `unrenamed` still
/// under its temporary name, and holds each table to the recorded answer
fn opens_as_v037(name: &str, unrenamed: Option<&str>, answers: Answers) {
    let dir = tempfile::tempdir().unwrap();
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v037");
    copy_dir(&fixtures.join(name), dir.path());
    if let Some(table) = unrenamed {
        for entry in std::fs::read_dir(dir.path().join("snapshots").join(table)).unwrap() {
            let path = entry.unwrap().path();
            std::fs::rename(&path, path.with_extension("bin.tmp")).unwrap();
        }
    }
    for open in ["first", "second"] {
        let db = Database::open(&dsn(dir.path()))
            .unwrap_or_else(|e| panic!("{name}, {unrenamed:?}, {open} open: {e}"));
        for (table, expected) in answers {
            assert_eq!(
                rows(&db, table),
                expected.map(<[_]>::to_vec),
                "{name}, {unrenamed:?}, {open} open, table {table}"
            );
        }
        db.close().unwrap();
    }
}

#[test]
fn the_row_logged_at_the_snapshot_lsn_is_replayed() {
    opens_as_v037(
        "row_at_the_snapshot_lsn",
        None,
        &[("t", Some(&[(1, 1), (2, 2)]))],
    );
}

#[test]
fn a_rename_logged_at_the_snapshot_lsn_that_the_snapshot_holds_is_passed_by() {
    opens_as_v037(
        "renamed_at_the_snapshot_lsn",
        None,
        &[("b", Some(&[(1, 1)])), ("a", None)],
    );
}

#[test]
fn records_of_a_table_nothing_made_are_passed_by() {
    opens_as_v037(
        "rows_after_an_unrecorded_snapshot",
        None,
        &[
            ("a", Some(&[(1, 1), (2, 2)])),
            ("b", Some(&[(1, 1), (2, 2)])),
        ],
    );
    opens_as_v037(
        "rows_after_an_unrecorded_snapshot",
        Some("b"),
        &[("a", Some(&[(1, 1), (2, 2)])), ("b", None)],
    );
    opens_as_v037(
        "retyped_without_a_creating_record",
        None,
        &[("a", Some(&[(1, 1)])), ("b", None)],
    );
}

/// Not the answer of v0.3.7, which is (2, 2): a catalog copy of v0.4.0 or
/// v0.4.1 is the same bytes as a creating record, and its table keeps its rows
#[test]
fn a_second_creating_record_of_a_table_drops_no_row() {
    for name in [
        "recreated_after_a_snapshot",
        "recreated_after_a_snapshot_at_0",
        "recreated_before_a_snapshot_cut_short",
        "recreated_in_the_log",
        "recreated_after_an_empty_snapshot",
    ] {
        opens_as_v037(name, None, &[("t", Some(&[(1, 1), (2, 2)]))]);
    }
}

#[test]
fn a_catalog_copy_of_v0_4_0_beside_a_snapshot_of_v0_3_7_keeps_the_row() {
    let dir = tempfile::tempdir().unwrap();
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v037");
    copy_dir(&fixtures.join("copy_after_a_stopped_restore"), dir.path());
    std::fs::create_dir(dir.path().join("volumes")).unwrap();
    for open in ["first", "second"] {
        let db = Database::open(&dsn(dir.path())).unwrap();
        assert_eq!(
            rows(&db, "\"ddl.bin\""),
            Some(vec![(1, 1)]),
            "{open} open: the row of a table nothing dropped"
        );
        db.close().unwrap();
    }
}
