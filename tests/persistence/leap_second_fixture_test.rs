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

//! A log an older build wrote a leap second into replays as that build
//! committed it: a column it turned to TEXT afterwards keeps its text, and
//! two keys it took as distinct both come back. The fixture and how it was
//! written are in tests/fixtures/leap_second

use std::path::Path;

use stoolap::Database;

fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_tree(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

fn texts(db: &Database, sql: &str) -> Vec<String> {
    db.query(sql, ())
        .unwrap_or_else(|e| panic!("{sql}: {e}"))
        .map(|row| row.unwrap().get::<String>(0).unwrap())
        .collect()
}

#[test]
fn a_leap_second_an_older_build_logged_replays_as_it_was_committed() {
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/leap_second/logged_leap");
    let dir = tempfile::tempdir().unwrap();
    copy_tree(&fixture, dir.path());
    let dsn = format!("file://{}", dir.path().display());
    let committed = ["2016-12-31T23:59:60.500+00:00".to_string()];
    let both = "SELECT CAST(id AS TEXT) FROM b ORDER BY id";
    let db = Database::open(&dsn).unwrap();
    assert_eq!(texts(&db, "SELECT ts FROM a"), committed);
    assert_eq!(texts(&db, both), ["1", "2"]);
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db.close().unwrap();
    let db = Database::open(&dsn).unwrap();
    assert_eq!(texts(&db, "SELECT ts FROM a"), committed);
    assert_eq!(texts(&db, both), ["1", "2"]);
}
