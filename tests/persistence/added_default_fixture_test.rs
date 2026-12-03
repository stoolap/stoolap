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

//! A column v0.4.0 added with a DEFAULT of another type gives a row sealed
//! before the add its default in the column's type, from the first open on.
//! The fixtures are in tests/fixtures/added_default

use std::path::Path;

use stoolap::core::Value;
use stoolap::storage::traits::Engine;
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

fn rows(db: &Database, sql: &str) -> Vec<String> {
    db.query(sql, ())
        .unwrap()
        .map(|row| {
            let row = row.unwrap();
            (0..row.len())
                .map(|i| row.get::<Value>(i).unwrap().to_string())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect()
}

/// The volume files of every table directory
fn volume_files(dir: &Path) -> Vec<std::ffi::OsString> {
    let mut names: Vec<_> = std::fs::read_dir(dir.join("volumes"))
        .unwrap()
        .map(|table| table.unwrap().path())
        .filter(|table| table.is_dir())
        .flat_map(|table| std::fs::read_dir(table).unwrap())
        .map(|entry| entry.unwrap().file_name())
        .filter(|name| name.to_string_lossy().ends_with(".vol"))
        .collect();
    names.sort();
    names
}

/// A copy of `fixture` in a directory of its own, and its DSN
fn copied(fixture: &str) -> (tempfile::TempDir, String) {
    let dir = tempfile::tempdir().unwrap();
    copy_tree(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/added_default")
            .join(fixture),
        dir.path(),
    );
    let dsn = format!("file://{}?compact_threshold=2", dir.path().display());
    (dir, dsn)
}

/// The answers to `sql` on the first open, after a checkpoint that rewrites
/// the volume, after a close and an open, and after a snapshot and a restore
fn answers(fixture: &str, sql: &str) -> [Vec<String>; 4] {
    let (dir, dsn) = copied(fixture);
    let written = volume_files(dir.path());
    let db = Database::open(&dsn).unwrap();
    let first = rows(&db, sql);
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let kept = volume_files(dir.path());
    assert!(
        written.iter().all(|name| !kept.contains(name)),
        "{fixture}: the checkpoint left {written:?} as it was"
    );
    let rewritten = rows(&db, sql);
    db.close().unwrap();
    let db = Database::open(&dsn).unwrap();
    let reopened = rows(&db, sql);
    db.execute("PRAGMA SNAPSHOT", ()).unwrap();
    db.execute("PRAGMA RESTORE", ()).unwrap();
    let restored = rows(&db, sql);
    db.close().unwrap();
    [first, rewritten, reopened, restored]
}

#[test]
fn a_text_column_added_with_default_true_reads_text_at_every_step() {
    let sql = "SELECT id, CAST(s AS TEXT), TYPEOF(s) FROM u ORDER BY id";
    let expected = vec!["1 true TEXT".to_string()];
    for fixture in ["added_logged", "added_checkpointed", "renamed_added_logged"] {
        let [first, rewritten, reopened, restored] = answers(fixture, sql);
        assert_eq!(first, expected, "{fixture}: the first open");
        assert_eq!(
            rewritten, expected,
            "{fixture}: after the volume is rewritten"
        );
        assert_eq!(reopened, expected, "{fixture}: after a close and an open");
        assert_eq!(restored, expected, "{fixture}: after a restore");
    }
}

#[test]
fn columns_added_with_defaults_of_other_types_read_their_own_type_at_every_step() {
    let sql = "SELECT id, CAST(s AS TEXT), TYPEOF(s), TYPEOF(i), TYPEOF(f), TYPEOF(b), \
               TYPEOF(ts), TYPEOF(n), TYPEOF(j) FROM u ORDER BY id";
    let row = |id| format!("{id} true TEXT INTEGER FLOAT BOOLEAN TIMESTAMP TEXT JSON");
    let expected = vec![row(1), row(2)];
    let [first, rewritten, reopened, restored] = answers("added_all_logged", sql);
    assert_eq!(first, expected, "the first open");
    assert_eq!(rewritten, expected, "after the volume is rewritten");
    assert_eq!(reopened, expected, "after a close and an open");
    assert_eq!(restored, expected, "after a restore");
}

#[test]
fn a_restore_from_a_backup_v040_took_after_its_replay_keeps_the_default_in_the_column_type() {
    let (_dir, dsn) = copied("added_backed_up");
    let default = |db: &Database| {
        let schema = db.engine().get_table_schema("u").unwrap();
        let s = schema.columns.iter().find(|col| col.name == "s").unwrap();
        s.default_value.clone()
    };
    let expected = Some(Value::text("true"));
    let db = Database::open(&dsn).unwrap();
    assert_eq!(default(&db), expected, "the first open");
    db.execute("PRAGMA RESTORE", ()).unwrap();
    assert_eq!(default(&db), expected, "after the restore");
    db.close().unwrap();
    let db = Database::open(&dsn).unwrap();
    assert_eq!(default(&db), expected, "after a close and an open");
    db.close().unwrap();
}
