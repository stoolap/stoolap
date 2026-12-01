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

//! A TRUNCATE the log replays for a name the open gave to another table's
//! moved files leaves those files on disk. Which rows that table reads
//! there is #1279's: the replay names tables, not their files

use std::path::Path;

use stoolap::Database;

fn crash_image(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            crash_image(&entry.path(), &target);
        } else if entry.file_name() != "db.lock" {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

fn volumes(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .map(|entries| {
            entries
                .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                .filter(|name| name.ends_with(".vol"))
                .collect()
        })
        .unwrap_or_default();
    names.sort();
    names
}

#[test]
fn a_replayed_truncate_of_an_earlier_table_leaves_the_files_moved_under_its_name() {
    let dir = tempfile::tempdir().unwrap();
    let image = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}?checkpoint_interval=3600", dir.path().display());
    let db = Database::open(&dsn).unwrap();
    for sql in [
        "CREATE TABLE a (id INTEGER PRIMARY KEY, v INTEGER)",
        "INSERT INTO a VALUES (1, 1), (2, 2)",
        "CREATE TABLE b (id INTEGER PRIMARY KEY, v INTEGER)",
        "INSERT INTO b VALUES (10, 10), (20, 20)",
        "PRAGMA CHECKPOINT",
        "TRUNCATE TABLE a",
        "DROP TABLE a",
        "ALTER TABLE b RENAME TO a",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let reader = db.clone();
    reader
        .execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
        .unwrap();
    reader.execute("SELECT COUNT(*) FROM a", ()).unwrap();
    db.execute("INSERT INTO a VALUES (30, 30)", ()).unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db.execute("ALTER TABLE a RENAME TO c", ()).unwrap();
    let moved = volumes(&dir.path().join("volumes").join("c"));
    assert!(!moved.is_empty(), "the rename moved no volume");
    crash_image(dir.path(), image.path());
    reader.execute("ROLLBACK", ()).unwrap();
    drop(reader);
    db.close().unwrap();

    let _reopened = Database::open(&format!("file://{}", image.path().display())).unwrap();
    let kept = volumes(&image.path().join("volumes").join("c"));
    for file in &moved {
        assert!(kept.contains(file), "the open removed {file} of table c");
    }
}
