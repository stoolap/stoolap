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

//! A backup PRAGMA SNAPSHOT wrote is restored only on request: an open
//! recovers from the volumes and the log, even when no table has a manifest

use std::path::Path;

use stoolap::Database;

fn open(dir: &Path, params: &str) -> Database {
    Database::open(&format!("file://{}{params}", dir.display())).unwrap()
}

fn tables(db: &Database) -> Vec<String> {
    let mut names: Vec<String> = db
        .query("SHOW TABLES", ())
        .unwrap()
        .map(|row| row.unwrap().get(0).unwrap())
        .collect();
    names.sort();
    names
}

fn ids(db: &Database, table: &str) -> Vec<i64> {
    db.query(&format!("SELECT id FROM {table} ORDER BY id"), ())
        .unwrap()
        .map(|row| row.unwrap().get(0).unwrap())
        .collect()
}

fn backed_up_table(dir: &Path) {
    let db = open(dir, "");
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1, 1), (2, 2)", ())
        .unwrap();
    db.close().unwrap();
    let db = open(dir, "");
    db.execute("PRAGMA SNAPSHOT", ()).unwrap();
    db.close().unwrap();
}

#[test]
fn the_only_table_dropped_after_a_backup_stays_dropped() {
    let dir = tempfile::tempdir().unwrap();
    backed_up_table(dir.path());
    let db = open(dir.path(), "");
    db.execute("DROP TABLE t", ()).unwrap();
    db.close().unwrap();
    let db = open(dir.path(), "");
    assert_eq!(tables(&db), Vec::<String>::new(), "the backup came back");
    db.restore_snapshot(None).unwrap();
    assert_eq!(ids(&db, "t"), [1, 2], "a restore on request");
}

#[test]
fn a_table_dropped_in_the_session_of_its_backup_stays_dropped() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path(), "");
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1, 1), (2, 2)", ())
        .unwrap();
    db.execute("PRAGMA SNAPSHOT", ()).unwrap();
    db.execute("DROP TABLE t", ()).unwrap();
    db.close().unwrap();
    let db = open(dir.path(), "");
    assert_eq!(tables(&db), Vec::<String>::new(), "the backup came back");
}

#[test]
fn a_table_named_like_a_backup_file_opens_a_database_from_before_volumes() {
    for name in ["ddl.bin", "ddl-1.bin", "manifest-1.json"] {
        let dir = tempfile::tempdir().unwrap();
        let table = format!("\"{name}\"");
        let db = open(dir.path(), "");
        db.execute(
            &format!("CREATE TABLE {table} (id INTEGER PRIMARY KEY)"),
            (),
        )
        .unwrap();
        db.execute(&format!("INSERT INTO {table} VALUES (1), (2)"), ())
            .unwrap();
        db.execute("PRAGMA SNAPSHOT", ()).unwrap();
        db.close().unwrap();
        // The shape a build before volumes left: table snapshots, no backup
        // files, and no log record carrying a table id
        std::fs::remove_dir_all(dir.path().join("volumes")).unwrap();
        std::fs::remove_dir_all(dir.path().join("wal")).unwrap();
        for entry in std::fs::read_dir(dir.path().join("snapshots")).unwrap() {
            let entry = entry.unwrap();
            let file = entry.file_name().into_string().unwrap();
            if entry.file_type().unwrap().is_file() && file != "snapshot_meta.bin" {
                std::fs::remove_file(entry.path()).unwrap();
            }
        }
        let db = open(dir.path(), "");
        assert_eq!(ids(&db, &table), [1, 2], "a table named {name}");
    }
}

#[test]
fn a_crash_after_every_backed_up_table_was_dropped_recovers_the_log_alone() {
    let dir = tempfile::tempdir().unwrap();
    backed_up_table(dir.path());
    let db = open(dir.path(), "?checkpoint_on_close=off");
    db.execute("DROP TABLE t", ()).unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db.execute("CREATE TABLE u (id INTEGER PRIMARY KEY)", ())
        .unwrap();
    db.execute("INSERT INTO u VALUES (7)", ()).unwrap();
    db.close().unwrap();
    let db = open(dir.path(), "");
    assert_eq!(tables(&db), ["u"], "the backup came back");
    assert_eq!(ids(&db, "u"), [7]);
}
