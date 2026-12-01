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

//! --reset-volumes and --restore over backups PRAGMA SNAPSHOT wrote: only a
//! restore brings a backup back, and it brings one backup's tables

use std::path::Path;
use std::process::Command;

use stoolap::Database;

/// stderr of the CLI run with `args` on the database in `dir`
fn cli(dir: &Path, args: &[&str]) -> String {
    let dsn = format!("file://{}", dir.display());
    let out = Command::new(env!("CARGO_BIN_EXE_stoolap"))
        .args(["-d", &dsn])
        .args(args)
        .env_remove("STOOLAP_AGENT")
        .output()
        .unwrap();
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(out.status.success(), "{args:?}: {stderr}");
    stderr
}

/// Tables x and y backed up, x dropped and y given a row, backed up again
fn two_backups(dir: &Path) {
    cli(
        dir,
        &[
            "-q",
            "-e",
            "CREATE TABLE x (id INTEGER PRIMARY KEY); INSERT INTO x VALUES (1); \
             CREATE TABLE y (id INTEGER PRIMARY KEY); INSERT INTO y VALUES (1)",
        ],
    );
    cli(dir, &["-q", "-e", "PRAGMA SNAPSHOT"]);
    std::thread::sleep(std::time::Duration::from_millis(10));
    cli(dir, &["-q", "-e", "DROP TABLE x; INSERT INTO y VALUES (2)"]);
    cli(dir, &["-q", "-e", "PRAGMA SNAPSHOT"]);
}

/// Each table with its ids
fn contents(dir: &Path) -> Vec<(String, Vec<i64>)> {
    let db = Database::open(&format!("file://{}", dir.display())).unwrap();
    let mut names: Vec<String> = db
        .query("SHOW TABLES", ())
        .unwrap()
        .map(|row| row.unwrap().get(0).unwrap())
        .collect();
    names.sort();
    let contents = names
        .into_iter()
        .map(|name| {
            let ids = db
                .query(&format!("SELECT id FROM {name} ORDER BY id"), ())
                .unwrap()
                .map(|row| row.unwrap().get(0).unwrap())
                .collect();
            (name, ids)
        })
        .collect();
    db.close().unwrap();
    contents
}

fn newest_backup() -> Vec<(String, Vec<i64>)> {
    vec![("y".to_string(), vec![1, 2])]
}

#[test]
fn reset_volumes_alone_restores_no_backup() {
    let dir = tempfile::tempdir().unwrap();
    two_backups(dir.path());
    let stderr = cli(dir.path(), &["--reset-volumes", "-e", "SELECT 1"]);
    assert!(
        stderr.contains("--restore"),
        "no word of the backups kept: {stderr}"
    );
    assert_eq!(
        contents(dir.path()),
        Vec::new(),
        "a backup came back on its own"
    );
    cli(dir.path(), &["-q", "--restore"]);
    assert_eq!(contents(dir.path()), newest_backup());
}

#[test]
fn reset_volumes_and_restore_bring_the_newest_backup() {
    let dir = tempfile::tempdir().unwrap();
    two_backups(dir.path());
    cli(dir.path(), &["-q", "--reset-volumes", "--restore"]);
    assert_eq!(contents(dir.path()), newest_backup());
}

#[test]
fn reset_volumes_removes_the_ids_of_a_move_left_unfinished() {
    let dir = tempfile::tempdir().unwrap();
    two_backups(dir.path());
    let ids = dir.path().join("table_ids.bin");
    std::fs::write(&ids, b"of the volumes and the log that go").unwrap();
    cli(dir.path(), &["-q", "--reset-volumes", "--restore"]);
    assert!(!ids.exists(), "table_ids.bin outlived the volumes");
    assert_eq!(contents(dir.path()), newest_backup());
}

#[test]
fn a_restore_without_a_complete_backup_brings_the_newest_backup_s_tables() {
    let dir = tempfile::tempdir().unwrap();
    two_backups(dir.path());
    let snapshots = dir.path().join("snapshots");
    for entry in std::fs::read_dir(&snapshots).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        if name.starts_with("ddl-") {
            std::fs::remove_file(&path).unwrap();
        }
    }
    cli(dir.path(), &["-q", "--restore"]);
    assert_eq!(contents(dir.path()), newest_backup());
}
