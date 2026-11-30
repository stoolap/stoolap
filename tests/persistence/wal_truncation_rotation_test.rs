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

//! A checkpoint writes its catalog copies into a file of its own, so the
//! truncation after it removes every file it covers; nothing is copied.

use std::path::Path;
use stoolap::Database;
use tempfile::tempdir;

fn wal_files(dir: &Path) -> Vec<(String, u64)> {
    let mut files: Vec<(String, u64)> = std::fs::read_dir(dir.join("wal"))
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| {
            let name = e.file_name().to_string_lossy().to_string();
            (name.starts_with("wal-") || name.starts_with("wal_")) && name.ends_with(".log")
        })
        .map(|e| {
            // Through a handle: a directory listing reports a stale length
            // for a file that is open for writing on Windows
            let len = std::fs::File::open(e.path())
                .unwrap()
                .metadata()
                .unwrap()
                .len();
            (e.file_name().to_string_lossy().to_string(), len)
        })
        .collect();
    files.sort();
    files
}

fn lsn_in(name: &str) -> u64 {
    let at = name.find("lsn-").unwrap() + 4;
    name[at..name[at..].find('.').unwrap() + at]
        .parse()
        .unwrap()
}

#[test]
fn a_checkpoint_removes_the_file_holding_the_records_it_covers() {
    let dir = tempdir().unwrap();
    let dsn = format!("file://{}?checkpoint_on_close=off", dir.path().display());
    let db = Database::open(&dsn).unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)", ())
        .unwrap();
    for i in 1..=20 {
        db.execute(&format!("INSERT INTO t VALUES ({}, 'r{}')", i, i), ())
            .unwrap();
    }
    let before = wal_files(dir.path());
    assert_eq!(before.len(), 1);

    // The copies open a file starting at the last record the old one
    // holds; the old file, covered whole, is removed
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let after = wal_files(dir.path());
    assert_eq!(after.len(), 1, "{:?}", after);
    let copies = &after[0];
    assert_ne!(copies.0, before[0].0);
    assert!(lsn_in(&copies.0) > lsn_in(&before[0].0));
    assert!(copies.1 > 0, "the copies are in it: {:?}", copies);

    // Writes after it land in that file
    for i in 21..=25 {
        db.execute(&format!("INSERT INTO t VALUES ({}, 'r{}')", i, i), ())
            .unwrap();
    }
    let written = wal_files(dir.path());
    assert_eq!(written.len(), 1);
    assert!(written[0].0 == copies.0 && written[0].1 > copies.1);

    // The next checkpoint covers it and removes it, an idle one too
    for checkpoint in ["the next", "an idle"] {
        let current = wal_files(dir.path())[0].0.clone();
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        let next = wal_files(dir.path());
        assert_eq!(next.len(), 1, "after {checkpoint} checkpoint: {:?}", next);
        assert_ne!(next[0].0, current, "after {checkpoint} checkpoint");
    }

    let _ = db.close();
    let db = Database::open(&dsn).unwrap();
    let count: i64 = db.query_one("SELECT COUNT(*) FROM t", ()).unwrap();
    assert_eq!(count, 25);
}

#[test]
fn rows_committed_after_a_checkpoint_are_recovered_from_its_file() {
    let dir = tempdir().unwrap();
    let dsn = format!("file://{}?checkpoint_on_close=off", dir.path().display());
    let db = Database::open(&dsn).unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1, 'a')", ()).unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    // The file the checkpoint's copies opened holds this row after them;
    // the row before the checkpoint is in a volume
    db.execute("INSERT INTO t VALUES (2, 'b')", ()).unwrap();
    assert_eq!(wal_files(dir.path()).len(), 1);

    let _ = db.close();
    let db = Database::open(&dsn).unwrap();
    let ids: Vec<i64> = db
        .query("SELECT id FROM t ORDER BY id", ())
        .unwrap()
        .map(|r| r.unwrap().get(0).unwrap())
        .collect();
    assert_eq!(ids, vec![1, 2]);
    db.execute("INSERT INTO t VALUES (3, 'c')", ()).unwrap();
    let _ = db.close();
    let db = Database::open(&dsn).unwrap();
    let count: i64 = db.query_one("SELECT COUNT(*) FROM t", ()).unwrap();
    assert_eq!(count, 3);
}
