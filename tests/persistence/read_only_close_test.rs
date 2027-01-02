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

//! A close after a session that wrote nothing leaves the files as they are

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use stoolap::Database;

fn files_under(dir: &Path, out: &mut BTreeMap<PathBuf, (u64, SystemTime)>) {
    for entry in fs::read_dir(dir).unwrap() {
        let entry = entry.unwrap();
        let meta = entry.metadata().unwrap();
        if meta.is_dir() {
            files_under(&entry.path(), out);
        } else {
            out.insert(entry.path(), (meta.len(), meta.modified().unwrap()));
        }
    }
}

/// Every file but db.lock, which each open writes its process id into
fn snapshot(dir: &Path) -> BTreeMap<PathBuf, (u64, SystemTime)> {
    let mut files = BTreeMap::new();
    files_under(dir, &mut files);
    files.remove(&dir.join("db.lock"));
    files
}

#[test]
fn close_after_reads_only_leaves_the_files_unchanged() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}", dir.path().display());
    let meta_path = dir.path().join("wal").join("checkpoint.meta");

    let db = Database::open(&dsn).unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT, n INTEGER)",
        (),
    )
    .unwrap();
    db.execute("CREATE INDEX t_n ON t (n)", ()).unwrap();
    for i in 1..=200 {
        db.execute(
            "INSERT INTO t VALUES ($1, $2, $3)",
            (i, format!("v{i}"), i % 7),
        )
        .unwrap();
    }
    db.close().unwrap();

    for _ in 0..2 {
        let before = snapshot(dir.path());
        let meta_before = fs::read(&meta_path).unwrap();
        let db = Database::open(&dsn).unwrap();
        assert_eq!(
            db.query_one::<i64, _>("SELECT COUNT(*) FROM t WHERE n = 3", ())
                .unwrap(),
            29
        );
        assert_eq!(
            db.query_one::<String, _>("SELECT v FROM t WHERE id = 42", ())
                .unwrap(),
            "v42"
        );
        db.close().unwrap();
        assert_eq!(
            snapshot(dir.path()),
            before,
            "a read-only session changed a file under the database"
        );
        assert_eq!(
            fs::read(&meta_path).unwrap(),
            meta_before,
            "a read-only session rewrote checkpoint.meta"
        );
    }

    let meta_before = fs::read(&meta_path).unwrap();
    let db = Database::open(&dsn).unwrap();
    db.execute("DELETE FROM t WHERE id = 7", ()).unwrap();
    db.close().unwrap();
    assert_ne!(
        fs::read(&meta_path).unwrap(),
        meta_before,
        "a session with a write did not checkpoint at close"
    );

    let db = Database::open(&dsn).unwrap();
    assert_eq!(
        db.query_one::<i64, _>("SELECT COUNT(*) FROM t", ())
            .unwrap(),
        199
    );
    db.close().unwrap();
}

#[test]
fn close_keeps_an_id_counter_raised_without_a_log_record() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}", dir.path().display());

    let db = Database::open(&dsn).unwrap();
    db.execute(
        "CREATE TABLE a (id INTEGER PRIMARY KEY AUTO_INCREMENT, v TEXT)",
        (),
    )
    .unwrap();
    db.execute("INSERT INTO a (v) VALUES ('x')", ()).unwrap();
    db.close().unwrap();

    let db = Database::open(&dsn).unwrap();
    db.execute("BEGIN", ()).unwrap();
    db.execute("SAVEPOINT s", ()).unwrap();
    db.execute("INSERT INTO a (v) VALUES ('y')", ()).unwrap();
    db.execute("ROLLBACK TO SAVEPOINT s", ()).unwrap();
    db.execute("COMMIT", ()).unwrap();
    db.close().unwrap();

    let db = Database::open(&dsn).unwrap();
    db.execute("INSERT INTO a (v) VALUES ('z')", ()).unwrap();
    assert_eq!(
        db.query_one::<i64, _>("SELECT id FROM a WHERE v = 'z'", ())
            .unwrap(),
        3,
        "the id the rolled-back insert took was given again after reopen"
    );
    db.close().unwrap();
}

#[cfg(feature = "test-failpoints")]
#[test]
fn close_keeps_an_id_counter_a_truncate_after_the_copies_lowered() {
    use stoolap::test_failpoints as fp;

    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}?checkpoint_interval=3600", dir.path().display());

    let db = Database::open(&dsn).unwrap();
    db.execute(
        "CREATE TABLE a (id INTEGER PRIMARY KEY AUTO_INCREMENT, v TEXT)",
        (),
    )
    .unwrap();
    db.execute("INSERT INTO a (v) VALUES ('x'), ('y')", ())
        .unwrap();
    let other = db.clone();
    fp::after_checkpoint_managers_taken(move || {
        std::thread::spawn(move || other.execute("TRUNCATE TABLE a", ()).unwrap())
            .join()
            .unwrap();
    });
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();

    db.execute("BEGIN", ()).unwrap();
    db.execute("SAVEPOINT s", ()).unwrap();
    db.execute("INSERT INTO a (v) VALUES ('p'), ('q')", ())
        .unwrap();
    db.execute("ROLLBACK TO SAVEPOINT s", ()).unwrap();
    db.execute("COMMIT", ()).unwrap();
    db.close().unwrap();

    let db = Database::open(&dsn).unwrap();
    db.execute("INSERT INTO a (v) VALUES ('z')", ()).unwrap();
    assert_eq!(
        db.query_one::<i64, _>("SELECT id FROM a WHERE v = 'z'", ())
            .unwrap(),
        3,
        "an id the rolled-back inserts took was given again after reopen"
    );
    db.close().unwrap();
}

#[cfg(feature = "test-failpoints")]
#[test]
fn close_waits_for_a_commit_in_flight() {
    use std::sync::mpsc;
    use std::time::Duration;
    use stoolap::test_failpoints as fp;

    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}", dir.path().display());

    let db = Database::open(&dsn).unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)", ())
        .unwrap();
    for i in 1..=50 {
        db.execute("INSERT INTO t VALUES ($1, 'v')", (i,)).unwrap();
    }
    db.close().unwrap();

    let db = Database::open(&dsn).unwrap();
    let other = db.clone();
    let (counted, reached) = mpsc::channel();
    let deleter = std::thread::spawn(move || {
        fp::after_commit_counted(move || {
            counted.send(()).unwrap();
            std::thread::sleep(Duration::from_millis(300));
        });
        other.execute("DELETE FROM t WHERE id = 7", ())
    });
    reached
        .recv_timeout(Duration::from_secs(5))
        .expect("the commit holds the seal fence");
    db.close().unwrap();
    let deleted = deleter.join().unwrap();
    assert!(
        deleted.is_ok(),
        "a commit in flight at close failed: {deleted:?}"
    );

    let db = Database::open(&dsn).unwrap();
    assert_eq!(
        db.query_one::<i64, _>("SELECT COUNT(*) FROM t WHERE id = 7", ())
            .unwrap(),
        0,
        "a delete committed while the database closed came back"
    );
    db.close().unwrap();
}
