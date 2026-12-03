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

//! A file database whose WAL cannot start does not open

use stoolap::Database;

fn dsn(dir: &std::path::Path) -> String {
    format!(
        "file://{}?sync_mode=full&checkpoint_on_close=off&checkpoint_interval=0",
        dir.display()
    )
}

/// A file where the WAL directory should be: the open fails, rather than
/// open a database whose writes nothing keeps
#[test]
fn a_database_whose_wal_cannot_start_does_not_open() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("wal"), b"not a directory").unwrap();
    let opened = Database::open(&dsn(dir.path()));
    assert!(opened.is_err(), "the open fails");
    drop(opened);
    // With the obstacle gone the database opens and keeps its writes
    std::fs::remove_file(dir.path().join("wal")).unwrap();
    let db = Database::open(&dsn(dir.path())).unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1)", ()).unwrap();
    db.close().unwrap();
    drop(db);
    let db = Database::open(&dsn(dir.path())).unwrap();
    let count: i64 = db.query_one("SELECT COUNT(*) FROM t", ()).unwrap();
    assert_eq!(count, 1);
    db.close().unwrap();
}

fn engine_config(dir: &std::path::Path) -> stoolap::storage::config::Config {
    let mut config = stoolap::storage::config::Config::with_path(dir.to_str().unwrap());
    config.cleanup.enabled = false;
    config.persistence.checkpoint_interval = 3600;
    config
}

fn table_t_with_a_volume(dir: &std::path::Path) {
    let db = Database::open(&format!("file://{}", dir.display())).unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1)", ()).unwrap();
    db.close().unwrap();
}

#[test]
fn an_engine_whose_lock_another_holder_had_opens_once_it_is_free() {
    use stoolap::storage::traits::Engine;
    let dir = tempfile::tempdir().unwrap();
    table_t_with_a_volume(dir.path());
    let holder = stoolap::storage::mvcc::file_lock::FileLock::acquire(dir.path()).unwrap();
    let engine = stoolap::storage::mvcc::MVCCEngine::new(engine_config(dir.path()));
    assert!(engine.open_engine().is_err(), "the lock is held");
    drop(holder);
    engine.open_engine().unwrap();
    let tx = engine.begin_transaction().unwrap();
    assert!(tx.get_table("t").is_ok(), "the second open recovered t");
    drop(tx);
    engine.close_engine().unwrap();
}

#[test]
fn an_engine_whose_open_failed_past_the_lock_fails_again_and_frees_the_lock() {
    let dir = tempfile::tempdir().unwrap();
    table_t_with_a_volume(dir.path());
    let table_dir = std::fs::read_dir(dir.path().join("volumes"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| path.is_dir())
        .unwrap();
    std::fs::write(table_dir.join("manifest.bin"), b"damaged manifest").unwrap();
    let engine = stoolap::storage::mvcc::MVCCEngine::new(engine_config(dir.path()));
    let first = engine.open_engine().unwrap_err().to_string();
    assert!(first.contains("failed to load manifest"), "{first}");
    assert!(!engine.is_open());
    let second = engine.open_engine().map_err(|e| e.to_string());
    assert_eq!(second, Err(first), "a second open fails the same way");
    assert!(
        stoolap::storage::mvcc::file_lock::FileLock::acquire(dir.path()).is_ok(),
        "the failed open let the lock go"
    );
}
