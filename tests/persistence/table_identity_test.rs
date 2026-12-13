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

//! A table's files belong to the table, not to its name: a rename or a name
//! taken again finds them after a crash, and a table whose files are gone
//! refuses the open instead of opening empty

use std::path::{Path, PathBuf};

use stoolap::Database;

fn dsn(dir: &Path) -> String {
    format!("file://{}?checkpoint_interval=3600", dir.display())
}

fn rows(db: &Database, sql: &str) -> Vec<(i64, i64)> {
    db.query(sql, ())
        .unwrap_or_else(|e| panic!("{sql}: {e}"))
        .map(|row| {
            let row = row.unwrap();
            (row.get(0).unwrap(), row.get(1).unwrap())
        })
        .collect()
}

fn count(db: &Database, table: &str) -> i64 {
    db.query_one(&format!("SELECT COUNT(*) FROM {table}"), ())
        .unwrap_or_else(|e| panic!("count of {table}: {e}"))
}

/// The database files as they stand, as a crash would leave them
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

/// The one table directory under `volumes/`
fn only_table_dir(db_dir: &Path) -> PathBuf {
    let dirs: Vec<PathBuf> = std::fs::read_dir(db_dir.join("volumes"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|path| path.is_dir())
        .collect();
    assert_eq!(dirs.len(), 1, "table directories: {dirs:?}");
    dirs.into_iter().next().unwrap()
}

#[cfg(feature = "test-failpoints")]
#[test]
fn direct_drop_keeps_the_manager_and_files_of_a_recreated_table() {
    use std::rc::Rc;
    use std::sync::mpsc;
    use std::time::Duration;
    use stoolap::core::Row;
    use stoolap::storage::mvcc::version_store::TransactionVersionStore;
    use stoolap::{test_failpoints as fp, Engine, Error};

    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let db = Database::open(&dsn(&db_dir)).unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1, 10)", ()).unwrap();
    db.engine().seal_for_test().unwrap();
    let old_path = only_table_dir(&db_dir);
    let old = db.engine().get_version_store("t").unwrap();
    let replacement = (*old.schema()).clone();
    let recorded = Rc::new(std::cell::RefCell::new(None));
    let at_manifest = recorded.clone();
    let old_manifest = old_path.join("manifest.bin");
    let creating = db.clone();
    fp::after_manifest_captured(move || {
        assert!(old_manifest.is_file());
        let (send, recv) = mpsc::sync_channel(1);
        let worker = std::thread::spawn(move || {
            let result = creating.engine().create_table(replacement);
            send.send(result).unwrap();
        });
        recv.recv_timeout(Duration::from_secs(5))
            .expect("CREATE waited on DROP manifest I/O")
            .unwrap();
        worker.join().unwrap();
        *at_manifest.borrow_mut() = Some(());
    });
    db.engine().drop_table_internal("t").unwrap();
    assert_eq!(recorded.borrow_mut().take(), Some(()));
    assert!(!old_path.join("manifest.bin").exists());
    let new_path = only_table_dir(&db_dir);
    assert_ne!(new_path, old_path);
    assert!(new_path.join("manifest.bin").is_file());
    let current = db.engine().get_version_store("t").unwrap();
    assert_ne!(
        std::sync::Arc::as_ptr(&old),
        std::sync::Arc::as_ptr(&current)
    );
    db.execute("INSERT INTO t VALUES (2, 20)", ()).unwrap();

    let mut txn = db.engine().begin_transaction().unwrap();
    let mut raw = TransactionVersionStore::new(current.clone(), txn.id());
    raw.put(3, Row::from(vec![3i64.into(), 30i64.into()]), false)
        .unwrap();
    let refused = Rc::new(std::cell::RefCell::new(None));
    let during_seal = refused.clone();
    fp::in_seal_after_rows_classified(move || *during_seal.borrow_mut() = Some(raw.commit()));
    db.engine().seal_for_test().unwrap();
    assert!(matches!(
        refused.borrow_mut().take(),
        Some(Err(Error::WriteConflict { .. }))
    ));
    txn.rollback().unwrap();
    assert_eq!(current.get_latest_version_id(2), None);
    assert_eq!(rows(&db, "SELECT id, v FROM t"), [(2, 20)]);
    assert_eq!(only_table_dir(&db_dir), new_path);
    assert!(std::fs::read_dir(&new_path).unwrap().any(|entry| {
        entry
            .unwrap()
            .path()
            .extension()
            .is_some_and(|ext| ext == "vol")
    }));
    let image = dir.path().join("image");
    crash_image(&db_dir, &image);
    let reopened = Database::open(&dsn(&image)).unwrap();
    assert_eq!(rows(&reopened, "SELECT id, v FROM t"), [(2, 20)]);
}

#[test]
fn a_name_a_rename_gave_away_and_a_new_table_took_keeps_both_tables_rows() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let image = dir.path().join("image");
    let db = Database::open(&dsn(&db_dir)).unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)",
        "INSERT INTO t VALUES (1, 1), (2, 2)",
        "PRAGMA CHECKPOINT",
        "ALTER TABLE t RENAME TO u",
        "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)",
        "INSERT INTO t SELECT value, value FROM generate_series(101, 150)",
    ] {
        db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
    let reader = db.clone();
    reader
        .execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
        .unwrap();
    assert_eq!(count(&reader, "t"), 50);
    db.execute("INSERT INTO u VALUES (3, 3)", ()).unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    crash_image(&db_dir, &image);
    reader.execute("ROLLBACK", ()).unwrap();
    drop(reader);
    db.close().unwrap();

    let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("the open failed: {e}"));
    assert_eq!(
        rows(&db, "SELECT id, n FROM u ORDER BY id"),
        vec![(1, 1), (2, 2), (3, 3)]
    );
    assert_eq!(
        rows(&db, "SELECT id, n FROM t ORDER BY id"),
        (101..=150).map(|v| (v, v)).collect::<Vec<_>>()
    );
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_rename_that_crashed_before_its_record_keeps_the_rows_across_two_opens() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let image = dir.path().join("image");
    let db = Database::open(&dsn(&db_dir)).unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)",
        "INSERT INTO t SELECT value, value FROM generate_series(1, 100)",
        "PRAGMA CHECKPOINT",
    ] {
        db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
    let (from, to) = (db_dir.clone(), image.clone());
    stoolap::test_failpoints::in_rename_after_the_move(move || crash_image(&from, &to));
    db.execute("ALTER TABLE t RENAME TO u", ()).unwrap();
    db.close().unwrap();
    assert!(image.exists(), "the rename took no crash image");

    let expected: Vec<(i64, i64)> = (1..=100).map(|v| (v, v)).collect();
    let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("the open failed: {e}"));
    assert_eq!(rows(&db, "SELECT id, n FROM t ORDER BY id"), expected);
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db.close().unwrap();

    let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("the reopen failed: {e}"));
    assert_eq!(rows(&db, "SELECT id, n FROM t ORDER BY id"), expected);
}

/// A table of 1001 rows, sealed and checkpointed, its log cut
fn sealed_table(db_dir: &Path) {
    let db = Database::open(&dsn(db_dir)).unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)",
        "INSERT INTO t SELECT value, value FROM generate_series(1, 1000)",
        "INSERT INTO t VALUES (1001, 1001)",
        "PRAGMA CHECKPOINT",
    ] {
        db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
    db.close().unwrap();
}

fn refused(db_dir: &Path) -> String {
    match Database::open(&dsn(db_dir)) {
        Ok(db) => panic!("the open succeeded with {} rows in t", count(&db, "t")),
        Err(e) => e.to_string(),
    }
}

#[test]
fn a_table_whose_manifest_is_gone_refuses_the_open() {
    let dir = tempfile::tempdir().unwrap();
    sealed_table(dir.path());
    let table_dir = only_table_dir(dir.path());
    std::fs::remove_file(table_dir.join("manifest.bin")).unwrap();

    let error = refused(dir.path());
    assert!(
        error.contains("'t'") && error.contains("manifest"),
        "the error names neither the table nor its manifest: {error}"
    );
    assert!(
        std::fs::read_dir(&table_dir).unwrap().count() > 0,
        "the refused open removed the table's volumes"
    );
}

#[test]
fn a_table_whose_directory_is_gone_refuses_the_open() {
    let dir = tempfile::tempdir().unwrap();
    sealed_table(dir.path());
    std::fs::remove_dir_all(only_table_dir(dir.path())).unwrap();

    let error = refused(dir.path());
    assert!(
        error.contains("'t'") && error.contains("manifest"),
        "the error names neither the table nor its manifest: {error}"
    );
}

/// The volume files in `table_dir`
fn volume_files(table_dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(table_dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "vol"))
        .collect();
    files.sort();
    files
}

#[test]
fn a_replayed_truncate_of_a_table_whose_manifest_is_gone_keeps_its_volumes() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let image = dir.path().join("image");
    let db = Database::open(&dsn(&db_dir)).unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)",
        "INSERT INTO t SELECT value, value FROM generate_series(1, 100)",
        "PRAGMA CHECKPOINT",
        "TRUNCATE TABLE t",
        "INSERT INTO t SELECT value, value FROM generate_series(101, 200)",
    ] {
        db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
    // A reader keeps a later row hot, so the checkpoint seals the rows
    // written after the TRUNCATE and the log keeps its record
    let reader = db.clone();
    reader
        .execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
        .unwrap();
    assert_eq!(count(&reader, "t"), 100);
    db.execute("INSERT INTO t VALUES (1000, 1000)", ()).unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    crash_image(&db_dir, &image);
    reader.execute("ROLLBACK", ()).unwrap();
    drop(reader);
    db.close().unwrap();

    let table_dir = only_table_dir(&image);
    let volumes = volume_files(&table_dir);
    assert!(!volumes.is_empty(), "the checkpoint sealed no volume");
    std::fs::remove_file(table_dir.join("manifest.bin")).unwrap();
    let error = refused(&image);
    assert!(
        error.contains("'t'") && error.contains("manifest"),
        "the error names neither the table nor its manifest: {error}"
    );
    for volume in &volumes {
        assert!(volume.exists(), "the refused open removed {volume:?}");
    }
}

/// A copy of a fixture database a build from before table ids wrote
fn fixture(name: &str, to: &Path) {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/table_ids");
    crash_image(&fixtures.join(name), to);
}

#[test]
fn a_table_from_before_ids_renamed_to_a_name_a_new_table_gave_up_keeps_its_rows() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let image = dir.path().join("image");
    fixture("sealed_before_ids", &db_dir);
    let db = Database::open(&dsn(&db_dir)).unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)",
        "DROP TABLE t",
        "ALTER TABLE s RENAME TO t",
    ] {
        db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
    // A reader keeps a later row hot, so the checkpoint writes the
    // manifest under the new name and the log keeps the records above
    let reader = db.clone();
    reader
        .execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
        .unwrap();
    assert_eq!(count(&reader, "t"), 100);
    db.execute("INSERT INTO t VALUES (1000, 1000)", ()).unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    crash_image(&db_dir, &image);
    reader.execute("ROLLBACK", ()).unwrap();
    drop(reader);
    db.close().unwrap();

    let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("the open failed: {e}"));
    let mut expected: Vec<(i64, i64)> = (1..=100).map(|v| (v, v)).collect();
    expected.push((1000, 1000));
    assert_eq!(rows(&db, "SELECT id, n FROM t ORDER BY id"), expected);
}
