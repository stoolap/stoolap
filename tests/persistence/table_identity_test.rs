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

/// The names under `volumes/` in `db_dir`, sorted
fn table_dirs(db_dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(db_dir.join("volumes"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

/// What `empty_beside_sealed` holds, and that its tables' directories are
/// named by ids with no journal left
fn assert_moved_to_ids(db: &Database, db_dir: &Path, case: &str) {
    let sealed: Vec<(i64, i64)> = (1..=100).map(|v| (v, v)).collect();
    assert_eq!(
        rows(db, "SELECT id, n FROM s ORDER BY id"),
        sealed,
        "{case}"
    );
    assert_eq!(
        rows(db, "SELECT id, n FROM s WHERE n = 50"),
        vec![(50, 50)],
        "{case}"
    );
    assert_eq!(count(db, "e"), 0, "{case}");
    assert_eq!(
        rows(db, "SELECT id, n FROM low ORDER BY id"),
        sealed[..3],
        "{case}"
    );
    let dirs = table_dirs(db_dir);
    assert_eq!(dirs.len(), 2, "{case}: {dirs:?}");
    for dir in &dirs {
        assert!(
            dir.len() == 32 && dir.bytes().all(|b| b.is_ascii_hexdigit()),
            "{case}: {dirs:?}"
        );
    }
    assert!(!db_dir.join("table_ids.bin").exists(), "{case}");
}

#[test]
fn tables_from_before_ids_move_to_directories_named_by_their_ids() {
    for case in ["as written", "the empty table without a directory"] {
        let dir = tempfile::tempdir().unwrap();
        fixture("empty_beside_sealed", dir.path());
        if case != "as written" {
            std::fs::remove_dir_all(dir.path().join("volumes").join("e")).unwrap();
        }
        let db = Database::open(&dsn(dir.path())).unwrap_or_else(|e| panic!("{case}: {e}"));
        assert_moved_to_ids(&db, dir.path(), case);

        let before = table_dirs(dir.path());
        db.execute("ALTER TABLE s RENAME TO r", ()).unwrap();
        assert_eq!(
            table_dirs(dir.path()),
            before,
            "{case}: a rename moved files"
        );
        db.execute("ALTER TABLE r RENAME TO s", ()).unwrap();
        db.execute("INSERT INTO e VALUES (1, 5)", ()).unwrap();
        assert!(
            db.execute("INSERT INTO e VALUES (2, 5)", ()).is_err(),
            "{case}: the unique index is gone"
        );
        db.execute("DELETE FROM e", ()).unwrap();
        db.close().unwrap();

        let db = Database::open(&dsn(dir.path())).unwrap_or_else(|e| panic!("{case}: {e}"));
        assert_moved_to_ids(&db, dir.path(), case);
    }
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_move_to_ids_cut_short_at_any_step_reopens_with_the_same_rows() {
    use stoolap::test_failpoints as failpoints;
    for step in [
        "ids written",
        "first directory moved",
        "catalog copies with ids written",
        "manifests with the cut written",
        "open done",
    ] {
        let dir = tempfile::tempdir().unwrap();
        let (db_dir, image) = (dir.path().join("db"), dir.path().join("image"));
        fixture("empty_beside_sealed", &db_dir);
        let (from, to) = (db_dir.clone(), image.clone());
        let crash = move || crash_image(&from, &to);
        match step {
            "ids written" => failpoints::after_table_ids_written(crash),
            "first directory moved" => failpoints::after_table_dir_moved(crash),
            "catalog copies with ids written" => failpoints::after_table_ids_written(|| {
                failpoints::after_catalog_copies_written(crash)
            }),
            "manifests with the cut written" => failpoints::after_table_ids_written(|| {
                failpoints::after_checkpoint_manifests_persisted(crash)
            }),
            _ => {}
        }
        let db = Database::open(&dsn(&db_dir)).unwrap_or_else(|e| panic!("{step}: {e}"));
        if step == "open done" {
            crash_image(&db_dir, &image);
        }
        assert!(image.exists(), "{step}: the step was not reached");
        db.close().unwrap();

        for round in ["the open", "the reopen"] {
            let case = format!("{step}, {round}");
            let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("{case}: {e}"));
            assert_moved_to_ids(&db, &image, &case);
            db.close().unwrap();
        }
    }
}

#[test]
fn an_engine_opened_on_tables_from_before_ids_takes_a_transaction() {
    use stoolap::storage::traits::Engine;
    let dir = tempfile::tempdir().unwrap();
    fixture("empty_beside_sealed", dir.path());
    let config = stoolap::storage::config::Config::with_path(dir.path().to_str().unwrap());
    let engine = stoolap::storage::mvcc::MVCCEngine::new(config);
    engine.open_engine().unwrap();
    let tx = engine
        .begin_transaction()
        .unwrap_or_else(|e| panic!("no transaction after the open: {e}"));
    assert!(tx.get_table("s").is_ok(), "table s is not there");
    drop(tx);
    let dirs = table_dirs(dir.path());
    assert!(
        dirs.len() == 2 && dirs.iter().all(|dir| dir.len() == 32),
        "{dirs:?}"
    );
    engine.close_engine().unwrap();
}

/// `sealed_before_ids` with the directory of `s` under the name `r`, as a
/// rename of an older build leaves it when it is cut short before its record
fn directory_under_another_name(db_dir: &Path) {
    fixture("sealed_before_ids", db_dir);
    let volumes = db_dir.join("volumes");
    std::fs::rename(volumes.join("s"), volumes.join("r")).unwrap();
}

fn assert_moved_from_another_name(db_dir: &Path, case: &str) {
    let sealed: Vec<(i64, i64)> = (1..=100).map(|v| (v, v)).collect();
    for round in ["the open", "the reopen"] {
        let db = Database::open(&dsn(db_dir)).unwrap_or_else(|e| panic!("{case}, {round}: {e}"));
        assert_eq!(
            rows(&db, "SELECT id, n FROM s ORDER BY id"),
            sealed,
            "{case}, {round}"
        );
        let dir = only_table_dir(db_dir);
        let name = dir.file_name().unwrap().to_string_lossy().into_owned();
        assert_eq!(name.len(), 32, "{case}, {round}: {name}");
        assert_eq!(volume_files(&dir).len(), 1, "{case}, {round}");
        assert!(!db_dir.join("table_ids.bin").exists(), "{case}, {round}");
        db.close().unwrap();
    }
}

#[test]
fn a_table_whose_directory_has_another_name_moves_with_its_files() {
    let dir = tempfile::tempdir().unwrap();
    directory_under_another_name(dir.path());
    assert_moved_from_another_name(dir.path(), "moved by the open");
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_table_whose_directory_has_another_name_moves_with_its_files_after_a_crash() {
    use stoolap::test_failpoints as failpoints;
    for step in ["first manifests written", "ids written"] {
        let dir = tempfile::tempdir().unwrap();
        let (db_dir, image) = (dir.path().join("db"), dir.path().join("image"));
        directory_under_another_name(&db_dir);
        let (from, to) = (db_dir.clone(), image.clone());
        let crash = move || crash_image(&from, &to);
        match step {
            "ids written" => failpoints::after_table_ids_written(crash),
            _ => failpoints::after_checkpoint_manifests_persisted(crash),
        }
        Database::open(&dsn(&db_dir)).unwrap().close().unwrap();
        assert!(image.exists(), "{step}: the step was not reached");
        assert_moved_from_another_name(&image, step);
    }
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_table_under_another_name_keeps_its_rows_when_the_open_seals_logged_rows_first() {
    let dir = tempfile::tempdir().unwrap();
    let (db_dir, image) = (dir.path().join("db"), dir.path().join("image"));
    fixture("logged_beside_sealed", &db_dir);
    let volumes = db_dir.join("volumes");
    std::fs::rename(volumes.join("s"), volumes.join("r")).unwrap();
    let (from, to) = (db_dir.clone(), image.clone());
    stoolap::test_failpoints::after_checkpoint_manifests_persisted(move || crash_image(&from, &to));
    Database::open(&dsn(&db_dir)).unwrap().close().unwrap();
    assert!(image.exists(), "the open took no checkpoint");

    let sealed: Vec<(i64, i64)> = (1..=100).map(|v| (v, v)).collect();
    for round in ["the open", "the reopen"] {
        let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("{round}: {e}"));
        assert_eq!(
            rows(&db, "SELECT id, n FROM s ORDER BY id"),
            sealed,
            "{round}"
        );
        assert_eq!(rows(&db, "SELECT id, n FROM h"), vec![(1, 1)], "{round}");
        let dirs = table_dirs(&image);
        assert!(
            dirs.len() == 2 && dirs.iter().all(|dir| dir.len() == 32),
            "{round}: {dirs:?}"
        );
        db.close().unwrap();
    }
}

#[test]
fn a_directory_in_the_way_of_a_table_under_another_name_refuses_the_open() {
    let dir = tempfile::tempdir().unwrap();
    fixture("logged_beside_sealed", dir.path());
    let volumes = dir.path().join("volumes");
    std::fs::rename(volumes.join("s"), volumes.join("r")).unwrap();
    std::fs::create_dir(volumes.join("s")).unwrap();
    let manifest = std::fs::read(volumes.join("r").join("manifest.bin")).unwrap();

    let error = match Database::open(&dsn(dir.path())) {
        Ok(_) => panic!("the open succeeded with a directory in the way"),
        Err(e) => e.to_string(),
    };
    for path in [volumes.join("r"), volumes.join("s")] {
        let path = path.display().to_string();
        assert!(error.contains(&path), "{path} is not named: {error}");
    }
    assert_eq!(
        std::fs::read(volumes.join("r").join("manifest.bin")).unwrap(),
        manifest,
        "the refused open wrote the manifest"
    );

    std::fs::remove_dir(volumes.join("s")).unwrap();
    let sealed: Vec<(i64, i64)> = (1..=100).map(|v| (v, v)).collect();
    for round in ["the open", "the reopen"] {
        let db = Database::open(&dsn(dir.path())).unwrap_or_else(|e| panic!("{round}: {e}"));
        assert_eq!(
            rows(&db, "SELECT id, n FROM s ORDER BY id"),
            sealed,
            "{round}"
        );
        assert_eq!(rows(&db, "SELECT id, n FROM h"), vec![(1, 1)], "{round}");
        db.close().unwrap();
    }
}

#[test]
fn two_directories_that_may_hold_one_table_refuse_the_open() {
    let dir = tempfile::tempdir().unwrap();
    fixture("empty_beside_sealed", dir.path());
    let volumes = dir.path().join("volumes");
    std::fs::rename(volumes.join("s"), volumes.join("r")).unwrap();
    std::fs::create_dir(volumes.join("s")).unwrap();
    std::fs::copy(
        volumes.join("e").join("manifest.bin"),
        volumes.join("s").join("manifest.bin"),
    )
    .unwrap();
    let manifest = std::fs::read(volumes.join("r").join("manifest.bin")).unwrap();

    let error = match Database::open(&dsn(dir.path())) {
        Ok(_) => panic!("the open succeeded with two directories for table s"),
        Err(e) => e.to_string(),
    };
    for path in [volumes.join("r"), volumes.join("s")] {
        let path = path.display().to_string();
        assert!(error.contains(&path), "{path} is not named: {error}");
    }
    assert_eq!(
        std::fs::read(volumes.join("r").join("manifest.bin")).unwrap(),
        manifest,
        "the refused open wrote the manifest"
    );
    assert!(!dir.path().join("table_ids.bin").exists(), "ids were given");

    std::fs::remove_dir_all(volumes.join("s")).unwrap();
    for round in ["the open", "the reopen"] {
        let db = Database::open(&dsn(dir.path())).unwrap_or_else(|e| panic!("{round}: {e}"));
        assert_moved_to_ids(&db, dir.path(), round);
        db.close().unwrap();
    }
}

/// Each directory under `volumes/` with the bytes of its manifest and its
/// volume files
fn directories_and_manifests(db_dir: &Path) -> Vec<(String, Vec<u8>, Vec<PathBuf>)> {
    let volumes = db_dir.join("volumes");
    let manifest = |dir: &String| std::fs::read(volumes.join(dir).join("manifest.bin")).unwrap();
    (table_dirs(db_dir).into_iter())
        .map(|dir| {
            (
                dir.clone(),
                manifest(&dir),
                volume_files(&volumes.join(&dir)),
            )
        })
        .collect()
}

/// The error of an open that must be refused with nothing moved or written
fn refused_unchanged(db_dir: &Path, named: &[&str]) {
    let before = directories_and_manifests(db_dir);
    let error = match Database::open(&dsn(db_dir)) {
        Ok(_) => panic!("the open succeeded"),
        Err(e) => e.to_string(),
    };
    for dir in named {
        let path = db_dir.join("volumes").join(dir).display().to_string();
        assert!(error.contains(&path), "{path} is not named: {error}");
    }
    assert_eq!(
        directories_and_manifests(db_dir),
        before,
        "the refused open moved or wrote"
    );
    assert!(!db_dir.join("table_ids.bin").exists(), "ids were given");
}

#[test]
fn one_directory_read_as_two_tables_refuses_the_open() {
    let dir = tempfile::tempdir().unwrap();
    fixture("empty_beside_sealed", dir.path());
    let volumes = dir.path().join("volumes");
    std::fs::remove_dir_all(volumes.join("e")).unwrap();
    std::fs::rename(volumes.join("s"), volumes.join("e")).unwrap();
    refused_unchanged(dir.path(), &["e"]);

    std::fs::rename(volumes.join("e"), volumes.join("s")).unwrap();
    for round in ["the open", "the reopen"] {
        let db = Database::open(&dsn(dir.path())).unwrap_or_else(|e| panic!("{round}: {e}"));
        assert_moved_to_ids(&db, dir.path(), round);
        db.close().unwrap();
    }
}

#[test]
fn two_directories_whose_manifests_name_one_table_refuse_the_open_unmoved() {
    let dir = tempfile::tempdir().unwrap();
    fixture("sealed_before_ids", dir.path());
    let volumes = dir.path().join("volumes");
    std::fs::rename(volumes.join("s"), volumes.join("a")).unwrap();
    crash_image(&volumes.join("a"), &volumes.join("b"));
    refused_unchanged(dir.path(), &["a", "b"]);

    std::fs::remove_dir_all(volumes.join("b")).unwrap();
    assert_moved_from_another_name(dir.path(), "one directory left");
}

#[test]
fn a_truncate_in_the_log_refuses_the_open_when_another_table_s_files_took_its_name() {
    for image in [
        "truncated_then_dropped",
        "created_again_truncated_then_dropped",
    ] {
        let dir = tempfile::tempdir().unwrap();
        fixture(image, dir.path());
        let volumes = dir.path().join("volumes");
        std::fs::rename(volumes.join("s"), volumes.join("e")).unwrap();
        refused_unchanged(dir.path(), &["e"]);

        std::fs::rename(volumes.join("e"), volumes.join("s")).unwrap();
        let sealed: Vec<(i64, i64)> = (1..=100).map(|v| (v, v)).collect();
        for round in ["the open", "the reopen"] {
            let db = Database::open(&dsn(dir.path()))
                .unwrap_or_else(|e| panic!("{image}, {round}: {e}"));
            assert_eq!(
                rows(&db, "SELECT id, n FROM s ORDER BY id"),
                sealed,
                "{image}, {round}"
            );
            assert!(
                db.query("SELECT id FROM e", ()).is_err(),
                "{image}, {round}: e is there"
            );
            db.close().unwrap();
        }
    }
}
