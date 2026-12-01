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
    stoolap::test_failpoints::in_rename_before_its_record(move || crash_image(&from, &to));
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

/// The names of the directories under `volumes/`
fn table_dirs(db_dir: &Path) -> Vec<String> {
    let mut dirs: Vec<String> = std::fs::read_dir(db_dir.join("volumes"))
        .unwrap()
        .map(|e| e.unwrap())
        .filter(|e| e.file_type().unwrap().is_dir())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    dirs.sort();
    dirs
}

/// Every file under `dir`, with its size
fn tree(dir: &Path) -> Vec<(PathBuf, u64)> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_dir() {
            files.extend(tree(&entry.path()));
        } else if entry.file_name() != "db.lock" {
            files.push((entry.path(), entry.metadata().unwrap().len()));
        }
    }
    files.sort();
    files
}

fn is_table_id(name: &str) -> bool {
    name.len() == 32 && name.bytes().all(|b| b.is_ascii_hexdigit())
}

/// The directory of `table`'s files, by the name its manifest records
fn dir_of(db_dir: &Path, table: &str) -> String {
    let dir = stoolap::storage::volume::manifest::table_dir_named(&db_dir.join("volumes"), table)
        .unwrap_or_else(|| panic!("no directory of table {table}"));
    dir.file_name().unwrap().to_string_lossy().into_owned()
}

fn series(from: i64, to: i64) -> Vec<(i64, i64)> {
    (from..=to).map(|v| (v, v)).collect()
}

/// The rows of the tables of fixture `renamed_after_cut`
fn assert_renamed_after_cut(db: &Database) {
    assert_eq!(
        rows(db, "SELECT id, n FROM a ORDER BY id"),
        vec![(1000, 1000)]
    );
    assert_eq!(rows(db, "SELECT id, n FROM b ORDER BY id"), vec![(7, 7)]);
    assert_eq!(rows(db, "SELECT id, n FROM c ORDER BY id"), series(1, 101));
    assert_eq!(rows(db, "SELECT id, n FROM d ORDER BY id"), series(1, 40));
}

#[test]
fn tables_from_before_ids_move_to_id_directories_with_their_rows() {
    let dir = tempfile::tempdir().unwrap();
    fixture("renamed_after_cut", dir.path());
    let db = Database::open(&dsn(dir.path())).unwrap_or_else(|e| panic!("the open failed: {e}"));
    assert_renamed_after_cut(&db);
    db.close().unwrap();

    let dirs = table_dirs(dir.path());
    assert!(dirs.iter().all(|d| is_table_id(d)), "directories: {dirs:?}");
    assert!(!dir.path().join("table_ids.bin").exists());
    let db = Database::open(&dsn(dir.path())).unwrap_or_else(|e| panic!("the reopen failed: {e}"));
    assert_renamed_after_cut(&db);
}

#[cfg(feature = "test-failpoints")]
#[test]
fn an_open_that_crashed_after_its_first_move_moves_the_rest_to_the_same_ids() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let image = dir.path().join("image");
    fixture("renamed_after_cut", &db_dir);
    let (from, to) = (db_dir.clone(), image.clone());
    stoolap::test_failpoints::in_id_migration_after_a_move(move || crash_image(&from, &to));
    let db = Database::open(&dsn(&db_dir)).unwrap_or_else(|e| panic!("the open failed: {e}"));
    db.close().unwrap();
    let moved: Vec<String> = ["c", "d"].iter().map(|t| dir_of(&db_dir, t)).collect();

    assert!(image.join("table_ids.bin").exists());
    let unmoved = table_dirs(&image);
    assert!(
        unmoved.iter().filter(|d| is_table_id(d)).count() == 1,
        "the crash image holds one moved directory: {unmoved:?}"
    );
    let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("the reopen failed: {e}"));
    assert_renamed_after_cut(&db);
    db.close().unwrap();
    let again: Vec<String> = ["c", "d"].iter().map(|t| dir_of(&image, t)).collect();
    assert_eq!(
        again, moved,
        "the second open moved the directories to other ids"
    );
    assert!(!image.join("table_ids.bin").exists());
}

#[test]
fn an_open_whose_checkpoint_cannot_cut_keeps_the_moves_until_it_can() {
    let dir = tempfile::tempdir().unwrap();
    fixture("renamed_after_cut", dir.path());
    let volumes = dir.path().join("volumes");
    let [listed] = volume_files(&volumes.join("d")).try_into().unwrap();
    let aside = dir.path().join("aside.vol");
    std::fs::rename(&listed, &aside).unwrap();

    let error = match Database::open(&dsn(dir.path())) {
        Ok(_) => panic!("the open cut the log without a volume of d"),
        Err(e) => e.to_string(),
    };
    assert!(
        error.contains("'d'") && error.contains("could not cut"),
        "the error names neither the table nor the cut: {error}"
    );
    assert!(dir.path().join("table_ids.bin").exists());
    let moved = dir_of(dir.path(), "d");
    assert!(is_table_id(&moved), "d's directory did not move: {moved}");

    std::fs::rename(
        &aside,
        volumes.join(&moved).join(listed.file_name().unwrap()),
    )
    .unwrap();
    let db = Database::open(&dsn(dir.path())).unwrap_or_else(|e| panic!("the reopen failed: {e}"));
    assert_renamed_after_cut(&db);
    db.close().unwrap();
    assert_eq!(dir_of(dir.path(), "d"), moved);
    assert!(!dir.path().join("table_ids.bin").exists());
}

#[test]
fn a_table_with_two_directories_refuses_the_open_and_moves_nothing() {
    let dir = tempfile::tempdir().unwrap();
    fixture("sealed_before_ids", dir.path());
    crash_image(&dir.path().join("volumes/s"), &dir.path().join("volumes/x"));
    let before = tree(dir.path());

    let error = match Database::open(&dsn(dir.path())) {
        Ok(_) => panic!("the open chose one of two directories of s"),
        Err(e) => e.to_string(),
    };
    assert!(
        error.contains("'s'") && error.contains("volumes/s") && error.contains("volumes/x"),
        "the error names neither the table nor both directories: {error}"
    );
    assert_eq!(tree(dir.path()), before);
}

#[test]
fn a_directory_a_dropped_table_left_stays_and_the_new_table_keeps_its_rows() {
    let dir = tempfile::tempdir().unwrap();
    fixture("dropped_left_behind", dir.path());
    let left = tree(&dir.path().join("volumes/t"));
    let db = Database::open(&dsn(dir.path())).unwrap_or_else(|e| panic!("the open failed: {e}"));
    assert_eq!(rows(&db, "SELECT id, n FROM t ORDER BY id"), vec![(5, 5)]);
    db.close().unwrap();
    assert_eq!(tree(&dir.path().join("volumes/t")), left);
}

#[test]
fn a_rename_whose_record_a_crash_lost_keeps_the_rows_under_the_old_name() {
    let dir = tempfile::tempdir().unwrap();
    fixture("crashed_rename", dir.path());
    let db = Database::open(&dsn(dir.path())).unwrap_or_else(|e| panic!("the open failed: {e}"));
    assert_eq!(rows(&db, "SELECT id, n FROM s ORDER BY id"), series(1, 100));
    db.close().unwrap();
    assert!(is_table_id(&dir_of(dir.path(), "s")));
    assert!(!dir.path().join("volumes/t").exists());
}

fn open_fixture(name: &str, dir: &Path) -> Database {
    fixture(name, dir);
    Database::open(&dsn(dir)).unwrap_or_else(|e| panic!("{name}: the open failed: {e}"))
}

#[test]
fn a_checkpoint_published_before_its_manifests_keeps_the_rows_they_hold() {
    let dir = tempfile::tempdir().unwrap();
    let db = open_fixture("published_before_manifests", dir.path());
    assert_eq!(rows(&db, "SELECT id, n FROM a ORDER BY id"), series(1, 150));
}

#[test]
fn catalog_copies_written_among_rows_keep_each_tables_rows() {
    let dir = tempfile::tempdir().unwrap();
    let db = open_fixture("copies_among_rows", dir.path());
    for n in 0..120i64 {
        let rows_of = rows(&db, &format!("SELECT id, n FROM t{n:03} ORDER BY id"));
        assert_eq!(rows_of, series(1, n % 7 + 1), "table t{n:03}");
    }
}

#[test]
fn a_second_rename_that_crashed_before_its_record_keeps_the_rows() {
    let dir = tempfile::tempdir().unwrap();
    let db = open_fixture("renamed_twice_crashed", dir.path());
    assert_eq!(rows(&db, "SELECT id, n FROM b ORDER BY id"), series(1, 100));
}

#[test]
fn a_rename_that_crashed_into_a_dropped_name_keeps_the_rows() {
    let dir = tempfile::tempdir().unwrap();
    let db = open_fixture("crashed_rename_to_a_dropped_name", dir.path());
    assert_eq!(rows(&db, "SELECT id, n FROM s ORDER BY id"), series(1, 100));
}

#[test]
fn tables_named_like_the_binding_file_move_with_their_rows() {
    let dir = tempfile::tempdir().unwrap();
    let db = open_fixture("named_like_the_binding", dir.path());
    assert_eq!(
        rows(&db, "SELECT id, n FROM \"table_ids.bin\" ORDER BY id"),
        series(1, 30)
    );
    assert_eq!(
        rows(&db, "SELECT id, n FROM \"table_ids.tmp\" ORDER BY id"),
        series(1, 20)
    );
}

#[cfg(feature = "test-failpoints")]
#[test]
fn an_open_that_crashed_after_its_catalog_copies_gives_the_same_ids_again() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let image = dir.path().join("image");
    fixture("renamed_after_cut", &db_dir);
    let (from, to) = (db_dir.clone(), image.clone());
    stoolap::test_failpoints::after_catalog_copies_written(move || crash_image(&from, &to));
    let db = Database::open(&dsn(&db_dir)).unwrap_or_else(|e| panic!("the open failed: {e}"));
    db.close().unwrap();
    assert!(image.exists(), "the open wrote no catalog copies");

    let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("the reopen failed: {e}"));
    assert_renamed_after_cut(&db);
}

#[cfg(feature = "test-failpoints")]
#[test]
fn an_open_that_crashed_after_a_new_tables_files_replays_from_where_it_bound_the_ids() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let image = dir.path().join("image");
    fixture("checkpoint_unpublished", &db_dir);
    let (from, to) = (db_dir.clone(), image.clone());
    stoolap::test_failpoints::after_manifest_captured(move || crash_image(&from, &to));
    let db = Database::open(&dsn(&db_dir)).unwrap_or_else(|e| panic!("the open failed: {e}"));
    assert_eq!(rows(&db, "SELECT id, n FROM a ORDER BY id"), series(1, 150));
    db.close().unwrap();
    assert!(image.exists(), "the open made no table files");

    let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("the reopen failed: {e}"));
    assert_eq!(rows(&db, "SELECT id, n FROM a ORDER BY id"), series(1, 150));
    assert_eq!(count(&db, "b"), 0);
}

#[test]
fn rows_sealed_without_a_boundary_before_a_published_one_keep() {
    let dir = tempfile::tempdir().unwrap();
    let mut expected = series(1, 100);
    expected.push((1000, 1000));
    let db = open_fixture("uncut_then_published", dir.path());
    assert_eq!(rows(&db, "SELECT id, n FROM a ORDER BY id"), expected);
    db.close().unwrap();

    let db = Database::open(&dsn(dir.path())).unwrap();
    assert_eq!(
        rows(&db, "SELECT id, n FROM a ORDER BY id"),
        expected,
        "after reopening"
    );
}

#[test]
fn a_table_sealed_without_a_boundary_after_a_straddled_cut_opens_with_every_row() {
    let dir = tempfile::tempdir().unwrap();
    let mut b = series(1, 50);
    b.push((1000, 1000));
    let db = open_fixture("straddled_then_unbounded", dir.path());
    assert_eq!(rows(&db, "SELECT id, n FROM a ORDER BY id"), series(1, 150));
    assert_eq!(rows(&db, "SELECT id, n FROM b ORDER BY id"), b);
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_snapshot_migration_that_crashed_between_manifests_of_a_cut_at_the_old_boundary_migrates_again()
{
    use stoolap::test_failpoints;

    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let image = dir.path().join("image");
    fixture("snapshot_at_the_log_end", &db_dir);
    let (from, to) = (db_dir.clone(), image.clone());
    test_failpoints::after_checkpoint_managers_taken(move || {
        test_failpoints::after_manifest_captured(move || {
            test_failpoints::after_manifest_captured(move || crash_image(&from, &to))
        })
    });
    let db = Database::open(&dsn(&db_dir)).unwrap_or_else(|e| panic!("the open failed: {e}"));
    db.close().unwrap();
    assert!(image.join("snapshots").exists(), "no crash image taken");

    let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("the reopen failed: {e}"));
    assert_eq!(rows(&db, "SELECT id, n FROM a ORDER BY id"), series(1, 100));
    assert_eq!(rows(&db, "SELECT id, n FROM b ORDER BY id"), series(1, 50));
}

#[cfg(feature = "test-failpoints")]
#[test]
fn an_open_that_crashed_while_its_cut_removed_log_files_replays_from_the_cut() {
    use stoolap::test_failpoints;

    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let image = dir.path().join("image");
    fixture("rotated_after_cut", &db_dir);
    let (from, to) = (db_dir.clone(), image.clone());
    test_failpoints::after_checkpoint_manifests_persisted(move || {
        test_failpoints::after_old_wal_file_removed(move || crash_image(&from, &to))
    });
    let db = Database::open(&dsn(&db_dir)).unwrap_or_else(|e| panic!("the open failed: {e}"));
    db.close().unwrap();
    assert!(image.exists(), "the cut removed no log file");

    let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("the reopen failed: {e}"));
    assert_eq!(rows(&db, "SELECT id, n FROM a ORDER BY id"), series(1, 150));
    assert_eq!(rows(&db, "SELECT id, n FROM c ORDER BY id"), series(1, 100));
}

#[test]
fn rows_sealed_without_a_boundary_after_their_cuts_tables_were_dropped_keep() {
    let dir = tempfile::tempdir().unwrap();
    let mut b = series(1, 50);
    b.push((1000, 1000));
    let db = open_fixture("dropped_then_unbounded", dir.path());
    assert_eq!(rows(&db, "SELECT id, n FROM b ORDER BY id"), b);
    assert!(
        db.query("SELECT COUNT(*) FROM a", ()).is_err(),
        "the dropped table came back"
    );
}

#[test]
fn rows_sealed_without_a_boundary_under_a_name_a_lost_rename_moved_keep() {
    let dir = tempfile::tempdir().unwrap();
    fixture("uncut_then_published", dir.path());
    // The rename moved the directory, and a crash lost its record
    std::fs::rename(dir.path().join("volumes/a"), dir.path().join("volumes/b")).unwrap();
    let mut expected = series(1, 100);
    expected.push((1000, 1000));
    let db = Database::open(&dsn(dir.path())).unwrap_or_else(|e| panic!("the open failed: {e}"));
    assert_eq!(rows(&db, "SELECT id, n FROM a ORDER BY id"), expected);
}

/// A crash image of the migration of `last_table_dropped`, taken when its
/// cut removed the log file that holds the drop
#[cfg(feature = "test-failpoints")]
fn migrated_until_the_drop_was_cut(dir: &Path) -> PathBuf {
    use stoolap::test_failpoints;

    let db_dir = dir.join("db");
    let image = dir.join("image");
    fixture("last_table_dropped", &db_dir);
    let (from, to) = (db_dir.clone(), image.clone());
    test_failpoints::after_checkpoint_manifests_persisted(move || {
        test_failpoints::after_old_wal_file_removed(move || crash_image(&from, &to))
    });
    let db = Database::open(&dsn(&db_dir)).unwrap_or_else(|e| panic!("the open failed: {e}"));
    db.close().unwrap();
    assert!(image.join("snapshots").exists(), "no crash image taken");
    image
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_snapshot_migration_that_crashed_after_its_cut_keeps_a_table_the_log_dropped_dropped() {
    let dir = tempfile::tempdir().unwrap();
    let image = migrated_until_the_drop_was_cut(dir.path());

    let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("the reopen failed: {e}"));
    assert!(
        db.query("SELECT COUNT(*) FROM a", ()).is_err(),
        "the dropped table came back"
    );
    assert!(!image.join("snapshots").exists(), "the snapshots stayed");
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_dropped_table_stays_dropped_beside_a_directory_without_a_manifest() {
    let dir = tempfile::tempdir().unwrap();
    let image = migrated_until_the_drop_was_cut(dir.path());
    // As the dropped table's files may stand, their manifest gone first
    std::fs::create_dir_all(image.join("volumes/0123456789abcdef0123456789abcdef")).unwrap();

    let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("the reopen failed: {e}"));
    assert!(
        db.query("SELECT COUNT(*) FROM a", ()).is_err(),
        "the dropped table came back"
    );
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_snapshot_migration_whose_copies_open_the_log_reopens_after_its_snapshots_went() {
    use stoolap::test_failpoints;

    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let image = dir.path().join("image");
    fixture("snapshot_at_the_log_end", &db_dir);
    for entry in std::fs::read_dir(db_dir.join("wal")).unwrap() {
        std::fs::remove_file(entry.unwrap().path()).unwrap();
    }
    // Snapshots that name no source LSN, as files before format 3 do
    for table in ["a", "b"] {
        for entry in std::fs::read_dir(db_dir.join("snapshots").join(table)).unwrap() {
            let path = entry.unwrap().path();
            let mut bytes = std::fs::read(&path).unwrap();
            bytes[28..36].copy_from_slice(&0u64.to_le_bytes());
            let body = bytes.len() - 4;
            let crc = crc32fast::hash(&bytes[..body]);
            bytes[body..].copy_from_slice(&crc.to_le_bytes());
            std::fs::write(&path, bytes).unwrap();
        }
    }
    let (from, to) = (db_dir.clone(), image.clone());
    test_failpoints::after_checkpoint_managers_taken(move || {
        test_failpoints::after_checkpoint_managers_taken(move || crash_image(&from, &to))
    });
    let db = Database::open(&dsn(&db_dir)).unwrap_or_else(|e| panic!("the open failed: {e}"));
    db.close().unwrap();
    assert!(image.exists(), "the open ran no second checkpoint");
    assert!(
        !image.join("snapshots").exists(),
        "the migration kept snapshots/"
    );

    let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("the reopen failed: {e}"));
    assert_eq!(rows(&db, "SELECT id, n FROM a ORDER BY id"), series(1, 100));
    assert_eq!(rows(&db, "SELECT id, n FROM b ORDER BY id"), series(1, 50));
}

#[cfg(unix)]
#[test]
fn a_snapshots_directory_that_cannot_be_listed_fails_the_open() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().unwrap();
    fixture("snapshot_at_the_log_end", dir.path());
    let snapshots = dir.path().join("snapshots");
    std::fs::set_permissions(&snapshots, std::fs::Permissions::from_mode(0o000)).unwrap();
    if std::fs::read_dir(&snapshots).is_ok() {
        // Permissions do not hold this user back
        std::fs::set_permissions(&snapshots, std::fs::Permissions::from_mode(0o755)).unwrap();
        return;
    }

    let hidden = Database::open(&dsn(dir.path()));
    std::fs::set_permissions(&snapshots, std::fs::Permissions::from_mode(0o755)).unwrap();
    assert!(hidden.is_err(), "the open went on without the snapshots");
    drop(hidden);

    let db = Database::open(&dsn(dir.path())).unwrap_or_else(|e| panic!("the reopen failed: {e}"));
    assert_eq!(rows(&db, "SELECT id, n FROM a ORDER BY id"), series(1, 100));
    assert_eq!(rows(&db, "SELECT id, n FROM b ORDER BY id"), series(1, 50));
}

#[test]
fn a_replay_started_early_for_unbounded_rows_keeps_an_id_counter_only_the_log_holds() {
    let dir = tempfile::tempdir().unwrap();
    let db = open_fixture("counter_before_unbounded", dir.path());
    assert_eq!(rows(&db, "SELECT id, n FROM a ORDER BY id"), series(1, 100));
    assert_eq!(
        rows(&db, "SELECT id, n FROM d ORDER BY id"),
        vec![(1000, 1000)]
    );
    db.execute("INSERT INTO c (n) VALUES (2)", ()).unwrap();
    assert_eq!(
        rows(&db, "SELECT id, n FROM c ORDER BY id"),
        vec![(2, 2)],
        "an id given before was given again"
    );
}

#[test]
fn a_replay_started_early_for_unbounded_rows_keeps_a_view_only_the_log_holds() {
    let dir = tempfile::tempdir().unwrap();
    let db = open_fixture("view_before_unbounded", dir.path());
    assert_eq!(rows(&db, "SELECT id, n FROM a ORDER BY id"), series(1, 100));
    assert_eq!(
        rows(&db, "SELECT id, n FROM d ORDER BY id"),
        vec![(1000, 1000)]
    );
    assert_eq!(count(&db, "v"), 1, "the view is gone");
}

#[test]
fn rows_sealed_without_a_boundary_under_a_dropped_tables_name_keep() {
    let dir = tempfile::tempdir().unwrap();
    let mut expected = series(1, 50);
    expected.push((1000, 1000));
    let db = open_fixture("recreated_then_unbounded", dir.path());
    assert_eq!(rows(&db, "SELECT id, n FROM a ORDER BY id"), expected);
}

#[test]
fn rows_sealed_without_a_boundary_beside_a_rolled_back_create_keep() {
    let dir = tempfile::tempdir().unwrap();
    let mut expected = series(1, 100);
    expected.push((1000, 1000));
    let db = open_fixture("rolled_back_create_then_unbounded", dir.path());
    assert_eq!(rows(&db, "SELECT id, n FROM a ORDER BY id"), expected);
    assert!(db.query("SELECT COUNT(*) FROM x", ()).is_err());
}

#[test]
fn a_table_created_before_a_boundary_published_without_its_copies_stays() {
    let dir = tempfile::tempdir().unwrap();
    let db = open_fixture("created_before_an_uncopied_boundary", dir.path());
    assert_eq!(count(&db, "b"), 0);
    assert!(
        db.query("SELECT COUNT(*) FROM a", ()).is_err(),
        "the dropped table came back"
    );
}

/// A first snapshot of v0.3.7 whose metadata was never written holds what
/// v0.3.7 itself finds on reopening it: the rows each of its builds
/// answered for the table, None for a table it did not find
#[test]
fn a_first_snapshot_without_its_metadata_opens_as_v0_3_7_opens_it() {
    type Answers = Vec<(&'static str, Option<Vec<(i64, i64)>>)>;
    let cases: Vec<(&str, Option<&str>, Answers)> = vec![
        (
            "first_snapshot_uncommitted",
            None,
            vec![
                ("c", Some(series(1, 100))),
                ("b", Some(series(1, 50))),
                ("a", None),
            ],
        ),
        (
            "first_snapshot_uncommitted",
            Some("b"),
            vec![("c", Some(series(1, 100))), ("b", None), ("a", None)],
        ),
        (
            "snapshot_at_the_log_end",
            Some("b"),
            vec![("a", Some(series(1, 100))), ("b", None)],
        ),
        (
            "recordless_table_beside_a_logged_one",
            None,
            vec![("a", Some(series(1, 100))), ("b", Some(series(1, 50)))],
        ),
        (
            "recordless_table_after_a_dropped_one",
            None,
            vec![("t", Some(vec![(7, 70)]))],
        ),
        (
            "recreated_in_a_transaction",
            None,
            vec![("t", Some(vec![]))],
        ),
        (
            "dropped_after_an_unrecorded_snapshot",
            None,
            vec![("t", None), ("k", Some(series(1, 3)))],
        ),
        (
            "renamed_then_its_name_taken",
            None,
            vec![("a", Some(vec![(5, 5)])), ("b", Some(vec![(1, 1), (9, 9)]))],
        ),
        (
            "row_at_the_snapshot_lsn",
            None,
            vec![("t", Some(vec![(1, 1), (2, 2)]))],
        ),
        (
            "renamed_at_the_snapshot_lsn",
            None,
            vec![("b", Some(vec![(1, 1)])), ("a", None)],
        ),
        (
            "rows_after_an_unrecorded_snapshot",
            None,
            vec![
                ("a", Some(vec![(1, 1), (2, 2)])),
                ("b", Some(vec![(1, 1), (2, 2)])),
            ],
        ),
        (
            "rows_after_an_unrecorded_snapshot",
            Some("b"),
            vec![("a", Some(vec![(1, 1), (2, 2)])), ("b", None)],
        ),
        (
            "retyped_without_a_creating_record",
            None,
            vec![("a", Some(vec![(1, 1)])), ("b", None)],
        ),
    ];
    for (name, file_not_renamed, answers) in cases {
        let dir = tempfile::tempdir().unwrap();
        fixture(name, dir.path());
        let snapshots = dir.path().join("snapshots");
        if let Some(table) = file_not_renamed {
            for entry in std::fs::read_dir(snapshots.join(table)).unwrap() {
                let path = entry.unwrap().path();
                std::fs::rename(&path, path.with_extension("bin.tmp")).unwrap();
            }
        }
        let _ = std::fs::remove_file(snapshots.join("snapshot_meta.bin"));
        for round in ["the open", "the reopen"] {
            let db = Database::open(&dsn(dir.path()))
                .unwrap_or_else(|e| panic!("{name}, {file_not_renamed:?}: {round} failed: {e}"));
            for (table, answer) in &answers {
                let sql = format!("SELECT id, n FROM {table} ORDER BY id");
                let at = format!("{name}, {file_not_renamed:?}, table {table}, {round}");
                match answer {
                    Some(expected) => assert_eq!(&rows(&db, &sql), expected, "{at}"),
                    None => assert!(db.query(&sql, ()).is_err(), "{at}: it is there"),
                }
            }
            db.close().unwrap();
            assert!(!snapshots.exists(), "{name}: the snapshots stayed");
        }
    }
}

/// The images of a table v0.3.7 dropped in a transaction, which it does
/// not log, and created again: v0.3.7 reopens each with (2, 2) alone
const CREATED_AGAIN: [&str; 5] = [
    "dropped_unlogged_then_created",
    "dropped_unlogged_then_created_in_the_log",
    "dropped_unlogged_then_created_after_a_snapshot_at_0",
    "dropped_unlogged_then_created_after_an_empty_snapshot",
    "dropped_unlogged_then_created_before_a_snapshot_cut_short",
];

#[test]
fn a_table_created_again_after_a_drop_v0_3_7_did_not_log_holds_its_new_rows_alone() {
    let mut wrong = Vec::new();
    for name in CREATED_AGAIN {
        let dir = tempfile::tempdir().unwrap();
        fixture(name, dir.path());
        for round in ["the open", "the reopen"] {
            let db = Database::open(&dsn(dir.path()))
                .unwrap_or_else(|e| panic!("{name}: {round} failed: {e}"));
            let held = rows(&db, "SELECT id, n FROM t ORDER BY id");
            if held != vec![(2, 2)] {
                wrong.push(format!("{name}, {round}: {held:?}"));
            }
            db.close().unwrap();
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_table_created_again_reads_the_same_after_a_crash_past_the_catalog_copies() {
    let mut wrong = Vec::new();
    for name in CREATED_AGAIN {
        let dir = tempfile::tempdir().unwrap();
        let db_dir = dir.path().join("db");
        let image = dir.path().join("image");
        fixture(name, &db_dir);
        let (from, to) = (db_dir.clone(), image.clone());
        stoolap::test_failpoints::after_catalog_copies_written(move || crash_image(&from, &to));
        let db = Database::open(&dsn(&db_dir)).unwrap();
        assert!(image.exists(), "{name}: the open wrote no catalog copy");
        db.close().unwrap();

        match Database::open(&dsn(&image)) {
            Ok(db) => {
                let held = rows(&db, "SELECT id, n FROM t ORDER BY id");
                if held != vec![(2, 2)] {
                    wrong.push(format!("{name}: {held:?}"));
                }
            }
            Err(e) => wrong.push(format!("{name}: the reopen failed: {e}")),
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn a_table_made_anew_on_its_creating_record_keeps_the_foreign_key_that_refers_to_it() {
    let dir = tempfile::tempdir().unwrap();
    let db = open_fixture("parent_created_as_a_snapshot_began", dir.path());
    assert_eq!(rows(&db, "SELECT id, n FROM p ORDER BY id"), vec![(1, 1)]);
    assert!(
        db.execute("INSERT INTO c VALUES (1, 5)", ()).is_err(),
        "the foreign key is gone"
    );
    db.execute("INSERT INTO c VALUES (2, 1)", ()).unwrap();
    assert_eq!(
        rows(&db, "SELECT id, parent_id FROM c ORDER BY id"),
        vec![(2, 1)]
    );
}

#[test]
fn a_catalog_copy_of_v0_4_0_beside_a_backup_read_as_snapshots_keeps_the_rows() {
    let dir = tempfile::tempdir().unwrap();
    let db = open_fixture("backup_read_as_snapshots", dir.path());
    assert_eq!(
        rows(&db, "SELECT id, n FROM t ORDER BY id"),
        vec![(1, 1), (2, 2)]
    );
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_published_cut_stands_beside_a_directory_without_a_manifest() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let image = dir.path().join("image");
    fixture("log_cut_then_last_table_dropped", &db_dir);
    let (from, to) = (db_dir.clone(), image.clone());
    stoolap::test_failpoints::after_checkpoint_published(move || crash_image(&from, &to));
    let db = Database::open(&dsn(&db_dir)).unwrap_or_else(|e| panic!("the open failed: {e}"));
    db.close().unwrap();
    assert!(image.exists(), "the migration published no cut");
    // As the dropped table's files may stand, their manifest gone first
    std::fs::create_dir_all(image.join("volumes/0123456789abcdef0123456789abcdef")).unwrap();

    let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("the reopen failed: {e}"));
    assert!(
        db.query("SELECT COUNT(*) FROM a", ()).is_err(),
        "the dropped table came back"
    );
}

#[cfg(feature = "test-failpoints")]
#[test]
fn the_snapshots_of_a_published_cut_stay_while_a_manifest_does_not_read() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let image = dir.path().join("image");
    fixture("snapshot_at_the_log_end", &db_dir);
    let (from, to) = (db_dir.clone(), image.clone());
    stoolap::test_failpoints::after_checkpoint_published(move || crash_image(&from, &to));
    let db = Database::open(&dsn(&db_dir)).unwrap_or_else(|e| panic!("the open failed: {e}"));
    db.close().unwrap();
    assert!(image.join("snapshots").exists(), "no crash image taken");
    let manifest = std::fs::read_dir(image.join("volumes"))
        .unwrap()
        .map(|entry| entry.unwrap().path().join("manifest.bin"))
        .find(|path| path.exists())
        .expect("the cut wrote no manifest");
    std::fs::write(&manifest, b"not a manifest").unwrap();

    assert!(
        Database::open(&dsn(&image)).is_err(),
        "the open read a manifest that is none"
    );
    assert!(
        image.join("snapshots/a").exists() && image.join("snapshots/b").exists(),
        "the snapshots went before the volumes were found"
    );
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_restore_that_crashed_after_its_checkpoint_was_published_reopens() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let image = dir.path().join("image");
    let db = Database::open(&dsn(&db_dir)).unwrap();
    for sql in [
        "CREATE TABLE a (id INTEGER PRIMARY KEY, n INTEGER)",
        "INSERT INTO a VALUES (1, 1), (2, 2)",
        "PRAGMA SNAPSHOT",
        "CREATE VIEW v AS SELECT id FROM a",
        "INSERT INTO a VALUES (3, 3)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let (from, to) = (db_dir.clone(), image.clone());
    stoolap::test_failpoints::after_checkpoint_published(move || crash_image(&from, &to));
    db.restore_snapshot(None).unwrap();
    assert!(image.exists(), "the restore published no checkpoint");
    db.close().unwrap();

    let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("the reopen failed: {e}"));
    assert_eq!(rows(&db, "SELECT id, n FROM a ORDER BY id"), series(1, 2));
    assert!(
        db.query("SELECT COUNT(*) FROM v", ()).is_err(),
        "a view from after the backup came back"
    );
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_view_a_restore_removed_stays_gone_once_the_last_table_is_dropped() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let image = dir.path().join("image");
    let second = dir.path().join("second");
    let db = Database::open(&dsn(&db_dir)).unwrap();
    for sql in [
        "CREATE TABLE a (id INTEGER PRIMARY KEY, n INTEGER)",
        "INSERT INTO a VALUES (1, 1), (2, 2)",
        "PRAGMA SNAPSHOT",
        "CREATE VIEW v AS SELECT 1 AS one",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let (from, to) = (db_dir.clone(), image.clone());
    stoolap::test_failpoints::after_checkpoint_published(move || crash_image(&from, &to));
    db.restore_snapshot(None).unwrap();
    assert!(image.exists(), "the restore published no checkpoint");
    db.close().unwrap();

    let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("the reopen failed: {e}"));
    assert!(db.query("SELECT one FROM v", ()).is_err(), "at the reopen");
    db.execute("DROP TABLE a", ()).unwrap();
    crash_image(&image, &second);
    db.close().unwrap();

    let db = Database::open(&dsn(&second)).unwrap_or_else(|e| panic!("the second open: {e}"));
    assert!(
        db.query("SELECT one FROM v", ()).is_err(),
        "a view from after the backup came back"
    );
    assert!(
        db.query("SELECT id FROM a", ()).is_err(),
        "the dropped table came back"
    );
}

#[test]
fn a_table_whose_manifest_a_first_checkpoint_did_not_reach_keeps_its_rows() {
    let dir = tempfile::tempdir().unwrap();
    let db = open_fixture("manifests_cut_short", dir.path());
    assert_eq!(rows(&db, "SELECT id, n FROM a ORDER BY id"), series(1, 100));
    assert_eq!(rows(&db, "SELECT id, n FROM b ORDER BY id"), series(1, 50));
    db.close().unwrap();

    let db = Database::open(&dsn(dir.path())).unwrap_or_else(|e| panic!("the reopen failed: {e}"));
    assert_eq!(
        rows(&db, "SELECT id, n FROM b ORDER BY id"),
        series(1, 50),
        "after reopening"
    );
}

#[test]
fn a_catalog_copy_keeps_the_rows_of_its_table_when_checkpoint_meta_is_lost() {
    let dir = tempfile::tempdir().unwrap();
    fixture("manifests_cut_short", dir.path());
    std::fs::remove_file(dir.path().join("wal").join("checkpoint.meta")).unwrap();
    for round in ["the open", "the reopen"] {
        let db = Database::open(&dsn(dir.path())).unwrap_or_else(|e| panic!("{round} failed: {e}"));
        assert_eq!(
            rows(&db, "SELECT id, n FROM a ORDER BY id"),
            series(1, 100),
            "{round}"
        );
        assert_eq!(
            rows(&db, "SELECT id, n FROM b ORDER BY id"),
            series(1, 50),
            "{round}"
        );
        db.close().unwrap();
    }
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_catalog_copy_keeps_its_rows_without_checkpoint_meta_after_a_crash_past_the_copies() {
    let dir = tempfile::tempdir().unwrap();
    let (db_dir, image) = (dir.path().join("db"), dir.path().join("image"));
    fixture("manifests_cut_short", &db_dir);
    std::fs::remove_file(db_dir.join("wal").join("checkpoint.meta")).unwrap();
    let (from, to) = (db_dir.clone(), image.clone());
    stoolap::test_failpoints::after_catalog_copies_written(move || crash_image(&from, &to));
    let db = Database::open(&dsn(&db_dir)).unwrap();
    assert!(image.exists(), "the open wrote no catalog copy");
    db.close().unwrap();

    let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("the reopen failed: {e}"));
    assert_eq!(rows(&db, "SELECT id, n FROM a ORDER BY id"), series(1, 100));
    assert_eq!(rows(&db, "SELECT id, n FROM b ORDER BY id"), series(1, 50));
}

#[test]
fn an_index_whose_copy_a_checkpoint_did_not_reach_still_holds() {
    let dir = tempfile::tempdir().unwrap();
    let db = open_fixture("index_copy_cut_short", dir.path());
    db.execute("INSERT INTO b VALUES (1, 5)", ()).unwrap();
    assert!(
        db.execute("INSERT INTO b VALUES (2, 5)", ()).is_err(),
        "the unique index is gone"
    );
}

#[test]
fn volumes_without_a_manifest_under_a_name_no_table_has_lose_no_row() {
    for name in ["c", "deadbeefdeadbeefdeadbeefdeadbeef"] {
        let dir = tempfile::tempdir().unwrap();
        fixture("manifests_cut_short", dir.path());
        let volumes = dir.path().join("volumes");
        std::fs::rename(volumes.join("b"), volumes.join(name)).unwrap();
        let db = Database::open(&dsn(dir.path()))
            .unwrap_or_else(|e| panic!("{name}: the open failed: {e}"));
        assert_eq!(
            rows(&db, "SELECT id, n FROM a ORDER BY id"),
            series(1, 100),
            "{name}"
        );
        assert_eq!(
            rows(&db, "SELECT id, n FROM b ORDER BY id"),
            series(1, 50),
            "{name}"
        );
    }
}

#[test]
fn an_index_whose_copy_a_checkpoint_did_not_reach_holds_after_a_column_was_added() {
    let dir = tempfile::tempdir().unwrap();
    let db = open_fixture("index_copy_cut_short_after_a_column", dir.path());
    db.execute("INSERT INTO b VALUES (1, 5, 0)", ()).unwrap();
    assert!(
        db.execute("INSERT INTO b VALUES (2, 5, 0)", ()).is_err(),
        "the unique index is gone"
    );
}

#[test]
fn an_index_whose_copy_a_checkpoint_did_not_reach_holds_after_a_log_rotation() {
    let dir = tempfile::tempdir().unwrap();
    let db = open_fixture("index_copy_cut_short_after_a_rotation", dir.path());
    assert_eq!(rows(&db, "SELECT id, n FROM b ORDER BY id"), series(1, 200));
    assert!(
        db.execute("INSERT INTO b VALUES (1000, 5)", ()).is_err(),
        "the unique index is gone"
    );
}

#[test]
fn an_id_on_another_table_does_not_vouch_for_a_table_from_before_ids() {
    let dir = tempfile::tempdir().unwrap();
    let mut expected = series(1, 100);
    expected.push((1000, 1000));
    let db = open_fixture("id_beside_unbounded", dir.path());
    assert_eq!(rows(&db, "SELECT id, n FROM a ORDER BY id"), expected);
    assert_eq!(rows(&db, "SELECT id, n FROM z ORDER BY id"), vec![(1, 1)]);
    db.close().unwrap();

    let db = Database::open(&dsn(dir.path())).unwrap_or_else(|e| panic!("the reopen failed: {e}"));
    assert_eq!(
        rows(&db, "SELECT id, n FROM a ORDER BY id"),
        expected,
        "after reopening"
    );
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_table_a_snapshot_migration_left_out_stays_out_once_the_last_table_is_dropped() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let image = dir.path().join("image");
    let second = dir.path().join("second");
    fixture("snapshot_at_the_log_end", &db_dir);
    let snapshots = db_dir.join("snapshots");
    for entry in std::fs::read_dir(snapshots.join("b")).unwrap() {
        let path = entry.unwrap().path();
        std::fs::rename(&path, path.with_extension("bin.tmp")).unwrap();
    }
    std::fs::remove_file(snapshots.join("snapshot_meta.bin")).unwrap();
    let (from, to) = (db_dir.clone(), image.clone());
    stoolap::test_failpoints::after_checkpoint_published(move || crash_image(&from, &to));
    let db = Database::open(&dsn(&db_dir)).unwrap();
    assert!(image.exists(), "the open published no checkpoint");
    db.close().unwrap();

    let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("the reopen failed: {e}"));
    assert_eq!(rows(&db, "SELECT id, n FROM a ORDER BY id"), series(1, 100));
    db.execute("DROP TABLE a", ()).unwrap();
    crash_image(&image, &second);
    db.close().unwrap();

    let db = Database::open(&dsn(&second)).unwrap_or_else(|e| panic!("the second open: {e}"));
    for table in ["a", "b"] {
        let sql = format!("SELECT id FROM {table}");
        assert!(db.query(&sql, ()).is_err(), "table {table} came back");
    }
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_backup_taken_after_a_snapshot_migration_s_cut_was_published_stays() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let image = dir.path().join("image");
    fixture("snapshot_at_the_log_end", &db_dir);
    let (from, to) = (db_dir.clone(), image.clone());
    stoolap::test_failpoints::after_checkpoint_published(move || crash_image(&from, &to));
    let db = Database::open(&dsn(&db_dir)).unwrap();
    assert!(image.exists(), "the open published no checkpoint");
    db.close().unwrap();

    let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("the reopen failed: {e}"));
    db.execute("PRAGMA SNAPSHOT", ()).unwrap();
    db.execute("INSERT INTO a VALUES (1000, 1000)", ()).unwrap();
    db.close().unwrap();

    let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("the second open: {e}"));
    db.restore_snapshot(None)
        .unwrap_or_else(|e| panic!("the backup is gone: {e}"));
    assert_eq!(rows(&db, "SELECT id, n FROM a ORDER BY id"), series(1, 100));
    assert_eq!(rows(&db, "SELECT id, n FROM b ORDER BY id"), series(1, 50));
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_restore_cut_short_after_its_manifests_reopens_beside_a_binding_of_an_older_cut() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let image = dir.path().join("image");
    let second = dir.path().join("second");
    fixture("snapshot_at_the_log_end", &db_dir);
    let (from, to) = (db_dir.clone(), image.clone());
    stoolap::test_failpoints::after_checkpoint_published(move || crash_image(&from, &to));
    let db = Database::open(&dsn(&db_dir)).unwrap();
    assert!(image.exists(), "the open published no checkpoint");
    db.close().unwrap();

    let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("the reopen failed: {e}"));
    db.execute("PRAGMA SNAPSHOT", ()).unwrap();
    db.execute("INSERT INTO a VALUES (1000, 1000)", ()).unwrap();
    let (from, to) = (image.clone(), second.clone());
    stoolap::test_failpoints::after_checkpoint_manifests_persisted(move || crash_image(&from, &to));
    db.restore_snapshot(None).unwrap();
    assert!(second.exists(), "the restore wrote no manifest");
    db.close().unwrap();

    let db = Database::open(&dsn(&second)).unwrap_or_else(|e| panic!("the second open: {e}"));
    assert_eq!(rows(&db, "SELECT id, n FROM a ORDER BY id"), series(1, 100));
    assert_eq!(rows(&db, "SELECT id, n FROM b ORDER BY id"), series(1, 50));
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_manifest_a_dropped_table_left_does_not_move_the_start_of_a_published_cut() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let image = dir.path().join("image");
    fixture("dropped_left_behind", &db_dir);
    let (from, to) = (db_dir.clone(), image.clone());
    stoolap::test_failpoints::after_checkpoint_published(move || crash_image(&from, &to));
    let db = Database::open(&dsn(&db_dir)).unwrap();
    assert!(image.exists(), "the open published no checkpoint");
    db.close().unwrap();

    let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("the reopen failed: {e}"));
    assert_eq!(rows(&db, "SELECT id, n FROM t ORDER BY id"), vec![(5, 5)]);
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_log_file_a_cut_could_not_remove_keeps_the_binding_that_vouches_for_the_cut() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let image = dir.path().join("image");
    fixture("snapshot_at_the_log_end", &db_dir);
    let snapshots = db_dir.join("snapshots");
    for entry in std::fs::read_dir(snapshots.join("b")).unwrap() {
        let path = entry.unwrap().path();
        std::fs::rename(&path, path.with_extension("bin.tmp")).unwrap();
    }
    std::fs::remove_file(snapshots.join("snapshot_meta.bin")).unwrap();
    stoolap::test_failpoints::keep_old_wal_files(true);
    let db = Database::open(&dsn(&db_dir)).unwrap();
    db.execute("DROP TABLE a", ()).unwrap();
    crash_image(&db_dir, &image);
    db.close().unwrap();
    stoolap::test_failpoints::keep_old_wal_files(false);

    let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("the reopen failed: {e}"));
    for table in ["a", "b"] {
        let sql = format!("SELECT id FROM {table}");
        assert!(db.query(&sql, ()).is_err(), "table {table} came back");
    }
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_migration_whose_cut_was_published_reopens_beside_volumes_without_a_manifest() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let image = dir.path().join("image");
    fixture("manifests_cut_short", &db_dir);
    let (from, to) = (db_dir.clone(), image.clone());
    stoolap::test_failpoints::after_checkpoint_published(move || crash_image(&from, &to));
    let db = Database::open(&dsn(&db_dir)).unwrap();
    assert!(image.exists(), "the open published no checkpoint");
    db.close().unwrap();

    let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("the reopen failed: {e}"));
    assert_eq!(rows(&db, "SELECT id, n FROM a ORDER BY id"), series(1, 100));
    assert_eq!(rows(&db, "SELECT id, n FROM b ORDER BY id"), series(1, 50));
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_binding_beside_an_unreadable_checkpoint_boundary_refuses_the_open() {
    let dir = tempfile::tempdir().unwrap();
    let image = migrated_until_the_drop_was_cut(dir.path());
    let meta = image.join("wal/checkpoint.meta");
    let mut bytes = std::fs::read(&meta).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0xff;
    std::fs::write(&meta, &bytes).unwrap();
    let before = tree(&image);

    assert!(
        Database::open(&dsn(&image)).is_err(),
        "the open took the published cut for none"
    );
    assert_eq!(tree(&image), before, "the refused open changed files");
}

#[test]
fn rows_sealed_without_a_boundary_beside_a_retyped_and_dropped_table_keep() {
    let dir = tempfile::tempdir().unwrap();
    let mut expected = series(1, 100);
    expected.push((1000, 1000));
    let db = open_fixture("retyped_then_dropped_beside_unbounded", dir.path());
    assert_eq!(rows(&db, "SELECT id, n FROM a ORDER BY id"), expected);
    assert!(db.query("SELECT COUNT(*) FROM t", ()).is_err());
}
