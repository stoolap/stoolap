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

//! A table created before table ids moves to a directory named by an id at
//! an open that finds the files holding the whole database; any other
//! database opens by name and moves at the open after its next clean close

use std::path::Path;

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

/// A copy of a fixture database a build from before table ids wrote
fn fixture(name: &str, to: &Path) {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/table_ids");
    crash_image(&fixtures.join(name), to);
}

/// The names of the table directories under `volumes/`, sorted
fn table_dirs(db_dir: &Path) -> Vec<String> {
    let mut dirs: Vec<String> = std::fs::read_dir(db_dir.join("volumes"))
        .unwrap()
        .map(|e| e.unwrap())
        .filter(|e| e.path().is_dir())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    dirs.sort();
    dirs
}

fn is_id(name: &str) -> bool {
    name.len() == 32 && name.bytes().all(|b| b.is_ascii_hexdigit())
}

fn hundred() -> Vec<(i64, i64)> {
    (1..=100).map(|v| (v, v)).collect()
}

/// What the `closed_by_*` fixtures hold, read through the table, its index and its view
fn assert_closed_fixture(db: &Database, when: &str) {
    assert_eq!(
        rows(db, "SELECT id, n FROM s ORDER BY id"),
        hundred(),
        "{when}"
    );
    assert_eq!(
        rows(db, "SELECT id, n FROM s WHERE n = 42"),
        [(42, 42)],
        "{when}"
    );
    assert_eq!(
        rows(db, "SELECT id, n FROM low ORDER BY id"),
        [(1, 1), (2, 2), (3, 3)],
        "{when}"
    );
    assert_eq!(count(db, "e"), 0, "{when}");
}

#[test]
fn a_database_an_earlier_release_closed_moves_its_tables_under_ids() {
    for release in ["closed_by_v0_4_0", "closed_by_v0_4_2", "closed_by_v0_5_1"] {
        let dir = tempfile::tempdir().unwrap();
        let db_dir = dir.path().join("db");
        let image = dir.path().join("image");
        fixture(release, &db_dir);

        let db = Database::open(&dsn(&db_dir)).unwrap_or_else(|e| panic!("{release}: {e}"));
        let moved = table_dirs(&db_dir);
        assert_eq!(moved.len(), 2, "{release}: {moved:?}");
        assert!(moved.iter().all(|dir| is_id(dir)), "{release}: {moved:?}");
        assert_closed_fixture(&db, release);
        crash_image(&db_dir, &image);
        db.execute("INSERT INTO e VALUES (1, 5)", ()).unwrap();
        let twice = db.execute("INSERT INTO e VALUES (2, 5)", ());
        assert!(
            twice.is_err(),
            "{release}: the unique index of e let 5 in twice"
        );
        db.close().unwrap();

        let db = Database::open(&dsn(&db_dir)).unwrap();
        assert_eq!(
            table_dirs(&db_dir),
            moved,
            "{release}: a second open moved a directory"
        );
        assert_eq!(rows(&db, "SELECT id, n FROM e"), [(1, 5)], "{release}");
        assert_eq!(
            rows(&db, "SELECT id, n FROM s ORDER BY id"),
            hundred(),
            "{release}"
        );
        db.close().unwrap();

        let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("{release}, killed: {e}"));
        assert_eq!(
            table_dirs(&image),
            moved,
            "{release}, killed after the open"
        );
        assert_closed_fixture(&db, release);
    }
}

#[test]
fn a_database_killed_after_a_commit_opens_by_name_and_moves_at_the_next_open() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    fixture("killed_after_a_commit", &db_dir);
    let mut expected = hundred();
    expected.push((101, 101));

    let db = Database::open(&dsn(&db_dir)).unwrap();
    assert_eq!(table_dirs(&db_dir), ["s"]);
    assert_eq!(rows(&db, "SELECT id, n FROM s ORDER BY id"), expected);
    let refused = db
        .execute("ALTER TABLE s RENAME TO r", ())
        .expect_err("a table without an id was renamed")
        .to_string();
    assert!(
        refused.contains("close the database and open it again"),
        "{refused}"
    );
    assert_eq!(count(&db, "s"), 101, "the refused rename changed the table");
    db.execute("CREATE TABLE n (id INTEGER PRIMARY KEY, v INTEGER)", ())
        .unwrap();
    db.execute("INSERT INTO n VALUES (7, 7)", ()).unwrap();
    let created: Vec<String> = (table_dirs(&db_dir).into_iter())
        .filter(|dir| is_id(dir))
        .collect();
    assert_eq!(created.len(), 1, "the new table's directory");
    db.close().unwrap();

    let db = Database::open(&dsn(&db_dir)).unwrap();
    let moved = table_dirs(&db_dir);
    assert_eq!(moved.len(), 2, "{moved:?}");
    assert!(moved.iter().all(|dir| is_id(dir)), "{moved:?}");
    assert!(
        moved.contains(&created[0]),
        "the table created with an id moved"
    );
    db.execute("ALTER TABLE s RENAME TO r", ()).unwrap();
    assert_eq!(rows(&db, "SELECT id, n FROM r ORDER BY id"), expected);
    assert_eq!(rows(&db, "SELECT id, v FROM n"), [(7, 7)]);
    db.close().unwrap();

    let db = Database::open(&dsn(&db_dir)).unwrap();
    assert_eq!(table_dirs(&db_dir), moved);
    assert_eq!(rows(&db, "SELECT id, n FROM r ORDER BY id"), expected);
    assert_eq!(rows(&db, "SELECT id, v FROM n"), [(7, 7)]);
}

#[test]
fn a_directory_with_volumes_that_no_table_names_keeps_every_table_by_name() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    fixture("closed_by_v0_5_1", &db_dir);
    crash_image(&db_dir.join("volumes/s"), &db_dir.join("volumes/left"));

    let db = Database::open(&dsn(&db_dir)).unwrap();
    assert_eq!(table_dirs(&db_dir), ["e", "left", "s"]);
    assert_closed_fixture(&db, "beside a directory no table names");
    db.close().unwrap();

    let db = Database::open(&dsn(&db_dir)).unwrap();
    assert_eq!(table_dirs(&db_dir), ["e", "left", "s"]);
    assert_closed_fixture(&db, "at the second open");
}

/// A directory no table names, holding the manifest of `s` and nothing else:
/// what a table dropped by a build that kept its manifest leaves behind
fn manifest_no_table_names(db_dir: &Path) -> std::path::PathBuf {
    let left = db_dir.join("volumes/left");
    crash_image(&db_dir.join("volumes/s"), &left);
    for entry in std::fs::read_dir(&left).unwrap() {
        let path = entry.unwrap().path();
        if path.file_name().is_some_and(|name| name != "manifest.bin") {
            std::fs::remove_file(path).unwrap();
        }
    }
    left
}

#[test]
fn a_manifest_no_table_names_whose_volumes_are_gone_is_removed_and_the_tables_move() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    fixture("closed_by_v0_5_1", &db_dir);
    let left = manifest_no_table_names(&db_dir);

    let db = Database::open(&dsn(&db_dir)).unwrap();
    assert!(
        !left.exists(),
        "the directory no table names is still there"
    );
    let dirs = table_dirs(&db_dir);
    assert!(
        dirs.len() == 2 && dirs.iter().all(|dir| is_id(dir)),
        "the tables beside a manifest that lists volumes no longer there: {dirs:?}"
    );
    assert_closed_fixture(&db, "beside a manifest without its volumes");
    db.close().unwrap();

    let db = Database::open(&dsn(&db_dir)).unwrap();
    assert_eq!(table_dirs(&db_dir), dirs);
    assert_closed_fixture(&db, "at the second open");
}

#[test]
fn a_manifest_no_table_names_stays_while_the_log_does_not_read_whole() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    fixture("closed_by_v0_5_1", &db_dir);
    let left = manifest_no_table_names(&db_dir);
    let manifest = std::fs::read(left.join("manifest.bin")).unwrap();
    let log = std::fs::read_dir(db_dir.join("wal"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|path| path.to_string_lossy().ends_with("lsn-0.log"))
        .unwrap();
    let written = std::fs::read(&log).unwrap();
    let mut bytes = written.clone();
    bytes.push(0x57);
    std::fs::write(&log, &bytes).unwrap();

    let db = Database::open(&dsn(&db_dir)).unwrap();
    assert_eq!(
        std::fs::read(left.join("manifest.bin")).unwrap(),
        manifest,
        "a manifest was removed on the word of a log that did not read whole"
    );
    assert_eq!(table_dirs(&db_dir), ["e", "left", "s"]);
    assert_closed_fixture(&db, "beside the byte");
    db.close().unwrap();

    std::fs::write(&log, &written).unwrap();
    let db = Database::open(&dsn(&db_dir)).unwrap();
    assert!(
        !left.exists(),
        "the directory no table names is still there"
    );
    assert!(table_dirs(&db_dir).iter().all(|dir| is_id(dir)));
    assert_closed_fixture(&db, "without the byte");
}

#[test]
fn a_table_without_volumes_whose_directory_lies_under_another_name_keeps_its_manifest() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    fixture("closed_by_v0_5_1", &db_dir);
    let other = db_dir.join("volumes/other");
    std::fs::rename(db_dir.join("volumes/e"), &other).unwrap();
    let manifest = std::fs::read(other.join("manifest.bin")).unwrap();

    let db = Database::open(&dsn(&db_dir)).unwrap();
    assert_eq!(
        std::fs::read(other.join("manifest.bin")).unwrap(),
        manifest,
        "the manifest of a table the catalog names was taken for one no table names"
    );
    assert_closed_fixture(&db, "with a directory under another name");
}

#[test]
fn a_database_from_before_volumes_moves_at_its_second_open() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    crash_image(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/testdata/v037db"),
        &db_dir,
    );

    let db = Database::open(&dsn(&db_dir)).unwrap();
    let named = table_dirs(&db_dir);
    assert!(
        !named.is_empty() && !named.iter().any(|dir| is_id(dir)),
        "{named:?}"
    );
    let counts: Vec<i64> = named.iter().map(|table| count(&db, table)).collect();
    db.close().unwrap();

    let db = Database::open(&dsn(&db_dir)).unwrap();
    let moved = table_dirs(&db_dir);
    assert!(
        moved.len() >= named.len() && moved.iter().all(|dir| is_id(dir)),
        "{moved:?}"
    );
    let after: Vec<i64> = named.iter().map(|table| count(&db, table)).collect();
    assert_eq!(after, counts, "the rows of {named:?}");
}

/// The `closed_by_v0_5_1` fixture opened with `arm` run first, which leaves
/// in `image` the files as a kill at one step of the move would
#[cfg(feature = "test-failpoints")]
fn killed_in_the_move(arm: impl FnOnce(Box<dyn FnOnce()>), step: &str) {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let image = dir.path().join("image");
    fixture("closed_by_v0_5_1", &db_dir);
    let (from, to) = (db_dir.clone(), image.clone());
    arm(Box::new(move || crash_image(&from, &to)));
    let db = Database::open(&dsn(&db_dir)).unwrap();
    assert!(image.exists(), "{step}: the open did not reach the step");
    db.close().unwrap();

    let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("{step}: {e}"));
    let moved = table_dirs(&image);
    assert_eq!(moved.len(), 2, "{step}: {moved:?}");
    assert!(moved.iter().all(|dir| is_id(dir)), "{step}: {moved:?}");
    assert_closed_fixture(&db, step);
    db.execute("ALTER TABLE s RENAME TO r", ()).unwrap();
    db.execute("INSERT INTO r VALUES (101, 101)", ()).unwrap();
    crash_image(&image, &db_dir.with_extension("renamed"));
    drop(db);

    let renamed = db_dir.with_extension("renamed");
    let db = Database::open(&dsn(&renamed)).unwrap_or_else(|e| panic!("{step}, renamed: {e}"));
    assert_eq!(
        count(&db, "r"),
        101,
        "{step}: the renamed table after a kill"
    );
    assert_eq!(table_dirs(&renamed), moved, "{step}");
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_kill_at_any_step_of_the_move_is_finished_by_the_next_open() {
    use stoolap::test_failpoints as fp;
    killed_in_the_move(
        fp::after_adoption_manifest_written,
        "the first manifest holds its id",
    );
    killed_in_the_move(
        fp::after_adoption_directory_moved,
        "the first directory moved",
    );
    killed_in_the_move(
        fp::after_catalog_copies_written,
        "the records carry the ids",
    );
    killed_in_the_move(
        fp::after_checkpoint_manifests_persisted,
        "the manifests hold the new boundary",
    );
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_stopped_move_refuses_the_open_while_a_table_is_left_read_only() {
    use stoolap::test_failpoints as fp;
    refused_with_a_read_only_table(fp::after_adoption_manifest_written, "the ids are taken");
    refused_with_a_read_only_table(
        fp::after_checkpoint_manifests_persisted,
        "the manifests hold the new boundary",
    );
}

/// A move stopped at the step `arm` names, opened with table s read-only
#[cfg(feature = "test-failpoints")]
fn refused_with_a_read_only_table(arm: impl FnOnce(Box<dyn FnOnce()>), step: &str) {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let image = dir.path().join("image");
    fixture("closed_by_v0_5_1", &db_dir);
    let (from, to) = (db_dir.clone(), image.clone());
    arm(Box::new(move || crash_image(&from, &to)));
    Database::open(&dsn(&db_dir)).unwrap().close().unwrap();
    assert!(image.exists(), "{step}: the open did not reach the step");

    fn under(dir: &Path, files: &mut Vec<(std::path::PathBuf, Vec<u8>)>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            match path.is_dir() {
                true => under(&path, files),
                false => files.push((path.clone(), std::fs::read(&path).unwrap())),
            }
        }
    }
    let volumes = || {
        let mut files = Vec::new();
        under(&image.join("volumes"), &mut files);
        files.sort();
        files
    };
    let before = volumes();
    stoolap::test_failpoints::read_only_at_next_open(&["s"]);
    let refused = match Database::open(&dsn(&image)) {
        Ok(_) => panic!("{step}: the open ran with a move it could not finish"),
        Err(e) => e.to_string(),
    };
    // Refused before the move's checkpoint, which would write the other table
    assert!(
        refused.contains("cannot record the ids") && refused.contains("was left read-only"),
        "{step}: {refused}"
    );
    assert_eq!(volumes(), before, "{step}: a file under volumes/ changed");

    let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("{step}, next open: {e}"));
    let moved = table_dirs(&image);
    assert!(moved.iter().all(|dir| is_id(dir)), "{step}: {moved:?}");
    assert_closed_fixture(&db, step);
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_stopped_move_whose_ids_cannot_be_recorded_refuses_the_open_until_they_can() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let image = dir.path().join("image");
    fixture("closed_by_v0_5_1", &db_dir);
    let (from, to) = (db_dir.clone(), image.clone());
    stoolap::test_failpoints::after_adoption_manifest_written(move || crash_image(&from, &to));
    Database::open(&dsn(&db_dir)).unwrap().close().unwrap();

    let volume = std::fs::read_dir(image.join("volumes/s"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|path| path.extension().is_some_and(|ext| ext == "vol"))
        .unwrap();
    let kept = dir.path().join("kept.vol");
    std::fs::rename(&volume, &kept).unwrap();
    let refused = match Database::open(&dsn(&image)) {
        Ok(_) => panic!("the open ran with a table whose id the log does not restate"),
        Err(e) => e.to_string(),
    };
    assert!(refused.contains("cannot record the ids"), "{refused}");

    std::fs::rename(&kept, &volume).unwrap();
    let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("with the volume back: {e}"));
    let moved = table_dirs(&image);
    assert!(moved.iter().all(|dir| is_id(dir)), "{moved:?}");
    assert_closed_fixture(&db, "with the volume back");
}

#[test]
fn a_table_whose_manifest_is_gone_beside_its_volume_is_not_given_an_empty_directory() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    fixture("closed_by_v0_5_1", &db_dir);
    let manifest = db_dir.join("volumes/s/manifest.bin");
    let kept = dir.path().join("kept.bin");
    std::fs::rename(&manifest, &kept).unwrap();

    if let Ok(db) = Database::open(&dsn(&db_dir)) {
        db.close().unwrap();
    }
    assert_eq!(table_dirs(&db_dir), ["e", "s"], "a table moved");

    std::fs::rename(&kept, &manifest).unwrap();
    for open in ["first", "second"] {
        let db = Database::open(&dsn(&db_dir)).unwrap_or_else(|e| panic!("{open} open: {e}"));
        assert_closed_fixture(&db, open);
        db.close().unwrap();
    }
}

#[test]
fn an_id_directory_no_record_names_is_not_given_to_a_table_of_its_name() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let other = dir.path().join("other");
    fixture("closed_by_v0_4_0", &db_dir);
    let db = Database::open(&dsn(&other)).unwrap();
    db.execute("CREATE TABLE e (id INTEGER PRIMARY KEY, n INTEGER)", ())
        .unwrap();
    for id in 1..=150 {
        db.execute(&format!("INSERT INTO e VALUES ({id}, {id})"), ())
            .unwrap();
    }
    db.close().unwrap();
    let foreign = table_dirs(&other);
    assert_eq!(foreign.len(), 1, "{foreign:?}");
    crash_image(
        &other.join("volumes").join(&foreign[0]),
        &db_dir.join("volumes").join(&foreign[0]),
    );

    for open in ["first", "second"] {
        let db = Database::open(&dsn(&db_dir)).unwrap_or_else(|e| panic!("{open} open: {e}"));
        assert_closed_fixture(&db, open);
        assert!(table_dirs(&db_dir).contains(&foreign[0]), "{open} open");
        db.close().unwrap();
    }
}

#[test]
fn a_database_holding_only_an_empty_table_moves_it_too() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    fixture("only_an_empty_table_v0_4_0", &db_dir);

    Database::open(&dsn(&db_dir)).unwrap().close().unwrap();
    let db = Database::open(&dsn(&db_dir)).unwrap();
    db.execute("ALTER TABLE e RENAME TO f", ())
        .unwrap_or_else(|e| panic!("after a close and an open: {e}"));
    db.execute("INSERT INTO f VALUES (1, 1)", ()).unwrap();
    let moved = table_dirs(&db_dir);
    assert!(moved.len() == 1 && is_id(&moved[0]), "{moved:?}");
    db.close().unwrap();

    let db = Database::open(&dsn(&db_dir)).unwrap();
    assert_eq!(rows(&db, "SELECT id, n FROM f"), [(1, 1)]);
    assert_eq!(table_dirs(&db_dir), moved);
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_kill_after_the_manifest_of_a_table_the_log_names_twice_is_finished() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let image = dir.path().join("image");
    fixture("catalog_copied_twice", &db_dir);
    let (from, to) = (db_dir.clone(), image.clone());
    stoolap::test_failpoints::after_adoption_manifest_written(move || crash_image(&from, &to));
    Database::open(&dsn(&db_dir)).unwrap().close().unwrap();
    assert_eq!(table_dirs(&image), ["s"]);

    let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(rows(&db, "SELECT id, n FROM s ORDER BY id"), hundred());
    let moved = table_dirs(&image);
    assert!(moved.len() == 1 && is_id(&moved[0]), "{moved:?}");
}

#[test]
fn a_kill_before_the_first_manifest_of_a_table_without_a_directory_is_tried_again() {
    for (left, file) in [
        ("its directory", None),
        ("an unfinished manifest", Some("manifest.manifest.tmp")),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let db_dir = dir.path().join("db");
        fixture("only_an_empty_table_v0_4_0", &db_dir);
        std::fs::create_dir_all(db_dir.join("volumes/e")).unwrap();
        if let Some(file) = file {
            std::fs::write(db_dir.join("volumes/e").join(file), b"cut short").unwrap();
        }

        Database::open(&dsn(&db_dir)).unwrap().close().unwrap();
        let db = Database::open(&dsn(&db_dir)).unwrap();
        db.execute("ALTER TABLE e RENAME TO f", ())
            .unwrap_or_else(|e| panic!("a kill that left {left}: {e}"));
        let moved = table_dirs(&db_dir);
        assert!(moved.len() == 1 && is_id(&moved[0]), "{left}: {moved:?}");
    }
}

#[test]
fn a_log_with_a_damaged_record_gives_no_table_an_id() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    fixture("closed_by_v0_5_1", &db_dir);
    let log = std::fs::read_dir(db_dir.join("wal"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|path| path.to_string_lossy().ends_with("lsn-0.log"))
        .unwrap();
    let mut bytes = std::fs::read(&log).unwrap();
    let view = (bytes.windows(6).rposition(|w| w == b"SELECT")).expect("the copy of the view");
    bytes[view] ^= 0xFF;
    std::fs::write(&log, &bytes).unwrap();
    let logs_before = std::fs::read_dir(db_dir.join("wal")).unwrap().count();

    let db = Database::open(&dsn(&db_dir)).unwrap();
    assert_eq!(table_dirs(&db_dir), ["e", "s"], "a table took an id");
    assert_eq!(
        std::fs::read(&log).unwrap(),
        bytes,
        "the open's checkpoint cut the damaged log"
    );
    assert_eq!(
        std::fs::read_dir(db_dir.join("wal")).unwrap().count(),
        logs_before
    );
    assert_eq!(rows(&db, "SELECT id, n FROM s ORDER BY id"), hundred());
    db.close().unwrap();
    assert_eq!(
        std::fs::read(&log).unwrap(),
        bytes,
        "a close with nothing written cut the damaged log"
    );

    let db = Database::open(&dsn(&db_dir)).unwrap();
    assert_eq!(
        table_dirs(&db_dir),
        ["e", "s"],
        "a table took an id at the second open"
    );
    assert_eq!(
        std::fs::read(&log).unwrap(),
        bytes,
        "the second open cut the damaged log"
    );
    assert_eq!(count(&db, "s"), 100);
}

#[cfg(unix)]
#[test]
fn a_log_file_that_does_not_open_gives_no_table_an_id() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    fixture("killed_after_a_commit", &db_dir);
    let wal = db_dir.join("wal");
    let log = std::fs::read_dir(&wal)
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|path| path.to_string_lossy().ends_with("lsn-105.log"))
        .unwrap();
    // A later file, so the one holding the committed row is not the one appended to
    std::fs::write(wal.join("wal_00000002-20261201-224337-lsn-107.log"), b"").unwrap();
    std::fs::set_permissions(&log, std::fs::Permissions::from_mode(0o000)).unwrap();
    if std::fs::File::open(&log).is_ok() {
        return; // a user no permission stops
    }

    if let Ok(db) = Database::open(&dsn(&db_dir)) {
        assert_eq!(table_dirs(&db_dir), ["s"], "a table took an id");
        db.close().unwrap();
    }
    assert_eq!(table_dirs(&db_dir), ["s"], "a table took an id");
    std::fs::set_permissions(&log, std::fs::Permissions::from_mode(0o644)).unwrap();
    let db = Database::open(&dsn(&db_dir)).unwrap();
    assert_eq!(
        count(&db, "s"),
        101,
        "the row in the file that did not open"
    );
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_log_file_the_listing_does_not_give_gives_no_table_an_id() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    fixture("killed_after_a_commit", &db_dir);
    // A later file, so the one holding the committed row is not the one appended to
    std::fs::write(
        db_dir.join("wal/wal_00000002-20261201-224337-lsn-107.log"),
        b"",
    )
    .unwrap();

    stoolap::test_failpoints::fail_wal_listing_of(Some("lsn-105.log"));
    let opened = Database::open(&dsn(&db_dir));
    stoolap::test_failpoints::fail_wal_listing_of(None);
    assert_eq!(table_dirs(&db_dir), ["s"], "a table took an id");
    if let Ok(db) = opened {
        db.close().unwrap();
    }
    assert_eq!(
        table_dirs(&db_dir),
        ["s"],
        "a table took an id at the close"
    );

    let db = Database::open(&dsn(&db_dir)).unwrap();
    assert_eq!(
        count(&db, "s"),
        101,
        "the row in the file the listing left out"
    );
}

/// The offset in `log` of the record with LSN `lsn`: the header holds its own
/// length at 6, the LSN at 8 and the data length at 24, and 4 bytes follow the data
fn record_at(log: &[u8], lsn: u64) -> usize {
    let mut at = 0;
    loop {
        let field = |from: usize, len: usize| {
            let mut bytes = [0u8; 8];
            bytes[..len].copy_from_slice(&log[at + from..at + from + len]);
            u64::from_le_bytes(bytes)
        };
        if field(8, 8) == lsn {
            return at;
        }
        at += (field(6, 2) + field(24, 4)) as usize + 4;
    }
}

#[test]
fn a_log_file_ending_in_bytes_no_record_holds_gives_no_table_an_id() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    fixture("closed_by_v0_5_1", &db_dir);
    let log = std::fs::read_dir(db_dir.join("wal"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|path| path.to_string_lossy().ends_with("lsn-0.log"))
        .unwrap();
    let written = std::fs::read(&log).unwrap();
    let mut bytes = written.clone();
    bytes.push(0x57);
    std::fs::write(&log, &bytes).unwrap();

    let db = Database::open(&dsn(&db_dir)).unwrap();
    assert_eq!(table_dirs(&db_dir), ["e", "s"], "a table took an id");
    assert_closed_fixture(&db, "beside the byte");
    db.close().unwrap();
    assert_eq!(std::fs::read(&log).unwrap(), bytes, "the log was changed");

    std::fs::write(&log, &written).unwrap();
    let db = Database::open(&dsn(&db_dir)).unwrap();
    assert!(table_dirs(&db_dir).iter().all(|dir| is_id(dir)));
    assert_closed_fixture(&db, "without the byte");
}

/// The `closed_by_v0_5_1` fixture with the copy of the view (LSN 120) and its
/// commit moved into the next log file, as a file start before them leaves them;
/// the path of that file
fn view_in_its_own_log_file(db_dir: &Path) -> std::path::PathBuf {
    fixture("closed_by_v0_5_1", db_dir);
    let named = |end: &str| {
        std::fs::read_dir(db_dir.join("wal"))
            .unwrap()
            .map(|e| e.unwrap().path())
            .find(|path| path.to_string_lossy().ends_with(end))
            .unwrap()
    };
    let (first, second) = (named("lsn-0.log"), named("lsn-121.log"));
    let bytes = std::fs::read(&first).unwrap();
    let view = record_at(&bytes, 120);
    std::fs::write(&first, &bytes[..view]).unwrap();
    let second = std::fs::rename(
        &second,
        second.with_file_name("wal_00000001-20261201-224336-lsn-119.log"),
    )
    .map(|()| second.with_file_name("wal_00000001-20261201-224336-lsn-119.log"))
    .unwrap();
    std::fs::write(&second, &bytes[view..]).unwrap();
    second
}

#[test]
fn a_header_that_contradicts_the_record_before_it_gives_no_table_an_id_in_any_file_layout() {
    // (offset in the header, bit) of the copy of the view: its LSN 120 reads as
    // 104, below the boundary; its previous LSN 119 reads as 103; its abort flag is set
    let fields = [
        ("the LSN", 8, 0x10),
        ("the previous LSN", 16, 0x10),
        ("the abort flag", 5, 0x04),
    ];
    for (what, offset, bit) in fields {
        for split in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let db_dir = dir.path().join("db");
            let log = if split {
                view_in_its_own_log_file(&db_dir)
            } else {
                fixture("closed_by_v0_5_1", &db_dir);
                std::fs::read_dir(db_dir.join("wal"))
                    .unwrap()
                    .map(|e| e.unwrap().path())
                    .find(|path| path.to_string_lossy().ends_with("lsn-0.log"))
                    .unwrap()
            };
            let written = std::fs::read(&log).unwrap();
            let mut bytes = written.clone();
            let view = record_at(&bytes, 120);
            bytes[view + offset] ^= bit;
            std::fs::write(&log, &bytes).unwrap();
            let layout = format!("{what}, view in its own file: {split}");

            Database::open(&dsn(&db_dir)).unwrap().close().unwrap();
            assert_eq!(
                table_dirs(&db_dir),
                ["e", "s"],
                "{layout}: a table took an id"
            );
            assert_eq!(
                std::fs::read(&log).unwrap(),
                bytes,
                "{layout}: the log was cut"
            );

            std::fs::write(&log, &written).unwrap();
            let db = Database::open(&dsn(&db_dir)).unwrap();
            assert!(table_dirs(&db_dir).iter().all(|dir| is_id(dir)), "{layout}");
            assert_closed_fixture(&db, &layout);
        }
    }
}

/// The `closed_by_v0_5_1` fixture's first log file and what it was written with
fn first_log_file(db_dir: &Path) -> (std::path::PathBuf, Vec<u8>) {
    fixture("closed_by_v0_5_1", db_dir);
    let log = std::fs::read_dir(db_dir.join("wal"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|path| path.to_string_lossy().ends_with("lsn-0.log"))
        .unwrap();
    let written = std::fs::read(&log).unwrap();
    (log, written)
}

#[test]
fn a_log_file_that_ends_before_the_lsn_the_next_file_is_named_by_gives_no_table_an_id() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let (log, written) = first_log_file(&db_dir);
    // The copy of the view and its commit are gone; the next file is named by LSN 121
    let kept = &written[..record_at(&written, 120)];
    std::fs::write(&log, kept).unwrap();

    Database::open(&dsn(&db_dir)).unwrap().close().unwrap();
    assert_eq!(table_dirs(&db_dir), ["e", "s"], "a table took an id");
    assert_eq!(std::fs::read(&log).unwrap(), kept, "the log was changed");

    std::fs::write(&log, &written).unwrap();
    let db = Database::open(&dsn(&db_dir)).unwrap();
    assert!(table_dirs(&db_dir).iter().all(|dir| is_id(dir)));
    assert_closed_fixture(&db, "with the file as written");
}

#[test]
fn a_database_whose_first_log_file_came_back_moves_then() {
    let dir = tempfile::tempdir().unwrap();
    let db_dir = dir.path().join("db");
    let (log, written) = first_log_file(&db_dir);
    std::fs::write(&log, b"").unwrap();
    if let Ok(db) = Database::open(&dsn(&db_dir)) {
        db.close().unwrap();
    }
    assert_eq!(table_dirs(&db_dir), ["e", "s"], "a table took an id");

    std::fs::write(&log, &written).unwrap();
    let db = Database::open(&dsn(&db_dir)).unwrap();
    assert!(table_dirs(&db_dir).iter().all(|dir| is_id(dir)));
    assert_closed_fixture(&db, "with the file as written");
}
