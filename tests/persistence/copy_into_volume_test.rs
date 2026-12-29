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

//! A COPY of enough rows, their ids rising past every id of the table,
//! writes them into volumes published by one commit; any other COPY loads
//! through the table, with the answers and errors it always gave

use std::io::Write;
use std::path::{Path, PathBuf};

use stoolap::storage::volume::manifest::table_dir_named;
use stoolap::Database;

/// Rows past the threshold a COPY writes volumes at
const ROWS: i64 = 70_000;

const TABLE: &str = "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER, s TEXT)";

fn dsn(dir: &Path) -> String {
    format!(
        "file://{}?checkpoint_interval=3600&compact_threshold=1000",
        dir.display()
    )
}

fn open(dir: &Path) -> Database {
    Database::open(&dsn(dir)).unwrap()
}

/// A CSV file of rows (id, id * 2, 'name_<id>') with a header
fn csv(dir: &Path, name: &str, ids: impl IntoIterator<Item = i64>) -> PathBuf {
    let path = dir.join(name);
    let mut out = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
    writeln!(out, "id,n,s").unwrap();
    for id in ids {
        writeln!(out, "{id},{},name_{id}", id * 2).unwrap();
    }
    out.flush().unwrap();
    path
}

fn copy_sql(path: &Path) -> String {
    format!(
        "COPY t FROM '{}' WITH (FORMAT CSV, HEADER true)",
        path.display()
    )
}

fn scalar(db: &Database, sql: &str) -> i64 {
    db.query_one(sql, ())
        .unwrap_or_else(|e| panic!("{sql}: {e}"))
}

/// The rows the volumes of table t hold
fn volume_rows(db: &Database) -> i64 {
    db.query("PRAGMA VOLUME_STATS", ())
        .unwrap()
        .map(|row| row.unwrap())
        .filter(|row| row.get::<String>(0).unwrap() == "t")
        .map(|row| row.get::<i64>(3).unwrap())
        .sum()
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_large_copy_into_a_versioned_table_stamps_each_row_through_the_transaction() {
    use stoolap::test_failpoints as fp;

    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let input = csv(dir.path(), "versioned.csv", 1..=ROWS);
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=0&hot_max_rows=0",
        dir.path().display()
    ))
    .unwrap();
    db.execute(&format!("{TABLE} WITH SYSTEM VERSIONING"), ())
        .unwrap();
    db.execute("BEGIN", ()).unwrap();
    let sql = copy_sql(&input);
    let error = db.execute(&sql, ()).unwrap_err().to_string();
    assert!(error.contains("explicit transaction"), "{error}");
    db.execute("ROLLBACK", ()).unwrap();
    fp::before_volume_load_publishes(|| panic!("COPY took the volume-only commit path"));
    assert_eq!(db.execute(&sql, ()).unwrap(), ROWS);
    assert_eq!(volume_rows(&db), 0);
    assert_eq!(scalar(&db, "SELECT COUNT(valid_from) FROM t"), ROWS);
    assert_eq!(scalar(&db, "SELECT COUNT(DISTINCT valid_from) FROM t"), 1);
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM t_history"), 0);
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    assert_eq!(volume_rows(&db), ROWS);
    db.execute("UPDATE t SET n = 11 WHERE id = 1", ()).unwrap();
    assert_eq!(scalar(&db, "SELECT n FROM t_history WHERE id = 1"), 2);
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

/// The volume files of table t
fn volume_files(dir: &Path) -> usize {
    let Some(table_dir) = table_dir_named(&dir.join("volumes"), "t") else {
        return 0;
    };
    std::fs::read_dir(table_dir)
        .map(|entries| {
            entries
                .filter(|e| e.as_ref().unwrap().path().extension() == Some("vol".as_ref()))
                .count()
        })
        .unwrap_or(0)
}

#[test]
fn a_copy_past_the_threshold_lands_in_volumes() {
    let dir = tempfile::tempdir().unwrap();
    let file = csv(dir.path(), "rows.csv", 1..=ROWS);
    let db = open(&dir.path().join("db"));
    db.execute(TABLE, ()).unwrap();
    assert_eq!(db.execute(&copy_sql(&file), ()).unwrap(), ROWS);
    assert_eq!(volume_rows(&db), ROWS, "the rows went into volumes");
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM t"), ROWS);
    assert_eq!(scalar(&db, "SELECT SUM(n) FROM t"), ROWS * (ROWS + 1));
    assert_eq!(scalar(&db, "SELECT n FROM t WHERE id = 69999"), 139_998);
    assert_eq!(
        db.query_one::<String, _>("SELECT s FROM t WHERE id = 12345", ())
            .unwrap(),
        "name_12345"
    );
}

#[test]
fn a_rename_refused_for_a_taken_name_leaves_the_copy_its_volumes() {
    let dir = tempfile::tempdir().unwrap();
    let file = csv(dir.path(), "rows.csv", 1..=ROWS);
    let db = open(&dir.path().join("db"));
    db.execute(TABLE, ()).unwrap();
    db.execute("CREATE TABLE u (id INTEGER PRIMARY KEY)", ())
        .unwrap();
    assert!(db.execute("ALTER TABLE t RENAME TO u", ()).is_err());
    assert_eq!(db.execute(&copy_sql(&file), ()).unwrap(), ROWS);
    assert_eq!(volume_rows(&db), ROWS, "the rows went into volumes");
}

#[test]
fn a_json_copy_past_the_threshold_lands_in_volumes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rows.json");
    let mut out = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
    for id in 1..=ROWS {
        writeln!(out, r#"{{"id": {id}, "n": {}, "s": "name_{id}"}}"#, id * 2).unwrap();
    }
    out.flush().unwrap();
    drop(out);
    let db = open(&dir.path().join("db"));
    db.execute(TABLE, ()).unwrap();
    let sql = format!("COPY t FROM '{}' WITH (FORMAT JSON)", path.display());
    assert_eq!(db.execute(&sql, ()).unwrap(), ROWS);
    assert_eq!(volume_rows(&db), ROWS);
    assert_eq!(scalar(&db, "SELECT SUM(n) FROM t"), ROWS * (ROWS + 1));
}

#[test]
fn a_copy_below_the_threshold_stays_hot() {
    let dir = tempfile::tempdir().unwrap();
    let file = csv(dir.path(), "rows.csv", 1..=1000);
    let db = open(&dir.path().join("db"));
    db.execute(TABLE, ()).unwrap();
    assert_eq!(db.execute(&copy_sql(&file), ()).unwrap(), 1000);
    assert_eq!(volume_rows(&db), 0);
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM t"), 1000);
}

#[test]
fn an_index_of_the_table_finds_the_rows_a_copy_wrote_into_volumes() {
    let dir = tempfile::tempdir().unwrap();
    let file = csv(dir.path(), "rows.csv", 1..=ROWS);
    let db = open(&dir.path().join("db"));
    db.execute(TABLE, ()).unwrap();
    db.execute("CREATE INDEX t_n ON t (n)", ()).unwrap();
    db.execute("CREATE INDEX t_s ON t (s)", ()).unwrap();
    db.execute(&copy_sql(&file), ()).unwrap();
    assert_eq!(volume_rows(&db), ROWS);
    assert_eq!(scalar(&db, "SELECT id FROM t WHERE n = 2000"), 1000);
    assert_eq!(scalar(&db, "SELECT id FROM t WHERE s = 'name_4321'"), 4321);
    assert_eq!(
        scalar(&db, "SELECT COUNT(*) FROM t WHERE n BETWEEN 100 AND 199"),
        50
    );
}

#[test]
fn a_table_with_a_unique_index_loads_through_the_table() {
    let dir = tempfile::tempdir().unwrap();
    let file = csv(dir.path(), "rows.csv", 1..=ROWS);
    let db = open(&dir.path().join("db"));
    db.execute(TABLE, ()).unwrap();
    db.execute("CREATE UNIQUE INDEX t_s ON t (s)", ()).unwrap();
    assert_eq!(db.execute(&copy_sql(&file), ()).unwrap(), ROWS);
    assert_eq!(volume_rows(&db), 0);
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM t"), ROWS);
}

#[test]
fn a_row_out_of_order_past_the_threshold_loads_through_the_table() {
    let dir = tempfile::tempdir().unwrap();
    let file = csv(dir.path(), "rows.csv", (2..=ROWS + 1).chain([1]));
    let db = open(&dir.path().join("db"));
    db.execute(TABLE, ()).unwrap();
    assert_eq!(db.execute(&copy_sql(&file), ()).unwrap(), ROWS + 1);
    assert_eq!(volume_rows(&db), 0);
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM t"), ROWS + 1);
    assert_eq!(scalar(&db, "SELECT n FROM t WHERE id = 1"), 2);
    assert_eq!(
        volume_files(&dir.path().join("db")),
        0,
        "the written volumes were removed"
    );
}

#[test]
fn a_duplicate_id_past_the_threshold_fails_the_copy_as_the_table_does() {
    let dir = tempfile::tempdir().unwrap();
    let file = csv(dir.path(), "rows.csv", (1..=ROWS).chain([70]));
    let db = open(&dir.path().join("db"));
    db.execute(TABLE, ()).unwrap();
    let error = db.execute(&copy_sql(&file), ()).unwrap_err().to_string();
    assert!(error.contains("primary key"), "{error}");
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM t"), 0);
}

#[test]
fn an_id_the_table_holds_fails_the_copy_as_the_table_does() {
    let dir = tempfile::tempdir().unwrap();
    let file = csv(dir.path(), "rows.csv", 1..=ROWS);
    let db = open(&dir.path().join("db"));
    db.execute(TABLE, ()).unwrap();
    db.execute("INSERT INTO t VALUES (35000, 0, 'held')", ())
        .unwrap();
    let error = db.execute(&copy_sql(&file), ()).unwrap_err().to_string();
    assert!(error.contains("primary key"), "{error}");
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM t"), 1);
}

#[test]
fn an_older_snapshot_does_not_see_the_copy() {
    let dir = tempfile::tempdir().unwrap();
    let file = csv(dir.path(), "rows.csv", 1..=ROWS);
    let db = open(&dir.path().join("db"));
    db.execute(TABLE, ()).unwrap();
    let reader = db.clone();
    reader
        .execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
        .unwrap();
    assert_eq!(scalar(&reader, "SELECT COUNT(*) FROM t"), 0);
    db.execute(&copy_sql(&file), ()).unwrap();
    assert_eq!(
        scalar(&reader, "SELECT COUNT(*) FROM t"),
        0,
        "a snapshot begun before the copy saw its rows"
    );
    reader.execute("COMMIT", ()).unwrap();
    assert_eq!(scalar(&reader, "SELECT COUNT(*) FROM t"), ROWS);
}

#[test]
fn auto_increment_ids_continue_past_a_copy() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rows.csv");
    let mut out = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
    for id in 1..=ROWS {
        writeln!(out, "{},name_{id}", id * 2).unwrap();
    }
    out.flush().unwrap();
    drop(out);
    let db = open(&dir.path().join("db"));
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY AUTO_INCREMENT, n INTEGER, s TEXT)",
        (),
    )
    .unwrap();
    let sql = format!(
        "COPY t (n, s) FROM '{}' WITH (FORMAT CSV, HEADER false)",
        path.display()
    );
    assert_eq!(db.execute(&sql, ()).unwrap(), ROWS);
    assert_eq!(volume_rows(&db), ROWS);
    assert_eq!(scalar(&db, "SELECT n FROM t WHERE id = 500"), 1000);
    db.execute("INSERT INTO t (n, s) VALUES (0, 'next')", ())
        .unwrap();
    assert_eq!(scalar(&db, "SELECT id FROM t WHERE s = 'next'"), ROWS + 1);
}

#[test]
fn a_committed_copy_is_there_after_a_crash() {
    let dir = tempfile::tempdir().unwrap();
    let file = csv(dir.path(), "rows.csv", 1..=ROWS);
    let db_dir = dir.path().join("db");
    let db = open(&db_dir);
    db.execute(TABLE, ()).unwrap();
    db.execute("INSERT INTO t VALUES (-1, 0, 'seed')", ())
        .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db.execute(&copy_sql(&file), ()).unwrap();
    db.execute("UPDATE t SET n = 0 WHERE id = 500", ()).unwrap();
    db.execute("DELETE FROM t WHERE id = 501", ()).unwrap();
    let image = dir.path().join("image");
    crash_image(&db_dir, &image);
    drop(db);
    for open_count in 1..=2 {
        let db = open(&image);
        assert_eq!(
            scalar(&db, "SELECT COUNT(*) FROM t"),
            ROWS,
            "open {open_count}"
        );
        assert_eq!(
            scalar(&db, "SELECT SUM(n) FROM t"),
            ROWS * (ROWS + 1) - 1000 - 1002,
            "open {open_count}"
        );
        db.close().unwrap();
    }
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_copy_crashed_before_its_marker_leaves_no_rows_and_no_file() {
    let dir = tempfile::tempdir().unwrap();
    let file = csv(dir.path(), "rows.csv", 1..=ROWS);
    let db_dir = dir.path().join("db");
    let image = dir.path().join("image");
    let db = open(&db_dir);
    db.execute(TABLE, ()).unwrap();
    db.execute("INSERT INTO t VALUES (-1, 0, 'seed')", ())
        .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let (from, to) = (db_dir.clone(), image.clone());
    stoolap::test_failpoints::before_commit_marker(move || crash_image(&from, &to));
    db.execute(&copy_sql(&file), ()).unwrap();
    drop(db);
    let db = open(&image);
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM t"), 1);
    assert_eq!(
        volume_files(&image),
        db.query("PRAGMA VOLUME_STATS", ()).unwrap().count(),
        "a volume file no commit attached was kept"
    );
}

/// The segment ids of table t's volumes
#[cfg(feature = "test-failpoints")]
fn segment_ids(db: &Database) -> Vec<i64> {
    db.query("PRAGMA VOLUME_STATS", ())
        .unwrap()
        .map(|row| row.unwrap())
        .filter(|row| row.get::<String>(0).unwrap() == "t")
        .map(|row| row.get::<i64>(1).unwrap())
        .collect()
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_copy_compacted_before_its_log_was_cut_attaches_no_second_time() {
    let dir = tempfile::tempdir().unwrap();
    let file = csv(dir.path(), "rows.csv", 1..=ROWS);
    let db_dir = dir.path().join("db");
    let compacting = |dir: &Path| {
        let dsn = format!(
            "file://{}?checkpoint_interval=3600&compact_threshold=2",
            dir.display()
        );
        Database::open(&dsn).unwrap()
    };
    let db = compacting(&db_dir);
    db.execute(TABLE, ()).unwrap();
    db.execute("INSERT INTO t VALUES (-1, 0, 'seed')", ())
        .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let reader = db.clone();
    reader
        .execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
        .unwrap();
    assert_eq!(scalar(&reader, "SELECT COUNT(*) FROM t"), 1);
    db.execute(&copy_sql(&file), ()).unwrap();
    let copied = segment_ids(&db);
    db.execute("INSERT INTO t VALUES (80000, 0, 'hot')", ())
        .unwrap();
    db.execute("DELETE FROM t WHERE id = 7", ()).unwrap();
    // The reader keeps the last row hot, so the log is kept past the copy
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    reader.execute("COMMIT", ()).unwrap();
    assert!(!db.engine().retire_volume_births_for_test("t"));
    let before = dir.path().join("before");
    let t_dir = table_dir_named(&db_dir.join("volumes"), "t").unwrap();
    crash_image(&t_dir, &before);
    db.engine().compact_for_test().unwrap();
    let compacted = segment_ids(&db);
    assert!(
        copied.iter().any(|id| !compacted.contains(id)),
        "the compaction left the copy's volume: {copied:?} {compacted:?}"
    );
    // Crashed after the compaction's manifest, before its inputs were removed
    let image = dir.path().join("image");
    crash_image(&db_dir, &image);
    for entry in std::fs::read_dir(&before).unwrap() {
        let entry = entry.unwrap();
        let target =
            (image.join("volumes").join(t_dir.file_name().unwrap())).join(entry.file_name());
        if entry.path().extension() == Some("vol".as_ref()) && !target.exists() {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
    drop((db, reader));
    let db = compacting(&image);
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM t"), ROWS + 1);
    let reopened = segment_ids(&db);
    assert!(
        copied
            .iter()
            .all(|id| compacted.contains(id) || !reopened.contains(id)),
        "the volume compacted away was attached again: {copied:?} {reopened:?}"
    );
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_truncate_while_the_copy_was_written_leaves_its_rows_whole() {
    let dir = tempfile::tempdir().unwrap();
    let file = csv(dir.path(), "rows.csv", 1..=ROWS);
    let db_dir = dir.path().join("db");
    let db = open(&db_dir);
    db.execute(TABLE, ()).unwrap();
    db.execute("INSERT INTO t VALUES (-1, 0, 'seed')", ())
        .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let other = db.clone();
    stoolap::test_failpoints::before_volume_load_publishes(move || {
        other.execute("TRUNCATE TABLE t", ()).unwrap();
    });
    assert_eq!(db.execute(&copy_sql(&file), ()).unwrap(), ROWS);
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM t"), ROWS);
    assert_eq!(
        volume_rows(&db),
        0,
        "a volume whose file the truncate retired was published"
    );
    db.close().unwrap();
    let db = open(&db_dir);
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM t"), ROWS);
    assert_eq!(scalar(&db, "SELECT SUM(n) FROM t"), ROWS * (ROWS + 1));
}

#[test]
fn generated_ids_then_a_duplicate_fail_the_copy_as_the_table_does() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rows.csv");
    let mut out = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
    writeln!(out, "id,n,s").unwrap();
    for id in 1..=ROWS {
        writeln!(out, ",{},name_{id}", id * 2).unwrap();
    }
    writeln!(out, "1,0,again").unwrap();
    out.flush().unwrap();
    drop(out);
    let db = open(&dir.path().join("db"));
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY AUTO_INCREMENT, n INTEGER, s TEXT)",
        (),
    )
    .unwrap();
    let error = db.execute(&copy_sql(&path), ()).unwrap_err().to_string();
    assert!(error.contains("primary key"), "{error}");
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM t"), 0);
}

#[test]
fn a_point_before_the_copy_does_not_read_its_rows() {
    let dir = tempfile::tempdir().unwrap();
    let file = csv(dir.path(), "rows.csv", 1..=ROWS);
    let db = open(&dir.path().join("db"));
    db.execute(TABLE, ()).unwrap();
    let mut tx = db.begin().unwrap();
    let before = tx.id();
    tx.execute("INSERT INTO t VALUES (-1, 0, 'seed')", ())
        .unwrap();
    tx.commit().unwrap();
    db.execute(&copy_sql(&file), ()).unwrap();
    let sql = format!("SELECT COUNT(*) FROM t AS OF TRANSACTION {before}");
    match db.query_one::<i64, _>(&sql, ()) {
        Ok(count) => assert_eq!(count, 1, "the point read rows committed after it"),
        Err(error) => assert!(error.to_string().contains("AS OF"), "{error}"),
    }
}

#[test]
fn a_renamed_table_keeps_a_copy_after_a_crash() {
    let dir = tempfile::tempdir().unwrap();
    let file = csv(dir.path(), "rows.csv", 1..=ROWS);
    let db_dir = dir.path().join("db");
    let db = open(&db_dir);
    db.execute(TABLE, ()).unwrap();
    db.execute("INSERT INTO t VALUES (-1, 0, 'seed')", ())
        .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db.execute(&copy_sql(&file), ()).unwrap();
    db.execute("ALTER TABLE t RENAME TO u", ()).unwrap();
    let image = dir.path().join("image");
    crash_image(&db_dir, &image);
    drop(db);
    let db = open(&image);
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM u"), ROWS + 1);
    assert_eq!(scalar(&db, "SELECT SUM(n) FROM u"), ROWS * (ROWS + 1));
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_copy_crashed_before_its_marker_on_a_new_table_leaves_no_rows() {
    let dir = tempfile::tempdir().unwrap();
    let file = csv(dir.path(), "rows.csv", 1..=ROWS);
    let db_dir = dir.path().join("db");
    let image = dir.path().join("image");
    let db = open(&db_dir);
    db.execute(TABLE, ()).unwrap();
    let (from, to) = (db_dir.clone(), image.clone());
    stoolap::test_failpoints::before_commit_marker(move || crash_image(&from, &to));
    db.execute(&copy_sql(&file), ()).unwrap();
    drop(db);
    let db = open(&image);
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM t"), 0);
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_crash_in_the_first_checkpoint_after_a_copy_keeps_its_rows() {
    let dir = tempfile::tempdir().unwrap();
    let file = csv(dir.path(), "rows.csv", 1..=ROWS);
    let db_dir = dir.path().join("db");
    let image = dir.path().join("image");
    let db = open(&db_dir);
    db.execute(TABLE, ()).unwrap();
    db.execute(&copy_sql(&file), ()).unwrap();
    // The checkpoint's boundary is published, no manifest written yet
    let (from, to) = (db_dir.clone(), image.clone());
    stoolap::test_failpoints::after_checkpoint_managers_taken(move || crash_image(&from, &to));
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    drop(db);
    let db = open(&image);
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM t"), ROWS);
    assert_eq!(scalar(&db, "SELECT SUM(n) FROM t"), ROWS * (ROWS + 1));
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_crash_in_a_checkpoint_after_one_the_copy_held_back_keeps_its_rows() {
    let dir = tempfile::tempdir().unwrap();
    let file = csv(dir.path(), "rows.csv", 1..=ROWS);
    let db_dir = dir.path().join("db");
    let image = dir.path().join("image");
    let db = open(&db_dir);
    db.execute(TABLE, ()).unwrap();
    // A checkpoint while the rows are logged writes the table's manifest
    // without cutting the log, its log position left at 0
    let checkpointer = db.clone();
    stoolap::test_failpoints::before_volume_load_publishes(move || {
        checkpointer.execute("PRAGMA CHECKPOINT", ()).unwrap();
    });
    db.execute(&copy_sql(&file), ()).unwrap();
    let (from, to) = (db_dir.clone(), image.clone());
    stoolap::test_failpoints::after_checkpoint_managers_taken(move || crash_image(&from, &to));
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    drop(db);
    let db = open(&image);
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM t"), ROWS);
    assert_eq!(scalar(&db, "SELECT SUM(n) FROM t"), ROWS * (ROWS + 1));
}

#[test]
fn a_copy_into_a_name_two_renames_passed_keeps_every_table_apart_after_a_crash() {
    let dir = tempfile::tempdir().unwrap();
    let file = csv(dir.path(), "rows.csv", 1..=ROWS);
    let db_dir = dir.path().join("db");
    let db = open(&db_dir);
    db.execute(TABLE, ()).unwrap();
    db.execute("INSERT INTO t VALUES (-1, 5, 'old'), (-2, 6, 'old')", ())
        .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db.execute("ALTER TABLE t RENAME TO u", ()).unwrap();
    db.execute(TABLE, ()).unwrap();
    db.execute(&copy_sql(&file), ()).unwrap();
    db.execute("ALTER TABLE u RENAME TO v", ()).unwrap();
    let image = dir.path().join("image");
    crash_image(&db_dir, &image);
    drop(db);
    let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("the open failed: {e}"));
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM t"), ROWS);
    assert_eq!(scalar(&db, "SELECT SUM(n) FROM t"), ROWS * (ROWS + 1));
    assert_eq!(scalar(&db, "SELECT SUM(n) FROM v"), 11);
    db.execute(
        "CREATE TABLE u (id INTEGER PRIMARY KEY, n INTEGER, s TEXT)",
        (),
    )
    .unwrap();
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM u"), 0);
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_checkpoint_during_the_commit_lists_no_volume_before_its_marker() {
    let dir = tempfile::tempdir().unwrap();
    let file = csv(dir.path(), "rows.csv", 1..=ROWS);
    let db_dir = dir.path().join("db");
    let image = dir.path().join("image");
    let db = open(&db_dir);
    db.execute(TABLE, ()).unwrap();
    db.execute("INSERT INTO t VALUES (-1, 0, 'seed')", ())
        .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    // A reader keeps a later row hot, so a checkpoint goes straight to
    // writing the manifests
    let reader = db.clone();
    reader
        .execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
        .unwrap();
    assert_eq!(scalar(&reader, "SELECT COUNT(*) FROM t"), 1);
    db.execute("INSERT INTO t VALUES (-2, 0, 'hot')", ())
        .unwrap();
    let checkpointer = db.clone();
    let (from, to) = (db_dir.clone(), image.clone());
    stoolap::test_failpoints::before_commit_marker(move || {
        let (done, wait) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            checkpointer.execute("PRAGMA CHECKPOINT", ()).unwrap();
            let _ = done.send(());
        });
        let _ = wait.recv_timeout(std::time::Duration::from_secs(2));
        crash_image(&from, &to);
    });
    db.execute(&copy_sql(&file), ()).unwrap();
    reader.execute("COMMIT", ()).unwrap();
    drop((db, reader));
    let db = open(&image);
    assert_eq!(
        scalar(&db, "SELECT COUNT(*) FROM t"),
        2,
        "a copy without its marker came back"
    );
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_unique_index_created_while_the_copy_was_written_checks_its_rows() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rows.csv");
    let mut out = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
    writeln!(out, "id,n,s").unwrap();
    for id in 1..=ROWS {
        writeln!(out, "{id},{},name_{}", id * 2, id % 10).unwrap();
    }
    out.flush().unwrap();
    drop(out);
    let db = open(&dir.path().join("db"));
    db.execute(TABLE, ()).unwrap();
    let other = db.clone();
    stoolap::test_failpoints::before_volume_load_publishes(move || {
        other
            .execute("CREATE UNIQUE INDEX t_s ON t (s)", ())
            .unwrap();
    });
    let error = db.execute(&copy_sql(&path), ()).unwrap_err().to_string();
    assert!(error.to_lowercase().contains("unique"), "{error}");
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM t"), 0);
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_copy_past_its_deadline_at_the_publication_commits_nothing() {
    use stoolap::executor::DeadlineSite;
    use stoolap::test_failpoints::{keep_deadlines, pass_deadline_after, FailpointGuard};
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let file = csv(dir.path(), "rows.csv", 1..=ROWS);
    let db = open(&dir.path().join("db"));
    db.execute(TABLE, ()).unwrap();
    stoolap::test_failpoints::before_volume_load_publishes(|| {
        pass_deadline_after(DeadlineSite::Copy, 0);
    });
    let stopped = db.execute_with_timeout(&copy_sql(&file), (), 3_600_000);
    keep_deadlines();
    assert!(
        matches!(stopped, Err(stoolap::Error::QueryCancelled)),
        "{stopped:?}"
    );
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM t"), 0);
    assert_eq!(volume_files(&dir.path().join("db")), 0);
}

#[test]
fn a_copy_after_a_truncate_is_there_after_a_crash() {
    let dir = tempfile::tempdir().unwrap();
    let file = csv(dir.path(), "rows.csv", 1..=ROWS);
    let db_dir = dir.path().join("db");
    let db = open(&db_dir);
    db.execute(TABLE, ()).unwrap();
    db.execute("INSERT INTO t VALUES (-1, 0, 'seed')", ())
        .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db.execute("TRUNCATE TABLE t", ()).unwrap();
    db.execute(&copy_sql(&file), ()).unwrap();
    let image = dir.path().join("image");
    crash_image(&db_dir, &image);
    drop(db);
    let db = open(&image);
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM t"), ROWS);
    assert_eq!(scalar(&db, "SELECT SUM(n) FROM t"), ROWS * (ROWS + 1));
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_table_created_again_as_the_copy_began_takes_no_rows_checked_by_the_old_one() {
    let dir = tempfile::tempdir().unwrap();
    let file = csv(dir.path(), "rows.csv", 1..=ROWS);
    let db = open(&dir.path().join("db"));
    db.execute(TABLE, ()).unwrap();
    let other = db.clone();
    stoolap::test_failpoints::before_volume_load_begins(move || {
        other.execute("DROP TABLE t", ()).unwrap();
        other
            .execute(
                "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER CHECK (n < 0), s TEXT)",
                (),
            )
            .unwrap();
    });
    let _ = db.execute(&copy_sql(&file), ());
    assert_eq!(
        scalar(&db, "SELECT COUNT(*) FROM t"),
        0,
        "rows the new table's CHECK refuses were published into it"
    );
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_copy_whose_marker_failed_leaves_the_history_readable() {
    use std::sync::atomic::Ordering::Release;
    use stoolap::test_failpoints::{FailpointGuard, WAL_WRITE_FAIL};
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let file = csv(dir.path(), "rows.csv", 1..=ROWS);
    let db = open(&dir.path().join("db"));
    db.execute(TABLE, ()).unwrap();
    let mut tx = db.begin().unwrap();
    let before = tx.id();
    tx.execute("INSERT INTO t VALUES (-1, 0, 'seed')", ())
        .unwrap();
    tx.commit().unwrap();
    // A sealed row makes the point read through the volumes, and a later
    // commit ends the point below the copy's sequence
    db.engine().seal_for_test().unwrap();
    db.execute("INSERT INTO t VALUES (-2, 0, 'later')", ())
        .unwrap();
    let sql = format!("SELECT COUNT(*) FROM t AS OF TRANSACTION {before}");
    assert_eq!(
        db.query_one::<i64, _>(&sql, ()).map_err(|e| e.to_string()),
        Ok(1)
    );
    stoolap::test_failpoints::before_commit_marker(|| WAL_WRITE_FAIL.store(true, Release));
    assert!(db.execute(&copy_sql(&file), ()).is_err());
    WAL_WRITE_FAIL.store(false, Release);
    // Another text than the first, which a result cache answers
    let sql = format!("SELECT COUNT(id) FROM t AS OF TRANSACTION {before}");
    assert_eq!(
        db.query_one::<i64, _>(&sql, ()).map_err(|e| e.to_string()),
        Ok(1)
    );
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_copy_after_a_truncate_compacted_before_a_crash_keeps_its_rows() {
    copy_compacted_before_a_crash_after(&["TRUNCATE TABLE t"]);
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_copy_into_a_table_created_again_compacted_before_a_crash_keeps_its_rows() {
    copy_compacted_before_a_crash_after(&["DROP TABLE t", TABLE]);
}

/// A COPY into table t after `emptied` empties it, compacted while the log
/// still holds `emptied`, then a crash: the open keeps every row the COPY
/// and the rows after it left
#[cfg(feature = "test-failpoints")]
fn copy_compacted_before_a_crash_after(emptied: &[&str]) {
    let dir = tempfile::tempdir().unwrap();
    let file = csv(dir.path(), "rows.csv", 1..=ROWS);
    let db_dir = dir.path().join("db");
    let compacting = |dir: &Path| {
        let dsn = format!(
            "file://{}?checkpoint_interval=3600&compact_threshold=2",
            dir.display()
        );
        Database::open(&dsn).unwrap()
    };
    let db = compacting(&db_dir);
    db.execute(TABLE, ()).unwrap();
    db.execute("INSERT INTO t VALUES (-1, 0, 'seed')", ())
        .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    for sql in emptied {
        db.execute(sql, ()).unwrap();
    }
    // A reader keeps a later row hot, so the checkpoint keeps the log
    let reader = db.clone();
    reader
        .execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
        .unwrap();
    assert_eq!(scalar(&reader, "SELECT COUNT(*) FROM t"), 0);
    db.execute(&copy_sql(&file), ()).unwrap();
    let copied = segment_ids(&db);
    db.execute("INSERT INTO t VALUES (80000, 0, 'hot')", ())
        .unwrap();
    db.execute("DELETE FROM t WHERE id = 7", ()).unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    reader.execute("COMMIT", ()).unwrap();
    assert!(!db.engine().retire_volume_births_for_test("t"));
    db.engine().seal_for_test().unwrap();
    db.engine().compact_for_test().unwrap();
    let compacted = segment_ids(&db);
    assert!(
        copied.iter().all(|id| !compacted.contains(id)),
        "the compaction left the copy's volume: {copied:?} {compacted:?}"
    );
    let image = dir.path().join("image");
    crash_image(&db_dir, &image);
    drop((db, reader));
    let db = compacting(&image);
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM t"), ROWS);
    assert_eq!(scalar(&db, "SELECT SUM(n) FROM t"), ROWS * (ROWS + 1) - 14);
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_point_read_while_the_copy_commits_does_not_read_its_rows() {
    let dir = tempfile::tempdir().unwrap();
    let file = csv(dir.path(), "rows.csv", 1..=ROWS);
    let db = open(&dir.path().join("db"));
    db.execute(TABLE, ()).unwrap();
    let mut tx = db.begin().unwrap();
    let before = tx.id();
    tx.execute("INSERT INTO t VALUES (-1, 0, 'seed')", ())
        .unwrap();
    tx.commit().unwrap();
    let reader = db.clone();
    let seen = std::sync::Arc::new(std::sync::Mutex::new(None));
    let into = std::sync::Arc::clone(&seen);
    stoolap::test_failpoints::before_commit_marker(move || {
        let sql = format!("SELECT COUNT(*) FROM t AS OF TRANSACTION {before}");
        *into.lock().unwrap() = Some(
            reader
                .query_one::<i64, _>(&sql, ())
                .map_err(|e| e.to_string()),
        );
    });
    db.execute(&copy_sql(&file), ()).unwrap();
    assert_eq!(seen.lock().unwrap().take(), Some(Ok(1)));
}

#[test]
fn a_row_deleted_before_a_truncate_does_not_hide_the_copy_of_its_id() {
    let dir = tempfile::tempdir().unwrap();
    let file = csv(dir.path(), "rows.csv", 1..=ROWS);
    let db_dir = dir.path().join("db");
    let db = open(&db_dir);
    db.execute(TABLE, ()).unwrap();
    db.execute("INSERT INTO t VALUES (7, 0, 'old')", ())
        .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db.execute("DELETE FROM t WHERE id = 7", ()).unwrap();
    db.execute("TRUNCATE TABLE t", ()).unwrap();
    db.execute(&copy_sql(&file), ()).unwrap();
    let image = dir.path().join("image");
    crash_image(&db_dir, &image);
    drop(db);
    let db = open(&image);
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM t"), ROWS);
    assert_eq!(scalar(&db, "SELECT n FROM t WHERE id = 7"), 14);
}

#[test]
fn a_row_deleted_before_a_truncate_under_another_name_does_not_hide_the_copy_of_its_id() {
    let dir = tempfile::tempdir().unwrap();
    let file = csv(dir.path(), "rows.csv", 1..=ROWS);
    let db_dir = dir.path().join("db");
    let db = open(&db_dir);
    db.execute(TABLE, ()).unwrap();
    db.execute("INSERT INTO t VALUES (7, 0, 'old')", ())
        .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    for sql in [
        "DELETE FROM t WHERE id = 7",
        "ALTER TABLE t RENAME TO u",
        "TRUNCATE TABLE u",
        "ALTER TABLE u RENAME TO t",
    ] {
        db.execute(sql, ()).unwrap();
    }
    db.execute(&copy_sql(&file), ()).unwrap();
    let image = dir.path().join("image");
    crash_image(&db_dir, &image);
    drop(db);
    let db = open(&image);
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM t"), ROWS);
    assert_eq!(scalar(&db, "SELECT n FROM t WHERE id = 7"), 14);
}

#[test]
fn a_name_given_again_after_a_rename_keeps_both_tables_after_a_crash() {
    let dir = tempfile::tempdir().unwrap();
    let file = csv(dir.path(), "rows.csv", 1..=ROWS);
    let db_dir = dir.path().join("db");
    let db = open(&db_dir);
    db.execute(TABLE, ()).unwrap();
    db.execute("INSERT INTO t VALUES (-1, 5, 'old'), (-2, 6, 'old')", ())
        .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db.execute("ALTER TABLE t RENAME TO u", ()).unwrap();
    db.execute(TABLE, ()).unwrap();
    db.execute(&copy_sql(&file), ()).unwrap();
    let image = dir.path().join("image");
    crash_image(&db_dir, &image);
    drop(db);
    let db = Database::open(&dsn(&image)).unwrap_or_else(|e| panic!("the open failed: {e}"));
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM u"), 2);
    assert_eq!(scalar(&db, "SELECT SUM(n) FROM u"), 11);
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM t"), ROWS);
    assert_eq!(scalar(&db, "SELECT SUM(n) FROM t"), ROWS * (ROWS + 1));
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_point_read_in_a_transaction_while_the_copy_commits_does_not_read_its_rows() {
    let dir = tempfile::tempdir().unwrap();
    let file = csv(dir.path(), "rows.csv", 1..=ROWS);
    let db = open(&dir.path().join("db"));
    db.execute(TABLE, ()).unwrap();
    let mut tx = db.begin().unwrap();
    let before = tx.id();
    tx.execute("INSERT INTO t VALUES (-1, 0, 'seed')", ())
        .unwrap();
    tx.commit().unwrap();
    let reader = db.clone();
    let seen = std::sync::Arc::new(std::sync::Mutex::new(None));
    let into = std::sync::Arc::clone(&seen);
    stoolap::test_failpoints::before_commit_marker(move || {
        reader.execute("BEGIN", ()).unwrap();
        let sql = format!("SELECT COUNT(*) FROM t AS OF TRANSACTION {before}");
        let read = reader
            .query_one::<i64, _>(&sql, ())
            .map_err(|e| e.to_string());
        reader.execute("COMMIT", ()).unwrap();
        *into.lock().unwrap() = Some(read);
    });
    db.execute(&copy_sql(&file), ()).unwrap();
    assert_eq!(seen.lock().unwrap().take(), Some(Ok(1)));
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_checkpoint_while_the_copy_is_logged_keeps_its_rows_in_the_log() {
    let dir = tempfile::tempdir().unwrap();
    let file = csv(dir.path(), "rows.csv", 1..=ROWS);
    let db_dir = dir.path().join("db");
    let db = open(&db_dir);
    db.execute(TABLE, ()).unwrap();
    db.execute("INSERT INTO t VALUES (-1, 0, 'seed')", ())
        .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    // The rows are in the log, not yet committed, when the checkpoint runs
    let checkpointer = db.clone();
    stoolap::test_failpoints::before_volume_load_publishes(move || {
        checkpointer.execute("PRAGMA CHECKPOINT", ()).unwrap();
    });
    db.execute(&copy_sql(&file), ()).unwrap();
    let image = dir.path().join("image");
    crash_image(&db_dir, &image);
    drop(db);
    let db = open(&image);
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM t"), ROWS + 1);
    assert_eq!(scalar(&db, "SELECT SUM(n) FROM t"), ROWS * (ROWS + 1));
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_row_committed_into_the_range_meanwhile_fails_the_copy() {
    let dir = tempfile::tempdir().unwrap();
    let file = csv(dir.path(), "rows.csv", 1..=ROWS);
    let db = open(&dir.path().join("db"));
    db.execute(TABLE, ()).unwrap();
    let writer = db.clone();
    stoolap::test_failpoints::before_volume_load_publishes(move || {
        writer
            .execute("INSERT INTO t VALUES (35000, 0, 'late')", ())
            .unwrap();
    });
    let error = db.execute(&copy_sql(&file), ()).unwrap_err().to_string();
    assert!(error.contains("primary key"), "{error}");
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM t"), 1);
    assert_eq!(volume_rows(&db), 0);
}

#[cfg(feature = "test-failpoints")]
mod in_setter {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;
    use stoolap::core::Value;

    thread_local! {
        static IN_SETTER: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
            const { std::cell::RefCell::new(None) };
    }

    /// Runs the armed callback once, then answers its argument
    #[derive(Default)]
    struct InSetter;

    impl stoolap::functions::ScalarFunction for InSetter {
        fn name(&self) -> &str {
            "COPY_IN_SETTER"
        }
        fn info(&self) -> stoolap::functions::FunctionInfo {
            use stoolap::functions::{
                FunctionDataType, FunctionInfo, FunctionSignature, FunctionType,
            };
            FunctionInfo::new(
                "COPY_IN_SETTER",
                FunctionType::Scalar,
                "runs the armed callback once",
                FunctionSignature::new(FunctionDataType::Any, vec![FunctionDataType::Any], 1, 1),
            )
            .non_deterministic()
        }
        fn evaluate(&self, args: &[Value]) -> stoolap::core::Result<Value> {
            if let Some(run) = IN_SETTER.with(|slot| slot.borrow_mut().take()) {
                run();
            }
            Ok(args[0].clone())
        }
        fn clone_box(&self) -> Box<dyn stoolap::functions::ScalarFunction> {
            Box::new(InSetter)
        }
    }

    /// An `UPDATE` setter holds the table's seal fence for reading; a COPY
    /// publishing its volumes holds the DDL guard and waits for the fence.
    /// A table the setter creates waits for the guard: the COPY gives its
    /// volumes up and loads the rows through the table
    #[test]
    fn a_copy_publishing_while_a_setter_waits_for_the_ddl_guard_loads_through_the_table() {
        let _guard = stoolap::test_failpoints::FailpointGuard::new();
        let finished = copy_in_setter(|| {});
        let loaded = Some((true, None, ROWS as usize));
        assert_eq!(finished, Ok((Some(1), loaded, ROWS + 1)));
    }

    /// A COPY whose deadline passed while it waited for the fence loads no
    /// row through the table, though the rows it read left charges unpaid
    /// that would let some through unread by the clock
    #[test]
    fn a_copy_past_its_deadline_at_the_fence_loads_nothing_through_the_table() {
        let _guard = stoolap::test_failpoints::FailpointGuard::new();
        let finished = copy_in_setter(stoolap::test_failpoints::pass_deadline_checks_here);
        let cancelled = Some((true, Some("QueryCancelled".to_string()), 0));
        assert_eq!(finished, Ok((Some(1), cancelled, 1)));
    }

    /// A COPY whose deadline passes as it loads through the table stops
    /// there: each row loaded is charged
    #[test]
    fn a_copy_whose_deadline_passes_as_it_loads_through_the_table_stops() {
        let _guard = stoolap::test_failpoints::FailpointGuard::new();
        let finished = copy_in_setter(|| {
            stoolap::test_failpoints::pass_deadline_after_here(
                stoolap::executor::DeadlineSite::Copy,
                5,
            )
        });
        let cancelled = Some((true, Some("QueryCancelled".to_string()), 5));
        assert_eq!(finished, Ok((Some(1), cancelled, 1)));
    }

    /// Runs a COPY of `ROWS` rows with an hour's deadline from an `UPDATE`
    /// setter on `t`, runs `at_ddl_guard` on the COPY's thread, whose
    /// deadline modes stay with it, and creates a table once the COPY
    /// holds the DDL guard: the rows updated, whether the table was made,
    /// the COPY's error if any and the rows it loaded through the table,
    /// and the rows `t` holds after
    #[allow(clippy::type_complexity)]
    fn copy_in_setter(
        at_ddl_guard: fn(),
    ) -> Result<(Option<i64>, Option<(bool, Option<String>, usize)>, i64), mpsc::RecvTimeoutError>
    {
        stoolap::functions::registry::global_registry()
            .register_scalar::<InSetter>()
            .unwrap();
        let (done, finished) = mpsc::channel();
        std::thread::spawn(move || {
            let dir = tempfile::tempdir().unwrap();
            let file = csv(dir.path(), "rows.csv", 1..=ROWS);
            let db = open(&dir.path().join("db"));
            db.execute(TABLE, ()).unwrap();
            db.execute("INSERT INTO t VALUES (-1, 0, 'seed')", ())
                .unwrap();
            let beside = db.clone();
            let results = std::rc::Rc::new(std::cell::Cell::new(None));
            let slot = std::rc::Rc::clone(&results);
            IN_SETTER.with(|setter| {
                *setter.borrow_mut() = Some(Box::new(move || {
                    let (held, holding) = mpsc::channel();
                    let loader = beside.clone();
                    let copy = std::thread::spawn(move || {
                        stoolap::test_failpoints::after_volume_load_holds_ddl(move || {
                            at_ddl_guard();
                            let _ = held.send(());
                        });
                        let copied = loader.execute_with_timeout(&copy_sql(&file), (), 3_600_000);
                        (copied, stoolap::test_failpoints::volume_load_rows_drained())
                    });
                    // The COPY holds the DDL guard and goes on to the fence
                    holding.recv_timeout(Duration::from_secs(30)).unwrap();
                    let created = beside.execute("CREATE TABLE z (id INTEGER PRIMARY KEY)", ());
                    let (copied, drained) = copy.join().unwrap();
                    let error = copied.err().map(|error| match error {
                        stoolap::Error::QueryCancelled => "QueryCancelled".to_string(),
                        other => format!("{other:?}"),
                    });
                    slot.set(Some((created.is_ok(), error, drained)));
                }))
            });
            let updated = db.execute("UPDATE t SET n = COPY_IN_SETTER(n) WHERE id = -1", ());
            let rows = scalar(&db, "SELECT COUNT(*) FROM t");
            IN_SETTER.with(|slot| drop(slot.borrow_mut().take()));
            drop(db);
            drop(dir);
            let _ = done.send((updated.ok(), results.take(), rows));
        });
        finished.recv_timeout(Duration::from_secs(60))
    }

    /// A checkpoint that gives up a table's seal, its fence held by the
    /// setter running it, leaves the table's rows to the log: the log is
    /// synced before the checkpoint returns, in a mode that syncs no commit
    #[test]
    fn a_checkpoint_that_gives_up_a_seal_leaves_the_hot_rows_durable() {
        let _guard = stoolap::test_failpoints::FailpointGuard::new();
        stoolap::functions::registry::global_registry()
            .register_scalar::<InSetter>()
            .unwrap();
        let (done, finished) = mpsc::channel();
        std::thread::spawn(move || {
            let dir = tempfile::tempdir().unwrap();
            let (db_dir, image) = (dir.path().join("db"), dir.path().join("image"));
            let db = Database::open(&format!(
                "file://{}?checkpoint_interval=3600&sync_mode=off&checkpoint_on_close=off",
                db_dir.display()
            ))
            .unwrap();
            db.execute(TABLE, ()).unwrap();
            db.execute("INSERT INTO t VALUES (-1, 0, 'seed')", ())
                .unwrap();
            db.execute("PRAGMA CHECKPOINT", ()).unwrap();
            // Committed, in no synced file yet
            db.execute("INSERT INTO t VALUES (7, 14, 'kept')", ())
                .unwrap();
            let beside = db.clone();
            let checkpoint = std::rc::Rc::new(std::cell::Cell::new(None));
            let slot = std::rc::Rc::clone(&checkpoint);
            IN_SETTER.with(|setter| {
                *setter.borrow_mut() = Some(Box::new(move || {
                    slot.set(Some(beside.execute("PRAGMA CHECKPOINT", ()).is_ok()));
                    crash_image(&db_dir, &image);
                }))
            });
            let updated = db.execute("UPDATE t SET n = COPY_IN_SETTER(n) WHERE id = 7", ());
            let reopened = Database::open(&format!(
                "file://{}?checkpoint_interval=3600",
                dir.path().join("image").display()
            ))
            .unwrap();
            let kept = scalar(&reopened, "SELECT COUNT(*) FROM t WHERE id = 7");
            IN_SETTER.with(|slot| drop(slot.borrow_mut().take()));
            drop(reopened);
            drop(db);
            drop(dir);
            let _ = done.send((updated.ok(), checkpoint.take(), kept));
        });
        let finished = finished.recv_timeout(Duration::from_secs(60));
        assert_eq!(finished, Ok((Some(1), Some(true), 1)));
    }
}
