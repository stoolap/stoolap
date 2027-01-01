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

//! ADD COLUMN on a system-versioned table gives the column to the table and
//! to its history table, both or neither: with hot and sealed rows, in
//! memory and in files, whatever cuts the statement and however the
//! database opens again

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use stoolap::test_failpoints::{self as fp, FailpointGuard};
use stoolap::{Database, Error};

use crate::synced_copy::synced_copy;

fn open(dir: &Path) -> Database {
    open_in_mode(dir, "normal")
}

fn open_in_mode(dir: &Path, mode: &str) -> Database {
    let dsn = format!(
        "file://{}?sync_mode={mode}&checkpoint_interval=0&checkpoint_on_close=off",
        dir.display()
    );
    Database::open(&dsn).unwrap_or_else(|e| panic!("the open failed: {e}"))
}

fn run(db: &Database, statements: &[&str]) {
    for sql in statements {
        db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
}

fn refused(db: &Database, sql: &str, part: &str) {
    let error = db.execute(sql, ()).expect_err(sql).to_string();
    assert!(error.contains(part), "{sql}: {error}");
}

fn rows(db: &Database, sql: &str) -> Vec<String> {
    db.query(sql, ())
        .unwrap_or_else(|e| panic!("{sql}: {e}"))
        .map(|row| {
            let row = row.unwrap();
            let cells = (0..row.len()).map(|at| row.get_value(at).unwrap().to_string());
            cells.collect::<Vec<_>>().join("|")
        })
        .collect()
}

fn columns(db: &Database, table: &str) -> String {
    let rows = db.query(&format!("SELECT * FROM {table}"), ()).unwrap();
    rows.columns().join(" ")
}

/// Table `t` system-versioned, with rows 1 and 2, and the first image of
/// row 1 and the deleted row 3 in its history; the rows of both tables are
/// sealed when `sealed`
fn versioned_table(db: &Database, sealed: bool) {
    run(
        db,
        &[
            "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)",
            "CREATE INDEX by_n ON t (n)",
            "INSERT INTO t VALUES (1, 10), (2, 20), (3, 30)",
            "ALTER TABLE t ADD SYSTEM VERSIONING",
            "UPDATE t SET n = 11 WHERE id = 1",
            "DELETE FROM t WHERE id = 3",
        ],
    );
    if sealed {
        run(db, &["PRAGMA CHECKPOINT"]);
    }
}

/// `check` over [`versioned_table`] in memory, in files and sealed
fn each_layout(name: &str, check: impl Fn(&Database, &str)) {
    let _guard = FailpointGuard::new();
    for layout in ["memory", "file", "sealed"] {
        let dir = tempfile::tempdir().unwrap();
        let db = match layout {
            "memory" => Database::open(&format!("memory://add_column_{name}")).unwrap(),
            _ => open(dir.path()),
        };
        versioned_table(&db, layout == "sealed");
        check(&db, layout);
        db.close().unwrap();
    }
}

/// `check` over the database in `dir` as each open finds it: from the log,
/// from the log again, sealed, and from the checkpoint's copy of the catalog
fn each_open(dir: &Path, check: impl Fn(&Database, &str)) {
    for turn in ["replayed", "replayed again", "sealed", "checkpointed"] {
        let db = open(dir);
        check(&db, turn);
        if turn == "sealed" {
            run(&db, &["PRAGMA CHECKPOINT"]);
            check(&db, "sealed, live");
        }
        db.close().unwrap();
    }
}

const ADD_BOTH: [&str; 2] = [
    "ALTER TABLE t ADD COLUMN c INTEGER DEFAULT 5",
    "ALTER TABLE t ADD COLUMN d TEXT",
];

const HISTORY: &str = "SELECT id, n, c, d FROM t_history ORDER BY id, valid_to";

/// How many images of a key end at the time the next one begins
const FOLLOWED: &str = "SELECT COUNT(*) FROM t_history a JOIN t_history b \
                        ON a.id = b.id AND a.valid_to = b.valid_from";

/// How many rows begin at the time an image of their key ends
const CURRENT: &str = "SELECT COUNT(*) FROM t JOIN t_history h \
                       ON t.id = h.id AND t.valid_from = h.valid_to";

/// The writes made once `t` has the columns, a statement each
const WRITES: [&str; 8] = [
    "UPDATE t SET c = 6, d = 'x' WHERE id = 2",
    "UPDATE t SET n = 21 WHERE id = 2",
    "INSERT INTO t VALUES (4, 40, 7, 'y')",
    "INSERT INTO t (id, n) VALUES (5, 50)",
    "INSERT INTO t VALUES (4, 41, 8, 'z') ON CONFLICT (id) DO UPDATE SET d = excluded.d",
    "DELETE FROM t WHERE id = 1",
    "UPDATE t SET d = 'w' WHERE id = 5",
    "UPDATE t SET d = 'v' WHERE id = 5",
];

fn check_written(db: &Database, when: &str) {
    assert_eq!(columns(db, "t"), "id n c d", "{when}");
    assert_eq!(
        columns(db, "t_history"),
        "id n valid_from valid_to c d",
        "{when}"
    );
    assert_eq!(
        rows(db, "SELECT * FROM t ORDER BY id"),
        ["2|21|6|x", "4|40|7|z", "5|50|5|v"],
        "{when}"
    );
    assert_eq!(
        rows(db, HISTORY),
        [
            "1|10|5|NULL",
            "1|11|5|NULL",
            "2|20|5|NULL",
            "2|20|6|x",
            "3|30|5|NULL",
            "4|40|7|y",
            "5|50|5|NULL",
            "5|50|5|w",
        ],
        "{when}"
    );
    assert_eq!(rows(db, FOLLOWED), ["3"], "{when}");
    assert_eq!(rows(db, CURRENT), ["3"], "{when}");
    let without = "SELECT COUNT(*) FROM t_history WHERE valid_from IS NULL \
                   OR valid_to IS NULL OR valid_from >= valid_to";
    assert_eq!(rows(db, without), ["0"], "{when}");
    assert_eq!(rows(db, "SELECT id FROM t WHERE n = 21"), ["2"], "{when}");
    assert_eq!(rows(db, "SELECT id FROM t WHERE c = 5"), ["5"], "{when}");
    assert_eq!(
        rows(db, "SELECT n FROM t_history WHERE id = 3 AND c = 5"),
        ["30"],
        "{when}"
    );
    assert_eq!(
        rows(db, "SHOW CREATE TABLE t_history"),
        [
            "t_history|CREATE TABLE t_history (id INTEGER, n INTEGER, valid_from TIMESTAMP, \
          valid_to TIMESTAMP, c INTEGER, d TEXT)"
        ],
        "{when}"
    );
}

/// A row that has not changed since before the column and an image that
/// ended before it hold the same value of it, the default or NULL
#[test]
fn both_tables_take_the_column_and_every_write_keeps_it() {
    let _guard = FailpointGuard::new();
    for layout in ["memory", "file", "sealed", "sealed after", "reopened"] {
        let dir = tempfile::tempdir().unwrap();
        let mut db = match layout {
            "memory" => Database::open("memory://add_column_written").unwrap(),
            _ => open(dir.path()),
        };
        versioned_table(&db, layout == "sealed");
        run(&db, &ADD_BOTH);
        if layout == "sealed after" {
            run(&db, &["PRAGMA CHECKPOINT"]);
        }
        if layout == "reopened" {
            db.close().unwrap();
            db = open(dir.path());
        }
        assert_eq!(
            rows(&db, "SELECT * FROM t ORDER BY id"),
            ["1|11|5|NULL", "2|20|5|NULL"],
            "{layout}"
        );
        assert_eq!(rows(&db, HISTORY), ["1|10|5|NULL", "3|30|5|NULL"]);
        run(&db, &WRITES);
        check_written(&db, layout);
        db.close().unwrap();
        if layout != "memory" {
            each_open(dir.path(), |db, turn| {
                check_written(db, &format!("{layout}, {turn}"));
            });
            let db = open(dir.path());
            run(
                &db,
                &["DELETE FROM t WHERE id = 2", "PRAGMA CHECKPOINT", "VACUUM"],
            );
            let images = "SELECT n, c, d FROM t_history WHERE id = 2 ORDER BY valid_to";
            assert_eq!(rows(&db, images), ["20|5|NULL", "20|6|x", "21|6|x"]);
        }
    }
}

#[test]
fn a_transaction_of_many_rows_and_a_copy_keep_the_columns() {
    let files = tempfile::tempdir().unwrap();
    let csv = files.path().join("rows.csv");
    std::fs::write(&csv, "4,40,1,a\n5,50,2,b\n").unwrap();
    each_layout("many", |db, layout| {
        run(
            db,
            &[
                ADD_BOTH[0],
                ADD_BOTH[1],
                &format!(
                    "COPY t FROM '{}' WITH (FORMAT CSV, HEADER false)",
                    csv.display()
                ),
                "BEGIN",
                "UPDATE t SET c = c + 1",
                "INSERT INTO t VALUES (6, 60, 6, 'new')",
                "UPDATE t SET d = 'own' WHERE id = 6",
                "UPDATE t SET n = 0 WHERE id = 5",
                "DELETE FROM t WHERE id = 4",
                "COMMIT",
            ],
        );
        assert_eq!(
            rows(db, "SELECT * FROM t ORDER BY id"),
            ["1|11|6|NULL", "2|20|6|NULL", "5|0|3|b", "6|60|6|own"],
            "{layout}"
        );
        assert_eq!(
            rows(db, HISTORY),
            [
                "1|10|5|NULL",
                "1|11|5|NULL",
                "2|20|5|NULL",
                "3|30|5|NULL",
                "4|40|1|a",
                "5|50|2|b",
            ],
            "{layout}"
        );
        // One commit, one time in both tables
        assert_eq!(
            rows(
                db,
                "SELECT COUNT(DISTINCT valid_from), COUNT(*) FROM t WHERE id <> 0"
            ),
            ["1|4"],
            "{layout}"
        );
    });
}

#[test]
fn the_table_alone_keeps_the_constraints_of_the_column() {
    each_layout("constraints", |db, layout| {
        for (sql, part) in [
            ("ALTER TABLE t ADD COLUMN e INTEGER NOT NULL", "not null"),
            (
                "ALTER TABLE t ADD COLUMN e INTEGER DEFAULT 5 CHECK (e > 5)",
                "CHECK",
            ),
            (
                "ALTER TABLE t ADD COLUMN e INTEGER CHECK (valid_from IS NULL)",
                "valid_from",
            ),
            ("ALTER TABLE t ADD COLUMN n TEXT", "duplicate column"),
            (
                "ALTER TABLE t ADD COLUMN valid_from TIMESTAMP",
                "'valid_from' is refused on 't': it takes a name the table's history uses",
            ),
            (
                "ALTER TABLE t ADD COLUMN Valid_To INTEGER",
                "'Valid_To' is refused on 't': it takes a name the table's history uses",
            ),
        ] {
            refused(db, sql, part);
            assert_eq!(columns(db, "t"), "id n", "{layout}: {sql}");
            assert_eq!(columns(db, "t_history"), "id n valid_from valid_to");
        }
        run(
            db,
            &[
                "ALTER TABLE t ADD COLUMN e INTEGER NOT NULL DEFAULT 5 CHECK (e > n - 20)",
                "UPDATE t SET e = 9 WHERE id = 1",
            ],
        );
        refused(db, "UPDATE t SET e = 0 WHERE id = 2", "CHECK");
        refused(db, "UPDATE t SET e = NULL WHERE id = 2", "not null");
        assert_eq!(
            rows(db, "SELECT * FROM t ORDER BY id"),
            ["1|11|9", "2|20|5"]
        );
        assert_eq!(
            rows(db, "SELECT id, n, e FROM t_history ORDER BY id, valid_to"),
            ["1|10|5", "1|11|5", "3|30|5"],
            "{layout}"
        );
        assert_eq!(
            rows(db, "SHOW CREATE TABLE t_history"),
            ["t_history|CREATE TABLE t_history (id INTEGER, n INTEGER, \
              valid_from TIMESTAMP, valid_to TIMESTAMP, e INTEGER)"]
        );
        assert_eq!(
            rows(db, "SHOW CREATE TABLE t"),
            ["t|CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER, \
              e INTEGER NOT NULL DEFAULT 5 CHECK (e > (n - 20))) WITH SYSTEM VERSIONING"]
        );

        // No row is left to lack the value: the images the history holds read NULL
        run(
            db,
            &[
                "DELETE FROM t",
                "ALTER TABLE t ADD COLUMN f INTEGER NOT NULL",
                "INSERT INTO t VALUES (1, 1, 1, 7)",
                "DELETE FROM t",
            ],
        );
        assert_eq!(
            rows(
                db,
                "SELECT f, COUNT(*) FROM t_history GROUP BY f ORDER BY 2"
            ),
            ["7|1", "NULL|5"],
            "{layout}"
        );
    });
}

#[test]
fn a_vector_column_goes_to_both_tables_with_its_dimensions() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    versioned_table(&db, true);
    run(
        &db,
        &[
            "ALTER TABLE t ADD COLUMN v VECTOR(2) DEFAULT '[1, 2]'",
            "UPDATE t SET v = '[3, 4]' WHERE id = 1",
            "UPDATE t SET v = '[5, 6]' WHERE id = 1",
        ],
    );
    refused(
        &db,
        "UPDATE t SET v = '[1, 2, 3]' WHERE id = 1",
        "dimension",
    );
    db.close().unwrap();
    each_open(dir.path(), |db, turn| {
        assert_eq!(
            rows(
                db,
                "SELECT id, VEC_TO_TEXT(v) FROM t_history ORDER BY id, valid_to"
            ),
            [
                "1|[1.0, 2.0]",
                "1|[1.0, 2.0]",
                "1|[3.0, 4.0]",
                "3|[1.0, 2.0]"
            ],
            "{turn}"
        );
    });
}

/// Neither table has column `c`, nor does either once the database opens
/// again, and the statement is taken then. A log that failed a write takes
/// no other before that: `writes` says whether it still does
fn check_neither(db: Database, dir: &Path, writes: bool, case: &str) {
    const CHANGE: &str = "UPDATE t SET n = 12 WHERE id = 1";
    let check = |db: &Database, when: &str| {
        assert_eq!(columns(db, "t"), "id n", "{case}, {when}");
        assert_eq!(
            columns(db, "t_history"),
            "id n valid_from valid_to",
            "{case}, {when}"
        );
    };
    check(&db, "live");
    assert_eq!(rows(&db, "SELECT * FROM t ORDER BY id"), ["1|11", "2|20"]);
    if writes {
        run(&db, &[CHANGE]);
        assert_eq!(rows(&db, CURRENT), ["1"], "{case}");
    }
    let _ = db.close();
    let db = open(dir);
    check(&db, "reopened");
    if !writes {
        run(&db, &[CHANGE]);
    }
    assert_eq!(rows(&db, "SELECT * FROM t ORDER BY id"), ["1|12", "2|20"]);
    run(&db, &[ADD_BOTH[0]]);
    db.close().unwrap();
    each_open(dir, |db, turn| {
        assert_eq!(
            rows(db, "SELECT * FROM t ORDER BY id"),
            ["1|12|5", "2|20|5"],
            "{case}, {turn}"
        );
        assert_eq!(
            rows(db, "SELECT id, n, c FROM t_history ORDER BY id, valid_to"),
            ["1|10|5", "1|11|5", "3|30|5"],
            "{case}, {turn}"
        );
    });
}

#[test]
fn a_statement_cut_or_refused_leaves_neither_table_with_the_column() {
    let _guard = FailpointGuard::new();
    for sealed in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let db = open(dir.path());
        versioned_table(&db, sealed);
        fp::cut_next_versioning_before_marker();
        refused(&db, ADD_BOTH[0], "cut before the marker");
        check_neither(db, dir.path(), true, &format!("cut, sealed: {sealed}"));

        let dir = tempfile::tempdir().unwrap();
        let db = open(dir.path());
        versioned_table(&db, sealed);
        fp::WAL_WRITE_FAIL.store(true, Ordering::SeqCst);
        let added = db.execute(ADD_BOTH[0], ());
        fp::WAL_WRITE_FAIL.store(false, Ordering::SeqCst);
        assert!(
            added.is_err() && !matches!(added, Err(Error::WalOutcomeUnknown { .. })),
            "{added:?}"
        );
        let case = format!("refused, sealed: {sealed}");
        check_neither(db, dir.path(), false, &case);
    }
}

/// The record may be in the log or not: no statement reads or writes a
/// table until the next open decides, and it decides for both. The write is
/// cut in its last bytes: the marker of the two records is lost, while the
/// one record of a table without a history is whole
#[test]
fn an_unknown_outcome_leaves_the_tables_closed() {
    let _guard = FailpointGuard::new();
    for versioned in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let db = open(dir.path());
        versioned_table(&db, true);
        let tables = match versioned {
            true => vec![("t", "id n"), ("t_history", "id n valid_from valid_to")],
            false => {
                run(&db, &["ALTER TABLE t DROP SYSTEM VERSIONING"]);
                vec![("t", "id n c")]
            }
        };
        fp::WAL_WRITE_PARTIAL.store(true, Ordering::SeqCst);
        fp::WAL_CUT_FAIL.store(true, Ordering::SeqCst);
        let added = db.execute(ADD_BOTH[0], ());
        fp::WAL_CUT_FAIL.store(false, Ordering::SeqCst);
        fp::WAL_WRITE_PARTIAL.store(false, Ordering::SeqCst);
        assert!(
            matches!(added, Err(Error::WalOutcomeUnknown { .. })),
            "versioned: {versioned}: {added:?}"
        );
        for (table, _) in &tables {
            let sql = format!("SELECT n FROM {table} WHERE id = 1");
            let answer = db.query(&sql, ()).and_then(|rows| {
                let rows: Result<Vec<_>, _> = rows.collect();
                rows.map(|rows| rows.len())
            });
            assert!(
                matches!(answer, Err(Error::SchemaChanged { .. })),
                "{table}, versioned: {versioned}: {answer:?}"
            );
        }
        let _ = db.close();
        let db = open(dir.path());
        for (table, held) in tables {
            assert_eq!(columns(&db, table), held, "{table}, versioned: {versioned}");
        }
    }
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

/// The log file of the database in `dir` that takes the next record
fn last_log(dir: &Path) -> PathBuf {
    let files = std::fs::read_dir(dir.join("wal")).unwrap();
    let logs = files.map(|entry| entry.unwrap().path());
    logs.filter(|path| path.extension().is_some_and(|kind| kind == "log"))
        .max()
        .unwrap()
}

fn log_length(dir: &Path) -> u64 {
    std::fs::metadata(last_log(dir)).unwrap().len()
}

fn cut_log(dir: &Path, length: u64) {
    let log = std::fs::OpenOptions::new().write(true).open(last_log(dir));
    log.unwrap().set_len(length).unwrap();
}

/// The log of a crash inside the statement ends anywhere in what it wrote
#[test]
fn a_log_that_ends_inside_the_statement_opens_with_both_columns_or_neither() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let (live, image) = (dir.path().join("live"), dir.path().join("image"));
    let db = open(&live);
    versioned_table(&db, false);
    let start = log_length(&live);
    let (from, to) = (live.clone(), image.clone());
    fp::after_versioning_recorded(move || crash_image(&from, &to));
    run(&db, &[ADD_BOTH[0]]);
    db.close().unwrap();
    let end = log_length(&image);
    assert!(start < end, "{start}, {end}");
    for length in (start..end).step_by(5).chain([end]) {
        let cut = dir.path().join(format!("cut_{length}"));
        crash_image(&image, &cut);
        cut_log(&cut, length);
        let db = open(&cut);
        let held = (columns(&db, "t"), columns(&db, "t_history"));
        let whole = match length == end {
            true => ("id n c", "id n valid_from valid_to c"),
            false => ("id n", "id n valid_from valid_to"),
        };
        assert_eq!(
            (held.0.as_str(), held.1.as_str()),
            whole,
            "{length} of {start} to {end}"
        );
    }
}

#[test]
fn a_crash_after_the_marker_opens_with_the_column_in_both_tables() {
    let _guard = FailpointGuard::new();
    for sealed in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let (live, image) = (dir.path().join("live"), dir.path().join("image"));
        let db = open(&live);
        versioned_table(&db, sealed);
        let (from, to) = (live.clone(), image.clone());
        fp::after_versioning_recorded(move || crash_image(&from, &to));
        run(&db, &[ADD_BOTH[0]]);
        db.close().unwrap();
        let db = open(&image);
        run(&db, &[ADD_BOTH[1]]);
        run(&db, &WRITES);
        check_written(&db, &format!("sealed: {sealed}"));
        db.close().unwrap();
        each_open(&image, |db, turn| {
            check_written(db, &format!("sealed: {sealed}, {turn}"));
        });
    }
}

/// The database in `dir` holds column `c` in both tables, with its default
/// in every row from before it, and takes what is written next, over every
/// open
fn check_both(dir: &Path, case: &str) {
    let db = open(dir);
    assert_eq!(columns(&db, "t"), "id n c", "{case}");
    assert_eq!(
        columns(&db, "t_history"),
        "id n valid_from valid_to c",
        "{case}"
    );
    assert_eq!(
        rows(&db, "SELECT * FROM t ORDER BY id"),
        ["1|11|5", "2|20|5"],
        "{case}"
    );
    assert_eq!(
        rows(&db, "SELECT id, n, c FROM t_history ORDER BY id, valid_to"),
        ["1|10|5", "3|30|5"],
        "{case}"
    );
    run(&db, &[ADD_BOTH[1]]);
    run(&db, &WRITES);
    check_written(&db, case);
    db.close().unwrap();
    each_open(dir, |db, turn| {
        check_written(db, &format!("{case}, {turn}"));
    });
}

/// Each sync mode, with the rows of both tables hot and sealed
const RETURNS: [(&str, bool); 4] = [
    ("full", false),
    ("full", true),
    ("normal", false),
    ("normal", true),
];

/// The statement syncs its records and their marker before it returns, in
/// Normal mode as in Full: the synced part of the log ends with that marker
#[test]
fn the_log_synced_when_the_statement_returns_holds_the_column_of_both_tables() {
    let _guard = FailpointGuard::new();
    for (mode, sealed) in RETURNS {
        let case = format!("{mode}, sealed: {sealed}");
        let dir = tempfile::tempdir().unwrap();
        let live = dir.path().join("live");
        let (whole, short) = (dir.path().join("whole"), dir.path().join("short"));
        fp::note_synced_files_under(Some(&live));
        let db = open_in_mode(&live, mode);
        versioned_table(&db, sealed);
        run(&db, &[ADD_BOTH[0]]);
        synced_copy(&live, &whole);
        fp::note_synced_files_under(None);
        db.close().unwrap();

        crash_image(&whole, &short);
        cut_log(&short, log_length(&whole) - 1);
        check_both(&whole, &case);
        let case = format!("{case}, a byte short");
        check_neither(open(&short), &short, true, &case);
    }
}

/// No close and no drop follows the statement, and nothing is written after
/// it. The system keeps what an ended process wrote, synced or not: this
/// says nothing about a loss of power
#[test]
fn a_process_that_ends_when_the_statement_returns_leaves_the_column_in_both_tables() {
    const NAME: &str = "versioning_add_column_test::\
        a_process_that_ends_when_the_statement_returns_leaves_the_column_in_both_tables";
    const CHILD_DIR: &str = "STOOLAP_ADD_COLUMN_EXIT_DIR";
    const CHILD_MODE: &str = "STOOLAP_ADD_COLUMN_EXIT_MODE";
    const CHILD_SEALED: &str = "STOOLAP_ADD_COLUMN_EXIT_SEALED";
    const RETURNED: i32 = 42;
    if let Some(dir) = std::env::var_os(CHILD_DIR) {
        let dir = PathBuf::from(dir);
        let db = open_in_mode(&dir, &std::env::var(CHILD_MODE).unwrap());
        versioned_table(&db, std::env::var_os(CHILD_SEALED).is_some());
        run(&db, &[ADD_BOTH[0]]);
        let length = log_length(&dir).to_string();
        std::fs::write(dir.with_extension("returned"), length).unwrap();
        std::process::exit(RETURNED);
    }

    let _guard = FailpointGuard::new();
    for (mode, sealed) in RETURNS {
        let case = format!("{mode}, sealed: {sealed}");
        let dir = tempfile::tempdir().unwrap();
        let files = dir.path().join("files");
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child
            .args(["--exact", NAME])
            .env(CHILD_DIR, &files)
            .env(CHILD_MODE, mode)
            .env_remove(CHILD_SEALED);
        if sealed {
            child.env(CHILD_SEALED, "yes");
        }
        assert_eq!(child.status().unwrap().code(), Some(RETURNED), "{case}");
        let returned = std::fs::read_to_string(files.with_extension("returned")).unwrap();
        assert_eq!(log_length(&files).to_string(), returned, "{case}");
        check_both(&files, &case);
    }
}

#[test]
fn a_backup_brings_back_the_columns_of_both_tables() {
    let _guard = FailpointGuard::new();
    for sealed in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let db = open(dir.path());
        versioned_table(&db, sealed);
        run(&db, &ADD_BOTH);
        run(&db, &WRITES[..4]);
        run(
            &db,
            &[
                "PRAGMA SNAPSHOT",
                "DELETE FROM t",
                "ALTER TABLE t ADD COLUMN later INTEGER",
                "ALTER TABLE t DROP SYSTEM VERSIONING",
                "DROP TABLE t_history",
                "PRAGMA RESTORE",
            ],
        );
        run(&db, &WRITES[4..]);
        check_written(&db, &format!("restored, sealed: {sealed}"));
        db.close().unwrap();
        each_open(dir.path(), |db, turn| {
            check_written(db, &format!("restored, sealed: {sealed}, {turn}"));
        });
    }
}

/// The hidden column leaves the middle of the table, and the history table
/// goes on as an ordinary one
#[test]
fn dropping_the_history_takes_the_hidden_column_from_the_middle() {
    let _guard = FailpointGuard::new();
    for layout in ["memory", "file", "sealed before", "sealed after"] {
        let dir = tempfile::tempdir().unwrap();
        let db = match layout {
            "memory" => Database::open("memory://add_column_dropped").unwrap(),
            _ => open(dir.path()),
        };
        versioned_table(&db, layout == "sealed before");
        run(&db, &ADD_BOTH);
        run(&db, &["CREATE INDEX by_c ON t (c)"]);
        run(&db, &WRITES);
        if layout == "sealed after" {
            run(&db, &["PRAGMA CHECKPOINT"]);
        }
        let (table, history) = (
            rows(&db, "SELECT * FROM t ORDER BY id"),
            rows(&db, "SELECT * FROM t_history ORDER BY id, valid_to"),
        );
        assert_eq!((table.len(), history.len()), (3, 8), "{layout}");
        run(&db, &["ALTER TABLE t DROP SYSTEM VERSIONING"]);
        let check = |db: &Database, when: &str| {
            assert!(db.query("SELECT valid_from FROM t", ()).is_err());
            assert_eq!(rows(db, "SELECT * FROM t ORDER BY id"), table, "{when}");
            assert_eq!(
                rows(db, "SELECT * FROM t_history ORDER BY id, valid_to"),
                history,
                "{when}"
            );
            assert_eq!(rows(db, "SELECT id FROM t WHERE c = 7"), ["4"], "{when}");
            assert_eq!(rows(db, "SELECT id FROM t WHERE n = 50"), ["5"], "{when}");
        };
        check(&db, layout);
        db.close().unwrap();
        if layout == "memory" {
            continue;
        }
        each_open(dir.path(), |db, turn| {
            check(db, &format!("{layout}, {turn}"));
        });
        let db = open(dir.path());
        run(
            &db,
            &[
                "UPDATE t SET d = 'last' WHERE id = 5",
                "DELETE FROM t_history WHERE id < 5",
                "UPDATE t_history SET c = 0 WHERE d = 'w'",
                "ALTER TABLE t ADD COLUMN valid_to INTEGER DEFAULT 1",
            ],
        );
        assert_eq!(
            rows(&db, "SELECT * FROM t WHERE id = 5"),
            ["5|50|5|last|1"],
            "{layout}"
        );
        assert_eq!(rows(&db, HISTORY), ["5|50|5|NULL", "5|50|0|w"], "{layout}");
    }
}

/// A second history begins with the columns the first one's table had
#[test]
fn a_second_history_holds_the_added_columns_before_its_times() {
    each_layout("second", |db, layout| {
        run(db, &ADD_BOTH);
        run(
            db,
            &[
                "ALTER TABLE t DROP SYSTEM VERSIONING",
                "DROP TABLE t_history",
                "ALTER TABLE t ADD SYSTEM VERSIONING",
                "ALTER TABLE t ADD COLUMN e INTEGER DEFAULT 1",
                "UPDATE t SET e = 2 WHERE id = 1",
            ],
        );
        assert_eq!(
            columns(db, "t_history"),
            "id n c d valid_from valid_to e",
            "{layout}"
        );
        assert_eq!(
            rows(db, "SELECT id, n, c, d, e FROM t_history"),
            ["1|11|5|NULL|1"],
            "{layout}"
        );
        assert_eq!(rows(db, "SELECT * FROM t WHERE id = 1"), ["1|11|5|NULL|2"]);
    });
}
