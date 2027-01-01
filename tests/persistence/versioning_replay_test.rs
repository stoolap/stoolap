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

//! A table and its history table begin together or not at all: cut before
//! the marker, crashed after it, replayed twice, checkpointed, backed up
//! and restored, and opened with the clock set back

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use stoolap::test_failpoints::{self as fp, FailpointGuard};
use stoolap::Database;

fn dsn(dir: &Path) -> String {
    format!(
        "file://{}?checkpoint_interval=0&checkpoint_on_close=off",
        dir.display()
    )
}

fn open(dir: &Path) -> Database {
    Database::open(&dsn(dir)).unwrap_or_else(|e| panic!("the open failed: {e}"))
}

fn run(db: &Database, statements: &[&str]) {
    for sql in statements {
        db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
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

fn tables(db: &Database) -> Vec<String> {
    let mut names = rows(db, "SHOW TABLES");
    names.sort();
    names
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

/// Table `t` with rows 1 and 2 sealed and rows 3 and 4 hot, one row of each
/// changed since
fn mixed_table(db: &Database) {
    run(
        db,
        &[
            "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)",
            "CREATE INDEX by_n ON t (n)",
            "INSERT INTO t VALUES (1, 10), (2, 20)",
            "PRAGMA CHECKPOINT",
            "INSERT INTO t VALUES (3, 30), (4, 40)",
            "UPDATE t SET n = n + 1 WHERE id IN (2, 3)",
        ],
    );
}

const ADD: &str = "ALTER TABLE t ADD SYSTEM VERSIONING";
const MIXED: [&str; 4] = ["1|10", "2|21", "3|31", "4|40"];

/// The one time every row of `t` holds
fn since(db: &Database) -> String {
    let times = rows(db, "SELECT DISTINCT valid_from FROM t");
    assert_eq!(times.len(), 1, "{times:?}");
    assert_ne!(times[0], "NULL");
    times.into_iter().next().unwrap()
}

/// The volume files of `dir` with their lengths
fn volumes(dir: &Path) -> Vec<(PathBuf, u64)> {
    let mut found = Vec::new();
    let mut pending = vec![dir.join("volumes")];
    while let Some(at) = pending.pop() {
        for entry in std::fs::read_dir(at).unwrap() {
            let entry = entry.unwrap();
            if entry.file_type().unwrap().is_dir() {
                pending.push(entry.path());
            } else if entry.path().extension().is_some_and(|e| e == "vol") {
                found.push((entry.path(), entry.metadata().unwrap().len()));
            }
        }
    }
    found.sort();
    found
}

#[test]
fn a_statement_cut_before_its_marker_leaves_nothing_of_either_table() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    mixed_table(&db);
    for sql in [
        ADD,
        "CREATE TABLE made (id INTEGER PRIMARY KEY) WITH SYSTEM VERSIONING",
    ] {
        fp::cut_next_versioning_before_marker();
        let error = db.execute(sql, ()).unwrap_err().to_string();
        assert!(error.contains("cut before the marker"), "{sql}: {error}");
        assert_eq!(tables(&db), ["t"], "{sql}");
    }
    assert_eq!(rows(&db, "SELECT * FROM t ORDER BY id"), MIXED);
    assert!(db.query("SELECT valid_from FROM t", ()).is_err());
    run(&db, &["UPDATE t SET n = 11 WHERE id = 1"]);
    db.close().unwrap();

    let db = open(dir.path());
    assert_eq!(tables(&db), ["t"]);
    assert_eq!(
        rows(&db, "SELECT * FROM t ORDER BY id"),
        ["1|11", "2|21", "3|31", "4|40"]
    );
    // The names are free, and the table takes a history as before
    run(
        &db,
        &[
            ADD,
            "CREATE TABLE made (id INTEGER PRIMARY KEY) WITH SYSTEM VERSIONING",
        ],
    );
    assert_eq!(tables(&db), ["made", "made_history", "t", "t_history"]);
    since(&db);
    db.close().unwrap();
    let db = open(dir.path());
    assert_eq!(tables(&db), ["made", "made_history", "t", "t_history"]);
}

#[test]
fn a_crash_after_the_marker_opens_with_both_tables() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let (live, added, created) = (
        dir.path().join("live"),
        dir.path().join("added"),
        dir.path().join("created"),
    );
    let db = open(&live);
    mixed_table(&db);
    let (from, to) = (live.clone(), added.clone());
    fp::after_versioning_recorded(move || crash_image(&from, &to));
    run(&db, &[ADD]);
    let (from, to) = (live.clone(), created.clone());
    fp::after_versioning_recorded(move || crash_image(&from, &to));
    run(
        &db,
        &["CREATE TABLE made (id INTEGER PRIMARY KEY) WITH SYSTEM VERSIONING"],
    );
    let stamp = since(&db);
    db.close().unwrap();

    for (image, expected) in [
        (&added, &["t", "t_history"][..]),
        (&created, &["made", "made_history", "t", "t_history"][..]),
    ] {
        // From the log, from the log again, then from the checkpoint's copy
        for turn in 0..4 {
            let db = open(image);
            assert_eq!(tables(&db), expected, "open {turn}");
            assert_eq!(since(&db), stamp, "open {turn}");
            assert_eq!(rows(&db, "SELECT * FROM t ORDER BY id"), MIXED);
            assert_eq!(rows(&db, "SELECT id FROM t WHERE n = 31"), ["3"]);
            assert!(db.execute("DELETE FROM t_history", ()).is_err());
            if turn == 1 {
                run(&db, &["PRAGMA CHECKPOINT"]);
            }
            db.close().unwrap();
        }
    }
}

#[test]
fn add_rewrites_no_volume_and_every_reopen_reads_its_time() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    mixed_table(&db);
    let before = volumes(dir.path());
    assert!(!before.is_empty());
    run(&db, &[ADD]);
    assert_eq!(volumes(dir.path()), before);
    let stamp = since(&db);
    run(
        &db,
        &["INSERT INTO t VALUES (5, 50)", "DELETE FROM t WHERE id = 1"],
    );
    db.close().unwrap();
    let expected = ["2|21|true", "3|31|true", "4|40|true", "5|50|false"];
    let shown =
        format!("SELECT *, valid_from IS NOT NULL AND valid_from = '{stamp}' FROM t ORDER BY id");
    for turn in 0..4 {
        let db = open(dir.path());
        assert_eq!(rows(&db, &shown), expected, "open {turn}");
        if turn == 1 {
            run(&db, &["PRAGMA CHECKPOINT"]);
            assert_eq!(rows(&db, &shown), expected, "checkpointed");
        }
        db.close().unwrap();
    }
}

#[test]
fn drop_and_a_second_history_replay_in_order() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    mixed_table(&db);
    run(
        &db,
        &[
            ADD,
            "INSERT INTO t VALUES (5, 50)",
            "ALTER TABLE t DROP SYSTEM VERSIONING",
            "INSERT INTO t VALUES (6, 60)",
            "ALTER TABLE t_history RENAME TO first_history",
            "INSERT INTO first_history VALUES (1, 1, NOW(), NOW())",
            ADD,
        ],
    );
    let stamp = since(&db);
    run(&db, &["INSERT INTO t VALUES (7, 70)"]);
    let read = "SELECT id, n, valid_from FROM t ORDER BY id";
    let expected = rows(&db, read);
    assert_eq!(expected.len(), 7);
    assert_eq!(
        rows(
            &db,
            &format!("SELECT id FROM t WHERE valid_from > '{stamp}'")
        ),
        ["7"]
    );
    db.close().unwrap();
    for turn in 0..4 {
        let db = open(dir.path());
        assert_eq!(tables(&db), ["first_history", "t", "t_history"]);
        assert_eq!(rows(&db, read), expected, "open {turn}");
        assert_eq!(rows(&db, "SELECT id FROM first_history"), ["1"]);
        if turn == 1 {
            run(&db, &["PRAGMA CHECKPOINT"]);
        }
        db.close().unwrap();
    }
}

const HOUR: i64 = 3_600_000_000_000;

/// The ids of `u` as of `time`, or the error
fn as_of(db: &Database, time: &str) -> Result<Vec<String>, String> {
    let sql = format!("SELECT id FROM u AS OF TIMESTAMP '{time}' ORDER BY id");
    let rows = db.query(&sql, ()).map_err(|e| e.to_string())?;
    let ids = rows.map(|row| row.and_then(|row| row.get::<i64>(0)));
    let ids: Result<Vec<i64>, _> = ids.collect();
    Ok(ids
        .map_err(|e| e.to_string())?
        .iter()
        .map(i64::to_string)
        .collect())
}

/// An open whose clock is behind the largest time a versioned table holds
/// begins at that time: no AS OF reads before it, and no commit gets a time
/// the table holds already
#[test]
fn an_open_with_the_clock_set_back_goes_on_from_the_largest_stored_time() {
    let guard = FailpointGuard::new();
    for checkpointed in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let db = open(dir.path());
        mixed_table(&db);
        run(
            &db,
            &[
                "CREATE TABLE u (id INTEGER PRIMARY KEY)",
                "INSERT INTO u VALUES (1)",
                ADD,
            ],
        );
        let stamp = since(&db);
        if checkpointed {
            run(&db, &["PRAGMA CHECKPOINT"]);
        }
        db.close().unwrap();

        fp::COMMIT_CLOCK_SHIFT.store(-HOUR, Ordering::Release);
        let db = open(dir.path());
        let before = shifted(&stamp, -1);
        let error = as_of(&db, &before).unwrap_err();
        assert!(error.contains("AS OF"), "{error}");
        run(&db, &["INSERT INTO u VALUES (2)"]);
        assert_eq!(as_of(&db, &stamp), Ok(vec!["1".to_string()]));
        assert!(as_of(&db, &before).is_err());
        // A second history begins above the first, not at the clock
        run(&db, &["ALTER TABLE u ADD SYSTEM VERSIONING"]);
        let later = rows(
            &db,
            "SELECT COUNT(*) FROM u JOIN t ON u.valid_from > t.valid_from",
        );
        assert_eq!(later, ["8"]);
        db.close().unwrap();
        fp::COMMIT_CLOCK_SHIFT.store(0, Ordering::Release);

        // With the clock ahead the open point is the clock's
        let db = open(dir.path());
        let error = as_of(&db, &stamp).unwrap_err();
        assert!(error.contains("AS OF"), "{error}");
        assert_eq!(as_of(&db, "2200-01-01").unwrap().len(), 2);
        db.close().unwrap();
    }
    drop(guard);
}

/// The time `text` shows, `seconds` later
fn shifted(text: &str, seconds: i64) -> String {
    let time = chrono::DateTime::parse_from_rfc3339(text).unwrap();
    (time + chrono::Duration::seconds(seconds)).to_rfc3339()
}

fn snapshots(dir: &Path, table: &str) -> Vec<PathBuf> {
    let mut found: Vec<PathBuf> = std::fs::read_dir(dir.join("snapshots").join(table))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    found.sort();
    found
}

#[test]
fn a_backup_brings_back_both_tables_or_the_restore_changes_nothing() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    mixed_table(&db);
    run(
        &db,
        &[
            "CREATE TABLE plain (id INTEGER PRIMARY KEY)",
            "INSERT INTO plain VALUES (1)",
            ADD,
            "PRAGMA SNAPSHOT",
        ],
    );
    let stamp = since(&db);
    let changes = [
        "ALTER TABLE t DROP SYSTEM VERSIONING",
        "DROP TABLE t_history",
        "UPDATE t SET n = 0",
        "INSERT INTO plain VALUES (2)",
    ];
    run(&db, &changes);

    // One of the pair is gone: nothing changes, the unrelated table neither
    for missing in ["t", "t_history"] {
        let snapshot = snapshots(dir.path(), missing).pop().unwrap();
        let aside = dir.path().join("aside.bin");
        std::fs::rename(&snapshot, &aside).unwrap();
        let error = db.execute("PRAGMA RESTORE", ()).unwrap_err().to_string();
        assert!(error.contains("needs the one of"), "{missing}: {error}");
        assert_eq!(tables(&db), ["plain", "t"], "{missing}");
        assert_eq!(rows(&db, "SELECT DISTINCT n FROM t"), ["0"], "{missing}");
        assert_eq!(rows(&db, "SELECT * FROM plain"), ["1", "2"], "{missing}");
        std::fs::rename(&aside, &snapshot).unwrap();
    }

    run(&db, &["PRAGMA RESTORE"]);
    let check = |db: &Database, when: &str| {
        assert_eq!(tables(db), ["plain", "t", "t_history"], "{when}");
        assert_eq!(since(db), stamp, "{when}");
        assert_eq!(rows(db, "SELECT * FROM t ORDER BY id"), MIXED, "{when}");
        assert_eq!(rows(db, "SELECT * FROM plain"), ["1"], "{when}");
        assert_eq!(rows(db, "SHOW INDEXES FROM t_history").len(), 1, "{when}");
        for sql in ["DELETE FROM t_history", "DROP TABLE t", "TRUNCATE TABLE t"] {
            assert!(db.execute(sql, ()).is_err(), "{when}: {sql}");
        }
    };
    check(&db, "restored");
    db.close().unwrap();
    let db = open(dir.path());
    check(&db, "reopened");
    run(&db, &["PRAGMA CHECKPOINT"]);
    db.close().unwrap();
    check(&open(dir.path()), "checkpointed");
}

#[test]
fn a_restore_past_the_end_of_a_history_brings_no_history_back() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    mixed_table(&db);
    run(&db, &[ADD, "PRAGMA SNAPSHOT"]);
    std::thread::sleep(std::time::Duration::from_millis(5));
    run(
        &db,
        &[
            "ALTER TABLE t DROP SYSTEM VERSIONING",
            "DROP TABLE t_history",
            "PRAGMA SNAPSHOT",
            "UPDATE t SET n = 0",
            "PRAGMA RESTORE",
        ],
    );
    assert_eq!(tables(&db), ["t"]);
    assert_eq!(rows(&db, "SELECT * FROM t ORDER BY id"), MIXED);
}

#[test]
fn a_restore_with_the_clock_set_back_goes_on_from_the_restored_time() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    mixed_table(&db);
    run(
        &db,
        &[
            "CREATE TABLE u (id INTEGER PRIMARY KEY)",
            ADD,
            "PRAGMA SNAPSHOT",
        ],
    );
    run(
        &db,
        &[
            "ALTER TABLE t DROP SYSTEM VERSIONING",
            "DROP TABLE t_history",
        ],
    );
    db.close().unwrap();
    fp::COMMIT_CLOCK_SHIFT.store(-HOUR, Ordering::Release);
    let db = open(dir.path());
    run(
        &db,
        &[
            "PRAGMA RESTORE",
            "INSERT INTO u VALUES (1)",
            "ALTER TABLE u ADD SYSTEM VERSIONING",
        ],
    );
    let later = "SELECT COUNT(*) FROM u JOIN t ON u.valid_from > t.valid_from";
    assert_eq!(rows(&db, later), ["4"]);
}

#[test]
fn reused_versioned_names_do_not_move_old_writes_on_reopen() {
    let _guard = FailpointGuard::new();
    for history in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let dsn = format!("{}&sync_mode=full", dsn(dir.path()));
        let db = Database::open(&dsn).unwrap();
        let ddl = db.clone();
        run(&db, &["CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)"]);
        if history {
            run(&db, &["CREATE TABLE t_history (id INTEGER, n INTEGER, valid_from TIMESTAMP, valid_to TIMESTAMP)"]);
        }
        run(&db, &["BEGIN"]);
        if history {
            run(
                &db,
                &["INSERT INTO t_history VALUES (10, 99, NOW(), NOW())"],
            );
            run(&ddl, &["ALTER TABLE t_history RENAME TO old", ADD]);
        } else {
            run(&db, &["INSERT INTO t VALUES (10, 99)"]);
            run(
                &ddl,
                &[
                    "ALTER TABLE t RENAME TO old",
                    "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER) WITH SYSTEM VERSIONING",
                ],
            );
        }
        run(&db, &["COMMIT"]);
        run(&ddl, &["INSERT INTO t VALUES (1, 10)"]);

        for reopen in [false, true] {
            let current = if reopen {
                Database::open(&dsn).unwrap()
            } else {
                db.clone()
            };
            assert_eq!(rows(&current, "SELECT id, n FROM t ORDER BY id"), ["1|10"]);
            assert!(rows(&current, "SELECT id, n FROM t_history").is_empty());
            assert_eq!(rows(&current, "SELECT id, n FROM old"), ["10|99"]);
            current.close().unwrap();
        }
    }
}

#[test]
fn versioned_dml_replays_both_tables_at_its_one_marker() {
    const CHILD_DSN: &str = "STOOLAP_VERSIONED_CRASH_DSN";
    const CHILD_MARKER: &str = "STOOLAP_VERSIONED_CRASH_MARKER";
    const HALTED: i32 = 42;
    if let Ok(dsn) = std::env::var(CHILD_DSN) {
        let db = Database::open(&dsn).unwrap();
        let halt: fn() = || std::process::exit(HALTED);
        if std::env::var_os(CHILD_MARKER).is_some() {
            fp::before_commit_visible(halt);
        } else {
            fp::before_commit_marker(halt);
        }
        run(&db, &["UPDATE t SET n = n + 100 WHERE id IN (1, 3)"]);
        panic!("commit did not reach the crash point");
    }

    let _guard = FailpointGuard::new();
    for durable in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let dsn = format!("{}&sync_mode=full", dsn(dir.path()));
        let db = Database::open(&dsn).unwrap();
        mixed_table(&db);
        run(&db, &[ADD]);
        let e = since(&db);
        db.close().unwrap();

        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child
            .args([
                "--exact",
                "versioning_replay_test::versioned_dml_replays_both_tables_at_its_one_marker",
            ])
            .env(CHILD_DSN, &dsn)
            .env_remove(CHILD_MARKER);
        if durable {
            child.env(CHILD_MARKER, "yes");
        }
        assert_eq!(child.status().unwrap().code(), Some(HALTED));

        let db = Database::open(&dsn).unwrap();
        let live = "SELECT id, n, valid_from FROM t ORDER BY id";
        let history = "SELECT id, n, valid_from, valid_to FROM t_history ORDER BY id, valid_from";
        let changed = "SELECT COUNT(*) FROM t AS b JOIN t_history h ON b.id = h.id \
                       WHERE b.valid_from = h.valid_to AND b.n = h.n + 100";
        if durable {
            assert_eq!(
                rows(&db, "SELECT * FROM t ORDER BY id"),
                ["1|110", "2|21", "3|131", "4|40"]
            );
            assert_eq!(rows(&db, changed), ["2"]);
            assert_eq!(
                rows(
                    &db,
                    &format!("SELECT COUNT(*) FROM t_history WHERE valid_from = '{e}'")
                ),
                ["2"]
            );
        } else {
            assert_eq!(rows(&db, "SELECT * FROM t ORDER BY id"), MIXED);
            assert!(rows(&db, history).is_empty());
            assert_eq!(since(&db), e);
        }
        let before = (rows(&db, live), rows(&db, history));
        run(&db, &["PRAGMA CHECKPOINT"]);
        db.close().unwrap();
        fp::COMMIT_CLOCK_SHIFT.store(-HOUR, Ordering::Release);
        let db = Database::open(&dsn).unwrap();
        assert_eq!((rows(&db, live), rows(&db, history)), before);
        run(&db, &["UPDATE t SET n = 200 WHERE id IN (1, 3)"]);
        assert_eq!(
            rows(
                &db,
                "SELECT COUNT(*) FROM t AS b JOIN t_history h ON b.id = h.id \
                             WHERE b.valid_from = h.valid_to AND h.valid_from < h.valid_to"
            ),
            ["2"]
        );
        assert_eq!(
            rows(&db, "SELECT COUNT(DISTINCT _rowid_) FROM t_history"),
            [if durable { "4" } else { "2" }]
        );
        fp::COMMIT_CLOCK_SHIFT.store(0, Ordering::Release);
    }
}

#[test]
fn reopened_and_restored_history_is_refused_by_direct_store_commits() {
    use stoolap::core::{Row, Value};
    use stoolap::storage::mvcc::version_store::TransactionVersionStore;
    use stoolap::storage::Engine;

    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    mixed_table(&db);
    run(
        &db,
        &[ADD, "UPDATE t SET n = 100 WHERE id = 1", "PRAGMA SNAPSHOT"],
    );
    let history = "SELECT * FROM t_history WHERE id = 1";
    let old = rows(&db, history);
    assert_eq!(old.len(), 1);
    db.close().unwrap();
    let db = open(dir.path());
    let check = |db: &Database| {
        let mut txn = db.engine().begin_transaction().unwrap();
        let history_store = db.engine().get_version_store("t_history").unwrap();
        let mut raw = TransactionVersionStore::new(history_store, txn.id());
        raw.put_new(9, Row::from_values(vec![Value::Integer(1); 4]))
            .unwrap();
        let error = raw.commit().unwrap_err().to_string();
        assert!(error.contains("holds the history"), "{error}");
        txn.rollback().unwrap();
        assert_eq!(rows(db, history), old);
    };
    check(&db);
    run(
        &db,
        &[
            "ALTER TABLE t DROP SYSTEM VERSIONING",
            "DROP TABLE t_history",
            "PRAGMA RESTORE",
        ],
    );
    check(&db);
}
