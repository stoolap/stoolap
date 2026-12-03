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

//! DDL from another session while a compaction writes its outputs: the
//! compaction publishes only over the table, columns and inputs it read

#![cfg(feature = "test-failpoints")]

use std::cell::Cell;
use std::rc::Rc;

use stoolap::storage::volume::manifest::table_dir_named;
use stoolap::test_failpoints as fp;
use stoolap::Database;

fn opened(dir: &tempfile::TempDir) -> (Database, String) {
    let dsn = format!(
        "file://{}/db?checkpoint_interval=3600&compact_threshold=2",
        dir.path().display()
    );
    (Database::open(&dsn).unwrap(), dsn)
}

/// Two volumes of `t (id, v)`, rows 1 to 6, row 2 deleted
fn two_volumes(db: &Database) {
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)",
        "INSERT INTO t VALUES (1, 1), (2, 2), (3, 3)",
        "PRAGMA CHECKPOINT",
        "INSERT INTO t VALUES (4, 4), (5, 5), (6, 6)",
        "DELETE FROM t WHERE id = 2",
    ] {
        db.execute(sql, ()).unwrap();
    }
}

/// Runs a checkpoint whose compaction runs `ddl` from another session once
/// its outputs are built; whether the hook ran and the compaction published
fn checkpoint_with_ddl_at_outputs(db: &Database, ddl: &'static [&'static str]) -> (bool, bool) {
    let (other, ran, published) = (
        db.clone(),
        Rc::new(Cell::new(false)),
        Rc::new(Cell::new(false)),
    );
    let (r, p) = (Rc::clone(&ran), Rc::clone(&published));
    fp::after_compaction_outputs_built(move || {
        std::thread::spawn(move || {
            for sql in ddl {
                other.execute(sql, ()).unwrap();
            }
        })
        .join()
        .unwrap();
        r.set(true);
    });
    fp::after_compaction_published(move || p.set(true));
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    fp::after_compaction_outputs_built(|| {});
    fp::after_compaction_published(|| {});
    (ran.get(), published.get())
}

/// The database files as they stand, as a crash would leave them
fn crash_image(from: &std::path::Path, to: &std::path::Path) {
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

fn rows(db: &Database, sql: &str) -> Vec<String> {
    db.query(sql, ())
        .unwrap()
        .map(|row| {
            let row = row.unwrap();
            (0..row.len())
                .map(|i| row.get::<stoolap::Value>(i).unwrap().to_string())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect()
}

#[test]
fn a_truncate_while_the_outputs_are_written_leaves_the_table_empty() {
    let dir = tempfile::tempdir().unwrap();
    let (db, dsn) = opened(&dir);
    two_volumes(&db);
    let (ran, published) = checkpoint_with_ddl_at_outputs(&db, &["TRUNCATE TABLE t"]);
    assert_eq!(
        (ran, published),
        (true, false),
        "(outputs built, published)"
    );
    assert_eq!(rows(&db, "SELECT COUNT(*) FROM t"), ["0"], "rows came back");
    db.close().unwrap();
    let db = Database::open(&dsn).unwrap();
    assert_eq!(
        rows(&db, "SELECT COUNT(*) FROM t"),
        ["0"],
        "rows came back, reopened"
    );
}

#[test]
fn a_rename_and_a_new_table_of_the_name_take_none_of_the_outputs() {
    let dir = tempfile::tempdir().unwrap();
    let (db, dsn) = opened(&dir);
    two_volumes(&db);
    let (ran, published) = checkpoint_with_ddl_at_outputs(
        &db,
        &[
            "ALTER TABLE t RENAME TO u",
            "CREATE TABLE t (id INTEGER PRIMARY KEY, w TEXT DEFAULT 'new')",
        ],
    );
    assert_eq!(
        (ran, published),
        (true, false),
        "(outputs built, published)"
    );
    let expected = ["1 1", "3 3", "4 4", "5 5", "6 6"];
    assert_eq!(rows(&db, "SELECT id, v FROM u ORDER BY id"), expected);
    assert!(
        rows(&db, "SELECT * FROM t").is_empty(),
        "the new table holds rows"
    );
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    assert_eq!(rows(&db, "SELECT id, v FROM u ORDER BY id"), expected);
    db.close().unwrap();
    let db = Database::open(&dsn).unwrap();
    assert_eq!(
        rows(&db, "SELECT id, v FROM u ORDER BY id"),
        expected,
        "reopened"
    );
    assert!(
        rows(&db, "SELECT * FROM t").is_empty(),
        "the new table holds rows, reopened"
    );
}

#[test]
fn a_column_change_while_deleted_rows_are_removed_keeps_them_deleted() {
    let dir = tempfile::tempdir().unwrap();
    let (db, dsn) = opened(&dir);
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)",
        "INSERT INTO t VALUES (1, 1), (2, 2)",
        "PRAGMA CHECKPOINT",
        "INSERT INTO t VALUES (3, 3), (4, 4)",
        "PRAGMA CHECKPOINT",
        "DELETE FROM t",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let (other, ran) = (db.clone(), Rc::new(Cell::new(false)));
    let r = Rc::clone(&ran);
    fp::after_compaction_dedup(move |_| {
        std::thread::spawn(move || {
            other
                .execute("ALTER TABLE t MODIFY COLUMN v FLOAT", ())
                .unwrap()
        })
        .join()
        .unwrap();
        r.set(true);
    });
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    fp::after_compaction_dedup(|_| {});
    assert!(ran.get(), "no compaction decided its rows");
    assert_eq!(
        rows(&db, "SELECT COUNT(*) FROM t"),
        ["0"],
        "deleted rows came back"
    );
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    assert_eq!(
        rows(&db, "SELECT COUNT(*) FROM t"),
        ["0"],
        "deleted rows came back later"
    );
    db.close().unwrap();
    let db = Database::open(&dsn).unwrap();
    assert_eq!(
        rows(&db, "SELECT COUNT(*) FROM t"),
        ["0"],
        "deleted rows came back, reopened"
    );
}

/// Two sealed volumes of `t (id, v)`, rows 1 to 6, a commit on another table
/// whose transaction id is returned, then row 5 deleted
fn sealed_then_deleted(dir: &tempfile::TempDir) -> (Database, i64) {
    let dsn = format!(
        "file://{}/db?checkpoint_interval=3600&compact_threshold=1000",
        dir.path().display()
    );
    let db = Database::open(&dsn).unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)",
        "CREATE TABLE o (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (1, 1), (2, 2), (3, 3)",
        "PRAGMA CHECKPOINT",
        "INSERT INTO t VALUES (4, 4), (5, 5), (6, 6)",
        "PRAGMA CHECKPOINT",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let before = {
        let mut tx = db.begin().unwrap();
        let id = tx.id();
        tx.execute("INSERT INTO o VALUES (1)", ()).unwrap();
        tx.commit().unwrap();
        id
    };
    db.execute("DELETE FROM t WHERE id = 5", ()).unwrap();
    (db, before)
}

#[test]
fn a_refused_publication_keeps_the_table_history() {
    let dir = tempfile::tempdir().unwrap();
    let (db, before) = sealed_then_deleted(&dir);
    let (ran, published) = checkpoint_with_ddl_at_outputs(&db, &["ALTER TABLE t RENAME TO u"]);
    assert_eq!(
        (ran, published),
        (true, false),
        "(outputs built, published)"
    );
    assert_eq!(
        rows(
            &db,
            &format!("SELECT COUNT(*) FROM u AS OF TRANSACTION {before}")
        ),
        ["6"],
        "the point before the delete"
    );
}

#[test]
fn a_table_renamed_away_and_back_during_the_rewrite_refuses_the_older_history() {
    let dir = tempfile::tempdir().unwrap();
    let (db, before) = sealed_then_deleted(&dir);
    let rename = |sql: &'static str| {
        let other = db.clone();
        move || {
            std::thread::spawn(move || other.execute(sql, ()).unwrap())
                .join()
                .unwrap();
        }
    };
    fp::after_compaction_planned(rename("ALTER TABLE t RENAME TO u"));
    let (ran, published) = checkpoint_with_ddl_at_outputs(&db, &["ALTER TABLE u RENAME TO t"]);
    fp::after_compaction_planned(|| {});
    assert_eq!((ran, published), (true, true), "(outputs built, published)");
    let sql = format!("SELECT COUNT(*) FROM t AS OF TRANSACTION {before}");
    let answer = db
        .query(&sql, ())
        .map(|mut rows| rows.next().map(|r| r.unwrap().get::<i64>(0)));
    let refused = answer
        .as_ref()
        .err()
        .is_some_and(|e| e.to_string().contains("older than"));
    assert!(
        refused,
        "a point before the applied delete answered: {answer:?}"
    );
}

#[test]
fn a_rename_through_the_engine_waits_for_the_publication() {
    let dir = tempfile::tempdir().unwrap();
    let (db, _dsn) = opened(&dir);
    two_volumes(&db);
    for sql in [
        "CREATE TABLE spare (id INTEGER PRIMARY KEY, w TEXT DEFAULT 'spare')",
        "INSERT INTO spare VALUES (100, 's')",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let (other, published) = (db.clone(), Rc::new(Cell::new(false)));
    let renames = Rc::new(Cell::new(None));
    let first = Rc::new(Cell::new(""));
    let (slot, seen) = (Rc::clone(&renames), Rc::clone(&first));
    // Armed from the compaction's own hook: a seal compares side files too
    fp::after_compaction_outputs_built(move || {
        fp::after_side_files_compared(move || {
            let (reached, settled) = std::sync::mpsc::channel();
            let thread = std::thread::spawn(move || {
                let waits = reached.clone();
                fp::on_ddl_guard_waiting(move || {
                    let _ = waits.send("waits");
                });
                other.engine().rename_table("t", "u").unwrap();
                other.engine().rename_table("spare", "t").unwrap();
                let _ = reached.send("landed");
            });
            seen.set(settled.recv().unwrap());
            slot.set(Some(thread));
        });
    });
    let p = Rc::clone(&published);
    fp::after_compaction_published(move || p.set(true));
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    fp::after_compaction_outputs_built(|| {});
    fp::after_side_files_compared(|| {});
    fp::after_compaction_published(|| {});
    renames
        .take()
        .expect("no publication compared its side files")
        .join()
        .unwrap();
    assert_eq!(first.get(), "waits", "the renames inside the publication");
    assert!(published.get(), "the compaction did not publish");
    assert_eq!(
        rows(&db, "SELECT id, v FROM u ORDER BY id"),
        ["1 1", "3 3", "4 4", "5 5", "6 6"]
    );
    assert_eq!(rows(&db, "SELECT id, w FROM t ORDER BY id"), ["100 s"]);
}

#[test]
fn a_column_added_or_added_again_maps_the_outputs_by_the_schema_at_publication() {
    let dir = tempfile::tempdir().unwrap();
    let (db, dsn) = opened(&dir);
    two_volumes(&db);
    let (ran, published) = checkpoint_with_ddl_at_outputs(
        &db,
        &[
            "ALTER TABLE t ADD COLUMN a TEXT DEFAULT 'a'",
            "ALTER TABLE t DROP COLUMN v",
            "ALTER TABLE t ADD COLUMN v TEXT DEFAULT 'again'",
        ],
    );
    assert_eq!((ran, published), (true, true), "(outputs built, published)");
    let expected = [
        "1 a again",
        "3 a again",
        "4 a again",
        "5 a again",
        "6 a again",
    ];
    assert_eq!(rows(&db, "SELECT id, a, v FROM t ORDER BY id"), expected);
    db.close().unwrap();
    let db = Database::open(&dsn).unwrap();
    assert_eq!(
        rows(&db, "SELECT id, a, v FROM t ORDER BY id"),
        expected,
        "reopened"
    );
}

#[test]
fn a_table_missing_a_volume_renamed_onto_a_chosen_name_is_not_planned() {
    let dir = tempfile::tempdir().unwrap();
    let (source, image) = (dir.path().join("source"), dir.path().join("db"));
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=3600&compact_threshold=1000",
        source.display()
    ))
    .unwrap();
    db.execute("CREATE TABLE m (id INTEGER PRIMARY KEY, w INTEGER)", ())
        .unwrap();
    db.execute("INSERT INTO m VALUES (1, 1), (2, 2), (3, 3)", ())
        .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let m_dir = table_dir_named(&source.join("volumes"), "m").unwrap();
    let first: Vec<_> = (std::fs::read_dir(&m_dir).unwrap())
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "vol"))
        .collect();
    assert_eq!(first.len(), 1, "one volume of m");
    let first = image.join(first[0].strip_prefix(&source).unwrap());
    for sql in [
        "INSERT INTO m VALUES (4, 4), (5, 5), (6, 6)",
        "PRAGMA CHECKPOINT",
        "INSERT INTO m VALUES (7, 7), (8, 8), (9, 9)",
        "PRAGMA CHECKPOINT",
    ] {
        db.execute(sql, ()).unwrap();
    }
    two_volumes(&db);
    db.execute("DELETE FROM m WHERE id = 1", ()).unwrap();
    // Taken before this checkpoint compacts m, which keeps its tombstone
    let (from, to) = (source.clone(), image.clone());
    fp::after_checkpoint_manifests_persisted(move || crash_image(&from, &to));
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db.close().unwrap();
    std::fs::remove_file(&first).unwrap();

    let (db, _dsn) = opened(&dir);
    let (other, planned) = (db.clone(), Rc::new(Cell::new(false)));
    fp::after_compaction_candidates_chosen(move || {
        std::thread::spawn(move || {
            other.engine().rename_table("t", "park").unwrap();
            other.engine().rename_table("m", "t").unwrap();
        })
        .join()
        .unwrap();
    });
    let p = Rc::clone(&planned);
    fp::after_compaction_planned(move || p.set(true));
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    fp::after_compaction_candidates_chosen(|| {});
    fp::after_compaction_planned(|| {});
    assert!(!planned.get(), "a rewrite planned on m, missing a volume");
    assert_eq!(
        rows(&db, "SELECT id, v FROM park ORDER BY id"),
        ["1 1", "3 3", "4 4", "5 5", "6 6"],
        "the chosen table, renamed once the tables were chosen"
    );
}

#[test]
fn an_index_created_while_the_outputs_are_written_finds_their_rows() {
    let dir = tempfile::tempdir().unwrap();
    let (db, dsn) = opened(&dir);
    two_volumes(&db);
    let (ran, published) = checkpoint_with_ddl_at_outputs(&db, &["CREATE INDEX t_v ON t (v)"]);
    assert_eq!((ran, published), (true, true), "(outputs built, published)");
    assert_eq!(rows(&db, "SELECT id FROM t WHERE v = 4"), ["4"]);
    assert!(rows(&db, "SELECT id FROM t WHERE v = 2").is_empty());
    db.close().unwrap();
    let db = Database::open(&dsn).unwrap();
    assert_eq!(rows(&db, "SELECT id FROM t WHERE v = 4"), ["4"], "reopened");
}

#[test]
fn ddl_that_leaves_the_table_alone_does_not_stop_the_publication() {
    let dir = tempfile::tempdir().unwrap();
    let (db, _dsn) = opened(&dir);
    two_volumes(&db);
    let (ran, published) = checkpoint_with_ddl_at_outputs(
        &db,
        &[
            "CREATE TABLE other (id INTEGER PRIMARY KEY)",
            "CREATE VIEW tv AS SELECT id FROM t",
            "DROP VIEW tv",
            "ALTER TABLE other RENAME TO other2",
            "DROP TABLE other2",
        ],
    );
    assert_eq!((ran, published), (true, true), "(outputs built, published)");
    assert_eq!(rows(&db, "SELECT COUNT(*) FROM t"), ["5"]);
}
