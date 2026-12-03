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

//! DDL from another session while a seal writes its volumes: the seal
//! publishes only into the table it read

#![cfg(feature = "test-failpoints")]

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::mpsc;
use std::time::Duration;

use stoolap::test_failpoints as fp;
use stoolap::Database;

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
fn a_seal_whose_table_name_another_table_took_publishes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!(
        "file://{}/db?checkpoint_interval=3600",
        dir.path().display()
    );
    let db = Database::open(&dsn).unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)",
        "INSERT INTO t VALUES (1, 1), (2, 2), (3, 3)",
        "CREATE TABLE spare (id INTEGER PRIMARY KEY, w TEXT DEFAULT 'spare')",
        "INSERT INTO spare VALUES (100, 's')",
        "PRAGMA CHECKPOINT",
        "INSERT INTO t VALUES (4, 4), (5, 5), (6, 6)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let (other, renamed) = (db.clone(), Rc::new(Cell::new(false)));
    let done = Rc::clone(&renamed);
    fp::after_seal_volumes_built(move || {
        std::thread::spawn(move || {
            other.execute("ALTER TABLE t RENAME TO u", ()).unwrap();
            other.execute("ALTER TABLE spare RENAME TO t", ()).unwrap();
        })
        .join()
        .unwrap();
        done.set(true);
    });
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    fp::after_seal_volumes_built(|| {});
    assert!(renamed.get(), "the seal built no volume");
    let volumes = |db: &Database| {
        let stats = rows(db, "PRAGMA VOLUME_STATS");
        ["u ", "t "].map(|table| stats.iter().filter(|s| s.starts_with(table)).count())
    };
    assert_eq!(volumes(&db), [1, 1], "the seal published a volume");
    let all = ["1 1", "2 2", "3 3", "4 4", "5 5", "6 6"];
    assert_eq!(rows(&db, "SELECT * FROM u ORDER BY id"), all);
    assert_eq!(rows(&db, "SELECT * FROM t ORDER BY id"), ["100 s"]);
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    assert_eq!(volumes(&db), [2, 1], "the next seal");
    assert_eq!(
        rows(&db, "SELECT * FROM u ORDER BY id"),
        all,
        "after the next seal"
    );
    db.close().unwrap();
    let db = Database::open(&dsn).unwrap();
    assert_eq!(rows(&db, "SELECT * FROM u ORDER BY id"), all, "reopened");
    assert_eq!(rows(&db, "SELECT * FROM t ORDER BY id"), ["100 s"]);
    db.close().unwrap();
}

const RENAMED_AWAY: [&str; 2] = ["ALTER TABLE t RENAME TO u", "ALTER TABLE spare RENAME TO t"];
const RENAMED_BACK: [&str; 2] = ["ALTER TABLE t RENAME TO spare", "ALTER TABLE u RENAME TO t"];

fn run_elsewhere(db: &Database, statements: [&'static str; 2]) {
    let other = db.clone();
    std::thread::spawn(move || {
        for sql in statements {
            other.execute(sql, ()).unwrap();
        }
    })
    .join()
    .unwrap();
}

/// `t (id, v)` with rows 1 to 3 sealed and row 4 hot, `spare (id)` sealed;
/// a checkpoint once the seal chose `t` gives `t`'s name to `spare` and
/// gives it back once a volume is built. The checkpoint's answer, and
/// whether a volume was built
fn checkpoint_with_the_name_lent(db: &Database, index: &str) -> (Result<(), String>, bool) {
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)",
        index,
        "INSERT INTO t VALUES (1, 1), (2, 2), (3, 3)",
        "CREATE TABLE spare (id INTEGER PRIMARY KEY)",
        "INSERT INTO spare VALUES (100)",
        "PRAGMA CHECKPOINT",
        "INSERT INTO t VALUES (4, 44)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let (away, back, built) = (db.clone(), db.clone(), Rc::new(Cell::new(false)));
    let seen = Rc::clone(&built);
    fp::after_seal_candidates_chosen(move || run_elsewhere(&away, RENAMED_AWAY));
    fp::after_seal_volumes_built(move || {
        run_elsewhere(&back, RENAMED_BACK);
        seen.set(true);
    });
    let checkpoint = db.execute("PRAGMA CHECKPOINT", ()).map(|_| ());
    fp::after_seal_candidates_chosen(|| {});
    fp::after_seal_volumes_built(|| {});
    if !built.get() {
        run_elsewhere(db, RENAMED_BACK);
    }
    (checkpoint.map_err(|e| e.to_string()), built.get())
}

#[test]
fn a_seal_whose_table_name_named_another_table_when_it_took_its_plan_seals_nothing() {
    for index in ["SELECT 1", "CREATE UNIQUE INDEX t_v ON t (v)"] {
        let dir = tempfile::tempdir().unwrap();
        let dsn = format!(
            "file://{}/db?checkpoint_interval=3600",
            dir.path().display()
        );
        let db = Database::open(&dsn).unwrap();
        let (checkpoint, built) = checkpoint_with_the_name_lent(&db, index);
        assert_eq!(checkpoint, Ok(()), "{index}");
        let all = ["1 1", "2 2", "3 3", "4 44"];
        assert_eq!(rows(&db, "SELECT * FROM t ORDER BY id"), all, "{index}");
        assert_eq!(rows(&db, "SELECT * FROM spare"), ["100"], "{index}");
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        assert_eq!(
            rows(&db, "SELECT * FROM t ORDER BY id"),
            all,
            "{index}: sealed"
        );
        db.close().unwrap();
        let db = Database::open(&dsn).unwrap();
        assert_eq!(
            rows(&db, "SELECT * FROM t ORDER BY id"),
            all,
            "{index}: reopened"
        );
        db.close().unwrap();
        assert!(!built, "{index}: a volume was built for the plan");
    }
}

#[test]
fn a_rename_waits_for_a_seal_that_took_the_manager_until_it_took_the_schema() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!(
        "file://{}/db?checkpoint_interval=3600",
        dir.path().display()
    );
    let db = Database::open(&dsn).unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)",
        "INSERT INTO t VALUES (1, 1), (2, 2), (3, 3)",
        "CREATE TABLE spare (id INTEGER PRIMARY KEY)",
        "INSERT INTO spare VALUES (100)",
        "PRAGMA CHECKPOINT",
        "INSERT INTO t VALUES (4, 44)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let (renamer, waited) = (db.clone(), Rc::new(Cell::new(false)));
    let (seen, handle) = (Rc::clone(&waited), Rc::new(RefCell::new(None)));
    let slot = Rc::clone(&handle);
    fp::after_seal_manager_taken(move || {
        let (waiting, waits) = mpsc::channel();
        *slot.borrow_mut() = Some(std::thread::spawn(move || {
            fp::on_ddl_guard_waiting(move || {
                let _ = waiting.send(());
            });
            for sql in RENAMED_AWAY {
                renamer.execute(sql, ()).unwrap();
            }
        }));
        seen.set(waits.recv_timeout(Duration::from_secs(5)).is_ok());
    });
    let checkpoint = db.execute("PRAGMA CHECKPOINT", ()).map(|_| ());
    fp::after_seal_manager_taken(|| {});
    let renamed = handle
        .borrow_mut()
        .take()
        .expect("the seal took the manager");
    renamed.join().unwrap();
    assert!(
        waited.get(),
        "the rename ran while the seal took the table's schema"
    );
    assert!(checkpoint.is_ok(), "{checkpoint:?}");
    run_elsewhere(&db, RENAMED_BACK);
    let all = ["1 1", "2 2", "3 3", "4 44"];
    assert_eq!(rows(&db, "SELECT * FROM t ORDER BY id"), all);
    assert_eq!(rows(&db, "SELECT * FROM spare"), ["100"]);
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    assert_eq!(rows(&db, "SELECT * FROM t ORDER BY id"), all, "sealed");
    db.close().unwrap();
    let db = Database::open(&dsn).unwrap();
    assert_eq!(rows(&db, "SELECT * FROM t ORDER BY id"), all, "reopened");
    db.close().unwrap();
}
