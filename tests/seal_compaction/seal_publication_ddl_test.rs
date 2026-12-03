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

use std::cell::Cell;
use std::rc::Rc;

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
