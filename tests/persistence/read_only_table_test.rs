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

//! A table an open leaves read-only is read as it is, and no statement,
//! checkpoint or background pass changes its rows, its catalog entry or a
//! file of its directory; the other tables are written as before

#![cfg(feature = "test-failpoints")]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use stoolap::storage::volume::manifest::table_dir_named;
use stoolap::test_failpoints as fp;
use stoolap::{Database, Error};

type Files = BTreeMap<PathBuf, Vec<u8>>;

fn files(dir: &Path) -> Files {
    let mut found = Files::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            found.extend(files(&path));
        } else {
            found.insert(path.clone(), std::fs::read(&path).unwrap());
        }
    }
    found
}

fn ints(db: &Database, sql: &str) -> Vec<Vec<Option<i64>>> {
    db.query(sql, ())
        .unwrap_or_else(|e| panic!("{sql}: {e}"))
        .map(|row| {
            let row = row.unwrap();
            (0..row.len()).map(|i| row.get(i).unwrap()).collect()
        })
        .collect()
}

fn texts(db: &Database, sql: &str) -> Vec<String> {
    db.query(sql, ())
        .unwrap_or_else(|e| panic!("{sql}: {e}"))
        .map(|row| {
            let row = row.unwrap();
            (0..row.len())
                .map(|i| row.get::<String>(i).unwrap_or_default())
                .collect::<Vec<_>>()
                .join("|")
        })
        .collect()
}

fn run(db: &Database, statements: &[&str]) {
    for sql in statements {
        db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
}

/// A closed database: `t` with row 1 in a volume and what `in_log` did to
/// it in the log alone, an index on it, a table `child` that refers to it,
/// a table `parent` that `kept` refers to, and `ok`
struct Closed {
    _dir: tempfile::TempDir,
    root: PathBuf,
    dsn: String,
}

impl Closed {
    fn new(in_log: &str) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("db");
        let dsn = format!(
            "file://{}?checkpoint_interval=3600&checkpoint_on_close=off",
            root.display()
        );
        let db = Database::open(&dsn).unwrap();
        run(
            &db,
            &[
                "CREATE TABLE t (id INTEGER PRIMARY KEY AUTO_INCREMENT, v INTEGER, k INTEGER)",
                "CREATE INDEX t_k ON t(k)",
                "INSERT INTO t VALUES (1, 10, 100)",
                "CREATE TABLE child (id INTEGER PRIMARY KEY, \
                 t_id INTEGER REFERENCES t(id) ON DELETE CASCADE)",
                "INSERT INTO child VALUES (1, 1)",
                "CREATE TABLE parent (id INTEGER PRIMARY KEY, v INTEGER)",
                "INSERT INTO parent VALUES (1, 1)",
                "CREATE TABLE kept (id INTEGER PRIMARY KEY, \
                 p_id INTEGER REFERENCES parent(id) ON DELETE CASCADE)",
                "INSERT INTO kept VALUES (1, 1)",
                "CREATE TABLE ok (id INTEGER PRIMARY KEY, v INTEGER)",
                "INSERT INTO ok VALUES (1, 1)",
                "PRAGMA CHECKPOINT",
                in_log,
            ],
        );
        db.close().unwrap();
        Closed {
            _dir: dir,
            root,
            dsn,
        }
    }

    /// The files of `table`'s directory
    fn files_of(&self, table: &str) -> Files {
        files(&table_dir_named(&self.root.join("volumes"), table).unwrap())
    }

    /// Opens with `t` and `kept` left read-only
    fn open_read_only(&self) -> Database {
        fp::read_only_at_next_open(&["t", "kept"]);
        Database::open(&self.dsn).unwrap()
    }
}

const ROW_IN_LOG: &str = "INSERT INTO t VALUES (2, 20, 200)";
const BOTH_ROWS: [[Option<i64>; 3]; 2] = [
    [Some(1), Some(10), Some(100)],
    [Some(2), Some(20), Some(200)],
];

fn refused(db: &Database, sql: &str, table: &str) {
    match db.execute(sql, ()) {
        Err(error @ Error::TableReadOnly { .. }) => {
            assert_eq!(error.kind(), "table_read_only", "{sql}");
            assert!(
                error
                    .to_string()
                    .starts_with(&format!("table '{table}' is read-only")),
                "{sql}: {error}"
            );
        }
        other => panic!("{sql}: {other:?}"),
    }
}

#[test]
fn a_read_only_table_is_read_and_takes_no_row_change() {
    let closed = Closed::new(ROW_IN_LOG);
    let before = closed.files_of("t");
    let db = closed.open_read_only();
    let read = "SELECT id, v, k FROM t ORDER BY id";
    assert_eq!(ints(&db, read), BOTH_ROWS);
    assert_eq!(ints(&db, "SELECT id FROM t WHERE k = 200"), [[Some(2)]]);
    for sql in [
        "INSERT INTO t VALUES (3, 30, 300)",
        "INSERT INTO t VALUES (3, 30, 300) RETURNING id",
        "INSERT INTO t VALUES (4, 40, 400), (5, 50, 500)",
        "INSERT INTO t SELECT id + 10, v, v FROM ok",
        "INSERT INTO t VALUES (1, 11, 111) ON CONFLICT (id) DO UPDATE SET v = 11",
        "UPDATE t SET v = 0",
        "UPDATE t SET v = 0 WHERE id = 1",
        "UPDATE t SET v = 0 WHERE k = 100",
        "UPDATE t SET v = 0 WHERE id IN (SELECT id FROM ok)",
        "DELETE FROM t",
        "DELETE FROM t WHERE id = 2",
    ] {
        refused(&db, sql, "t");
    }
    refused(&db, "TRUNCATE TABLE kept", "kept");
    refused(&db, "DELETE FROM parent WHERE id = 1", "kept");
    assert_eq!(ints(&db, read), BOTH_ROWS);
    assert_eq!(ints(&db, "SELECT id FROM parent"), [[Some(1)]]);
    assert_eq!(closed.files_of("t"), before, "a file of t changed");
}

#[test]
fn a_statement_in_a_transaction_is_refused_and_the_rest_commits() {
    let closed = Closed::new(ROW_IN_LOG);
    let db = closed.open_read_only();
    run(&db, &["BEGIN", "INSERT INTO ok VALUES (2, 2)"]);
    refused(&db, "INSERT INTO t VALUES (3, 30, 300)", "t");
    run(&db, &["COMMIT"]);
    assert_eq!(
        ints(&db, "SELECT id FROM ok ORDER BY id"),
        [[Some(1)], [Some(2)]]
    );
    assert_eq!(ints(&db, "SELECT id, v, k FROM t ORDER BY id"), BOTH_ROWS);
}

#[test]
fn a_read_only_table_takes_no_schema_index_or_name_change() {
    let closed = Closed::new(ROW_IN_LOG);
    let before = closed.files_of("t");
    let db = closed.open_read_only();
    let indexes = texts(&db, "SHOW INDEXES FROM t");
    let log = files(&closed.root.join("wal"));
    for sql in [
        "ALTER TABLE t ADD COLUMN n INTEGER",
        "ALTER TABLE t DROP COLUMN v",
        "ALTER TABLE t RENAME COLUMN v TO w",
        "ALTER TABLE t MODIFY COLUMN v TEXT",
        "ALTER TABLE t RENAME TO t2",
        "ALTER TABLE t AUTO_INCREMENT = 1000",
        "ALTER TABLE t CLUSTER BY (v)",
        "CREATE INDEX t_v ON t(v)",
        "DROP INDEX t_k ON t",
        "DROP TABLE t CASCADE",
        "ANALYZE t",
    ] {
        refused(&db, sql, "t");
    }
    refused(&db, "DROP TABLE kept", "kept");
    // A change of `parent` would write `kept`'s foreign key again
    refused(&db, "ALTER TABLE parent RENAME TO parent2", "kept");
    refused(&db, "DROP TABLE parent CASCADE", "kept");
    assert_eq!(
        files(&closed.root.join("wal")),
        log,
        "the log took a record"
    );
    assert_eq!(texts(&db, "SHOW INDEXES FROM t"), indexes);
    assert_eq!(ints(&db, "SELECT id, v, k FROM t ORDER BY id"), BOTH_ROWS);
    assert_eq!(ints(&db, "SELECT id FROM parent"), [[Some(1)]]);
    assert_eq!(closed.files_of("t"), before, "a file of t changed");
}

#[test]
fn no_checkpoint_or_pass_writes_a_read_only_table_and_its_logged_row_stays() {
    let closed = Closed::new(ROW_IN_LOG);
    let before = closed.files_of("t");
    let db = closed.open_read_only();
    assert_eq!(closed.files_of("t"), before, "the open changed a file of t");
    for id in 2..8 {
        db.execute(&format!("INSERT INTO ok VALUES ({id}, {id})"), ())
            .unwrap();
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    run(&db, &["VACUUM", "VACUUM t", "ANALYZE", "PRAGMA SNAPSHOT"]);
    let analyzed = "SELECT COUNT(*) FROM _sys_table_stats WHERE table_name = ";
    assert_eq!(ints(&db, &format!("{analyzed}'ok'")), [[Some(1)]]);
    assert_eq!(ints(&db, &format!("{analyzed}'t'")), [[Some(0)]]);
    let _ = ints(&db, "PRAGMA INDEX_BACKFILL");
    match db.execute("PRAGMA RESTORE", ()) {
        Err(Error::TableReadOnly { .. }) => {}
        other => panic!("PRAGMA RESTORE: {other:?}"),
    }
    assert_eq!(ints(&db, "SELECT id, v, k FROM t ORDER BY id"), BOTH_ROWS);
    assert_eq!(closed.files_of("t"), before, "a file of t changed");
    db.close().unwrap();
    assert_eq!(
        closed.files_of("t"),
        before,
        "the close changed a file of t"
    );

    let db = Database::open(&closed.dsn).unwrap();
    assert_eq!(
        ints(&db, "SELECT id, v, k FROM t ORDER BY id"),
        BOTH_ROWS,
        "the row the log alone held"
    );
    assert_eq!(ints(&db, "SELECT COUNT(*) FROM ok"), [[Some(7)]]);
    run(&db, &["INSERT INTO t VALUES (3, 30, 300)"]);
}

#[test]
fn a_delete_the_log_alone_holds_hides_its_sealed_row_through_a_vacuum() {
    let closed = Closed::new("DELETE FROM t WHERE id = 1");
    let before = closed.files_of("t");
    let db = closed.open_read_only();
    let none: [[Option<i64>; 1]; 0] = [];
    assert_eq!(ints(&db, "SELECT id FROM t"), none);
    run(&db, &["VACUUM", "PRAGMA CHECKPOINT"]);
    assert_eq!(ints(&db, "SELECT id FROM t"), none, "after the vacuum");
    assert_eq!(closed.files_of("t"), before, "a file of t changed");
    db.close().unwrap();

    let db = Database::open(&closed.dsn).unwrap();
    assert_eq!(ints(&db, "SELECT id FROM t"), none, "after a reopen");
}

#[test]
fn a_load_from_a_file_into_a_read_only_table_is_refused() {
    let closed = Closed::new(ROW_IN_LOG);
    let before = closed.files_of("t");
    let db = closed.open_read_only();
    let csv = closed.root.join("rows.csv");
    std::fs::write(&csv, "3,30,300\n4,40,400\n").unwrap();
    let copy = format!(
        "COPY t FROM '{}' WITH (FORMAT CSV, HEADER false)",
        csv.display()
    );
    refused(&db, &copy, "t");
    assert_eq!(ints(&db, "SELECT id, v, k FROM t ORDER BY id"), BOTH_ROWS);
    assert_eq!(closed.files_of("t"), before, "a file of t changed");
}

fn side_files(files: &Files) -> usize {
    (files.keys())
        .filter(|path| path.extension().is_some_and(|e| e == "sidx"))
        .count()
}

#[test]
fn no_side_file_is_built_for_a_read_only_table() {
    let closed = Closed::new(ROW_IN_LOG);
    for (path, _) in closed.files_of("t") {
        if path.extension().is_some_and(|e| e == "sidx") {
            std::fs::remove_file(path).unwrap();
        }
    }
    let before = closed.files_of("t");
    let db = closed.open_read_only();
    let _ = ints(&db, "PRAGMA INDEX_BACKFILL");
    assert_eq!(ints(&db, "SELECT id FROM t WHERE k = 100"), [[Some(1)]]);
    assert_eq!(closed.files_of("t"), before, "a file of t changed");
}

#[test]
fn a_side_file_its_index_no_longer_stands_for_stays_with_a_read_only_table() {
    let closed = Closed::new(ROW_IN_LOG);
    let with_index = closed.files_of("t");
    let db = Database::open(&closed.dsn).unwrap();
    db.execute("DROP INDEX t_k ON t", ()).unwrap();
    db.close().unwrap();
    for (path, bytes) in with_index.iter().filter(|(path, _)| !path.exists()) {
        std::fs::write(path, bytes).unwrap();
    }
    let before = closed.files_of("t");
    assert_eq!(side_files(&before), 1, "the side file of the dropped index");
    let db = closed.open_read_only();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    assert_eq!(closed.files_of("t"), before, "a file of t changed");
}
