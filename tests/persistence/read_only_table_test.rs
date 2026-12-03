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

use stoolap::storage::traits::Engine;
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
        Self::with_log(&[in_log])
    }

    fn with_log(in_log: &[&str]) -> Self {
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
            ],
        );
        run(&db, in_log);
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
        self.open_with(&["t", "kept"], "")
    }

    /// Opens with `tables` left read-only, `options` added to the DSN
    fn open_with(&self, tables: &[&str], options: &str) -> Database {
        fp::read_only_at_next_open(tables);
        Database::open(&format!("{}{options}", self.dsn)).unwrap()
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
    // A key no row of `kept` holds removes nothing there
    run(
        &db,
        &[
            "INSERT INTO parent VALUES (2, 2)",
            "DELETE FROM parent WHERE id = 2",
        ],
    );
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
    let rows: String = (3..70_003).map(|id| format!("{id},{id},{id}\n")).collect();
    std::fs::write(&csv, rows).unwrap();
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
fn a_drop_in_a_transaction_is_refused_as_one_outside_is() {
    let closed = Closed::new(ROW_IN_LOG);
    let before = closed.files_of("kept");
    let db = closed.open_read_only();
    let log = files(&closed.root.join("wal"));
    run(&db, &["BEGIN"]);
    refused(&db, "DROP TABLE kept", "kept");
    refused(&db, "DROP TABLE parent CASCADE", "kept");
    run(&db, &["ROLLBACK"]);
    assert_eq!(
        files(&closed.root.join("wal")),
        log,
        "the log took a record"
    );
    assert_eq!(ints(&db, "SELECT id, p_id FROM kept"), [[Some(1), Some(1)]]);
    assert_eq!(ints(&db, "SELECT id FROM parent"), [[Some(1)]]);
    // The key still stands: the cascade it asks for is what is refused
    refused(&db, "DELETE FROM parent WHERE id = 1", "kept");
    assert_eq!(closed.files_of("kept"), before, "a file of kept changed");
}

fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_tree(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

#[test]
fn a_table_with_no_volume_yet_is_left_read_only_too() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/table_ids/only_an_empty_table_v0_4_0");
    copy_tree(&fixture, dir.path());
    fp::read_only_at_next_open(&["e"]);
    let db = Database::open(&format!("file://{}", dir.path().display())).unwrap();
    refused(&db, "INSERT INTO e VALUES (1, 1)", "e");
    assert_eq!(ints(&db, "SELECT COUNT(*) FROM e"), [[Some(0)]]);
}

#[test]
fn a_column_a_read_only_table_refers_to_keeps_its_name() {
    let closed = Closed::new(ROW_IN_LOG);
    let db = closed.open_read_only();
    let log = files(&closed.root.join("wal"));
    refused(&db, "ALTER TABLE parent RENAME COLUMN id TO new_id", "kept");
    assert_eq!(
        files(&closed.root.join("wal")),
        log,
        "the log took a record"
    );
    assert_eq!(ints(&db, "SELECT id FROM parent"), [[Some(1)]]);
    run(&db, &["ALTER TABLE parent RENAME COLUMN v TO w"]);
    assert_eq!(ints(&db, "SELECT id, w FROM parent"), [[Some(1), Some(1)]]);
}

#[test]
fn a_table_handle_refuses_the_changes_a_statement_is_refused() {
    let closed = Closed::new(ROW_IN_LOG);
    let before = closed.files_of("t");
    let db = closed.open_read_only();
    let read_only = |result: stoolap::Result<()>, what: &str| match result {
        Err(Error::TableReadOnly { .. }) => {}
        other => panic!("{what}: {other:?}"),
    };
    let mut tx = db.engine().begin_transaction().unwrap();
    let added =
        stoolap::core::SchemaColumn::new(3, "n", stoolap::core::DataType::Integer, true, false);
    read_only(tx.add_table_column("t", added), "add_table_column");
    read_only(tx.drop_table_column("t", "v"), "drop_table_column");
    read_only(tx.rename_table_column("t", "v", "w"), "rename_table_column");
    let table = tx.get_table("t").unwrap();
    read_only(table.drop_index("t_k"), "drop_index");
    read_only(table.create_index("t_v", &["v"], false), "create_index");
    read_only(
        table.create_btree_index("v", false, None),
        "create_btree_index",
    );
    let metric = stoolap::storage::index::HnswDistanceMetric::L2;
    read_only(
        table.create_hnsw_index("t_h", "v", false, 16, 64, 64, metric),
        "create_hnsw_index",
    );
    // The two halves of a truncate the engine offers on their own
    read_only(
        db.engine().record_truncate_table("t"),
        "record_truncate_table",
    );
    let store = db.engine().get_version_store("t").unwrap();
    read_only(store.truncate_all().map(|_| ()), "truncate_all");
    drop(table);
    tx.rollback().unwrap();
    assert_eq!(ints(&db, "SELECT id, v, k FROM t ORDER BY id"), BOTH_ROWS);
    assert_eq!(ints(&db, "SELECT id FROM t WHERE k = 200"), [[Some(2)]]);
    assert_eq!(closed.files_of("t"), before, "a file of t changed");
}

#[test]
fn a_statement_that_would_change_nothing_is_not_refused() {
    let closed = Closed::new(ROW_IN_LOG);
    let db = closed.open_read_only();
    run(
        &db,
        &[
            "DROP INDEX IF EXISTS none ON t",
            "CREATE INDEX IF NOT EXISTS t_k ON t(k)",
        ],
    );
}

#[test]
fn a_vacuum_leaves_the_hot_versions_of_a_read_only_table() {
    let closed = Closed::with_log(&[
        ROW_IN_LOG,
        "UPDATE t SET v = 21 WHERE id = 2",
        "INSERT INTO t VALUES (3, 30, 300)",
        "DELETE FROM t WHERE id = 3",
    ]);
    let db = closed.open_with(&["t"], "&cleanup=off");
    let chains = |db: &Database| {
        (db.query("PRAGMA MEMORY_STATS", ()).unwrap())
            .map(|row| row.unwrap())
            .find(|row| row.get::<String>(0).unwrap() == "t")
            .map(|row| row.get::<i64>(5).unwrap())
    };
    let before = chains(&db);
    let cleaned = ints(&db, "VACUUM t");
    assert_eq!(
        cleaned[0][..2],
        [Some(0), Some(0)],
        "deleted rows and old versions cleaned"
    );
    assert_eq!(chains(&db), before, "chain entries of t");
    assert_eq!(ints(&db, "SELECT v FROM t WHERE id = 2"), [[Some(21)]]);
}

/// A database in the shape a build before volumes left: tables `t` and
/// `ok` in table snapshots, no volume and no log
fn in_snapshots_alone(dir: &Path) -> String {
    let dsn = format!("file://{}", dir.display());
    let db = Database::open(&dsn).unwrap();
    run(
        &db,
        &[
            "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)",
            "INSERT INTO t VALUES (1, 1), (2, 2)",
            "CREATE TABLE ok (id INTEGER PRIMARY KEY, v INTEGER)",
            "INSERT INTO ok VALUES (1, 1)",
            "PRAGMA SNAPSHOT",
        ],
    );
    db.close().unwrap();
    std::fs::remove_dir_all(dir.join("volumes")).unwrap();
    std::fs::remove_dir_all(dir.join("wal")).unwrap();
    for entry in std::fs::read_dir(dir.join("snapshots")).unwrap() {
        let entry = entry.unwrap();
        let file = entry.file_name().into_string().unwrap();
        if entry.file_type().unwrap().is_file() && file != "snapshot_meta.bin" {
            std::fs::remove_file(entry.path()).unwrap();
        }
    }
    dsn
}

#[test]
fn an_engine_whose_open_was_refused_stays_closed() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = in_snapshots_alone(dir.path());
    let mut config = stoolap::storage::config::Config::with_path(dir.path().to_str().unwrap());
    config.cleanup.enabled = false;
    let engine = stoolap::storage::mvcc::MVCCEngine::new(config);
    fp::read_only_at_next_open(&["t"]);
    let first = engine.open_engine().unwrap_err().to_string();
    assert!(first.contains("table 't' was left read-only"), "{first}");
    assert_eq!(engine.open_engine().unwrap_err().to_string(), first);
    assert!(
        matches!(engine.begin_transaction(), Err(Error::EngineNotOpen)),
        "a transaction began on an engine that did not open"
    );
    let kept = |dir: &Path| -> Files {
        let lock = dir.join("db.lock");
        (files(dir).into_iter())
            .filter(|(path, _)| *path != lock)
            .collect()
    };
    let before = kept(dir.path());
    assert!(
        matches!(engine.force_checkpoint_cycle(), Err(Error::EngineNotOpen)),
        "a checkpoint ran on an engine that did not open"
    );
    engine.close_engine().unwrap();
    assert_eq!(kept(dir.path()), before, "the engine wrote a file");

    // The engine that did not open holds neither the lock nor the log
    let db = Database::open(&dsn).unwrap();
    assert_eq!(
        ints(&db, "SELECT id FROM t ORDER BY id"),
        [[Some(1)], [Some(2)]]
    );
    assert_eq!(ints(&db, "SELECT id FROM ok"), [[Some(1)]]);
    // The directory is another engine's now: this one changes no file of it
    assert!(
        matches!(
            engine.record_truncate_table("ok"),
            Err(Error::EngineNotOpen)
        ),
        "a truncate was recorded by an engine that did not open"
    );
    drop(engine);
    db.close().unwrap();
    let db = Database::open(&dsn).unwrap();
    assert_eq!(
        ints(&db, "SELECT id FROM ok"),
        [[Some(1)]],
        "after a reopen"
    );
}

#[test]
fn an_open_waits_for_a_close_of_the_same_engine_to_finish() {
    use std::sync::mpsc::channel;
    let dir = tempfile::tempdir().unwrap();
    let config = stoolap::storage::config::Config::with_path(dir.path().to_str().unwrap());
    let engine = std::sync::Arc::new(stoolap::storage::mvcc::MVCCEngine::new(config));
    engine.open_engine().unwrap();
    let (answered, answer) = channel();
    let (back, after) = channel();
    let beside = std::sync::Arc::clone(&engine);
    fp::after_close_began(move || {
        std::thread::spawn(move || answered.send(beside.open_engine()).unwrap());
        let early = answer.recv_timeout(std::time::Duration::from_millis(300));
        back.send((early.map(|r| r.map_err(|e| e.to_string())), answer))
            .unwrap();
    });
    engine.close_engine().unwrap();
    let (early, answer) = after.recv().unwrap();
    assert!(early.is_err(), "answered while the close ran: {early:?}");
    // What an open of a closed engine comes to is not this test's: it ran
    // after the close let its lock and its log go
    let _after_the_close = answer.recv().unwrap();
}

#[test]
fn an_open_beside_one_that_is_refused_is_refused_with_it() {
    use std::sync::mpsc::channel;
    let dir = tempfile::tempdir().unwrap();
    in_snapshots_alone(dir.path());
    let config = stoolap::storage::config::Config::with_path(dir.path().to_str().unwrap());
    let engine = std::sync::Arc::new(stoolap::storage::mvcc::MVCCEngine::new(config));
    let (reached, at_the_point) = channel();
    let (go_on, held) = channel::<()>();
    let first = {
        let engine = std::sync::Arc::clone(&engine);
        std::thread::spawn(move || {
            fp::read_only_at_next_open(&["t"]);
            fp::before_read_only_at_next_open(move || {
                reached.send(()).unwrap();
                held.recv().unwrap();
            });
            engine.open_engine()
        })
    };
    at_the_point.recv().unwrap();
    let (done, second) = channel();
    let beside = {
        let engine = std::sync::Arc::clone(&engine);
        std::thread::spawn(move || done.send(engine.open_engine()).unwrap())
    };
    let early = second.recv_timeout(std::time::Duration::from_millis(300));
    assert!(
        early.is_err(),
        "answered while the first open ran: {early:?}"
    );
    go_on.send(()).unwrap();
    let first = first.join().unwrap().unwrap_err().to_string();
    let second = second.recv().unwrap().unwrap_err().to_string();
    beside.join().unwrap();
    assert!(first.contains("table 't' was left read-only"), "{first}");
    assert_eq!(second, first);
}

#[test]
fn the_two_halves_of_a_truncate_name_a_renamed_table_alike() {
    let closed = Closed::with_log(&[ROW_IN_LOG, "ALTER TABLE ok RENAME TO \"FiNe\""]);
    let db = closed.open_with(&["fine"], "");
    let recorded = db.engine().record_truncate_table("FiNe").unwrap_err();
    let store = db.engine().get_version_store("fine").unwrap();
    let truncated = store.truncate_all().unwrap_err();
    assert_eq!(truncated.to_string(), recorded.to_string());
    assert!(
        recorded.to_string().starts_with("table 'fine'"),
        "{recorded}"
    );
    assert_eq!(ints(&db, "SELECT id FROM \"FiNe\""), [[Some(1)]]);
}

#[test]
fn a_database_still_in_an_older_version_s_snapshots_refuses_the_open() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = in_snapshots_alone(dir.path());
    fp::read_only_at_next_open(&["t"]);
    let refused = match Database::open(&dsn) {
        Ok(_) => panic!("opened with a read-only table that no volume holds"),
        Err(error) => error.to_string(),
    };
    assert!(
        refused.contains("table 't' was left read-only"),
        "{refused}"
    );

    let db = Database::open(&dsn).unwrap();
    assert_eq!(
        ints(&db, "SELECT id FROM t ORDER BY id"),
        [[Some(1)], [Some(2)]]
    );
    assert_eq!(ints(&db, "SELECT id FROM ok"), [[Some(1)]]);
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
