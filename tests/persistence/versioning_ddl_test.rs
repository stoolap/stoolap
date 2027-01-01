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

//! The statements that begin and end a table's history, and what the table
//! and its history table refuse in between, in memory and in files, with
//! hot and sealed rows, before and after a reopen

use stoolap::test_failpoints::FailpointGuard;
use stoolap::{Database, Error};

fn run(db: &Database, statements: &[&str]) {
    for sql in statements {
        db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
}

fn refused(db: &Database, sql: &str, parts: &[&str]) {
    let error = match db.query(sql, ()) {
        Ok(_) => panic!("{sql} was taken"),
        Err(error) => error.to_string(),
    };
    for part in parts {
        assert!(error.contains(part), "{sql}: {error}");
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

fn count(db: &Database, sql: &str) -> i64 {
    db.query_one(sql, ())
        .unwrap_or_else(|e| panic!("{sql}: {e}"))
}

fn tables(db: &Database) -> Vec<String> {
    let mut names = rows(db, "SHOW TABLES");
    names.sort();
    names
}

/// `check` over a database `setup` has run on: in memory, in files, and in
/// files closed and opened again, from the log and from a checkpoint
fn each_database(name: &str, setup: &[&str], check: impl Fn(&Database, &str)) {
    let _guard = FailpointGuard::new();
    for layout in ["memory", "file", "replayed", "checkpointed"] {
        let dir = tempfile::tempdir().unwrap();
        let dsn = match layout {
            "memory" => format!("memory://versioning_{name}"),
            _ => format!(
                "file://{}?checkpoint_interval=0&checkpoint_on_close=off",
                dir.path().display()
            ),
        };
        let mut db = Database::open(&dsn).unwrap();
        run(&db, setup);
        if layout == "checkpointed" {
            run(&db, &["PRAGMA CHECKPOINT"]);
        }
        if layout == "replayed" || layout == "checkpointed" {
            db.close().unwrap();
            db = Database::open(&dsn).unwrap();
        }
        check(&db, layout);
        db.close().unwrap();
    }
}

const PLAIN: [&str; 2] = [
    "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER, name TEXT)",
    "INSERT INTO t VALUES (1, 10, 'a'), (2, 20, 'b')",
];

const VERSIONED: [&str; 3] = [PLAIN[0], PLAIN[1], "ALTER TABLE t ADD SYSTEM VERSIONING"];

#[test]
fn create_makes_the_table_and_its_history_table() {
    let setup = [
        "CREATE TABLE T (id INTEGER PRIMARY KEY, n INTEGER NOT NULL CHECK (n > 0) UNIQUE, \
         name TEXT DEFAULT 'none') WITH SYSTEM VERSIONING",
        "INSERT INTO t VALUES (1, 10, 'a')",
    ];
    each_database("create", &setup, |db, layout| {
        assert_eq!(tables(db), ["t", "t_history"], "{layout}");
        assert_eq!(rows(db, "SELECT * FROM t"), ["1|10|a"], "{layout}");
        assert_eq!(
            rows(db, "SHOW CREATE TABLE t_history"),
            [
                "t_history|CREATE TABLE t_history (id INTEGER, n INTEGER, name TEXT, \
              valid_from TIMESTAMP, valid_to TIMESTAMP)"
            ],
            "{layout}"
        );
        let indexes = rows(db, "SHOW INDEXES FROM t_history");
        assert_eq!(indexes.len(), 1, "{layout}: {indexes:?}");
        assert!(indexes[0].contains("|id|BTREE|false"), "{indexes:?}");
        assert_eq!(count(db, "SELECT COUNT(*) FROM t_history"), 0, "{layout}");
        // The table keeps its own constraints
        refused(db, "INSERT INTO t VALUES (2, 10, 'b')", &["unique"]);
        refused(db, "INSERT INTO t VALUES (2, -1, 'b')", &["CHECK"]);
        run(db, &["INSERT INTO t (id, n) VALUES (2, 20)"]);
        assert_eq!(rows(db, "SELECT name FROM t WHERE id = 2"), ["none"]);
        refused(
            db,
            "CREATE TABLE t (id INTEGER PRIMARY KEY) WITH SYSTEM VERSIONING",
            &["already exists"],
        );
        run(
            db,
            &["CREATE TABLE IF NOT EXISTS t (id INTEGER PRIMARY KEY) WITH SYSTEM VERSIONING"],
        );
    });
}

#[test]
fn add_begins_the_history_of_the_rows_it_finds_at_one_time() {
    each_database("add", &VERSIONED, |db, layout| {
        assert_eq!(tables(db), ["t", "t_history"], "{layout}");
        assert_eq!(rows(db, "SELECT * FROM t"), ["1|10|a", "2|20|b"]);
        let counts = "SELECT COUNT(*), COUNT(valid_from), COUNT(DISTINCT valid_from) FROM t";
        assert_eq!(rows(db, counts), ["2|2|1"], "{layout}");
        refused(
            db,
            "ALTER TABLE t ADD SYSTEM VERSIONING",
            &["already system-versioned"],
        );
        run(db, &["INSERT INTO t VALUES (3, 30, 'c')"]);
        assert_eq!(
            rows(db, "SELECT * FROM t ORDER BY id"),
            ["1|10|a", "2|20|b", "3|30|c"],
            "{layout}"
        );
    });
}

#[test]
fn drop_takes_the_column_away_and_leaves_the_history_an_ordinary_table() {
    let setup = [
        &VERSIONED[..],
        &[
            "INSERT INTO t VALUES (3, 30, 'c')",
            "ALTER TABLE t DROP SYSTEM VERSIONING",
        ],
    ]
    .concat();
    each_database("drop", &setup, |db, layout| {
        assert_eq!(tables(db), ["t", "t_history"], "{layout}");
        refused(
            db,
            "SELECT valid_from FROM t",
            &["column 'valid_from' not found"],
        );
        refused(
            db,
            "ALTER TABLE t DROP SYSTEM VERSIONING",
            &["not system-versioned"],
        );
        refused(
            db,
            "ALTER TABLE t ADD SYSTEM VERSIONING",
            &["a table named 't_history' exists"],
        );
        run(
            db,
            &[
                "INSERT INTO t_history VALUES (1, 1, 'x', NOW(), NOW())",
                "ALTER TABLE t ADD COLUMN extra INTEGER",
                "ALTER TABLE t_history DROP COLUMN valid_to",
                "ALTER TABLE t_history RENAME TO kept",
                "ALTER TABLE t ADD SYSTEM VERSIONING",
            ],
        );
        assert_eq!(tables(db), ["kept", "t", "t_history"], "{layout}");
        assert_eq!(count(db, "SELECT COUNT(*) FROM kept"), 1, "{layout}");
        assert_eq!(
            rows(db, "SELECT *, valid_from IS NOT NULL FROM t ORDER BY id"),
            ["1|10|a|NULL|true", "2|20|b|NULL|true", "3|30|c|NULL|true"],
            "{layout}"
        );
        run(
            db,
            &[
                "ALTER TABLE t DROP SYSTEM VERSIONING",
                "DROP TABLE t_history",
                "DROP TABLE t",
            ],
        );
        assert_eq!(tables(db), ["kept"], "{layout}");
    });
}

#[test]
fn the_history_table_refuses_every_write_and_change() {
    each_database("history", &VERSIONED, |db, layout| {
        let dir = tempfile::tempdir().unwrap();
        let csv = dir.path().join("rows.csv");
        std::fs::write(&csv, "id\n1\n").unwrap();
        let copy = format!("COPY T_History FROM '{}' WITH (FORMAT CSV)", csv.display());
        for sql in [
            "INSERT INTO t_history VALUES (1, 1, 'a', NOW(), NOW())",
            "INSERT INTO t_history (id) VALUES (1)",
            "INSERT INTO T_HISTORY SELECT *, NOW(), NOW() FROM t",
            "INSERT INTO t_history (id) VALUES (1) RETURNING *",
            "UPDATE t_history SET n = 1",
            "UPDATE t_history SET n = 1 WHERE id = 1",
            "DELETE FROM t_history",
            "DELETE FROM t_history WHERE id = 1",
            // No row to write is no reason to take the statement
            "INSERT INTO t_history (id) SELECT id FROM t WHERE 1 = 2",
            "INSERT INTO t_history (id) SELECT id FROM t WHERE 1 = 2 RETURNING id",
            "INSERT INTO t_history (id) VALUES (1) ON CONFLICT DO NOTHING",
            "UPDATE t_history SET n = 1 WHERE id = 1 AND 1 = 2",
            "UPDATE t_history SET n = 1 WHERE id IN (SELECT id FROM t WHERE 1 = 2)",
            "DELETE FROM t_history WHERE id = 1 AND 1 = 2",
            "WITH c AS (SELECT 5 AS id) DELETE FROM t_history WHERE id IN (SELECT id FROM c)",
            "TRUNCATE TABLE t_history",
            "DROP TABLE t_history",
            "DROP TABLE IF EXISTS t_history",
            "ALTER TABLE t_history RENAME TO other",
            "ALTER TABLE t_history RENAME COLUMN n TO m",
            "ALTER TABLE t_history ADD COLUMN m INTEGER",
            "ALTER TABLE t_history DROP COLUMN n",
            "ALTER TABLE t_history MODIFY COLUMN n INTEGER NOT NULL",
            "ALTER TABLE t_history ADD SYSTEM VERSIONING",
            "ALTER TABLE t_history DROP SYSTEM VERSIONING",
            "ALTER TABLE t_history CLUSTER BY (n)",
            "CREATE INDEX i ON t_history (n)",
            "CREATE UNIQUE INDEX i ON t_history (n)",
            "CREATE INDEX i ON t_history (id, n)",
            "DROP INDEX history_t_id ON t_history",
            &copy,
        ] {
            refused(db, sql, &["_history", "history of system-versioned table"]);
        }
        assert_eq!(count(db, "SELECT COUNT(*) FROM t_history"), 0, "{layout}");
        assert_eq!(rows(db, "SHOW INDEXES FROM t_history").len(), 1, "{layout}");

        // A prepared write, and one of an explicit transaction
        let insert = db.prepare("INSERT INTO t_history (id) VALUES ($1)");
        assert!(insert.and_then(|insert| insert.execute((1i64,))).is_err());
        run(db, &["BEGIN"]);
        refused(db, "DELETE FROM t_history", &["history of"]);
        run(db, &["ROLLBACK", "ANALYZE t_history", "VACUUM"]);
    });
}

#[test]
fn the_versioned_table_refuses_what_its_history_cannot_follow() {
    each_database("table", &VERSIONED, |db, layout| {
        for sql in [
            "ALTER TABLE t DROP COLUMN n",
            "ALTER TABLE t DROP COLUMN valid_from",
            "ALTER TABLE t MODIFY COLUMN n TEXT",
            "TRUNCATE TABLE t",
            "DROP TABLE t",
            "DROP TABLE IF EXISTS t",
            "ALTER TABLE t RENAME TO u",
            "ALTER TABLE t RENAME COLUMN n TO m",
            "ALTER TABLE t RENAME COLUMN valid_from TO m",
        ] {
            refused(
                db,
                sql,
                &["on 't'", "ALTER TABLE t DROP SYSTEM VERSIONING first"],
            );
        }
        for sql in [
            "CREATE INDEX i ON t (valid_from)",
            "CREATE INDEX i ON t (n, VALID_FROM)",
            "CREATE UNIQUE INDEX i ON t (valid_from)",
            "ALTER TABLE t CLUSTER BY (valid_from)",
            "ALTER TABLE t CLUSTER BY (n, valid_from)",
            "ALTER TABLE t MODIFY COLUMN valid_from TEXT",
            "ALTER TABLE t MODIFY COLUMN valid_from TIMESTAMP NOT NULL",
        ] {
            refused(db, sql, &["'valid_from'", "system versioning"]);
        }
        for sql in [
            "ALTER TABLE t MODIFY COLUMN n INTEGER CHECK (valid_from IS NULL)",
            "CREATE TABLE c (id INTEGER PRIMARY KEY, w TIMESTAMP REFERENCES t(valid_from))",
        ] {
            refused(db, sql, &["valid_from"]);
        }
        assert_eq!(rows(db, "SELECT * FROM t"), ["1|10|a", "2|20|b"]);
        assert_eq!(tables(db), ["t", "t_history"], "{layout}");
    });
}

/// A DEFAULT reads no column, whichever it names: the hidden one is taken
/// in a definition as any other name is, and fails the INSERT that uses it
#[test]
fn a_default_that_names_the_column_reads_none() {
    let setup = [
        "CREATE TABLE made (id INTEGER PRIMARY KEY, w TIMESTAMP DEFAULT valid_from) \
         WITH SYSTEM VERSIONING",
        "CREATE TABLE added (id INTEGER PRIMARY KEY, w TIMESTAMP DEFAULT valid_from)",
        "ALTER TABLE added ADD SYSTEM VERSIONING",
        "CREATE TABLE changed (id INTEGER PRIMARY KEY, w TIMESTAMP) WITH SYSTEM VERSIONING",
        "ALTER TABLE changed MODIFY COLUMN w TIMESTAMP DEFAULT valid_from",
    ];
    each_database("default", &setup, |db, layout| {
        for table in ["made", "added", "changed"] {
            let insert = format!("INSERT INTO {table} (id) VALUES (1)");
            refused(db, &insert, &["'valid_from' not found"]);
            let all = format!("SELECT * FROM {table}");
            assert!(rows(db, &all).is_empty(), "{layout}: {table}");
            run(db, &[&format!("INSERT INTO {table} VALUES (1, NULL)")]);
            assert_eq!(rows(db, &all), ["1|NULL"], "{layout}: {table}");
        }
    });
}

#[test]
fn what_the_history_need_not_follow_is_taken_and_survives_a_reopen() {
    let setup = [
        &VERSIONED[..],
        &[
            "CREATE INDEX by_n ON t (n)",
            "ALTER TABLE t MODIFY COLUMN n INTEGER NOT NULL CHECK (n < 100)",
            "ALTER TABLE t MODIFY COLUMN name TEXT DEFAULT 'none'",
            "ALTER TABLE t CLUSTER BY (n)",
            "CREATE TABLE c (id INTEGER PRIMARY KEY, w INTEGER REFERENCES t(id))",
            "INSERT INTO t (id, n) VALUES (3, 30)",
        ],
    ]
    .concat();
    each_database("taken", &setup, |db, layout| {
        assert_eq!(
            rows(db, "SELECT * FROM t WHERE n >= 20 ORDER BY id"),
            ["2|20|b", "3|30|none"],
            "{layout}"
        );
        refused(db, "INSERT INTO t VALUES (4, 400, 'd')", &["CHECK"]);
        refused(db, "INSERT INTO t VALUES (4, NULL, 'd')", &["null"]);
        refused(db, "INSERT INTO c VALUES (1, 9)", &["foreign key"]);
        assert_eq!(count(db, "SELECT COUNT(valid_from) FROM t"), 3, "{layout}");
        run(db, &["DROP INDEX by_n ON t"]);
    });
}

#[test]
fn a_table_that_cannot_keep_a_history_says_why_and_stays_as_it_was() {
    let setup = [
        "CREATE TABLE keyless (a INTEGER)",
        "CREATE TABLE composite (a INTEGER, b INTEGER, PRIMARY KEY (a, b))",
        "CREATE TABLE begins (id INTEGER PRIMARY KEY, Valid_From INTEGER)",
        "CREATE TABLE ends (id INTEGER PRIMARY KEY, valid_to INTEGER)",
        "CREATE TABLE beside (id INTEGER PRIMARY KEY)",
        "CREATE TABLE Beside_History (a INTEGER)",
        "CREATE TABLE viewed (id INTEGER PRIMARY KEY)",
        "CREATE VIEW viewed_history AS SELECT 1 AS a",
        "CREATE TABLE made_history (a INTEGER)",
    ];
    each_database("cannot", &setup, |db, layout| {
        let before = tables(db);
        let key = &["PRIMARY KEY of one INTEGER column"][..];
        let taken = &["takes a name the history uses"][..];
        for (table, columns, why) in [
            ("keyless", "(a INTEGER)", key),
            (
                "composite",
                "(a INTEGER, b INTEGER, PRIMARY KEY (a, b))",
                key,
            ),
            (
                "begins",
                "(id INTEGER PRIMARY KEY, VALID_FROM INTEGER)",
                taken,
            ),
            ("ends", "(id INTEGER PRIMARY KEY, valid_to INTEGER)", taken),
        ] {
            refused(
                db,
                &format!("ALTER TABLE {table} ADD SYSTEM VERSIONING"),
                why,
            );
            let create = format!("CREATE TABLE made{columns} WITH SYSTEM VERSIONING");
            refused(db, &create, &["made"]);
            let create = format!("CREATE TABLE fresh{columns} WITH SYSTEM VERSIONING");
            refused(db, &create, why);
        }
        refused(
            db,
            "ALTER TABLE beside ADD SYSTEM VERSIONING",
            &["a table named 'beside_history' exists"],
        );
        refused(
            db,
            "ALTER TABLE viewed ADD SYSTEM VERSIONING",
            &["a view named 'viewed_history' exists"],
        );
        refused(
            db,
            "CREATE TABLE made (id INTEGER PRIMARY KEY) WITH SYSTEM VERSIONING",
            &["a table named 'made_history' exists"],
        );
        refused(
            db,
            "ALTER TABLE nowhere ADD SYSTEM VERSIONING",
            &["nowhere"],
        );
        assert_eq!(tables(db), before, "{layout}");
        run(
            db,
            &[
                "INSERT INTO beside VALUES (1)",
                "INSERT INTO beside_history VALUES (1)",
                "ALTER TABLE beside ADD COLUMN b INTEGER",
            ],
        );
    });
}

#[test]
fn a_column_of_a_new_table_cannot_name_the_one_it_takes() {
    let _guard = FailpointGuard::new();
    let db = Database::open("memory://versioning_names").unwrap();
    for column in [
        "a INTEGER CHECK (valid_from IS NULL)",
        "a TIMESTAMP REFERENCES t(valid_from)",
    ] {
        let sql =
            format!("CREATE TABLE t (id INTEGER PRIMARY KEY, {column}) WITH SYSTEM VERSIONING");
        refused(&db, &sql, &["valid_from"]);
    }
    refused(
        &db,
        "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER) WITH SYSTEM VERSIONING \
         CLUSTER BY (valid_from)",
        &["CLUSTER"],
    );
    refused(
        &db,
        "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER) CLUSTER BY (valid_from) \
         WITH SYSTEM VERSIONING",
        &["valid_from"],
    );
    assert!(tables(&db).is_empty());
}

#[test]
fn a_table_made_from_a_select_names_the_two_statements() {
    let _guard = FailpointGuard::new();
    let db = Database::open("memory://versioning_ctas").unwrap();
    run(&db, &PLAIN);
    for sql in [
        "CREATE TABLE c WITH SYSTEM VERSIONING AS SELECT * FROM t",
        "CREATE TABLE c AS SELECT * FROM t WITH SYSTEM VERSIONING",
    ] {
        refused(
            &db,
            sql,
            &["create the table WITH SYSTEM VERSIONING first, then INSERT INTO it"],
        );
    }
    assert_eq!(tables(&db), ["t"]);
}

#[test]
fn a_name_that_only_looks_like_a_history_table_is_an_ordinary_table() {
    let setup = [
        "CREATE TABLE _history (id INTEGER PRIMARY KEY)",
        "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)",
        "CREATE TABLE t_history (id INTEGER PRIMARY KEY, n INTEGER)",
        "CREATE TABLE lone_history (id INTEGER PRIMARY KEY, n INTEGER)",
        "CREATE TABLE v (id INTEGER PRIMARY KEY, n INTEGER) WITH SYSTEM VERSIONING",
    ];
    each_database("looks", &setup, |db, layout| {
        run(
            db,
            &[
                "INSERT INTO _history VALUES (1)",
                "INSERT INTO t_history VALUES (1, 1)",
                "UPDATE t_history SET n = 2",
                "INSERT INTO lone_history VALUES (1, 1)",
                "DELETE FROM lone_history",
                "TRUNCATE TABLE t_history",
                "ALTER TABLE lone_history ADD SYSTEM VERSIONING",
                "DROP TABLE _history",
                "DROP TABLE t_history",
            ],
        );
        assert_eq!(
            tables(db),
            [
                "lone_history",
                "lone_history_history",
                "t",
                "v",
                "v_history"
            ],
            "{layout}"
        );
        refused(db, "DELETE FROM lone_history_history", &["'lone_history'"]);
    });
}

#[test]
fn a_transaction_creates_no_versioned_table() {
    let _guard = FailpointGuard::new();
    let db = Database::open("memory://versioning_transaction").unwrap();
    run(&db, &["BEGIN"]);
    refused(
        &db,
        "CREATE TABLE t (id INTEGER PRIMARY KEY) WITH SYSTEM VERSIONING",
        &["in an open transaction"],
    );
    run(&db, &["ROLLBACK"]);
    assert!(tables(&db).is_empty());
}

#[test]
fn the_versioning_of_a_new_table_follows_its_columns() {
    let _guard = FailpointGuard::new();
    let db = Database::open("memory://versioning_place").unwrap();
    for sql in [
        "CREATE TABLE t WITH SYSTEM VERSIONING (id INTEGER PRIMARY KEY)",
        "CREATE TABLE IF NOT EXISTS t WITH SYSTEM VERSIONING (id INTEGER PRIMARY KEY)",
        "CREATE TABLE t WITH SYSTEM VERSIONING (id INTEGER PRIMARY KEY) WITH SYSTEM VERSIONING",
        "CREATE TABLE t WITH SYSTEM VERSIONING",
    ] {
        refused(&db, sql, &["follows the column list"]);
        assert!(tables(&db).is_empty(), "{sql}: {:?}", tables(&db));
    }
}

/// A hidden column in a schema handed to the engine, one copied from a
/// versioned table too, would make a history without its table or its time
#[test]
fn a_schema_brings_no_hidden_column_of_its_own() {
    use stoolap::core::{DataType, SchemaBuilder};
    use stoolap::storage::Engine;
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}", dir.path().display());
    let db = Database::open(&dsn).unwrap();
    run(&db, &VERSIONED);
    let mut marked = SchemaBuilder::new("u")
        .column("id", DataType::Integer, false, true)
        .column("began", DataType::Timestamp, true, false)
        .build();
    marked.columns[1].hidden = true;
    let mut copied = db.engine().get_table_schema("t").unwrap().as_ref().clone();
    copied.table_name = "u".to_string();
    copied.table_name_lower = "u".to_string();
    for (what, schema) in [("marked", marked), ("copied", copied)] {
        let error = db.engine().create_table(schema.clone()).expect_err(what);
        assert!(error.to_string().contains("system versioning"), "{error}");
        let mut txn = db.engine().begin_transaction().unwrap();
        let error = txn.create_table("u", schema).map(|_| ()).expect_err(what);
        assert!(error.to_string().contains("system versioning"), "{error}");
        txn.commit().unwrap();
        assert_eq!(tables(&db), ["t", "t_history"], "{what}");
    }
    db.close().unwrap();
    let db = Database::open(&dsn).unwrap();
    assert_eq!(tables(&db), ["t", "t_history"]);
    assert_eq!(rows(&db, "SELECT * FROM t"), ["1|10|a", "2|20|b"]);
}

/// A table another open transaction has created may still be undone, and the
/// history table would be left alone
#[test]
fn add_waits_for_no_creation_still_to_be_undone() {
    const ADD: &str = "ALTER TABLE t ADD SYSTEM VERSIONING";
    let _guard = FailpointGuard::new();
    // The other connection also drops the table and takes that back, which
    // puts it there again under another transaction's name
    for undone_drop in [false, true] {
        for end in ["ROLLBACK", "COMMIT"] {
            let what = format!("{end}, a drop undone: {undone_drop}");
            let db = Database::open(&format!("memory://versioning_creating_{end}_{undone_drop}"))
                .unwrap();
            let other = db.clone();
            run(&db, &["BEGIN", "CREATE TABLE t (id INTEGER PRIMARY KEY)"]);
            refused(&other, ADD, &["try again once it ends"]);
            if undone_drop {
                run(&other, &["BEGIN", "DROP TABLE t", "ROLLBACK"]);
                refused(&other, ADD, &["try again once it ends"]);
            }
            run(&db, &[end]);
            if end == "ROLLBACK" {
                assert!(tables(&other).is_empty(), "{what}: {:?}", tables(&other));
                run(&other, &["CREATE TABLE t (id INTEGER PRIMARY KEY)"]);
            }
            run(&other, &[ADD]);
            assert_eq!(tables(&other), ["t", "t_history"], "{what}");
        }
    }
}

#[test]
fn a_foreign_key_and_an_id_counter_go_on_under_versioning() {
    let setup = [
        "CREATE TABLE parent (id INTEGER PRIMARY KEY)",
        "INSERT INTO parent VALUES (1), (2)",
        "CREATE TABLE made (id INTEGER PRIMARY KEY AUTO_INCREMENT, \
         p INTEGER REFERENCES parent(id) ON DELETE CASCADE) WITH SYSTEM VERSIONING",
        "INSERT INTO made (p) VALUES (1), (2)",
        "CREATE TABLE added (id INTEGER PRIMARY KEY AUTO_INCREMENT, \
         p INTEGER REFERENCES parent(id) ON DELETE CASCADE)",
        "INSERT INTO added (p) VALUES (1), (2)",
        "DELETE FROM added WHERE id = 2",
        "ALTER TABLE added ADD SYSTEM VERSIONING",
    ];
    each_database("constraints", &setup, |db, layout| {
        for table in ["made", "added"] {
            refused(
                db,
                &format!("INSERT INTO {table} (p) VALUES (9)"),
                &["foreign key"],
            );
            run(db, &[&format!("INSERT INTO {table} (p) VALUES (2)")]);
            let last = format!("SELECT MAX(id) FROM {table}");
            assert!(count(db, &last) >= 3, "{layout}: {table}");
            let indexes = rows(db, &format!("SHOW INDEXES FROM {table}"));
            assert!(indexes[0].contains("|p|"), "{layout}: {indexes:?}");
        }
        run(db, &["DELETE FROM parent WHERE id = 2"]);
        for table in ["made", "added"] {
            assert_eq!(
                rows(db, &format!("SELECT p FROM {table}")),
                ["1"],
                "{layout}"
            );
        }
    });
}

/// A write made before a history began or ended belongs to the table as it
/// was: its commit fails, and the same write made again is taken
#[test]
fn a_write_open_across_the_change_does_not_commit() {
    let _guard = FailpointGuard::new();
    for sealed in [false, true] {
        for write in [
            "INSERT INTO t VALUES (3, 30, 'c')",
            "UPDATE t SET n = 0 WHERE id = 2",
            "UPDATE t SET id = 9 WHERE id = 2",
            "DELETE FROM t WHERE id = 2",
        ] {
            let dir = tempfile::tempdir().unwrap();
            let db = Database::open(&format!("file://{}", dir.path().display())).unwrap();
            run(&db, &PLAIN);
            if sealed {
                run(&db, &["PRAGMA CHECKPOINT"]);
            }
            let writer = db.clone();
            for change in [
                "ALTER TABLE t ADD SYSTEM VERSIONING",
                "ALTER TABLE t DROP SYSTEM VERSIONING",
            ] {
                let what = format!("{write} across {change}, sealed: {sealed}");
                run(&writer, &["BEGIN", write]);
                run(&db, &[change]);
                let error = writer.execute("COMMIT", ()).expect_err(&what);
                assert!(
                    matches!(error, Error::SchemaChanged { .. }),
                    "{what}: {error}"
                );
                let _ = writer.execute("ROLLBACK", ());
                assert_eq!(
                    rows(&db, "SELECT * FROM t ORDER BY id"),
                    ["1|10|a", "2|20|b"],
                    "{what}"
                );
            }
            run(&writer, &["BEGIN", write, "COMMIT"]);
        }
    }
}

#[test]
fn a_prepared_write_follows_the_table_across_the_change() {
    let _guard = FailpointGuard::new();
    let db = Database::open("memory://versioning_prepared").unwrap();
    run(&db, &PLAIN);
    let insert = db.prepare("INSERT INTO t VALUES ($1, $1, 'p')").unwrap();
    let update = db.prepare("UPDATE t SET n = n + 1 WHERE id = $1").unwrap();
    let delete = db.prepare("DELETE FROM t WHERE id = $1").unwrap();
    let returning = db
        .prepare("UPDATE t SET n = n + 1 WHERE id = $1 RETURNING *")
        .unwrap();
    let mut id = 10i64;
    let mut step = |when: &str| {
        for _ in 0..2 {
            id += 1;
            insert.execute((id,)).unwrap();
            update.execute((id,)).unwrap();
            let row = returning.query((id,)).unwrap().next().unwrap().unwrap();
            assert_eq!(row.len(), 3, "{when}");
            assert_eq!(row.get::<i64>(1).unwrap(), id + 2, "{when}");
            assert_eq!(delete.execute((id,)).unwrap(), 1, "{when}");
        }
        assert_eq!(rows(&db, "SELECT id FROM t"), ["1", "2"], "{when}");
    };
    step("before");
    run(&db, &["ALTER TABLE t ADD SYSTEM VERSIONING"]);
    step("while versioned");
    run(&db, &["ALTER TABLE t DROP SYSTEM VERSIONING"]);
    step("after");
}
