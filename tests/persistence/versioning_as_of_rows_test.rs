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

//! What AS OF TIMESTAMP on a system-versioned table asks of the table and
//! of its history: the statement's own conditions, no more rows than they
//! need, and one layout of both tables whatever another session changes

use std::path::Path;

use stoolap::core::Value;
use stoolap::test_failpoints::{self as fp, FailpointGuard};
use stoolap::{Database, Error};

const NOW: i64 = i64::MAX;

fn open(dir: &Path) -> Database {
    let dsn = format!(
        "file://{}?checkpoint_interval=0&checkpoint_on_close=off",
        dir.display()
    );
    Database::open(&dsn).unwrap_or_else(|e| panic!("the open failed: {e}"))
}

fn run(db: &Database, statements: &[&str]) {
    for sql in statements {
        db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
}

fn read(db: &Database, sql: &str, params: Vec<Value>) -> Result<Vec<String>, Error> {
    db.query(sql, params)?
        .map(|row| {
            let row = row?;
            let cells = (0..row.len()).map(|at| row.get_value(at).unwrap().to_string());
            Ok(cells.collect::<Vec<_>>().join("|"))
        })
        .collect()
}

/// The rows of `sql`, whose every `$1` is `time`
fn rows(db: &Database, sql: &str, time: i64) -> Vec<String> {
    read(db, sql, vec![Value::Integer(time)]).unwrap_or_else(|e| panic!("{sql} at {time}: {e}"))
}

fn nanos(db: &Database, sql: &str) -> i64 {
    let row = db.query(sql, ()).unwrap().next().unwrap().unwrap();
    match row.get_value(0) {
        Some(Value::Timestamp(at)) => at.timestamp_nanos_opt().unwrap(),
        other => panic!("{sql}: {other:?}"),
    }
}

/// Conditions that compare columns and values of every pair of types, and
/// the ids of the rows of [`TYPED`] each keeps, as an ordinary read and one
/// AS OF of a table without system versioning kept them in 0.5.2
const CONDITIONS: [(&str, &[&str]); 48] = [
    ("i = '1'", &["1"]),
    ("i = 1.0", &["1"]),
    ("i = 1.5", &[]),
    ("i < 1.5", &["1"]),
    ("i > '0'", &["1", "2"]),
    ("i = 'x'", &[]),
    ("i IN ('1', 2)", &["1", "2"]),
    ("i IN (1.0)", &["1"]),
    ("i BETWEEN '0' AND '1'", &["1"]),
    ("f = 1", &["1"]),
    ("f = '1'", &["1"]),
    ("f = '1.0'", &["1"]),
    ("s = 1", &["1"]),
    ("s > 0", &["1"]),
    ("s = 1.0", &["1"]),
    ("s IN (1)", &["1"]),
    ("s LIKE '1%'", &["1"]),
    ("ts = '2026-01-01'", &["1"]),
    ("ts > '2025-12-31'", &["1", "2"]),
    ("ts < '2026-01-01 00:00:01'", &["1"]),
    ("ts = 'x'", &[]),
    ("ts IN ('2026-01-01')", &["1"]),
    ("ts BETWEEN '2025-01-01' AND '2027-01-01'", &["1", "2"]),
    ("ts = 1767225600", &[]),
    ("b = 1", &[]),
    ("b = 'true'", &["1"]),
    ("b = 't'", &["1"]),
    ("b", &["1"]),
    ("NOT b", &["2"]),
    ("b IN (1)", &[]),
    ("b > 0", &[]),
    ("i = TRUE", &[]),
    ("j = '{\"a\":1}'", &[]),
    ("j = '{ \"a\": 1 }'", &[]),
    ("i = $2", &["1"]),
    ("ts = $3", &["1"]),
    ("s = $2", &["1"]),
    ("b = $2", &["1"]),
    ("f = $3", &[]),
    ("i <> '1'", &["2"]),
    ("ts <> '2026-01-01'", &["2"]),
    ("ts = '2026-01-01T00:00:00Z'", &["1"]),
    ("ts > 'x'", &[]),
    ("i > 'x'", &[]),
    ("i < 'x'", &[]),
    ("i IS NOT NULL", &["1", "2"]),
    ("i + 0 = '1'", &["1"]),
    ("COALESCE(ts, NOW()) = '2026-01-01'", &["1"]),
];

const TYPED: &str = "INSERT INTO t VALUES (1, 1, 1.0, '1', '2026-01-01', TRUE, '{\"a\":1}'), \
                     (2, 2, 2.5, 'x', '2026-06-01', FALSE, '{}'), \
                     (3, NULL, NULL, NULL, NULL, NULL, NULL)";

/// Every condition keeps the same rows of the table and of its history
#[test]
fn a_condition_keeps_the_rows_it_keeps_of_an_ordinary_table() {
    let _guard = FailpointGuard::new();
    for sealed in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let db = open(dir.path());
        run(
            &db,
            &[
                "CREATE TABLE t (id INTEGER PRIMARY KEY, i INTEGER, f FLOAT, s TEXT, \
                 ts TIMESTAMP, b BOOLEAN, j JSON) WITH SYSTEM VERSIONING",
                "CREATE INDEX by_i ON t (i)",
                "CREATE INDEX by_s ON t (s)",
                "CREATE INDEX by_ts ON t (ts)",
                TYPED,
            ],
        );
        if sealed {
            run(&db, &["PRAGMA CHECKPOINT"]);
        }
        let inserted = nanos(&db, "SELECT MAX(valid_from) FROM t");
        let check = |time: i64, when: &str| {
            for (condition, ids) in CONDITIONS {
                for sql in [
                    format!("SELECT id FROM t AS OF TIMESTAMP $1 WHERE {condition} ORDER BY id"),
                    format!(
                        "SELECT x.id FROM (SELECT 1 AS one) o JOIN t AS OF TIMESTAMP $1 x \
                         ON one = 1 WHERE {condition} ORDER BY x.id"
                    ),
                    format!(
                        "SELECT value FROM generate_series(1, 3) WHERE value IN \
                         (SELECT id FROM t AS OF TIMESTAMP $1 WHERE {condition}) ORDER BY value"
                    ),
                ] {
                    let mut params = vec![Value::Integer(time)];
                    // As many values as the text names
                    if sql.contains("$2") || sql.contains("$3") {
                        params.push(Value::text("1"));
                    }
                    let sql = match sql.contains("$3") {
                        true => {
                            params[1] = Value::text("2026-01-01");
                            sql.replace("$3", "$2")
                        }
                        false => sql,
                    };
                    let kept = read(&db, &sql, params).unwrap_or_else(|e| panic!("{sql}: {e}"));
                    assert_eq!(kept, ids, "{when}, sealed {sealed}: {sql}");
                }
            }
        };
        check(NOW, "in the table");
        run(&db, &["DELETE FROM t"]);
        if sealed {
            run(&db, &["PRAGMA CHECKPOINT"]);
        }
        check(inserted, "in its history");
        let all = "SELECT COUNT(*) FROM t AS OF TIMESTAMP $1";
        assert_eq!(rows(&db, all, NOW), ["0"]);
        assert_eq!(rows(&db, all, inserted), ["3"]);
    }
}

/// A condition on one side of an outer join is asked where the join asks
/// it, not of the rows the join must keep
#[test]
fn an_outer_join_keeps_the_rows_of_its_time() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    run(
        &db,
        &[
            "CREATE TABLE a (id INTEGER PRIMARY KEY, n INTEGER) WITH SYSTEM VERSIONING",
            "CREATE TABLE b (id INTEGER PRIMARY KEY, s TEXT) WITH SYSTEM VERSIONING",
            "INSERT INTO a VALUES (1, 10), (2, 20), (3, 30)",
            "INSERT INTO b VALUES (1, 'x'), (3, 'y'), (4, 'z')",
        ],
    );
    let time = nanos(&db, "SELECT MAX(valid_from) FROM b");
    // Every row of that time: one still in its table, the others in the
    // history, deleted or under other values
    run(
        &db,
        &[
            "UPDATE a SET n = 11 WHERE id = 1",
            "DELETE FROM a WHERE id = 3",
            "UPDATE b SET s = 'x2' WHERE id = 1",
            "DELETE FROM b WHERE id = 4",
        ],
    );
    let join = |kind: &str, rest: &str| {
        format!(
            "SELECT a.id, a.n, b.id, b.s FROM a AS OF TIMESTAMP $1 {kind} JOIN \
             b AS OF TIMESTAMP $1 ON a.id = b.id {rest} ORDER BY a.id, b.id"
        )
    };
    let cases: [(&str, &str, &[&str]); 15] = [
        ("LEFT", "", &["1|10|1|x", "2|20|NULL|NULL", "3|30|3|y"]),
        (
            "LEFT",
            "AND b.s = 'x'",
            &["1|10|1|x", "2|20|NULL|NULL", "3|30|NULL|NULL"],
        ),
        (
            "LEFT",
            "AND a.n > 10",
            &["1|10|NULL|NULL", "2|20|NULL|NULL", "3|30|3|y"],
        ),
        ("LEFT", "WHERE b.s = 'x'", &["1|10|1|x"]),
        ("LEFT", "WHERE b.s IS NULL", &["2|20|NULL|NULL"]),
        ("LEFT", "WHERE a.n = 30", &["3|30|3|y"]),
        ("LEFT", "WHERE a.id = 1", &["1|10|1|x"]),
        ("RIGHT", "WHERE a.n IS NULL", &["NULL|NULL|4|z"]),
        ("RIGHT", "WHERE b.id = 3", &["3|30|3|y"]),
        (
            "RIGHT",
            "AND a.n > 10",
            &["3|30|3|y", "NULL|NULL|1|x", "NULL|NULL|4|z"],
        ),
        (
            "FULL",
            "",
            &["1|10|1|x", "2|20|NULL|NULL", "3|30|3|y", "NULL|NULL|4|z"],
        ),
        ("FULL", "WHERE a.id IS NULL", &["NULL|NULL|4|z"]),
        ("FULL", "WHERE b.s IS NULL", &["2|20|NULL|NULL"]),
        (
            "FULL",
            "AND a.n = 10 AND b.s = 'x'",
            &[
                "1|10|1|x",
                "2|20|NULL|NULL",
                "3|30|NULL|NULL",
                "NULL|NULL|3|y",
                "NULL|NULL|4|z",
            ],
        ),
        ("INNER", "WHERE b.s = 'y' AND a.n = 30", &["3|30|3|y"]),
    ];
    for sealed in [false, true] {
        if sealed {
            run(&db, &["PRAGMA CHECKPOINT"]);
        }
        for (kind, rest, expected) in cases {
            let sql = join(kind, rest);
            assert_eq!(rows(&db, &sql, time), expected, "sealed {sealed}: {sql}");
        }
    }
}

/// 3,000 rows sealed, every third changed since `time`, with an index
fn wide_table(db: &Database) -> i64 {
    run(
        db,
        &[
            "CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER, s TEXT) WITH SYSTEM VERSIONING",
            "CREATE INDEX by_k ON t (k)",
            "INSERT INTO t SELECT value, value * 2, 's' || CAST(value AS TEXT) \
             FROM generate_series(1, 3000)",
        ],
    );
    let time = nanos(db, "SELECT MAX(valid_from) FROM t");
    run(
        db,
        &[
            "UPDATE t SET k = 0 - id WHERE id % 3 = 0",
            "PRAGMA CHECKPOINT",
        ],
    );
    time
}

#[test]
fn a_read_of_a_few_rows_leaves_the_others_unread() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let time = wide_table(&db);
    let few = [
        // A current row by its key: the history is not opened
        ("SELECT s FROM t AS OF TIMESTAMP $1 WHERE id = 100", 1),
        // One the history holds
        ("SELECT s FROM t AS OF TIMESTAMP $1 WHERE id = 99", 1),
        (
            "SELECT s FROM t AS OF TIMESTAMP $1 WHERE id = 99 AND k = 198",
            1,
        ),
        (
            "SELECT id FROM t AS OF TIMESTAMP $1 WHERE id BETWEEN 97 AND 101",
            5,
        ),
        (
            "SELECT x.s FROM (SELECT 1 AS one) o JOIN t AS OF TIMESTAMP $1 x ON one = 1 \
             WHERE x.id = 99",
            1,
        ),
        (
            "SELECT (SELECT s FROM t AS OF TIMESTAMP $1 WHERE id = 99)",
            1,
        ),
    ];
    for (sql, count) in few {
        let before = fp::volume_rows_left();
        assert_eq!(rows(&db, sql, time).len(), count, "{sql}");
        let left = fp::volume_rows_left() - before;
        assert!(left <= count, "{sql}: {left} rows left to scan");
    }
    let before = fp::volume_rows_left();
    let whole = "SELECT s FROM t AS OF TIMESTAMP $1";
    assert_eq!(rows(&db, whole, time).len(), 3_000);
    let left = fp::volume_rows_left() - before;
    assert!(left >= 3_000, "{whole}: {left} rows left to scan");
}

/// A read of four volumes with 100,000 rows gives them to workers
#[test]
fn rows_left_to_workers_are_counted_to_their_reader() {
    use stoolap::storage::Engine;

    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    run(&db, &["CREATE TABLE t (id INTEGER PRIMARY KEY)"]);
    for volume in 0..4 {
        let (first, last) = (volume * 25_000 + 1, (volume + 1) * 25_000);
        let insert = format!("INSERT INTO t SELECT value FROM generate_series({first}, {last})");
        run(&db, &[&insert, "PRAGMA CHECKPOINT"]);
    }
    let tx = db.engine().begin_transaction().unwrap();
    let table = tx.get_table("t").unwrap();
    let before = fp::volume_rows_left();
    assert_eq!(table.collect_all_rows(None).unwrap().len(), 100_000);
    assert_eq!(fp::volume_rows_left() - before, 100_000);
}

/// The plan of each of the two reads: a key of the table, the index of the
/// history on the table's key, an index the table has
#[test]
fn both_tables_are_read_by_the_indexes_they_have() {
    let _guard = FailpointGuard::new();
    let db = Database::open("memory://versioning_as_of_indexes").unwrap();
    let time = {
        run(
            &db,
            &[
                "CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER, s TEXT) WITH SYSTEM VERSIONING",
                "CREATE INDEX by_k ON t (k)",
                "INSERT INTO t SELECT value, value, 's' FROM generate_series(1, 200)",
            ],
        );
        let time = nanos(&db, "SELECT MAX(valid_from) FROM t");
        run(&db, &["UPDATE t SET s = 'u' WHERE id % 2 = 0"]);
        time
    };
    let cases: [(&str, &[&str]); 4] = [
        // The current row, by its key alone
        ("id = 7", &[]),
        // Its old image too, the one row asked of the history
        ("id = 8", &[]),
        ("k = 8", &["Index by_k (k =)", "Seq"]),
        ("s = 's' LIMIT 1", &["Seq", "Seq"]),
    ];
    for (condition, accesses) in cases {
        let sql = format!("SELECT s FROM t AS OF TIMESTAMP $1 WHERE {condition}");
        fp::take_scan_accesses();
        assert_eq!(rows(&db, &sql, time), ["s"], "{sql}");
        assert_eq!(fp::take_scan_accesses(), accesses, "{sql}");
    }
}

/// What another session does between the read of the table and that of its
/// history, and the error it may end the read with
#[test]
fn a_change_between_the_two_reads_never_mixes_them() {
    let _guard = FailpointGuard::new();
    let changed = Some("schema changed; retry");
    let changes: [(&[&str], Option<&str>); 7] = [
        (&["UPDATE t SET n = 5", "DELETE FROM t WHERE id = 1"], None),
        (&["TRUNCATE TABLE other"], None),
        (&["PRAGMA CHECKPOINT"], None),
        (&["ALTER TABLE t ADD COLUMN c INTEGER DEFAULT 5"], changed),
        (&["ALTER TABLE t DROP SYSTEM VERSIONING"], changed),
        (
            &[
                "ALTER TABLE t DROP SYSTEM VERSIONING",
                "DROP TABLE t_history",
                "ALTER TABLE t ADD SYSTEM VERSIONING",
            ],
            Some("keeps no history of an earlier time"),
        ),
        (
            &["ALTER TABLE t DROP SYSTEM VERSIONING", "DROP TABLE t"],
            Some("'t'"),
        ),
    ];
    for ((statements, error), prepared) in
        (changes.into_iter()).flat_map(|change| [(change, false), (change, true)])
    {
        let dir = tempfile::tempdir().unwrap();
        let db = open(dir.path());
        run(
            &db,
            &[
                "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER) WITH SYSTEM VERSIONING",
                "CREATE TABLE other (id INTEGER PRIMARY KEY)",
                "INSERT INTO other VALUES (1)",
                "INSERT INTO t VALUES (1, 10), (2, 20)",
            ],
        );
        let time = nanos(&db, "SELECT MAX(valid_from) FROM t");
        run(&db, &["UPDATE t SET n = 21 WHERE id = 2"]);
        let sql = "SELECT id, n FROM t AS OF TIMESTAMP $1 ORDER BY id";
        if prepared {
            // Its plan is kept
            assert_eq!(rows(&db, sql, time), ["1|10", "2|20"]);
        }
        let other = db.clone();
        fp::before_history_read(move || run(&other, statements));
        let answer = read(&db, sql, vec![Value::Integer(time)]).map_err(|e| e.to_string());
        match error {
            None => assert_eq!(answer.unwrap(), ["1|10", "2|20"], "{statements:?}"),
            Some(shown) => {
                let error = answer.expect_err(statements[0]);
                assert!(error.contains(shown), "{statements:?}: {error}");
            }
        }
    }
}
