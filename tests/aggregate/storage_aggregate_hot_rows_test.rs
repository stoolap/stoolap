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

//! A storage aggregate under a WHERE hides the sealed copies of the hot
//! rows it reads and of the rows tombstones name, as the general read
//! does, without gathering every hot row id

#![cfg(feature = "test-failpoints")]

use stoolap::test_failpoints::{aggregate_paths_taken, reset_aggregate_paths, take_read_paths};
use stoolap::Database;

use crate::oracle;

/// Each statement's answer, recorded when its twin, which the volumes do
/// not aggregate, gave the same
const RECORDED: oracle::Answers = answers!("storage_aggregate_hot_rows");

/// Each statement, the path that answers it, and its twin, whose WHERE the
/// table cannot compute
const STATEMENTS: [(&str, &str, &str); 4] = [
    (
        "SELECT g, COUNT(*), SUM(v) FROM t WHERE v > 0 GROUP BY g ORDER BY g",
        "storage_grouped",
        "SELECT g, COUNT(*), SUM(v) FROM t WHERE v + 0 > 0 GROUP BY g ORDER BY g",
    ),
    (
        "SELECT g, COUNT(*), MIN(ts), MAX(ts) FROM t WHERE v > 0 AND ts >= 500 GROUP BY g ORDER BY g",
        "storage_grouped",
        "SELECT g, COUNT(*), MIN(ts), MAX(ts) FROM t WHERE v + 0 > 0 AND ts >= 500 GROUP BY g ORDER BY g",
    ),
    (
        "SELECT COUNT(*), SUM(v), MIN(v), MAX(v) FROM t WHERE v > 0",
        "storage_filtered",
        "SELECT COUNT(*), SUM(v), MIN(v), MAX(v) FROM t WHERE v + 0 > 0",
    ),
    (
        "SELECT COUNT(*) FROM t WHERE g = 'g3' AND v > 10",
        "storage_filtered",
        "SELECT COUNT(*) FROM t WHERE g = 'g3' AND v + 0 > 10",
    ),
];

/// The column names, then each row's typed values in the statement's order
fn answer(db: &Database, sql: &str) -> Result<Vec<String>, String> {
    let rows = db.query(sql, ()).map_err(|e| e.to_string())?;
    let mut out = vec![rows.columns().join(", ")];
    for row in rows {
        let row = row.map_err(|e| e.to_string())?;
        let values: Vec<String> = (0..row.len())
            .map(|i| format!("{:?}", row.get_value(i)))
            .collect();
        out.push(values.join(", "));
    }
    Ok(out)
}

/// What is wrong with `db`'s answers in `context`, and with the reads
/// that gave them
fn check(db: &Database, context: &str, wrong: &mut Vec<String>) {
    for (sql, path, twin) in STATEMENTS {
        reset_aggregate_paths();
        take_read_paths();
        let given = answer(db, sql);
        let taken = aggregate_paths_taken();
        let reads = take_read_paths();
        if taken != [path] {
            wrong.push(format!("{context}: {sql}: took {taken:?}, expected {path}"));
        }
        if reads.contains(&"seg.hide_hot_copies") {
            wrong.push(format!("{context}: {sql}: gathered every hot row id"));
        }
        let confirm = || {
            reset_aggregate_paths();
            let answer = answer(db, twin);
            let taken = aggregate_paths_taken();
            assert!(
                !taken.iter().any(|path| path.starts_with("storage")),
                "{twin}: the twin took {taken:?}"
            );
            answer
        };
        let key = format!("{context}: {sql}");
        wrong.extend(oracle::check_confirmed(&RECORDED, &key, &given, confirm));
    }
}

#[test]
fn storage_aggregates_hide_sealed_copies_as_the_general_read() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!("file://{}/hot_rows", dir.path().display())).unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, g TEXT, v INTEGER, ts INTEGER)",
        (),
    )
    .unwrap();
    db.execute(
        "INSERT INTO t SELECT value, 'g' || CAST(value % 5 AS TEXT), value % 50, value \
         FROM generate_series(1, 2000)",
        (),
    )
    .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let mut wrong = Vec::new();
    check(&db, "sealed", &mut wrong);

    // Sealed rows whose hot versions fail the WHERE, pass it, are deleted,
    // and deleted then inserted again, beside new hot rows
    for sql in [
        "UPDATE t SET v = -1 WHERE id % 7 = 0",
        "UPDATE t SET v = v + 100, g = 'g9' WHERE id % 11 = 0",
        "DELETE FROM t WHERE id % 13 = 0",
        "DELETE FROM t WHERE id IN (2, 3)",
        "INSERT INTO t VALUES (2, 'g2', -5, 2), (3, 'g3', 40, 3)",
        "INSERT INTO t SELECT value, 'g' || CAST(value % 3 AS TEXT), value % 30 - 10, value \
         FROM generate_series(2001, 2600)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    check(&db, "sealed and hot", &mut wrong);

    // A transaction's own writes over sealed and hot rows
    db.execute("BEGIN", ()).unwrap();
    for sql in [
        "UPDATE t SET v = -2 WHERE id % 17 = 0",
        "DELETE FROM t WHERE id % 19 = 0",
        "INSERT INTO t VALUES (5000, 'g3', 25, 5000)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    check(&db, "transaction", &mut wrong);
    db.execute("ROLLBACK", ()).unwrap();

    // Another session's writes it has not committed show nothing yet: the
    // answers are those recorded for "sealed and hot"
    let other = db.clone();
    other.execute("BEGIN", ()).unwrap();
    for sql in [
        "UPDATE t SET v = -3 WHERE id % 23 = 0",
        "DELETE FROM t WHERE id % 29 = 0",
    ] {
        other.execute(sql, ()).unwrap();
    }
    check(&db, "sealed and hot", &mut wrong);
    other.execute("ROLLBACK", ()).unwrap();

    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
