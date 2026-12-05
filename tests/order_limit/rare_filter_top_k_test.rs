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

//! A sealed top-k read under an equality another index reads, which keeps
//! rows only far along the order, leaves the walk once it passes its budget
//! for the statement's read of that index; a common filter, or one that can
//! fail, keeps the walk

#![cfg(feature = "test-failpoints")]

use stoolap::test_failpoints::top_k_index_reads;
use stoolap::Database;

/// t: 100,000 sealed rows, v = id, u = 500 for the last 500 rows and
/// id % 97 before them, w = id % 37; each of v, u and w indexed
fn sealed() -> (tempfile::TempDir, Database) {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}?checkpoint_interval=0", dir.path().display());
    let db = Database::open(&dsn).unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER, u INTEGER, w INTEGER)",
        "CREATE INDEX iv ON t(v)",
        "CREATE INDEX iu ON t(u)",
        "CREATE INDEX iw ON t(w)",
        "INSERT INTO t SELECT value, value, \
         CASE WHEN value > 99500 THEN 500 ELSE value % 97 END, value % 37 \
         FROM generate_series(1, 100000)",
        "PRAGMA CHECKPOINT",
    ] {
        db.execute(sql, ()).unwrap();
    }
    (dir, db)
}

/// The ids `sql` gives, in order, and whether its walk answered: it left
/// for no index read
fn ids(db: &Database, sql: &str, param: Option<i64>) -> (Vec<i64>, bool) {
    let before = top_k_index_reads();
    let rows = match param {
        Some(value) => db.query(sql, (value,)),
        None => db.query(sql, ()),
    };
    let ids = rows
        .unwrap()
        .map(|row| row.unwrap().get::<i64>(0).unwrap())
        .collect();
    (ids, top_k_index_reads() == before)
}

#[test]
fn a_rare_filter_far_along_the_order_reads_its_rows_by_its_index() {
    let (_dir, db) = sealed();
    // (statement, its answer, whether the walk answers)
    let cases: &[(&str, &[i64], bool)] = &[
        // Far along the order: the index of u answers
        (
            "SELECT id FROM t WHERE u = 500 ORDER BY v LIMIT 3",
            &[99501, 99502, 99503],
            false,
        ),
        (
            "SELECT id FROM t WHERE u = 500 ORDER BY v LIMIT 2 OFFSET 2",
            &[99503, 99504],
            false,
        ),
        // Ties in the order column, broken by row id
        (
            "SELECT id FROM t WHERE u = 500 ORDER BY w LIMIT 3",
            &[99530, 99567, 99604],
            false,
        ),
        // At the start of a descending order the walk meets them first
        (
            "SELECT id FROM t WHERE u = 500 ORDER BY v DESC LIMIT 2 OFFSET 1",
            &[99999, 99998],
            true,
        ),
        // A common filter fills the walk before its budget
        (
            "SELECT id FROM t WHERE w = 5 ORDER BY v LIMIT 3",
            &[5, 42, 79],
            true,
        ),
        // A range has no equality another index reads
        (
            "SELECT id FROM t WHERE u > 499 ORDER BY v LIMIT 2",
            &[99501, 99502],
            true,
        ),
        // A WHERE that can fail keeps the walk, whose order finds its errors
        (
            "SELECT id FROM t WHERE u = 500 AND ABS(w) >= 0 ORDER BY v LIMIT 2",
            &[99501, 99502],
            true,
        ),
    ];
    for &(sql, want, walks) in cases {
        let (got, walked) = ids(&db, sql, None);
        assert_eq!(got, want, "{sql}");
        assert_eq!(walked, walks, "{sql}");
    }
    // A prepared statement decides on each run's value
    let sql = "SELECT id FROM t WHERE u = $1 ORDER BY v LIMIT 2";
    for (value, want, walks) in [
        (500, [99501, 99502], false),
        (5, [5, 102], true),
        (500, [99501, 99502], false),
    ] {
        let (got, walked) = ids(&db, sql, Some(value));
        assert_eq!(got, want, "{sql} with {value}");
        assert_eq!(walked, walks, "{sql} with {value}");
    }
    // A hot row before every sealed one is the first
    db.execute("INSERT INTO t VALUES (100001, 0, 500, 1)", ())
        .unwrap();
    db.execute("UPDATE t SET v = -1 WHERE id = 99800", ())
        .unwrap();
    let sql = "SELECT id FROM t WHERE u = 500 ORDER BY v LIMIT 3";
    let (got, walked) = ids(&db, sql, None);
    assert_eq!(got, [99800, 100001, 99501], "{sql}");
    assert!(!walked, "{sql}");
}
