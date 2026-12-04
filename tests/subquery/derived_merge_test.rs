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

//! A FROM subquery that only names columns of one table and filters its rows
//! is read as the table: it gives its recorded answer, names and errors
//! included, recorded only when the subquery's own run (the same statement
//! with `OFFSET 0` in the subquery, which keeps it) gives the same, in memory,
//! over sealed and hot rows, inside a transaction that writes them and when
//! prepared

use stoolap::api::{Rows, Transaction};
use stoolap::Database;

use crate::oracle;

const RECORDED: oracle::Answers = answers!("derived_merge");

/// Statements read as their subquery's table, a CTE read once among them
const MERGED: [&str; 8] = [
    "SELECT COUNT(*), SUM(c) FROM (SELECT v AS c FROM ev WHERE v >= 0) q",
    "SELECT * FROM (SELECT id, v AS c FROM ev WHERE v >= 0) q WHERE c < 3 ORDER BY id",
    "SELECT q.* FROM (SELECT ev.id, k FROM ev WHERE id < 20) q ORDER BY q.id DESC",
    "SELECT k, COUNT(*) AS n, MAX(c) FROM (SELECT k, v AS c FROM ev) q WHERE c IS NOT NULL \
     GROUP BY k HAVING COUNT(*) > 5 ORDER BY n DESC, k",
    "SELECT DISTINCT c FROM (SELECT v AS c FROM ev WHERE id BETWEEN 10 AND 60) q ORDER BY c LIMIT 5",
    "SELECT q.id AS i, c + 1 AS d FROM (SELECT id, v AS c FROM ev) q \
     WHERE c IN (1, 2) OR c IS NULL ORDER BY i",
    "SELECT k, SUM(c) FROM (SELECT e.k, e.v AS c FROM ev e WHERE e.k <> 'k4') q GROUP BY k ORDER BY k",
    "WITH w AS (SELECT k, v AS c FROM ev WHERE v > 3) SELECT k, SUM(c) FROM w \
     WHERE c < 15 GROUP BY k ORDER BY k",
];

/// Statements whose subquery runs on its own: what it gives or how the
/// statement reads it could differ from the table's read
const KEPT: [&str; 19] = [
    // A subquery WHERE that reads its own alias, or can fail on a row the
    // statement's WHERE would spare
    "SELECT COUNT(*) FROM (SELECT v AS c FROM ev WHERE c > 0) q",
    "SELECT COUNT(*) FROM (SELECT v AS c FROM ev WHERE c NOT IN ()) q",
    "SELECT COUNT(*) FROM (SELECT v AS c FROM ev WHERE c IN ()) q",
    "SELECT c FROM (SELECT n AS c FROM flags WHERE n + 1 > 0) q WHERE c < 10",
    // A comparison that would convert its literal to the table column's type
    "SELECT id FROM (SELECT id, b FROM flags) q WHERE b IS NOT DISTINCT FROM 'garbage'",
    "SELECT id FROM (SELECT id, b FROM flags) q WHERE b IS DISTINCT FROM 'garbage' ORDER BY id",
    "SELECT id FROM (SELECT id, ts FROM flags) q WHERE ts IS NOT DISTINCT FROM 'garbage'",
    // An item named as another column of the table, which a key reads
    // before the column
    "SELECT v, id FROM (SELECT v AS id, id AS v FROM ev) q WHERE id > 1 ORDER BY id, v",
    "SELECT id, v FROM (SELECT v AS id, id AS v, k AS j FROM ev) q ORDER BY v DESC, id",
    "SELECT DISTINCT ON (id) id, v FROM (SELECT v AS id, id AS v FROM ev) q ORDER BY id, v",
    "SELECT k, COUNT(*) AS v FROM (SELECT k, v FROM ev) q GROUP BY k ORDER BY v, k",
    "SELECT SUM(c) FROM (SELECT v AS c FROM ev ORDER BY id LIMIT 10) q",
    "SELECT COUNT(*) FROM (SELECT v AS c FROM ev WHERE v <> 0) q WHERE 60 / c > 1",
    "SELECT SUM(c) FROM (SELECT v + 1 AS c FROM ev) q",
    "SELECT COUNT(*) FROM (SELECT DISTINCT k FROM ev) q",
    "SELECT COUNT(*), SUM(v) FROM (SELECT v FROM pos) q",
    "SELECT c AS id, id AS c FROM (SELECT id, v AS c FROM ev WHERE id < 5) q ORDER BY c",
    "SELECT COUNT(*) FROM (SELECT v AS c FROM ev) q WHERE v > 0",
    "SELECT COUNT(*) FROM (SELECT v AS c FROM ev WHERE id IN (SELECT id FROM ev WHERE v = 1)) q",
];

/// The prepared statement and its arguments
const PREPARED: &str =
    "SELECT k, COUNT(*) FROM (SELECT v AS c, k FROM ev WHERE v > $1 AND k <> $2) q \
     WHERE c < 15 GROUP BY k ORDER BY k";

fn setup(db: &Database) {
    for sql in [
        "CREATE TABLE ev (id INTEGER PRIMARY KEY, k TEXT NOT NULL, v INTEGER)",
        "CREATE INDEX ev_v ON ev (v)",
        "INSERT INTO ev SELECT value, 'k' || CAST(value % 5 AS TEXT), \
         CASE WHEN value % 17 = 0 THEN NULL ELSE value % 23 - 3 END FROM generate_series(0, 199)",
        "CREATE VIEW pos AS SELECT id, v FROM ev WHERE v > 0",
        "CREATE TABLE flags (id INTEGER PRIMARY KEY, b BOOLEAN, ts TIMESTAMP, n INTEGER)",
        "INSERT INTO flags VALUES (1, NULL, NULL, 1), (2, TRUE, '2026-01-01 00:00:00', 9223372036854775807), \
         (3, FALSE, '2025-01-01 00:00:00', 2)",
    ] {
        db.execute(sql, ()).unwrap();
    }
}

/// `sql` with `OFFSET 0` in its subquery or CTE, which keeps its own run
fn kept(sql: &str) -> String {
    let end = match sql.starts_with("WITH") {
        true => ") SELECT",
        false => ") q",
    };
    assert_eq!(sql.matches(end).count(), 1, "{sql}");
    sql.replacen(end, &format!(" OFFSET 0{end}"), 1)
}

/// The column names, then each row's values with their types, or the error
fn rows(tx: &mut Transaction, sql: &str, params: &[i64]) -> Result<Vec<String>, String> {
    collect(match params {
        [] => tx.query(sql, ()),
        [low, key] => tx.query(sql, (*low, format!("k{key}"))),
        _ => unreachable!(),
    })
}

/// The column names, then each row's values with their types, or the error
fn collect(rows: stoolap::Result<Rows>) -> Result<Vec<String>, String> {
    let rows = rows.map_err(|e| e.to_string())?;
    let names = format!("columns: {}", rows.columns().join("|"));
    let mut answer = vec![names];
    for row in rows {
        let row = row.map_err(|e| e.to_string())?;
        answer.push(format!(
            "{:?}",
            (0..row.len()).map(|i| row.get_value(i)).collect::<Vec<_>>()
        ));
    }
    Ok(answer)
}

/// Whether the plan of `sql` runs a subquery of its own
fn derived(db: &Database, sql: &str) -> bool {
    let plan = collect(db.query(&format!("EXPLAIN {sql}"), ())).unwrap();
    let runs = |line: &String| line.contains("Derived") || line.contains("Subquery Scan");
    plan.iter().any(runs)
}

/// `sql`'s answer in `ctx`, checked against the one recorded, which the
/// subquery's own run confirms
fn answer(
    tx: &mut Transaction,
    ctx: &str,
    sql: &str,
    params: &[i64],
) -> Result<Vec<String>, String> {
    let got = rows(tx, sql, params);
    let confirm = || rows(tx, &kept(sql), params);
    let key = format!("{ctx}: {sql} {params:?}");
    if let Some(error) = oracle::check_confirmed(&RECORDED, &key, &got, confirm) {
        panic!("{error}");
    }
    got
}

/// Every statement's answer in `ctx`, before and inside a transaction that
/// writes the rows they read
fn check(db: &Database, ctx: &str) {
    for sql in MERGED {
        assert!(!derived(db, sql), "{sql} runs its subquery");
        assert!(derived(db, &kept(sql)), "{sql} with OFFSET 0");
    }
    for sql in KEPT.iter().filter(|sql| !sql.contains("WHERE v > 0")) {
        assert!(derived(db, sql), "{sql} is read as its table");
    }
    // A run aggregates the table's rows, not the subquery's
    let paths = |sql: &str| {
        let plan = collect(db.query(&format!("EXPLAIN ANALYZE {sql}"), ())).unwrap();
        plan.last().unwrap().clone()
    };
    let (merged, kept) = (paths(MERGED[0]), paths(&kept(MERGED[0])));
    assert!(!merged.contains("aggregate.hash_groups"), "{ctx}: {merged}");
    assert!(kept.contains("aggregate.hash_groups"), "{ctx}: {kept}");
    let mut tx = db.begin().unwrap();
    let mut before = Vec::new();
    for sql in MERGED.iter().chain(&KEPT) {
        before.push(answer(&mut tx, &format!("{ctx} before"), sql, &[]));
    }
    for sql in [
        "INSERT INTO ev VALUES (1000, 'k1', 2), (1001, 'k4', NULL), (1002, 'k9', 0)",
        "DELETE FROM ev WHERE id IN (1, 2, 40)",
        "UPDATE ev SET v = 1 WHERE id IN (3, 11, 50)",
        "UPDATE ev SET k = 'k9' WHERE id = 12",
    ] {
        tx.execute(sql, ()).unwrap();
    }
    let mut inside = Vec::new();
    for sql in MERGED.iter().chain(&KEPT) {
        inside.push(answer(&mut tx, &format!("{ctx} inside"), sql, &[]));
    }
    assert_ne!(inside, before);
    tx.rollback().unwrap();

    let plan = collect(db.query(&format!("EXPLAIN {PREPARED}"), (0, "k1"))).unwrap();
    assert!(
        !plan.iter().any(|line| line.contains("Derived")),
        "{plan:?}"
    );
    let statement = db.prepare(PREPARED).unwrap();
    for params in [[0, 1], [10, 3], [-5, 9]] {
        let mut tx = db.begin().unwrap();
        let got = collect(statement.query_in(&mut tx, (params[0], format!("k{}", params[1]))));
        let recorded = answer(&mut tx, &format!("{ctx} prepared"), PREPARED, &params);
        assert_eq!(got, recorded, "{params:?}");
        tx.rollback().unwrap();
    }
}

#[test]
fn derived_merge_gives_its_recorded_answers_in_memory_and_over_sealed_rows() {
    let db = Database::open("memory://derived_merge_memory").unwrap();
    setup(&db);
    check(&db, "memory");

    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!("file://{}", dir.path().display())).unwrap();
    setup(&db);
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    // Hot rows beside the sealed ones
    db.execute(
        "INSERT INTO ev VALUES (500, 'k2', 7), (501, 'k3', NULL), (502, 'k0', -1)",
        (),
    )
    .unwrap();
    db.execute("UPDATE ev SET v = 0 WHERE id = 5", ()).unwrap();
    check(&db, "sealed");
}

#[test]
fn a_held_merge_is_decided_again_after_the_table_changes() {
    let db = Database::open("memory://derived_merge_held").unwrap();
    let sql = "SELECT id FROM (SELECT id, b FROM h) q WHERE b IS DISTINCT FROM 'garbage' \
               ORDER BY id";
    db.execute("CREATE TABLE h (id INTEGER PRIMARY KEY, b TEXT)", ())
        .unwrap();
    db.execute(
        "INSERT INTO h VALUES (1, NULL), (2, 'garbage'), (3, 'x')",
        (),
    )
    .unwrap();
    let statement = db.prepare(sql).unwrap();
    let run = || collect(statement.query(()));
    assert_eq!(run(), collect(db.query(&kept(sql), ())));
    assert!(!derived(&db, sql));
    // A BOOLEAN column, whose comparison with text the merge refuses
    db.execute("DROP TABLE h", ()).unwrap();
    db.execute("CREATE TABLE h (id INTEGER PRIMARY KEY, b BOOLEAN)", ())
        .unwrap();
    db.execute("INSERT INTO h VALUES (1, NULL), (2, TRUE), (3, FALSE)", ())
        .unwrap();
    assert!(derived(&db, sql));
    assert_eq!(run(), collect(db.query(&kept(sql), ())));
}
