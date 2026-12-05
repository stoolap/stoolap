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

//! A primary key join that orders its rows under a LIMIT or OFFSET keeps
//! only the rows its top-N holds as it makes them. Its rows, their order
//! among equal keys and the error a key or a SELECT item raises are the
//! ones a sort over every joined row gives, recorded only when the
//! standard path's answer agrees

use stoolap::Database;

use crate::oracle;

const RECORDED: oracle::Answers = answers!("join_top_rows");

/// A statement and one the standard path answers the same: DISTINCT, as
/// every row is distinct, leaves the order and the cut to it
const CASES: &[(&str, &str)] = &[
    (
        "SELECT t.id, u.x FROM t JOIN u ON u.id = t.a ORDER BY u.x DESC, t.id LIMIT 5",
        "SELECT DISTINCT t.id, u.x FROM t JOIN u ON u.id = t.a ORDER BY u.x DESC, t.id LIMIT 5",
    ),
    // Equal keys keep the joined rows' order
    (
        "SELECT t.id, u.x FROM t JOIN u ON u.id = t.a ORDER BY u.x LIMIT 7 OFFSET 3",
        "SELECT DISTINCT t.id, u.x FROM t JOIN u ON u.id = t.a ORDER BY u.x LIMIT 7 OFFSET 3",
    ),
    (
        "SELECT t.id, u.x + 0 AS y FROM t JOIN u ON u.id = t.a ORDER BY u.x + 0, t.id \
         LIMIT 4 OFFSET 2",
        "SELECT DISTINCT t.id, u.x + 0 AS y FROM t JOIN u ON u.id = t.a \
         ORDER BY u.x + 0, t.id LIMIT 4 OFFSET 2",
    ),
    (
        "SELECT t.id, u.x FROM t LEFT JOIN u ON u.id = t.a ORDER BY u.x NULLS FIRST, t.id \
         LIMIT 6",
        "SELECT DISTINCT t.id, u.x FROM t LEFT JOIN u ON u.id = t.a \
         ORDER BY u.x NULLS FIRST, t.id LIMIT 6",
    ),
    // The smaller side probes the larger one's key
    (
        "SELECT u.id, t.id, u.x FROM u JOIN t ON t.id = u.k ORDER BY u.x, u.id LIMIT 5",
        "SELECT DISTINCT u.id, t.id, u.x FROM u JOIN t ON t.id = u.k ORDER BY u.x, u.id \
         LIMIT 5",
    ),
    (
        "SELECT * FROM t JOIN u USING (id) ORDER BY u.x DESC, id LIMIT 4",
        "SELECT DISTINCT * FROM t JOIN u USING (id) ORDER BY u.x DESC, id LIMIT 4",
    ),
    (
        "SELECT t.id, t.b, u.x FROM t NATURAL JOIN u ORDER BY t.b, t.id DESC LIMIT 4",
        "SELECT DISTINCT t.id, t.b, u.x FROM t NATURAL JOIN u ORDER BY t.b, t.id DESC LIMIT 4",
    ),
    // A condition on the joined rows, with a block, asked before the keys
    (
        "SELECT t.id, u.x FROM t JOIN u ON u.id = t.a \
         WHERE t.b + u.x > (SELECT MIN(x) FROM u) ORDER BY u.x, t.id LIMIT 5",
        "SELECT DISTINCT t.id, u.x FROM t JOIN u ON u.id = t.a \
         WHERE t.b + u.x > (SELECT MIN(x) FROM u) ORDER BY u.x, t.id LIMIT 5",
    ),
    (
        "SELECT t.id, u.x FROM t JOIN u ON u.id = t.a AND t.b < u.x ORDER BY u.x, t.id LIMIT 5",
        "SELECT DISTINCT t.id, u.x FROM t JOIN u ON u.id = t.a AND t.b < u.x \
         ORDER BY u.x, t.id LIMIT 5",
    ),
    (
        "SELECT t.id, u.x FROM t JOIN u ON u.id = t.a ORDER BY u.x, t.id LIMIT 0",
        "SELECT DISTINCT t.id, u.x FROM t JOIN u ON u.id = t.a ORDER BY u.x, t.id LIMIT 0",
    ),
    (
        "SELECT t.id, u.x FROM t JOIN u ON u.id = t.a ORDER BY u.x, t.id OFFSET 150",
        "SELECT DISTINCT t.id, u.x FROM t JOIN u ON u.id = t.a ORDER BY u.x, t.id OFFSET 150",
    ),
    // Fewer joined rows than the LIMIT
    (
        "SELECT t.id, u.x FROM t JOIN u ON u.id = t.a WHERE t.id < 12 ORDER BY u.x, t.id \
         LIMIT 50",
        "SELECT DISTINCT t.id, u.x FROM t JOIN u ON u.id = t.a WHERE t.id < 12 \
         ORDER BY u.x, t.id LIMIT 50",
    ),
    // A key's error in an early joined row, then in a late one: rows 4 and
    // 184 join the same row of u, which the join pairs in the order of t
    (
        "SELECT t.id, u.x FROM t JOIN u ON u.id = t.a \
         ORDER BY CAST(CASE WHEN t.id = 4 THEN 'early' ELSE '1' END AS INTEGER), t.id LIMIT 3",
        "SELECT DISTINCT t.id, u.x FROM t JOIN u ON u.id = t.a \
         ORDER BY CAST(CASE WHEN t.id = 4 THEN 'early' ELSE '1' END AS INTEGER), t.id LIMIT 3",
    ),
    (
        "SELECT t.id, u.x FROM t JOIN u ON u.id = t.a \
         ORDER BY CAST(CASE WHEN t.id = 184 THEN 'late' ELSE '1' END AS INTEGER), t.id LIMIT 3",
        "SELECT DISTINCT t.id, u.x FROM t JOIN u ON u.id = t.a \
         ORDER BY CAST(CASE WHEN t.id = 184 THEN 'late' ELSE '1' END AS INTEGER), t.id LIMIT 3",
    ),
    // A SELECT item failing in an early row comes before a key failing in a
    // later one, as the rows are projected one by one
    (
        "SELECT t.id, CAST(CASE WHEN t.id = 4 THEN 'item' ELSE '1' END AS INTEGER) AS q \
         FROM t JOIN u ON u.id = t.a \
         ORDER BY CAST(CASE WHEN t.id = 184 THEN 'late' ELSE '1' END AS INTEGER), t.id LIMIT 3",
        "SELECT DISTINCT t.id, CAST(CASE WHEN t.id = 4 THEN 'item' ELSE '1' END AS INTEGER) \
         AS q FROM t JOIN u ON u.id = t.a \
         ORDER BY CAST(CASE WHEN t.id = 184 THEN 'late' ELSE '1' END AS INTEGER), t.id LIMIT 3",
    ),
    // So does a condition on the joined rows failing in a later row, as every
    // row's conditions run before the keys
    (
        "SELECT t.id, u.x FROM t JOIN u ON u.id = t.a \
         WHERE CAST(CASE WHEN t.id = 184 THEN 'where' ELSE '1' END AS INTEGER) + u.x > 0 \
         ORDER BY CAST(CASE WHEN t.id = 4 THEN 'early' ELSE '1' END AS INTEGER), t.id LIMIT 3",
        "SELECT DISTINCT t.id, u.x FROM t JOIN u ON u.id = t.a \
         WHERE CAST(CASE WHEN t.id = 184 THEN 'where' ELSE '1' END AS INTEGER) + u.x > 0 \
         ORDER BY CAST(CASE WHEN t.id = 4 THEN 'early' ELSE '1' END AS INTEGER), t.id LIMIT 3",
    ),
    (
        "SELECT t.id, u.x FROM t JOIN u ON u.id = t.a \
         AND CAST(CASE WHEN t.id = 184 THEN 'on' ELSE '1' END AS INTEGER) + u.x > 0 \
         ORDER BY CAST(CASE WHEN t.id = 4 THEN 'early' ELSE '1' END AS INTEGER), t.id LIMIT 3",
        "SELECT DISTINCT t.id, u.x FROM t JOIN u ON u.id = t.a \
         AND CAST(CASE WHEN t.id = 184 THEN 'on' ELSE '1' END AS INTEGER) + u.x > 0 \
         ORDER BY CAST(CASE WHEN t.id = 4 THEN 'early' ELSE '1' END AS INTEGER), t.id LIMIT 3",
    ),
    // Only the rows kept are projected: an item failing in a row let go
    // raises nothing, one failing in a row kept raises its error
    (
        "SELECT t.id, CAST(CASE WHEN t.id = 4 THEN 'item' ELSE '1' END AS INTEGER) AS q \
         FROM t JOIN u ON u.id = t.a ORDER BY u.x DESC, t.id LIMIT 3",
        "SELECT id, CAST(CASE WHEN id = 4 THEN 'item' ELSE '1' END AS INTEGER) AS q \
         FROM (SELECT DISTINCT t.id, u.x FROM t JOIN u ON u.id = t.a \
         ORDER BY u.x DESC, t.id LIMIT 3) s ORDER BY x DESC, id",
    ),
    (
        "SELECT t.id, CAST(CASE WHEN t.id = 4 THEN 'item' ELSE '1' END AS INTEGER) AS q \
         FROM t JOIN u ON u.id = t.a ORDER BY t.id LIMIT 5",
        "SELECT id, CAST(CASE WHEN id = 4 THEN 'item' ELSE '1' END AS INTEGER) AS q \
         FROM (SELECT DISTINCT t.id FROM t JOIN u ON u.id = t.a ORDER BY t.id LIMIT 5) s \
         ORDER BY id",
    ),
];

fn setup(db: &Database) {
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER, b INTEGER)",
        "INSERT INTO t SELECT value, CASE WHEN value % 13 = 0 THEN NULL \
         ELSE value % 60 + 1 END, value % 7 FROM generate_series(1, 200)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY, k INTEGER, x INTEGER, b INTEGER)",
        "INSERT INTO u SELECT value, value * 3, (value * 13) % 17, value % 7 \
         FROM generate_series(1, 50)",
    ] {
        db.execute(sql, ()).unwrap();
    }
}

/// The column names, then each row's values with their types, or the error
fn run(db: &Database, sql: &str, limit: Option<i64>) -> Result<Vec<String>, String> {
    let rows = match limit {
        Some(limit) => db.prepare(sql).and_then(|p| p.query((limit,))),
        None => db.query(sql, ()),
    }
    .map_err(|e| e.to_string())?;
    let mut out = vec![rows.columns().join(", ")];
    for row in rows {
        let row = row.map_err(|e| e.to_string())?;
        out.push(format!(
            "{:?}",
            (0..row.len()).map(|i| row.get_value(i)).collect::<Vec<_>>()
        ));
    }
    Ok(out)
}

#[test]
fn a_join_keeping_its_top_rows_answers_as_the_whole_sort() {
    let memory = Database::open("memory://join_top_rows").unwrap();
    setup(&memory);
    // The inner rows both sealed and hot
    let dir = tempfile::tempdir().unwrap();
    let sealed = Database::open(&format!(
        "file://{}?checkpoint_on_close=off",
        dir.path().display()
    ))
    .unwrap();
    setup(&sealed);
    sealed.execute("PRAGMA CHECKPOINT", ()).unwrap();
    for sql in [
        "UPDATE u SET x = x + 5 WHERE id % 4 = 0",
        "DELETE FROM u WHERE id % 9 = 0",
        "INSERT INTO u SELECT value, value * 3, value % 17, value % 7 \
         FROM generate_series(51, 61)",
    ] {
        sealed.execute(sql, ()).unwrap();
    }

    let mut wrong = Vec::new();
    for (ctx, db) in [("memory", &memory), ("sealed", &sealed)] {
        for (sql, reference) in CASES {
            let key = format!("{ctx}: {sql}");
            let confirm = || run(db, reference, None);
            if let Some(error) =
                oracle::check_confirmed(&RECORDED, &key, &run(db, sql, None), confirm)
            {
                wrong.push(error);
            }
        }
        // A prepared statement run again with another LIMIT
        let sql = "SELECT t.id, u.x FROM t JOIN u ON u.id = t.a ORDER BY u.x DESC, t.id LIMIT $1";
        for limit in [3, 8] {
            let key = format!("{ctx}: {sql} [{limit}]");
            let reference = sql.replacen("SELECT", "SELECT DISTINCT", 1);
            let confirm = || run(db, &reference, Some(limit));
            let answer = run(db, sql, Some(limit));
            if let Some(error) = oracle::check_confirmed(&RECORDED, &key, &answer, confirm) {
                wrong.push(error);
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// A key failing beside a SELECT name no joined column answers, or after
/// the statement's deadline passed, raises the error the sort over every
/// row raises: the missing name, the cancellation
#[test]
fn a_failing_key_comes_after_a_missing_name_and_the_deadline() {
    let db = Database::open("memory://join_top_rows_errors").unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, s TEXT)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY, x INTEGER)",
        "INSERT INTO t VALUES (1, 'bad')",
        "INSERT INTO u VALUES (1, 5)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let missing = "SELECT t.missing FROM t JOIN u ON u.id = t.id ORDER BY CAST(t.s AS INTEGER)";
    let late = "SELECT t.id FROM t JOIN u ON u.id = t.id \
                ORDER BY SLEEP(0.3), CAST(t.s AS INTEGER)";
    db.execute("PRAGMA QUERY_TIMEOUT = 100", ()).unwrap();
    for (sql, error) in [
        (missing, "column 't.missing' not found"),
        (late, "query cancelled"),
    ] {
        for sql in [sql.to_string(), format!("{sql} LIMIT 1")] {
            assert_eq!(run(&db, &sql, None), Err(error.to_string()), "{sql}");
        }
    }
}
