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

use std::sync::atomic::{AtomicI64, Ordering};

use stoolap::core::Value;
use stoolap::functions::scalar::SleepFunction;
use stoolap::functions::{
    global_registry, AggregateFunction, FunctionDataType, FunctionInfo, FunctionSignature,
    FunctionType, ScalarFunction,
};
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

/// A database whose one joined row's `t.s` reads as no INTEGER
fn bad_row(dsn: &str) -> Database {
    let db = Database::open(dsn).unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, s TEXT)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY, x INTEGER)",
        "INSERT INTO t VALUES (1, 'bad')",
        "INSERT INTO u VALUES (1, 5)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    db
}

/// The answer of `sql`, and of it under `LIMIT 1`, the same
fn same_under_limit(db: &Database, sql: &str, answer: Result<Vec<String>, String>) {
    for sql in [sql.to_string(), format!("{sql} LIMIT 1")] {
        assert_eq!(run(db, &sql, None), answer, "{sql}");
    }
}

/// A key failing beside a name no joined column answers, in a SELECT item
/// or in a key that never reads it, raises the missing name, as the sort
/// over every row checks every name first
#[test]
fn a_failing_key_comes_after_a_missing_name() {
    let db = bad_row("memory://join_top_rows_missing_name");
    for sql in [
        "SELECT t.missing FROM t JOIN u ON u.id = t.id ORDER BY CAST(t.s AS INTEGER)",
        "SELECT t.id FROM t JOIN u ON u.id = t.id \
         ORDER BY t.missing IN (), CAST(t.s AS INTEGER)",
    ] {
        same_under_limit(&db, sql, Err("column 't.missing' not found".into()));
    }
}

/// A key failing after the statement's deadline passed raises the
/// cancellation, as the sort over every row checks the deadline after it
#[cfg(feature = "test-failpoints")]
#[test]
fn a_failing_key_comes_after_the_deadline() {
    use stoolap::executor::DeadlineSite;
    use stoolap::test_failpoints::{
        count_deadline_charges, deadline_charges, keep_deadlines, pass_deadline_after,
        FailpointGuard,
    };

    // The deadline failpoints are process-wide
    let _guard = FailpointGuard::new();
    let db = bad_row("memory://join_top_rows_deadline");
    db.execute("PRAGMA QUERY_TIMEOUT = 60000", ()).unwrap();
    let sql = "SELECT t.id FROM t JOIN u ON u.id = t.id ORDER BY CAST(t.s AS INTEGER)";
    for sql in [sql.to_string(), format!("{sql} LIMIT 1")] {
        // Every probe the statement makes passes; the deadline is found
        // passed after them
        count_deadline_charges(DeadlineSite::IndexProbe);
        let _ = run(&db, &sql, None);
        pass_deadline_after(DeadlineSite::IndexProbe, deadline_charges());
        let answer = run(&db, &sql, None);
        keep_deadlines();
        assert_eq!(answer, Err("query cancelled".into()), "{sql}");
    }
}

static DRAWS: AtomicI64 = AtomicI64::new(0);

/// TEXT that reads as no INTEGER at its first call of a statement, then as 7
#[derive(Default)]
struct FirstBad;

impl ScalarFunction for FirstBad {
    fn name(&self) -> &str {
        "JOIN_TOP_FIRST_BAD"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo {
            name: "JOIN_TOP_FIRST_BAD".into(),
            ..SleepFunction.info()
        }
    }

    fn evaluate(&self, _args: &[Value]) -> stoolap::core::Result<Value> {
        let text = match DRAWS.fetch_add(1, Ordering::Relaxed) {
            0 => "bad",
            _ => "7",
        };
        Ok(Value::text(text))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(Self)
    }
}

/// A failing key drawing per call is drawn again by the sort over every
/// row, which then gives its row
#[test]
fn a_key_drawing_per_call_is_drawn_again_after_its_error() {
    let _ = global_registry().register_scalar::<FirstBad>();
    let db = bad_row("memory://join_top_rows_per_call");
    let sql = "SELECT t.id FROM t JOIN u ON u.id = t.id \
               ORDER BY CAST(JOIN_TOP_FIRST_BAD() AS INTEGER)";
    for sql in [sql.to_string(), format!("{sql} LIMIT 1")] {
        DRAWS.store(0, Ordering::Relaxed);
        let answer = Ok(vec!["id".to_string(), "[Some(Integer(1))]".to_string()]);
        assert_eq!(run(&db, &sql, None), answer, "{sql}");
    }
    // The same over a joined side's merged columns
    let db = side_merges("memory://join_top_rows_per_call_merged");
    let sql = "SELECT b.k FROM a RIGHT JOIN b USING (k) JOIN c ON c.id = b.y \
               ORDER BY CAST(JOIN_TOP_FIRST_BAD() AS INTEGER), b.k";
    let all = ["k", "[Some(Integer(1))]", "[Some(Integer(2))]"].map(String::from);
    for (sql, rows) in [(sql.to_string(), 3), (format!("{sql} LIMIT 1"), 2)] {
        DRAWS.store(0, Ordering::Relaxed);
        assert_eq!(run(&db, &sql, None), Ok(all[..rows].to_vec()), "{sql}");
    }
}

/// Its argument, registered only after a statement ran without it
#[derive(Default)]
struct LateKey;

impl ScalarFunction for LateKey {
    fn name(&self) -> &str {
        "JOIN_TOP_LATE_KEY"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo {
            name: "JOIN_TOP_LATE_KEY".into(),
            ..SleepFunction.info()
        }
    }

    fn evaluate(&self, args: &[Value]) -> stoolap::core::Result<Value> {
        Ok(args[0].clone())
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(Self)
    }
}

/// A key over a joined side's merged columns naming a function not yet
/// registered is compiled again on the same statement's next run, which
/// finds the function and keeps only the top row, not the one its SELECT
/// item fails on
#[test]
fn a_key_naming_a_function_registered_later_is_compiled_again() {
    let db = side_merges("memory://join_top_rows_late_key");
    let stmt = db
        .prepare(
            "SELECT CAST(COALESCE(CAST(a.x AS TEXT), 'bad') AS INTEGER) AS v \
             FROM a RIGHT JOIN b USING (k) JOIN c ON c.id = b.y \
             ORDER BY JOIN_TOP_LATE_KEY(b.k) DESC LIMIT 1",
        )
        .unwrap();
    let run = || -> stoolap::core::Result<Vec<Value>> {
        stmt.query(())?.map(|row| row?.get::<Value>(0)).collect()
    };
    let missing = run().expect_err("the function is not registered yet");
    assert!(
        missing.to_string().contains("JOIN_TOP_LATE_KEY"),
        "{missing}"
    );
    global_registry().register_scalar::<LateKey>().unwrap();
    assert_eq!(run().unwrap(), vec![Value::Integer(0)]);

    // The same when the name first holds only an aggregate, which the key
    // cannot read where the rows are not grouped
    global_registry()
        .register_aggregate::<LatePairAggregate>()
        .unwrap();
    let stmt = db
        .prepare(
            "SELECT CAST(COALESCE(CAST(a.x AS TEXT), 'bad') AS INTEGER) AS v \
             FROM a RIGHT JOIN b USING (k) JOIN c ON c.id = b.y \
             ORDER BY JOIN_TOP_LATE_PAIR(b.k) DESC LIMIT 1",
        )
        .unwrap();
    let run = || -> stoolap::core::Result<Vec<Value>> {
        stmt.query(())?.map(|row| row?.get::<Value>(0)).collect()
    };
    let _ = run();
    global_registry().register_scalar::<LatePair>().unwrap();
    assert_eq!(run().unwrap(), vec![Value::Integer(0)]);
}

/// Its argument, registered under the name of an aggregate already there
#[derive(Default)]
struct LatePair;

impl ScalarFunction for LatePair {
    fn name(&self) -> &str {
        "JOIN_TOP_LATE_PAIR"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo {
            name: "JOIN_TOP_LATE_PAIR".into(),
            ..SleepFunction.info()
        }
    }

    fn evaluate(&self, args: &[Value]) -> stoolap::core::Result<Value> {
        Ok(args[0].clone())
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(Self)
    }
}

/// An aggregate answering NULL, under the name `LatePair` takes later
#[derive(Default)]
struct LatePairAggregate;

impl AggregateFunction for LatePairAggregate {
    fn name(&self) -> &str {
        "JOIN_TOP_LATE_PAIR"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "JOIN_TOP_LATE_PAIR",
            FunctionType::Aggregate,
            "answers NULL",
            FunctionSignature::new(FunctionDataType::Any, vec![FunctionDataType::Any], 1, 1),
        )
    }

    fn accumulate(&mut self, _value: &Value) {}

    fn result(&self) -> stoolap::core::Result<Value> {
        Ok(Value::Null(stoolap::core::DataType::Integer))
    }

    fn reset(&mut self) {}

    fn clone_box(&self) -> Box<dyn AggregateFunction> {
        Box::new(Self)
    }
}

/// Tables `a`, `b`, `c` and `d` where `a RIGHT JOIN b USING (k)` has a row
/// with no `a` row (b.k = 1), and a RIGHT JOIN of `d` after it one with no
/// `b` row (d.k = 3); `c` joins every row
fn side_merges(dsn: &str) -> Database {
    let db = Database::open(dsn).unwrap();
    for sql in [
        "CREATE TABLE a (k INTEGER PRIMARY KEY, x INTEGER)",
        "CREATE TABLE b (k INTEGER PRIMARY KEY, y INTEGER)",
        "CREATE TABLE c (id INTEGER PRIMARY KEY, z INTEGER)",
        "CREATE TABLE d (k INTEGER PRIMARY KEY, link_id INTEGER)",
        "INSERT INTO a VALUES (2, 0)",
        "INSERT INTO b VALUES (1, 1), (2, 1)",
        "INSERT INTO c VALUES (1, 7)",
        "INSERT INTO d VALUES (2, 1), (3, 1)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    db
}

/// A key naming bare the merged column of a joined side's RIGHT or FULL
/// JOIN USING reads the merged value, not the left side's NULL, and one
/// naming a table's column reads that table's: the rows are in that order,
/// a key failing only on the left side's NULL fails neither the whole sort
/// nor the top rows, and a SELECT item failing only on a row the top rows
/// leave out does not fail them
#[test]
fn a_key_names_a_joined_sides_merged_column() {
    let db = side_merges("memory://join_top_rows_side_merge");
    let row = |k: i64| format!("[Some(Integer({k}))]");
    let mut cases = Vec::new();
    for join in ["RIGHT", "FULL"] {
        let from = format!("FROM a {join} JOIN b USING (k) JOIN c ON c.id = b.y");
        let ordered = format!("SELECT b.k {from} ORDER BY k + 0 DESC NULLS FIRST");
        let failing = format!(
            "SELECT b.k {from} ORDER BY CAST(COALESCE(CAST(k AS TEXT), 'bad') AS INTEGER) DESC"
        );
        cases.extend([
            (ordered.clone(), vec![row(2), row(1)]),
            (ordered + " LIMIT 1", vec![row(2)]),
            (failing.clone(), vec![row(2), row(1)]),
            (failing + " LIMIT 1", vec![row(2)]),
        ]);
    }
    // b.k is NULL where d.k = 3; the bare k after both joins is d.k
    let chained = "SELECT d.k FROM a RIGHT JOIN b USING (k) RIGHT JOIN d USING (k) \
                   JOIN c ON c.id = d.link_id ORDER BY";
    for (key, rows) in [
        ("b.k NULLS FIRST", vec![row(3), row(2)]),
        ("k + 0 DESC", vec![row(3), row(2)]),
    ] {
        let sql = format!("{chained} {key}");
        cases.extend([
            (sql.clone(), rows.clone()),
            (sql + " LIMIT 1", rows[..1].to_vec()),
        ]);
    }
    for (sql, rows) in cases {
        let answer = Ok([vec!["k".to_string()], rows].concat());
        assert_eq!(run(&db, &sql, None), answer, "{sql}");
    }
    // The row b.k = 1 reads a.x NULL, which the item fails on
    let sql = "SELECT CAST(COALESCE(CAST(a.x AS TEXT), 'bad') AS INTEGER) AS v \
               FROM a RIGHT JOIN b USING (k) JOIN c ON c.id = b.y \
               ORDER BY a.x NULLS LAST LIMIT 1";
    let answer = Ok(vec!["v".to_string(), "[Some(Integer(0))]".to_string()]);
    assert_eq!(run(&db, sql, None), answer, "{sql}");
    // A LEFT JOIN's merged k is b.k beside the derived table's own k,
    // named or not: row b.k = 1 has no match there
    for source in ["(SELECT 2 AS k)", "(SELECT 2 AS k) AS q"] {
        let sql = format!(
            "SELECT b.k FROM b LEFT JOIN {source} USING (k) JOIN c ON c.id = b.y \
             ORDER BY k + 0 DESC NULLS FIRST"
        );
        for (sql, rows) in [
            (sql.clone(), vec![row(2), row(1)]),
            (sql + " LIMIT 1", vec![row(2)]),
        ] {
            let answer = Ok([vec!["k".to_string()], rows].concat());
            assert_eq!(run(&db, &sql, None), answer, "{sql}");
        }
    }
    // b.k reads b's column beside a later source's own k, named or not
    for source in ["(SELECT 0 AS k)", "(SELECT 0 AS k) AS q"] {
        let sql = format!(
            "SELECT a.x FROM a RIGHT JOIN b USING (k) CROSS JOIN {source} \
             JOIN c ON c.id = b.y ORDER BY b.k DESC, a.x NULLS FIRST LIMIT 1"
        );
        let answer = Ok(vec!["x".to_string(), "[Some(Integer(0))]".to_string()]);
        assert_eq!(run(&db, &sql, None), answer, "{sql}");
    }
    // c has no k, nor n beside a later source's n: the missing name comes
    // before a key's error
    for sql in [
        "SELECT c.k FROM a RIGHT JOIN b USING (k) JOIN c ON c.id = b.y \
         ORDER BY CAST(COALESCE(CAST(a.x AS TEXT), 'bad') AS INTEGER)",
        "SELECT c.n FROM a RIGHT JOIN b USING (k) CROSS JOIN (SELECT 0 AS n) \
         JOIN c ON c.id = b.y ORDER BY CAST(CASE WHEN k = 1 THEN 'bad' ELSE '0' END AS INTEGER)",
    ] {
        let missing = sql.split_whitespace().nth(1).unwrap_or_default();
        same_under_limit(&db, sql, Err(format!("column '{missing}' not found")));
    }
    // An alias a key reads only where the compiler folds it away keeps the
    // top rows, so the item failing on the row they leave out does not run
    for key in ["winner IN ()", "FALSE"] {
        let sql = format!(
            "SELECT b.k AS winner, CAST(COALESCE(CAST(a.x AS TEXT), 'bad') AS INTEGER) AS v \
             FROM a RIGHT JOIN b USING (k) JOIN c ON c.id = b.y \
             ORDER BY {key}, b.k DESC LIMIT 1"
        );
        let answer = Ok(["winner, v", "[Some(Integer(2)), Some(Integer(0))]"].map(String::from));
        assert_eq!(run(&db, &sql, None), answer.map(Vec::from), "{sql}");
    }
}

/// Keys over a side's merge that do not compile, as one reading a SELECT
/// alias, are found so once: the prepared statement run again compiles
/// nothing, whatever its LIMIT
#[cfg(feature = "test-failpoints")]
#[test]
fn keys_over_a_sides_merge_that_do_not_compile_are_not_compiled_again() {
    use stoolap::test_failpoints::{one_shot_compiles, program_compiles};

    let db = side_merges("memory://join_top_rows_side_merge_alias");
    let from = "SELECT b.k AS winner FROM a RIGHT JOIN b USING (k) JOIN c ON c.id = b.y";
    let rows = ["winner", "[Some(Integer(2))]", "[Some(Integer(1))]"].map(String::from);
    // A key reading a SELECT alias, and one holding a scalar subquery
    for keys in [
        "b.k DESC, winner + 1",
        "winner IN (), b.k + (SELECT 0) DESC",
    ] {
        let sql = format!("{from} ORDER BY {keys} LIMIT $1");
        for (limit, again) in [(1, false), (2, true), (1, true)] {
            let before = (program_compiles(), one_shot_compiles());
            let answer = run(&db, &sql, Some(limit));
            let compiled = (program_compiles() - before.0) - (one_shot_compiles() - before.1);
            assert_eq!(
                answer,
                Ok(rows[..=limit as usize].to_vec()),
                "{sql} {limit}"
            );
            if again {
                assert_eq!(compiled, 0, "{sql} LIMIT {limit} run again");
            }
        }
    }
}
