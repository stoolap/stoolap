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

//! A join with a side that is not a table, a CTE, a view, a derived table,
//! a VALUES list or a table function, runs its subqueries as the plan's
//! blocks and answers as the same join over a table holding the side's rows

#![cfg(feature = "test-failpoints")]

use crate::oracle;

use std::sync::{Mutex, MutexGuard};

use stoolap::test_failpoints::{general_path_hits, GeneralPath};
use stoolap::Database;

// The counters are process-wide
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

const MECHANISMS: [GeneralPath; 3] = [
    GeneralPath::PushdownConstant,
    GeneralPath::ProjectionEvaluator,
    GeneralPath::OrderByEvaluator,
];

fn hits() -> Vec<usize> {
    MECHANISMS
        .iter()
        .map(|path| general_path_hits(*path))
        .collect()
}

/// The answer of `sql` and the general path mechanisms it ran
fn run(db: &Database, sql: &str) -> (Result<Vec<String>, String>, Vec<GeneralPath>) {
    let before = hits();
    let got = answer(db, sql);
    let ran = MECHANISMS
        .iter()
        .zip(before.iter().zip(hits()))
        .filter(|(_, (before, now))| now > *before)
        .map(|(path, _)| *path)
        .collect();
    (got, ran)
}

/// t joins the side, w is what the subqueries read; the side's rows are
/// u's ids, 1 to 3
const SETUP: &[&str] = &[
    "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER, b INTEGER)",
    "INSERT INTO t VALUES (1, 1, 10), (2, 2, 20), (3, 4, 30), (4, NULL, 40), (5, 3, 50), (6, 1, 60)",
    "CREATE TABLE u (id INTEGER PRIMARY KEY, x INTEGER)",
    "INSERT INTO u VALUES (1, 7), (2, 8), (3, 9)",
    "CREATE TABLE w (id INTEGER PRIMARY KEY, x INTEGER, y INTEGER)",
    "INSERT INTO w VALUES (1, 1, 1), (2, 2, 6), (3, 3, 5), (4, 1, 2), (5, 2, 2)",
    "CREATE VIEW uv AS SELECT id FROM u",
];

fn hot(name: &str) -> Database {
    let db = Database::open(&format!("memory://join_source_sides_{name}")).unwrap();
    for sql in SETUP {
        db.execute(sql, ()).unwrap();
    }
    db
}

fn sealed(dir: &tempfile::TempDir) -> Database {
    let path = dir.path().join("db");
    let db = Database::open(&format!("file://{}?checkpoint_interval=0", path.display())).unwrap();
    for sql in SETUP {
        db.execute(sql, ()).unwrap();
    }
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db
}

/// Each side as `{with}` and `{s}` write it, the side named s
const SIDES: &[(&str, &str, &str)] = &[
    ("cte", "WITH s AS (SELECT id FROM u) ", "s"),
    ("cte not inlined", "WITH s (id) AS (SELECT id FROM u) ", "s"),
    (
        "derived over every column",
        "",
        "(SELECT id, x FROM u) AS s",
    ),
    ("view", "", "uv AS s"),
    ("derived", "", "(SELECT id FROM u) AS s"),
    ("values", "", "(VALUES (1), (2), (3)) AS s (id)"),
    ("table function", "", "generate_series(1, 3) AS s (id)"),
];

/// Each statement over t and the side s
const SHAPES: &[&str] = &[
    "SELECT t.id, s.id FROM t JOIN {s} ON s.id = t.a WHERE t.b > (SELECT MIN(y) * 10 FROM w)",
    "SELECT t.id, s.id FROM t JOIN {s} ON s.id = t.a \
     WHERE EXISTS (SELECT 1 FROM w WHERE w.x = s.id AND w.y = t.id)",
    "SELECT t.id, s.id FROM t JOIN {s} ON s.id = t.a WHERE s.id IN (SELECT x FROM w WHERE y > 4)",
    "SELECT t.id, s.id FROM t JOIN {s} ON s.id = t.a \
     WHERE s.id < (SELECT MAX(w.x) FROM w WHERE w.y = s.id)",
    "SELECT t.id, s.id FROM t LEFT JOIN {s} ON s.id = t.a \
     WHERE s.id IS NULL OR s.id IN (SELECT x FROM w WHERE y = 2)",
    "SELECT t.id, s.id FROM t LEFT JOIN {s} ON s.id = t.a AND s.id < (SELECT MAX(x) FROM w)",
    "SELECT t.id, (SELECT COUNT(*) FROM w WHERE w.x = s.id) FROM t JOIN {s} ON s.id = t.a",
    "SELECT s.id, t.id FROM {s} JOIN t ON t.a = s.id WHERE NOT EXISTS (SELECT 1 FROM w WHERE w.y = t.id)",
    "SELECT s.id, t.id FROM {s} LEFT JOIN t ON t.a = s.id AND t.b > 10 \
     WHERE t.id IS NULL OR t.id IN (SELECT y FROM w)",
    "SELECT s.id, t.id FROM {s} JOIN t ON t.a = s.id \
     WHERE s.id + t.id > ALL (SELECT y FROM w WHERE w.x = s.id)",
];

/// The rows of `sql` as sorted text, or the error
fn answer(db: &Database, sql: &str) -> Result<Vec<String>, String> {
    let rows = db.query(sql, ()).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for row in rows {
        let row = row.map_err(|e| e.to_string())?;
        out.push(
            (0..row.len())
                .map(|i| match row.get::<Option<String>>(i) {
                    Ok(value) => value.unwrap_or_else(|| "NULL".into()),
                    Err(e) => format!("<{e}>"),
                })
                .collect::<Vec<_>>()
                .join("|"),
        );
    }
    out.sort();
    Ok(out)
}

fn prepared_line(db: &Database, sql: &str) -> String {
    db.query(&format!("EXPLAIN {sql}"), ())
        .unwrap()
        .map(|row| row.unwrap().get::<String>(0).unwrap())
        .find(|line| line.trim_start().starts_with("Prepared:"))
        .map(|line| line.trim().to_string())
        .unwrap_or_default()
}

#[test]
fn a_join_over_a_side_that_is_not_a_table_runs_its_blocks() {
    let _guard = serial();
    let dir = tempfile::tempdir().unwrap();
    let mut wrong = Vec::new();
    for (context, db) in [("hot", hot("matrix")), ("sealed", sealed(&dir))] {
        for &(kind, with, side) in SIDES {
            for shape in SHAPES {
                let sql = format!("{with}{}", shape.replace("{s}", side));
                let (want, table_ran) = run(&db, &shape.replace("{s}", "u AS s"));
                let (got, ran) = run(&db, &sql);
                if got != want {
                    wrong.push(format!(
                        "{context} {kind}: {sql}: gave {got:?}, a table side {want:?}"
                    ));
                }
                if !table_ran.is_empty() {
                    wrong.push(format!(
                        "{context}: {shape} over a table: ran {table_ran:?}"
                    ));
                }
                if !ran.is_empty() {
                    wrong.push(format!("{context} {kind}: {sql}: ran {ran:?}"));
                }
                let line = prepared_line(&db, &sql);
                if line != "Prepared: yes" {
                    wrong.push(format!("{context} {kind}: {sql}: EXPLAIN {line}"));
                }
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

#[test]
fn a_join_whose_limit_is_cut_into_a_cte_it_keeps_runs_as_explain_says() {
    let _guard = serial();
    let db = hot("limit_cut");
    let shape = "SELECT c.a, (SELECT MAX(x) FROM w) FROM c LEFT JOIN u ON u.id = c.a \
                 ORDER BY c.a LIMIT 2";
    for (with, line, old) in [
        (
            "WITH c AS (SELECT a, COUNT(*) AS n FROM t GROUP BY a) ",
            "Prepared: yes",
            false,
        ),
        (
            "WITH c (a, n) AS (SELECT a, COUNT(*) FROM t GROUP BY a) ",
            "Prepared: yes",
            false,
        ),
    ] {
        let sql = format!("{with}{shape}");
        let (got, ran) = run(&db, &sql);
        assert_eq!(got.map(|rows| rows.len()), Ok(2), "{sql}");
        assert_eq!(prepared_line(&db, &sql), line, "{sql}");
        assert_eq!(!ran.is_empty(), old, "{sql}: ran {ran:?}");
    }
}

const RECORDED_UNNAMED: oracle::Answers = answers!("join_source_sides_unnamed");
const RECORDED_CTE_OVER_JOIN: oracle::Answers = answers!("join_source_sides_cte_over_join");

/// The row count and the most RANDOM() draws the general path made for
/// each side and shape, in the order the test reads them
const DRAWS: [[(usize, usize); 6]; 4] = [
    [(1, 1), (15, 17), (1, 5000), (1, 5000), (1, 5000), (1, 5000)],
    [(1, 1), (15, 17), (1, 2), (1, 1), (1, 5000), (1, 3)],
    [(1, 1), (15, 17), (1, 5000), (1, 5000), (1, 5000), (1, 5000)],
    [
        (1, 5000),
        (15, 5000),
        (1, 5000),
        (1, 5000),
        (1, 5000),
        (1, 5000),
    ],
];

/// The row count and the most rows the general path generated for each
/// table function shape
const GENERATED: [(usize, usize); 6] = [
    (1, 100000),
    (1, 100000),
    (1, 1),
    (1, 3),
    (1, 100000),
    (1, 9),
];

#[test]
fn a_side_without_a_name_runs_prepared() {
    let _guard = serial();
    let db = hot("unnamed");
    for side in ["(VALUES (1), (2))", "(SELECT id FROM u)"] {
        for shape in [
            "SELECT t.id FROM t JOIN {s} ON t.id = (SELECT MIN(y) FROM w)",
            "SELECT t.id FROM t JOIN {s} ON TRUE WHERE t.id = (SELECT MIN(y) FROM w)",
            "SELECT t.id, (SELECT MAX(y) FROM w) FROM t JOIN {s} ON TRUE",
        ] {
            let sql = shape.replace("{s}", side);
            assert_eq!(
                oracle::check_answer(&RECORDED_UNNAMED, &sql, &answer(&db, &sql)),
                None
            );
            assert_eq!(prepared_line(&db, &sql), "Prepared: yes", "{sql}");
        }
    }
    // A block reads a column of the side that has no name by its own name
    let sql = "SELECT t.id, (SELECT COUNT(*) FROM w WHERE w.y = column1) FROM t \
               JOIN (VALUES (1), (2)) ON TRUE WHERE t.id > (SELECT MIN(y) FROM w) ORDER BY 1, 2";
    assert!(answer(&db, sql).is_ok(), "{sql}: {:?}", answer(&db, sql));
    assert_eq!(prepared_line(&db, sql), "Prepared: yes", "{sql}");
}

#[test]
fn a_natural_or_using_join_of_sides_without_a_name_merges_each_side_s_column() {
    let _guard = serial();
    let dir = tempfile::tempdir().unwrap();
    let dbs = [("hot", hot("unnamed_using")), ("sealed", sealed(&dir))];
    let sql =
        "SELECT column1, (SELECT 1) FROM (VALUES (1), (2)) JOIN (VALUES (2), (3)) USING (column1)";
    assert_eq!(answer(&dbs[0].1, sql), Ok(vec!["2|1".to_string()]), "{sql}");
    const PAIR: &str = "(VALUES (1), (2)){l} {join} (VALUES (2), (3)){r}";
    for (shape, join) in [
        (
            "SELECT column1, (SELECT 1) FROM {pair} USING (column1)",
            "JOIN",
        ),
        ("SELECT column1, (SELECT 1) FROM {pair}", "NATURAL JOIN"),
        ("SELECT column1 FROM {pair} USING (column1)", "JOIN"),
        ("SELECT column1 FROM {pair}", "NATURAL JOIN"),
        (
            "SELECT column1, (SELECT 1) FROM {pair} USING (column1)",
            "LEFT JOIN",
        ),
        (
            "SELECT column1, (SELECT 1) FROM {pair}",
            "NATURAL LEFT JOIN",
        ),
        (
            "SELECT *, (SELECT 1) FROM {pair} USING (column1)",
            "LEFT JOIN",
        ),
        (
            "SELECT * FROM {pair} USING (column1) WHERE (SELECT 1) = 1",
            "JOIN",
        ),
        (
            "SELECT column1 FROM {pair} USING (column1) ORDER BY (SELECT 1), column1",
            "LEFT JOIN",
        ),
        (
            "SELECT (SELECT 1), column1 FROM {pair} USING (column1) WHERE column1 = 1",
            "LEFT JOIN",
        ),
        (
            "SELECT column1, (SELECT column1) FROM {pair} USING (column1)",
            "LEFT JOIN",
        ),
        (
            "SELECT column1, column2, (SELECT 1) FROM (VALUES (1, 5), (2, 6)){l} \
             {join} (VALUES (2, 6), (3, 7)){r} USING (column1, column2)",
            "JOIN",
        ),
        (
            "SELECT k, (SELECT 1) FROM (SELECT a AS k FROM t){l} \
             {join} (SELECT x - 6 AS k FROM u){r} USING (k)",
            "LEFT JOIN",
        ),
        (
            "SELECT k, (SELECT 1) FROM (SELECT a AS k FROM t){l} \
             {join} (SELECT x - 6 AS k FROM u){r}",
            "NATURAL JOIN",
        ),
    ] {
        let shape = shape.replace("{pair}", PAIR).replace("{join}", join);
        let spelled = |l: &str, r: &str| shape.replace("{l}", l).replace("{r}", r);
        let named = spelled(" AS x", " AS y");
        for (l, r) in [("", ""), (" AS x", ""), ("", " AS y")] {
            let sql = spelled(l, r);
            for (mode, db) in &dbs {
                assert_eq!(answer(db, &sql), answer(db, &named), "{mode}: {sql}");
            }
        }
    }
    for sql in [
        "SELECT t.a FROM t JOIN (SELECT 1 AS id, 2 AS id) USING (id)",
        "SELECT t.a, (SELECT 1) FROM t JOIN (SELECT 1 AS id, 2 AS id) USING (id)",
        "SELECT t.a, (SELECT 1) FROM (SELECT 1 AS id, 2 AS id) JOIN t USING (id)",
    ] {
        for (mode, db) in &dbs {
            assert_eq!(
                answer(db, sql),
                Err("invalid argument: column reference 'id' is ambiguous".to_string()),
                "{mode}: {sql}"
            );
        }
    }
}

#[test]
fn a_side_read_as_rows_reads_no_more_of_it_than_the_general_path() {
    use stoolap::test_failpoints::{random_draws, tvf_rows};
    let _guard = serial();
    let db = Database::open("memory://join_source_sides_read_once").unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER, b INTEGER)",
        "INSERT INTO t SELECT g.value, g.value % 7, g.value FROM generate_series(1, 20) g",
        "CREATE TABLE u (id INTEGER PRIMARY KEY, x INTEGER)",
        "INSERT INTO u SELECT g.value, g.value % 1000 FROM generate_series(1, 5000) g",
        "CREATE TABLE w (id INTEGER PRIMARY KEY, x INTEGER)",
        "INSERT INTO w VALUES (1, 1), (2, 2)",
        "CREATE VIEW ru AS SELECT id, x, RANDOM() AS r FROM u",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let count = |sql: &str| answer(&db, sql).map(|rows| rows.len());
    let draws = |sql: &str| {
        let before = random_draws();
        (count(sql), random_draws() - before)
    };
    let mut wrong = Vec::new();
    for ((with, side), bounds) in [
        ("", "(SELECT id, x, RANDOM() AS r FROM u) AS s"),
        ("", "ru AS s"),
        ("WITH s AS (SELECT id, x, RANDOM() AS r FROM u) ", "s"),
        ("WITH s (id, x, r) AS (SELECT id, x, RANDOM() FROM u) ", "s"),
    ]
    .into_iter()
    .zip(DRAWS)
    {
        for (shape, bound) in [
            "SELECT s.id, (SELECT 1) FROM {s} JOIN t ON t.a = s.id LIMIT 1",
            "SELECT s.id, t.id FROM {s} JOIN t ON t.id = s.x \
             WHERE t.b > (SELECT MIN(x) FROM w) LIMIT 15",
            "SELECT s.id, t.id FROM {s} JOIN t ON t.id = s.x \
             WHERE s.id IN (SELECT x FROM w) LIMIT 1",
            "SELECT s.id FROM {s} JOIN t ON t.a = s.id \
             WHERE s.id > 0 OR s.id = (SELECT MIN(x) FROM w) LIMIT 1",
            "SELECT s.id FROM {s} JOIN t ON t.a = s.id \
             WHERE EXISTS (SELECT 1 FROM w WHERE w.x = s.id) LIMIT 1",
            "SELECT s.id, (SELECT 1) FROM {s} JOIN t ON t.a = s.id WHERE s.id = 3 LIMIT 1",
        ]
        .into_iter()
        .zip(bounds)
        {
            let sql = format!("{with}{}", shape.replace("{s}", side));
            let got = draws(&sql);
            if got.0 != Ok(bound.0) || got.1 > bound.1 {
                wrong.push(format!(
                    "{sql}: rows and draws {got:?}, the general path {bound:?}"
                ));
            }
        }
    }
    let generated = |sql: &str| {
        let before = tvf_rows();
        (count(sql), tvf_rows() - before)
    };
    for (series, bound) in [
        "SELECT s.id, (SELECT 1) FROM generate_series(1, 100000) AS s (id) \
         JOIN t ON t.a = s.id LIMIT 1",
        "SELECT s.id, t.id FROM generate_series(1, 100000) AS s (id) JOIN t ON t.a = s.id \
         WHERE s.id IN (SELECT x FROM w) LIMIT 1",
        "SELECT s.id, (SELECT 1) FROM generate_series(1, 1000000) AS s (id) \
         JOIN t ON t.a = s.id WHERE s.id = 1 LIMIT 1",
        "SELECT s.id, (SELECT 1) FROM generate_series(1, 1000000) AS s (id) \
         JOIN t ON t.a = s.id WHERE s.id BETWEEN 2 AND 4 LIMIT 1",
        "SELECT s.id FROM generate_series(1, 100000) AS s (id) JOIN t ON t.a = s.id \
         WHERE s.id > 0 OR s.id = (SELECT MIN(x) FROM w) LIMIT 1",
        "SELECT s.id FROM generate_series(1, 100000) AS s (id) JOIN t ON t.a = s.id \
         WHERE s.id < 10 AND EXISTS (SELECT 1 FROM w WHERE w.x = s.id) LIMIT 1",
    ]
    .into_iter()
    .zip(GENERATED)
    {
        let got = generated(series);
        if got.0 != Ok(bound.0) || got.1 > bound.1 {
            wrong.push(format!(
                "{series}: rows and generated {got:?}, the general path {bound:?}"
            ));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_cte_over_a_join_keeps_its_plan_unless_its_names_wait_for_its_run() {
    let _guard = serial();
    let db = hot("cte_over_join");
    for (with, join, line) in [
        (
            "WITH c AS (SELECT u.id FROM u JOIN w ON w.id = u.id) ",
            "SELECT a.id FROM c a JOIN c b ON a.id = b.id \
             WHERE EXISTS (SELECT 1 FROM t WHERE t.id = a.id)",
            "Prepared: yes",
        ),
        (
            "WITH c AS (SELECT * FROM u JOIN w ON w.id = u.id) ",
            "SELECT t2.id FROM t AS t2 JOIN c ON TRUE \
             WHERE EXISTS (SELECT 1 FROM t WHERE t.id = t2.id)",
            "Prepared: yes",
        ),
    ] {
        let sql = &format!("{with}{join}");
        let (got, ran) = run(&db, sql);
        assert_eq!(
            oracle::check_answer(&RECORDED_CTE_OVER_JOIN, sql, &got),
            None
        );
        assert_eq!(prepared_line(&db, sql), line, "{sql}");
        assert_eq!(
            !ran.is_empty(),
            line != "Prepared: yes",
            "{sql}: the CTE path runs the join without its plan: {ran:?}"
        );
    }
}

mod drops_before_the_join {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use stoolap::core::{Result, Value};
    use stoolap::functions::registry::global_registry;
    use stoolap::functions::{
        FunctionDataType, FunctionInfo, FunctionSignature, FunctionType, ScalarFunction,
    };
    use stoolap::Database;

    static CALLS: AtomicUsize = AtomicUsize::new(0);

    /// Returns its argument and counts its calls
    #[derive(Default)]
    struct SideCalls;

    impl ScalarFunction for SideCalls {
        fn name(&self) -> &str {
            "SIDE_CALLS"
        }
        fn info(&self) -> FunctionInfo {
            FunctionInfo::new(
                "SIDE_CALLS",
                FunctionType::Scalar,
                "test counter",
                FunctionSignature::new(
                    FunctionDataType::Integer,
                    vec![FunctionDataType::Any],
                    1,
                    1,
                ),
            )
        }
        fn evaluate(&self, args: &[Value]) -> Result<Value> {
            CALLS.fetch_add(1, Ordering::Relaxed);
            Ok(args[0].clone())
        }
        fn clone_box(&self) -> Box<dyn ScalarFunction> {
            Box::new(SideCalls)
        }
    }

    #[test]
    fn a_side_s_condition_on_values_read_once_drops_its_rows_before_the_join() {
        let _guard = super::serial();
        global_registry().register_scalar::<SideCalls>().unwrap();
        let db = Database::open("memory://join_source_sides_drops_first").unwrap();
        for sql in [
            "CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER)",
            "INSERT INTO t SELECT g.value, 1 FROM generate_series(1, 100) g",
            "CREATE TABLE u (id INTEGER PRIMARY KEY, k INTEGER)",
            "INSERT INTO u SELECT g.value, 1 FROM generate_series(1, 500) g",
            "CREATE TABLE w (id INTEGER PRIMARY KEY, x INTEGER)",
            "INSERT INTO w VALUES (1, 1), (2, 2)",
            "CREATE VIEW uk AS SELECT id, k FROM u",
        ] {
            db.execute(sql, ()).unwrap();
        }
        let run = |sql: &str| {
            let before = CALLS.load(Ordering::Relaxed);
            let rows = super::answer(&db, sql).map(|rows| rows.len());
            (rows, CALLS.load(Ordering::Relaxed) - before)
        };
        let mut wrong = Vec::new();
        for (with, side) in [
            ("", "(SELECT id, k FROM u) AS s"),
            ("", "uk AS s"),
            ("WITH s (id, k) AS (SELECT id, k FROM u) ", "s"),
        ] {
            for condition in [
                "SIDE_CALLS(s.id) = 1 OR s.id = (SELECT MIN(x) FROM w)",
                "SIDE_CALLS(s.id) = (SELECT MAX(x) FROM w) OR EXISTS (SELECT 1 FROM w WHERE x > 5)",
            ] {
                let shape =
                    format!("SELECT s.id, t.id FROM {side} JOIN t ON t.k = s.k WHERE {condition}");
                // The general path's rows and calls: each side row once
                let want = (Ok(100), 500);
                let got = run(&format!("{with}{shape}"));
                if got.0 != want.0 || got.1 > want.1 {
                    wrong.push(format!(
                        "{with}{shape}: {:?} rows and {} calls, the general path {:?} and {}",
                        got.0, got.1, want.0, want.1
                    ));
                }
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }
}

mod a_failed_read {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use stoolap::core::{Error, Result, Value};
    use stoolap::functions::registry::global_registry;
    use stoolap::functions::{
        FunctionDataType, FunctionInfo, FunctionSignature, FunctionType, ScalarFunction,
    };
    use stoolap::Database;

    static CALLS: AtomicUsize = AtomicUsize::new(0);

    /// Fails on its first call of a run, then returns its argument
    #[derive(Default)]
    struct FailOnce;

    impl ScalarFunction for FailOnce {
        fn name(&self) -> &str {
            "FAIL_ONCE"
        }
        fn info(&self) -> FunctionInfo {
            FunctionInfo::new(
                "FAIL_ONCE",
                FunctionType::Scalar,
                "test failure",
                FunctionSignature::new(
                    FunctionDataType::Integer,
                    vec![FunctionDataType::Any],
                    1,
                    1,
                ),
            )
        }
        fn evaluate(&self, args: &[Value]) -> Result<Value> {
            match CALLS.fetch_add(1, Ordering::Relaxed) {
                0 => Err(Error::invalid_argument("FAIL_ONCE failed")),
                _ => Ok(args[0].clone()),
            }
        }
        fn clone_box(&self) -> Box<dyn ScalarFunction> {
            Box::new(FailOnce)
        }
    }

    #[test]
    fn an_uncorrelated_block_s_failed_read_is_raised_by_the_row_that_needs_it() {
        let _guard = super::serial();
        global_registry().register_scalar::<FailOnce>().unwrap();
        let db = Database::open("memory://join_source_sides_failed_read").unwrap();
        for sql in [
            "CREATE TABLE t (id INTEGER PRIMARY KEY)",
            "INSERT INTO t VALUES (1)",
            "CREATE TABLE u (id INTEGER PRIMARY KEY)",
            "INSERT INTO u VALUES (1)",
            "CREATE TABLE w (id INTEGER PRIMARY KEY, x INTEGER)",
            "INSERT INTO w VALUES (1, 1)",
        ] {
            db.execute(sql, ()).unwrap();
        }
        let run = |sql: &str| {
            CALLS.store(0, Ordering::Relaxed);
            (super::answer(&db, sql), CALLS.load(Ordering::Relaxed))
        };
        let needed = "SELECT s.id FROM (SELECT id FROM u) AS s JOIN t ON t.id = s.id \
                      WHERE s.id = 0 OR s.id = (SELECT FAIL_ONCE(x) FROM w)";
        let (got, calls) = run(needed);
        assert!(
            got.as_ref().is_err_and(|e| e.contains("FAIL_ONCE failed")),
            "{needed}: the row that needs the block raises its error: {got:?}"
        );
        assert_eq!(calls, 1, "{needed}: the block is read once");
        let unneeded = "SELECT s.id FROM (SELECT id FROM u) AS s JOIN t ON t.id = s.id \
                        WHERE s.id = 1 OR s.id = (SELECT FAIL_ONCE(x) FROM w)";
        assert_eq!(
            run(unneeded).0,
            Ok(vec!["1".to_string()]),
            "{unneeded}: no row needs the block"
        );
    }
}

#[test]
fn a_table_function_side_the_join_cuts_generates_what_it_needs() {
    use stoolap::test_failpoints::tvf_rows;
    let _guard = serial();
    let db = Database::open("memory://join_source_sides_cut_series").unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (1), (2)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let mut wrong = Vec::new();
    for (sql, rows) in [
        (
            "SELECT s.n FROM generate_series(1, 10000001) AS s(n) JOIN t ON t.id = s.n LIMIT 1",
            ["1"],
        ),
        (
            "SELECT s.n FROM generate_series(1, 10000001) AS s(n) JOIN t ON t.id = s.n \
             LIMIT 1 OFFSET 1",
            ["2"],
        ),
    ] {
        let before = tvf_rows();
        let got = answer(&db, sql);
        let generated = tvf_rows() - before;
        if got != Ok(rows.map(String::from).to_vec()) || generated > 1000 {
            wrong.push(format!("{sql}: {got:?}, {generated} rows generated"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_zero_join_limit_generates_no_table_function_rows() {
    use stoolap::test_failpoints::tvf_rows;
    let db = Database::open("memory://join_source_zero_limit").unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1), (2)", ()).unwrap();
    let mut wrong = Vec::new();
    for (shape, columns) in [
        ("SELECT s.n FROM {s} CROSS JOIN t LIMIT 0", &["n"][..]),
        ("SELECT s.n FROM t CROSS JOIN {s} LIMIT 0", &["n"][..]),
        (
            "SELECT s.n FROM {s} CROSS JOIN t CROSS JOIN t AS u LIMIT 0",
            &["n"][..],
        ),
        (
            "SELECT t.id, s.n FROM t LEFT JOIN {s} ON s.n = t.id LIMIT 0",
            &["id", "n"][..],
        ),
        (
            "SELECT t.id, s.n FROM {s} LEFT JOIN t ON s.n = t.id LIMIT 0",
            &["id", "n"][..],
        ),
        (
            "SELECT s.n FROM {s} CROSS JOIN t ORDER BY s.n DESC LIMIT 0",
            &["n"][..],
        ),
        (
            "SELECT s.n FROM {s} CROSS JOIN t WHERE s.n > 0 LIMIT 0",
            &["n"][..],
        ),
        (
            "SELECT s.n FROM {s} LEFT JOIN t ON s.n = t.id WHERE s.n > 0 LIMIT 0",
            &["n"][..],
        ),
        (
            "SELECT s.n FROM t RIGHT JOIN {s} ON s.n = t.id WHERE s.n > 0 LIMIT 0",
            &["n"][..],
        ),
        (
            "SELECT s.n FROM t FULL JOIN {s} ON s.n = t.id ORDER BY s.n LIMIT 0",
            &["n"][..],
        ),
        (
            "SELECT s.n FROM {s} FULL JOIN t ON s.n = t.id ORDER BY s.n LIMIT 0",
            &["n"][..],
        ),
    ] {
        for source in [
            "generate_series(1, 3) AS s(n)",
            "generate_series(1, 10000001) AS s(n)",
            "generate_series(1, (SELECT 10000001)) AS s(n)",
        ] {
            let sql = shape.replace("{s}", source);
            let before = tvf_rows();
            let got = db.query(&sql, ()).and_then(|mut rows| {
                let names = rows.columns().to_vec();
                let count = rows.try_fold(0, |count, row| row.map(|_| count + 1))?;
                Ok((names, count))
            });
            let generated = tvf_rows() - before;
            if !matches!(&got, Ok((names, 0)) if names == columns) || generated != 0 {
                wrong.push(format!("{sql}: {got:?}, {generated} rows generated"));
            }
        }
    }
    let sql = "SELECT j.value FROM JSON_EACH('[1,2]') AS j CROSS JOIN t LIMIT 0";
    let before = tvf_rows();
    assert_eq!(answer(&db, sql), Ok(vec![]));
    assert_eq!(tvf_rows() - before, 0, "{sql}");
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_zero_join_limit_checks_names_and_keeps_the_existing_row_errors() {
    let db = Database::open("memory://join_source_zero_limit_errors").unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, bad TEXT)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1, 'bad')", ()).unwrap();
    let cast = "type error: cannot cast TEXT 'bad' to INTEGER";
    for (sql, message) in [
        ("SELECT s.missing FROM generate_series(1, 3) AS s CROSS JOIN t LIMIT 0", "column 's.missing' not found"),
        ("SELECT s.value FROM generate_series(1, (SELECT 3)) AS s CROSS JOIN t WHERE s.missing > 0 LIMIT 0", "column 'missing' not found"),
        ("SELECT s.value FROM generate_series(1, 3) AS s JOIN t ON s.missing = t.id LIMIT 0", "column 's.missing' not found"),
        ("SELECT t.id FROM t LEFT JOIN generate_series(1, 3) AS s ON s.missing = t.id ORDER BY t.id LIMIT 0", "column 's.missing' not found"),
        ("SELECT s.value FROM generate_series(1, 3) AS s CROSS JOIN t ORDER BY s.missing LIMIT 0", "column 's.missing' not found"),
        ("SELECT t.id FROM t CROSS JOIN generate_series(1, 3) AS s WHERE CAST(t.bad AS INTEGER) > s.value LIMIT 0", cast),
        ("SELECT t.id FROM t CROSS JOIN generate_series(1, 3) AS s CROSS JOIN t AS u WHERE CAST(t.bad AS INTEGER) > s.value LIMIT 0", cast),
        ("SELECT t.id FROM t CROSS JOIN t AS u WHERE CAST(t.bad AS INTEGER) > 1 LIMIT 0", cast),
        ("SELECT t.id FROM t CROSS JOIN generate_series(1, 3) AS s WHERE CAST(t.bad AS INTEGER) > 1 ORDER BY t.id LIMIT 0", cast),
        ("SELECT s.value FROM t CROSS JOIN generate_series(CAST('bad' AS INTEGER), 3) AS s LIMIT 0", cast),
        ("SELECT s.value FROM t CROSS JOIN generate_series(1, 3, 0) AS s LIMIT 0", "invalid argument: GENERATE_SERIES step must not be zero"),
    ] {
        assert_eq!(answer(&db, sql), Err(message.to_string()), "{sql}");
    }
}

#[test]
fn a_zero_join_limit_does_not_shorten_aggregate_or_distinct_input() {
    let db = Database::open("memory://join_source_zero_limit_whole_input").unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1)", ()).unwrap();
    let cap = "invalid argument: GENERATE_SERIES would generate more than 10000000 rows";
    for projection in ["COUNT(*)", "DISTINCT s.value"] {
        let sql = format!(
            "SELECT {projection} FROM generate_series(1, 10000001) AS s CROSS JOIN t LIMIT 0"
        );
        assert_eq!(answer(&db, &sql), Err(cap.to_string()), "{sql}");
    }
}

#[test]
fn a_zero_join_limit_keeps_where_errors_on_a_null_padded_side() {
    let db = Database::open("memory://join_source_zero_limit_padded_where").unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1)", ()).unwrap();
    let cast = "type error: cannot cast TEXT 'bad' to INTEGER";
    for from in [
        "t LEFT JOIN generate_series(1, 3) s",
        "generate_series(1, 3) s RIGHT JOIN t",
        "t FULL JOIN generate_series(1, 3) s",
        "generate_series(1, 3) s FULL JOIN t",
    ] {
        let sql = format!(
            "SELECT t.id FROM {from} ON s.value = t.id \
             WHERE CASE WHEN s.value IS NOT NULL THEN CAST('bad' AS INTEGER) ELSE 0 END > 1 LIMIT 0"
        );
        assert_eq!(answer(&db, &sql), Err(cast.to_string()), "{sql}");
    }
}

#[test]
fn a_zero_join_limit_does_not_turn_a_match_into_a_null_padded_row() {
    let db = Database::open("memory://join_source_zero_limit_no_unmatched").unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1)", ()).unwrap();
    let sql = "SELECT CAST(COALESCE(CAST(s.value AS TEXT), 'bad') AS INTEGER) AS v \
               FROM t LEFT JOIN generate_series(1, 3) s ON s.value = t.id ORDER BY v LIMIT 0";
    assert_eq!(answer(&db, sql), Ok(vec![]));
}

#[test]
fn a_prepared_join_can_change_between_zero_and_positive_limits() {
    use stoolap::test_failpoints::tvf_rows;
    let db = Database::open("memory://join_source_prepared_zero_limit").unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1)", ()).unwrap();
    let stmt = db
        .prepare("SELECT s.value FROM generate_series(1, 3) AS s CROSS JOIN t LIMIT $1 OFFSET $2")
        .unwrap();
    for (limit, offset, want) in [(0i64, 0i64, &[][..]), (1, 1, &[2][..]), (0, 1, &[][..])] {
        let before = tvf_rows();
        let rows: Vec<i64> = stmt
            .query((limit, offset))
            .unwrap()
            .map(|row| row.unwrap().get(0).unwrap())
            .collect();
        assert_eq!(rows, want, "LIMIT {limit} OFFSET {offset}");
        if limit == 0 {
            assert_eq!(tvf_rows() - before, 0);
        }
    }
}

#[test]
fn a_zero_join_limit_inside_a_scalar_subquery_generates_no_table_function_rows() {
    use stoolap::core::Value;
    use stoolap::test_failpoints::tvf_rows;
    let db = Database::open("memory://join_source_scalar_zero_limit").unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1)", ()).unwrap();
    let sql = "SELECT (SELECT s.value FROM generate_series(1, 10000001) AS s CROSS JOIN t LIMIT 0)";
    let before = tvf_rows();
    let mut rows = db.query(sql, ()).unwrap();
    assert!(matches!(
        rows.next().unwrap().unwrap().get_value(0).unwrap(),
        Value::Null(_)
    ));
    assert!(rows.next().is_none());
    assert_eq!(tvf_rows() - before, 0);
}
