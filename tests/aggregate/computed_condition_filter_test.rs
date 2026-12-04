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

//! An aggregate under a WHERE comparing arithmetic over columns of the
//! row, such as `c * a > 100`, is computed by the table: the volumes
//! compute the condition from their columns, the hot rows are asked it
//! after the conjuncts that cannot fail. Each answer is recorded only when
//! the statement with the arithmetic left to the expression VM gave the same

#![cfg(feature = "test-failpoints")]

use stoolap::core::Value;
use stoolap::test_failpoints::{aggregate_paths_taken, program_compiles, reset_aggregate_paths};
use stoolap::Database;

use crate::oracle;

/// NULLs, a zero divisor at a = 10, and row 1, outside x = 2, whose
/// `c * a` overflows
const ROWS: &str = "INSERT INTO r VALUES \
    (1, 'p', 1, 9223372036854775807, 2, 1.5, 10), \
    (2, 'p', 2, 10, 20, 2.5, 20), \
    (3, 'q', 2, 5, 30, 40.0, 30), \
    (4, 'q', 2, NULL, 30, 3.0, 40), \
    (5, 'q', 2, 1, 1, NULL, 50), \
    (6, 'p', 2, 50, 3, 0.5, 60), \
    (7, 'r', 2, -7, -20, -1.0, 70), \
    (8, 'r', 3, 4, 40, 4.0, 80)";

/// Aggregates the volumes compute under the condition
const AGGREGATES: &[&str] = &[
    "SELECT COUNT(*), SUM(v) FROM r WHERE x = 2 AND c * a > 100",
    "SELECT d, COUNT(*), SUM(v) FROM r WHERE x = 2 AND c * a > 100 GROUP BY d",
    "SELECT COUNT(*) FROM r WHERE x = 2 AND a + c >= f",
    "SELECT d, MIN(v), MAX(v) FROM r WHERE x = 2 AND -a < c - 10 GROUP BY d",
    "SELECT COUNT(*) FROM r WHERE x = 2 AND c / (a - 10) > 0",
    "SELECT COUNT(*), SUM(a) FROM r WHERE x = 2 AND a % 3 = 1",
    "SELECT COUNT(*), SUM(v) FROM r WHERE x = 2 AND c * a > 100 AND v > a",
    "SELECT d, COUNT(*) FROM r WHERE x = 2 AND f * 2.5 > a GROUP BY d",
    // Asked after x = 2, so row 1, hot when mixed, does not overflow
    "SELECT COUNT(*), SUM(v) FROM r WHERE c * a > 100 AND x = 2",
];

/// Aggregates whose answer is checked whichever path gives it
const OTHERS: &[&str] = &[
    // A NOT is not a conjunction the volumes take
    "SELECT COUNT(*) FROM r WHERE NOT (c * a > 100) AND x = 2",
    // Row 1 overflows: the statement fails as the VM's does
    "SELECT COUNT(*) FROM r WHERE c * a > 100",
    "SELECT d, COUNT(*) FROM r WHERE c * a > 100 GROUP BY d",
];

/// Shapes the table leaves to the VM: a qualified name, text, a call and
/// a subquery
const DECLINED: &[&str] = &[
    "SELECT COUNT(*) FROM r WHERE x = 2 AND r.c * r.a > 100",
    "SELECT COUNT(*) FROM r WHERE x = 2 AND LENGTH(d) * a > 3",
    "SELECT COUNT(*) FROM r WHERE x = 2 AND ABS(c) * a > 100",
    "SELECT COUNT(*) FROM r WHERE x = 2 AND c * a > (SELECT MIN(w) FROM s)",
];

/// The conditions, each as the VM answers it: its first column inside a
/// call storage does not take
const CONDITIONS: &[(&str, &str)] = &[
    ("c * a > 100", "COALESCE(c, c) * a > 100"),
    ("a + c >= f", "COALESCE(a, a) + c >= f"),
    ("-a < c - 10", "-COALESCE(a, a) < c - 10"),
    ("c / (a - 10) > 0", "COALESCE(c, c) / (a - 10) > 0"),
    ("a % 3 = 1", "COALESCE(a, a) % 3 = 1"),
    ("f * 2.5 > a", "COALESCE(f, f) * 2.5 > a"),
];

fn reference(sql: &str) -> String {
    CONDITIONS
        .iter()
        .fold(sql.to_string(), |sql, (condition, vm)| {
            sql.replace(condition, vm)
        })
}

/// A table of `ROWS`: hot, sealed, or sealed and then written to: a row
/// added, one whose condition changes, one deleted, and row 1 made hot
fn open(db: Database, context: &str) -> Database {
    for sql in [
        "CREATE TABLE r (id INTEGER PRIMARY KEY, d TEXT, x INTEGER, a INTEGER, \
         c INTEGER, f FLOAT, v INTEGER)",
        ROWS,
        "CREATE TABLE s (id INTEGER PRIMARY KEY, w INTEGER)",
        "INSERT INTO s VALUES (2, 10), (3, 20), (6, 30), (7, 40)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    if context != "memory" {
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    if context == "mixed" {
        for sql in [
            "INSERT INTO r VALUES (9, 'p', 2, 30, 30, 9.0, 90)",
            "UPDATE r SET c = 1 WHERE id = 3",
            "DELETE FROM r WHERE id = 6",
            "UPDATE r SET v = 11 WHERE id = 1",
        ] {
            db.execute(sql, ()).unwrap();
        }
    }
    db
}

/// A value with its type, so INTEGER 3 and FLOAT 3.0 differ
fn render(value: &Value) -> String {
    match value {
        Value::Integer(n) => format!("i:{n}"),
        Value::Float(f) => format!("f:{f:?}"),
        other => format!("{other}"),
    }
}

/// The column names and the rows, sorted unless the statement orders
/// them, or the error, and the aggregate paths that answered
fn run(db: &Database, sql: &str) -> (Result<Vec<String>, String>, Vec<&'static str>) {
    reset_aggregate_paths();
    let answer = db
        .query(sql, ())
        .map_err(|e| e.to_string())
        .and_then(|rows| {
            let mut out = vec![format!("columns: {}", rows.columns().join("|"))];
            let mut body = Vec::new();
            for row in rows {
                let row = row.map_err(|e| e.to_string())?;
                body.push(
                    (0..row.len())
                        .map(|i| render(row.get_value(i).unwrap()))
                        .collect::<Vec<_>>()
                        .join("|"),
                );
            }
            if !sql.contains("ORDER BY") {
                body.sort();
            }
            out.extend(body);
            Ok(out)
        });
    (answer, aggregate_paths_taken())
}

const RECORDED: oracle::Answers = answers!("computed_condition_filter");

fn file(dir: &tempfile::TempDir, name: &str) -> Database {
    Database::open(&format!(
        "file://{}/{name}?checkpoint_interval=0",
        dir.path().display()
    ))
    .unwrap()
}

#[test]
fn an_aggregate_under_arithmetic_over_columns_is_the_table_s_as_recorded() {
    let dir = tempfile::tempdir().unwrap();
    let contexts = [
        (
            "memory",
            open(
                Database::open("memory://computed_condition_filter").unwrap(),
                "memory",
            ),
        ),
        ("sealed", open(file(&dir, "sealed"), "sealed")),
        ("mixed", open(file(&dir, "mixed"), "mixed")),
    ];
    let mut wrong = Vec::new();
    for (context, db) in &contexts {
        for &sql in AGGREGATES.iter().chain(OTHERS) {
            let (got, taken) = run(db, sql);
            // The volumes compute an aggregate; the hot store's rows are the scan's
            let stored = taken.iter().any(|path| path.starts_with("storage_"));
            if AGGREGATES.contains(&sql) && (*context != "memory") != stored {
                wrong.push(format!("{context}: {sql}: took {taken:?}"));
            }
            let vm = reference(sql);
            let confirm = || {
                let (want, vm_taken) = run(db, &vm);
                assert!(
                    !vm_taken.iter().any(|path| path.starts_with("storage_")),
                    "{context}: {vm}: took {vm_taken:?}"
                );
                want
            };
            let key = format!("{context}: {sql}");
            if let Some(error) = oracle::check_confirmed(&RECORDED, &key, &got, confirm) {
                wrong.push(error);
            }
        }
        for &sql in DECLINED {
            let (got, taken) = run(db, sql);
            if taken.iter().any(|path| path.starts_with("storage_")) {
                wrong.push(format!("{context}: {sql}: took {taken:?}"));
            }
            let derived = sql.replace("FROM r WHERE", "FROM (SELECT * FROM r OFFSET 0) r WHERE");
            let confirm = || run(db, &derived).0;
            let key = format!("{context}: {sql}");
            if let Some(error) = oracle::check_confirmed(&RECORDED, &key, &got, confirm) {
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

const PREPARED: oracle::Answers = answers!("computed_condition_filter_prepared");

#[test]
fn a_prepared_condition_binds_each_run_s_parameter_to_the_program_it_holds() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(file(&dir, "prepared"), "sealed");
    let mut wrong = Vec::new();
    for sql in [
        "SELECT COUNT(*), SUM(v) FROM r WHERE x = 2 AND c * a > $1",
        "SELECT d, COUNT(*) FROM r WHERE x = 2 AND c * a > $1 GROUP BY d ORDER BY d",
    ] {
        let prepared = db.prepare(sql).unwrap();
        let twin = db.prepare(&reference(sql)).unwrap();
        let rows = |statement: &stoolap::Statement, bound: &Value| {
            reset_aggregate_paths();
            let answer = statement
                .query((bound.clone(),))
                .map_err(|e| e.to_string())
                .and_then(|rows| {
                    let mut out = vec![format!("columns: {}", rows.columns().join("|"))];
                    for row in rows {
                        let row = row.map_err(|e| e.to_string())?;
                        out.push(
                            (0..row.len())
                                .map(|i| render(row.get_value(i).unwrap()))
                                .collect::<Vec<_>>()
                                .join("|"),
                        );
                    }
                    Ok(out)
                });
            (answer, aggregate_paths_taken())
        };
        // A text value leaves the condition to the VM; the runs after it
        // still read the program the first one compiled
        for (run, (bound, value)) in [
            ("100", Value::Integer(100)),
            ("0", Value::Integer(0)),
            ("99.5", Value::Float(99.5)),
            ("'150'", Value::text("150")),
            ("160", Value::Integer(160)),
            ("100", Value::Integer(100)),
        ]
        .into_iter()
        .enumerate()
        {
            let compiles = program_compiles();
            let (got, taken) = rows(&prepared, &value);
            let compiled = program_compiles() - compiles;
            if run > 0 && compiled != 0 {
                wrong.push(format!("{sql} ${bound}: compiled {compiled}"));
            }
            let stored = taken.iter().any(|path| path.starts_with("storage_"));
            if stored == matches!(value, Value::Text(_)) {
                wrong.push(format!("{sql} ${bound}: took {taken:?}"));
            }
            let key = format!("{sql} ${bound}");
            let confirm = || rows(&twin, &value).0;
            if let Some(error) = oracle::check_confirmed(&PREPARED, &key, &got, confirm) {
                wrong.push(error);
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

const ALTERED: oracle::Answers = answers!("computed_condition_filter_altered");

#[test]
fn a_column_an_old_volume_lacks_is_its_default_and_a_renamed_one_its_values() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(file(&dir, "altered"), "sealed");
    for sql in [
        "ALTER TABLE r ADD COLUMN k INTEGER DEFAULT 7",
        "ALTER TABLE r RENAME COLUMN c TO cc",
        "INSERT INTO r VALUES (9, 'p', 2, 30, 30, 9.0, 90, 1)",
        "CREATE TABLE q (id INTEGER PRIMARY KEY, \"true\" INTEGER)",
        "INSERT INTO q VALUES (1, 8), (2, 3)",
        "PRAGMA CHECKPOINT",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let mut wrong = Vec::new();
    for sql in [
        "SELECT COUNT(*), SUM(v) FROM r WHERE x = 2 AND k * a > 100",
        "SELECT d, COUNT(*) FROM r WHERE x = 2 AND cc * a > k GROUP BY d",
        // A column named true is a column, not the literal
        "SELECT COUNT(*), SUM(id) FROM q WHERE \"true\" + 1 = 9",
    ] {
        let (got, taken) = run(&db, sql);
        if !taken.iter().any(|path| path.starts_with("storage_")) {
            wrong.push(format!("{sql}: took {taken:?}"));
        }
        let vm = sql
            .replace("k * a", "COALESCE(k, k) * a")
            .replace("cc * a", "COALESCE(cc, cc) * a")
            .replace("\"true\" + 1", "COALESCE(\"true\", \"true\") + 1");
        let confirm = || run(&db, &vm).0;
        if let Some(error) = oracle::check_confirmed(&ALTERED, sql, &got, confirm) {
            wrong.push(error);
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_selective_key_beside_a_computed_condition_walks_its_side_file() {
    use stoolap::executor::DeadlineSite;
    use stoolap::test_failpoints::{count_deadline_charges, deadline_charges, keep_deadlines};
    let _guard = stoolap::test_failpoints::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = file(&dir, "walk");
    for sql in [
        "CREATE TABLE w (id INTEGER PRIMARY KEY, k INTEGER, a INTEGER, b INTEGER)",
        "CREATE INDEX w_k ON w (k)",
        // k spread over every row group, so no zone map narrows a key
        "INSERT INTO w SELECT g.value, (g.value * 7919) % 600000, g.value % 10, g.value % 7 \
         FROM generate_series(1, 600000) g",
        // The one row of k = 700000, whose a * b overflows
        "INSERT INTO w VALUES (600001, 700000, 9223372036854775807, 2)",
        "PRAGMA CHECKPOINT",
        "PRAGMA query_timeout = 3600000",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let walked = |sql: &str| {
        count_deadline_charges(DeadlineSite::StorageAggregate);
        let (got, taken) = run(&db, sql);
        let charges = deadline_charges();
        keep_deadlines();
        (got, taken, charges)
    };
    // Row 123450 holds k = 200550, a = 0 and b = 5; a scan charges each of ten row groups
    let (got, taken, charges) =
        walked("SELECT COUNT(*), SUM(id) FROM w WHERE k = 200550 AND a * b < 10");
    assert_eq!(
        got,
        Ok(vec![
            "columns: COUNT(*)|SUM(id)".to_string(),
            "i:1|i:123450".to_string()
        ])
    );
    assert_eq!(taken, ["storage_filtered"]);
    assert_eq!(charges, 1, "the side file names one row");
    // Row 123456 holds k = 248064, a = 6 and b = 4: named, then dropped by a * b < 10
    let (got, _, charges) =
        walked("SELECT COUNT(*), SUM(id) FROM w WHERE k = 248064 AND a * b < 10");
    assert_eq!(
        got,
        Ok(vec![
            "columns: COUNT(*)|SUM(id)".to_string(),
            "i:0|NULL".to_string()
        ])
    );
    assert_eq!(charges, 1, "the side file names one row");
    // The row the side file names overflows: the statement fails with it
    let (got, _, charges) =
        walked("SELECT COUNT(*), SUM(id) FROM w WHERE k = 700000 AND a * b > 0");
    let error = got.expect_err("a * b overflows");
    assert!(error.contains("overflow"), "{error}");
    assert_eq!(charges, 1, "the side file names one row");
}

/// The table's read line shows the whole WHERE it computes
#[test]
fn explain_shows_the_whole_where_on_the_table_s_read() {
    let db = open(
        Database::open("memory://computed_explain").unwrap(),
        "sealed",
    );
    for (sql, line) in [
        (
            "EXPLAIN SELECT COUNT(*) FROM r WHERE x = 2 AND c * a > 100",
            "StorageFiltered r ((x = 2) AND ((c * a) > 100))",
        ),
        (
            "EXPLAIN SELECT d, COUNT(*) FROM r WHERE x = 2 AND c * a > 100 GROUP BY d",
            "StorageGrouped r (d) ((x = 2) AND ((c * a) > 100))",
        ),
    ] {
        let plan: Vec<String> = db
            .query(sql, ())
            .unwrap()
            .map(|row| row.unwrap().get::<String>(0).unwrap())
            .collect();
        assert!(plan.iter().any(|l| l.trim() == line), "{sql}: {plan:#?}");
    }
}

const ERRORS: oracle::Answers = answers!("computed_condition_filter_errors");

/// Rows whose `c * a > 0` overflows, with the operands its error names,
/// and a row whose SUM(v * 2) overflows
const WHERE_MAX_2: &str = "0, 2, 9223372036854775807, 0";
const WHERE_3_MAX: &str = "0, 9223372036854775807, 3, 0";
const SUM_MAX: &str = "0, 1, 1, 9223372036854775807";

/// 30,000 rows from `first` with a = c = v = 1, but for the row in their
/// middle, which takes `a` and `c`
fn batch_of(first: i64, a: &str, c: &str) -> String {
    let middle = first + 15_000;
    format!(
        "SELECT value, 0, CASE value WHEN {middle} THEN {a} ELSE 1 END, \
         CASE value WHEN {middle} THEN {c} ELSE 1 END, 1 \
         FROM generate_series({first}, {})",
        first + 29_999
    )
}

/// The statement fails with the error its own read meets first: the oldest
/// volume's rows, the newer volumes', then the hot rows, whichever of the
/// WHERE and the calls raises it, serial and parallel alike
#[test]
fn a_failing_row_fails_the_statement_with_the_error_its_read_meets_first() {
    let dir = tempfile::tempdir().unwrap();
    let max = "9223372036854775807";
    // Each context's INSERT sources, a checkpoint after each but the last
    let contexts: [(&str, Vec<String>); 5] = [
        (
            "sealed where, hot sum",
            vec![
                format!("VALUES (1, {WHERE_MAX_2})"),
                format!("VALUES (2, {SUM_MAX})"),
            ],
        ),
        (
            "sealed sum, hot where",
            vec![
                format!("VALUES (1, {SUM_MAX})"),
                format!("VALUES (2, {WHERE_MAX_2})"),
            ],
        ),
        (
            "sealed where, hot where of a lower id",
            vec![
                format!("VALUES (2, {WHERE_MAX_2})"),
                format!("VALUES (1, {WHERE_3_MAX})"),
            ],
        ),
        (
            "two volumes",
            vec![
                format!("VALUES (1, {WHERE_MAX_2})"),
                format!("VALUES (2, {WHERE_3_MAX})"),
                String::new(),
            ],
        ),
        (
            "four volumes",
            vec![
                batch_of(1, "2", max),
                batch_of(30_001, "1", "1"),
                batch_of(60_001, "1", "1"),
                batch_of(90_001, max, "3"),
                String::new(),
            ],
        ),
    ];
    let mut wrong = Vec::new();
    for (n, (context, batches)) in contexts.iter().enumerate() {
        let db = file(&dir, &format!("errors{n}"));
        db.execute(
            "CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER, a INTEGER, c INTEGER, v INTEGER)",
            (),
        )
        .unwrap();
        for (i, batch) in batches.iter().enumerate() {
            if !batch.is_empty() {
                db.execute(&format!("INSERT INTO t {batch}"), ()).unwrap();
            }
            if i + 1 < batches.len() {
                db.execute("PRAGMA CHECKPOINT", ()).unwrap();
            }
        }
        for sql in [
            "SELECT SUM(v * 2) FROM t WHERE c * a > 0",
            "SELECT k, SUM(v * 2) FROM t WHERE c * a > 0 GROUP BY k",
        ] {
            let (got, _) = run(&db, sql);
            let confirm = || run(&db, &sql.replace("c * a", "COALESCE(c, c) * a")).0;
            let key = format!("{context}: {sql}");
            if let Some(error) = oracle::check_confirmed(&ERRORS, &key, &got, confirm) {
                wrong.push(error);
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

const UNKNOWN: oracle::Answers = answers!("computed_condition_filter_unknown");

/// Only FALSE ends an AND: a computed condition that is UNKNOWN for a row
/// leaves the conditions after it to run, and their error fails the
/// statement, in the hot rows, the volumes and the side file's walk
#[test]
fn an_unknown_computed_condition_leaves_the_conditions_after_it_to_run() {
    let dir = tempfile::tempdir().unwrap();
    let max = "9223372036854775807";
    let mut wrong = Vec::new();
    for context in ["memory", "sealed", "mixed", "walked"] {
        let db = match context {
            "memory" => Database::open("memory://computed_unknown").unwrap(),
            _ => file(&dir, &format!("unknown_{context}")),
        };
        db.execute(
            "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER, b INTEGER, x INTEGER)",
            (),
        )
        .unwrap();
        // Row 1 holds a NULL a and a b whose double overflows
        let failing = format!("(1, NULL, {max}, 1)");
        match context {
            "memory" | "sealed" => {
                db.execute(&format!("INSERT INTO t VALUES {failing}, (2, 5, 1, 2)"), ())
                    .unwrap();
            }
            "mixed" => {
                db.execute("INSERT INTO t VALUES (2, 5, 1, 2)", ()).unwrap();
                db.execute("PRAGMA CHECKPOINT", ()).unwrap();
                db.execute(&format!("INSERT INTO t VALUES {failing}"), ())
                    .unwrap();
            }
            _ => {
                db.execute("CREATE INDEX t_x ON t (x)", ()).unwrap();
                db.execute(
                    "INSERT INTO t SELECT value, 5, 1, value FROM generate_series(2, 300000)",
                    (),
                )
                .unwrap();
                db.execute(&format!("INSERT INTO t VALUES {failing}"), ())
                    .unwrap();
            }
        }
        if context == "sealed" || context == "walked" {
            db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        }
        for sql in [
            "SELECT COUNT(*) FROM t WHERE x = 1 AND a * 2 > 0 AND b * 2 > 0",
            "SELECT x, COUNT(*) FROM t WHERE x = 1 AND a * 2 > 0 AND b * 2 > 0 GROUP BY x",
            "SELECT COUNT(*) FROM t WHERE x >= 1 AND a * 2 > 0 AND b * 2 > 0",
            "SELECT COUNT(*) FROM t WHERE x >= 1 AND b * 2 > 0 AND a * 2 > 0",
            // FALSE past the UNKNOWN ends the AND before the overflow
            "SELECT COUNT(*) FROM t WHERE x >= 1 AND a * 2 > 0 AND x * 2 < 0 AND b * 2 > 0",
            // A comparison of a column with a value ends it at UNKNOWN
            "SELECT COUNT(*) FROM t WHERE x >= 1 AND a > 0 AND b * 2 > 0",
            // So does a comparison of two columns, before or after an
            // UNKNOWN computed condition
            "SELECT COUNT(*) FROM t WHERE x >= 1 AND a > id AND b * 2 > 0",
            "SELECT COUNT(*) FROM t WHERE x >= 1 AND a * 2 > 0 AND a > id AND b * 2 > 0",
        ] {
            let (got, _) = run(&db, sql);
            let confirm = || run(&db, &format!("{sql} AND RANDOM() >= 0")).0;
            let key = format!("{context}: {sql}");
            if let Some(error) = oracle::check_confirmed(&UNKNOWN, &key, &got, confirm) {
                wrong.push(error);
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
