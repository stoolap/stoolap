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

//! Every path that answers a DISTINCT gives its recorded answer, recorded
//! only when the rows path answers the same, and every path is exercised:
//! a path added without a case here fails the coverage check

#![cfg(feature = "test-failpoints")]

use stoolap::core::Value;
use stoolap::test_failpoints::{distinct_paths, distinct_paths_taken, reset_distinct_paths};
use stoolap::Database;

use crate::oracle;

const RECORDED: oracle::Answers = answers!("distinct_path_equivalence");

/// (context, path the query takes there, query, the same query on the rows
/// path, which confirms the answer recorded)
const CASES: &[(&str, &str, &str, &str)] = &[
    (
        "memory",
        "values",
        "SELECT DISTINCT g FROM t",
        "SELECT DISTINCT g + 0 AS g FROM t",
    ),
    (
        "memory",
        "values",
        "SELECT DISTINCT g AS x FROM t ORDER BY x DESC LIMIT 2",
        "SELECT DISTINCT g + 0 AS x FROM t ORDER BY x DESC LIMIT 2",
    ),
    (
        "sealed",
        "values",
        "SELECT DISTINCT g FROM t",
        "SELECT DISTINCT g + 0 AS g FROM t",
    ),
    (
        "sealed",
        "values",
        "SELECT DISTINCT s FROM t ORDER BY s",
        "SELECT DISTINCT LOWER(s) AS s FROM t",
    ),
    (
        "mixed",
        "values",
        "SELECT DISTINCT g FROM t",
        "SELECT DISTINCT g + 0 AS g FROM t",
    ),
    (
        "memory",
        "rows",
        "SELECT DISTINCT a + 0 AS a FROM t WHERE a > 0",
        "SELECT DISTINCT a + 0 AS a FROM t WHERE a > 0 AND id + 0 = id",
    ),
    (
        "memory",
        "grouped",
        "SELECT DISTINCT a FROM t WHERE a > 0",
        "SELECT DISTINCT a + 0 AS a FROM t WHERE a > 0",
    ),
    (
        "sealed",
        "grouped",
        "SELECT DISTINCT g, s FROM t ORDER BY g, s",
        "SELECT DISTINCT g + 0 AS g, LOWER(s) AS s FROM t",
    ),
    (
        "mixed",
        "grouped",
        "SELECT DISTINCT t.s, t.g FROM t WHERE id > 1",
        "SELECT DISTINCT LOWER(s) AS s, g + 0 AS g FROM t WHERE id > 1",
    ),
    (
        "sealed",
        "rows",
        "SELECT DISTINCT a AS g, g AS x FROM t WHERE id > 0",
        "SELECT DISTINCT a + 0 AS g, g + 0 AS x FROM t WHERE id > 0",
    ),
    (
        "memory",
        "scan",
        "SELECT DISTINCT a + 0 FROM t WHERE a > (SELECT MIN(g) FROM t)",
        "SELECT DISTINCT a + 0 FROM t WHERE a > 1 AND id + 0 = id",
    ),
];

fn open(db: Database, seal: bool) -> Database {
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, g INTEGER, s TEXT, a INTEGER)",
        (),
    )
    .unwrap();
    db.execute("CREATE INDEX t_g ON t(g)", ()).unwrap();
    db.execute(
        "INSERT INTO t VALUES (1, 1, 'x', 1), (2, 1, 'x', 2), (3, 2, 'y', 10), \
         (4, 2, NULL, NULL), (5, NULL, 'y', 2)",
        (),
    )
    .unwrap();
    if seal {
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    db
}

/// A value with its type, so INTEGER 3 and FLOAT 3.0 differ
fn render(value: &Value) -> String {
    match value {
        Value::Integer(n) => format!("i:{n}"),
        Value::Float(f) => format!("f:{f:?}"),
        Value::Text(s) => format!("t:{s}"),
        other => format!("{other}"),
    }
}

/// The column names and the rows sorted, or the error
type Answer = Result<(Vec<String>, Vec<String>), String>;

/// The answer to `sql` and the paths that answered it
fn run(db: &Database, sql: &str) -> (Answer, Vec<&'static str>) {
    reset_distinct_paths();
    let answer = db
        .query(sql, ())
        .map_err(|e| e.to_string())
        .and_then(|rows| {
            let columns = rows.columns().to_vec();
            let mut out = Vec::new();
            for row in rows {
                let row = row.map_err(|e| e.to_string())?;
                out.push(
                    (0..row.len())
                        .map(|i| render(row.get_value(i).unwrap()))
                        .collect::<Vec<_>>()
                        .join("|"),
                );
            }
            out.sort();
            Ok((columns, out))
        });
    (answer, distinct_paths_taken())
}

#[test]
fn every_distinct_path_answers_as_the_rows_path() {
    let memory = open(
        Database::open("memory://distinct_path_equivalence").unwrap(),
        false,
    );
    let sealed_dir = tempfile::tempdir().unwrap();
    let sealed = open(
        Database::open(&format!(
            "file://{}?checkpoint_interval=0",
            sealed_dir.path().display()
        ))
        .unwrap(),
        true,
    );
    let mixed_dir = tempfile::tempdir().unwrap();
    let mixed = open(
        Database::open(&format!(
            "file://{}?checkpoint_interval=0",
            mixed_dir.path().display()
        ))
        .unwrap(),
        true,
    );
    mixed
        .execute(
            "INSERT INTO t VALUES (6, 3, 'z', 3); DELETE FROM t WHERE id = 3",
            (),
        )
        .unwrap();
    let mut wrong = Vec::new();
    let mut covered: Vec<&str> = Vec::new();
    for &(ctx, path, sql, reference) in CASES {
        let db = match ctx {
            "sealed" => &sealed,
            "mixed" => &mixed,
            _ => &memory,
        };
        let (got, taken) = run(db, sql);
        if taken != [path] {
            wrong.push(format!("{ctx}: {sql}: took {taken:?}, expected [{path}]"));
        }
        let lines = |answer: Answer| {
            answer.map(|(columns, rows)| {
                let names = format!("columns: {}", columns.join("|"));
                std::iter::once(names).chain(rows).collect::<Vec<_>>()
            })
        };
        let confirm = || {
            let (want, reference_taken) = run(db, reference);
            assert_eq!(reference_taken, ["rows"], "{ctx}: {reference}");
            lines(want)
        };
        let key = format!("{ctx}: {sql}");
        if let Some(error) = oracle::check_confirmed(&RECORDED, &key, &lines(got), confirm) {
            wrong.push(error);
        }
        covered.extend(taken);
    }
    for path in distinct_paths() {
        if !covered.contains(&path) {
            wrong.push(format!("no case takes the {path} path"));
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
fn a_transaction_with_its_own_writes_reads_its_rows_not_the_values() {
    let db = open(
        Database::open("memory://distinct_path_transaction").unwrap(),
        false,
    );
    let mut tx = db.begin().unwrap();
    let values = |tx: &mut stoolap::api::Transaction, sql: &str| -> Vec<Option<i64>> {
        reset_distinct_paths();
        let mut values: Vec<Option<i64>> = tx
            .query(sql, ())
            .unwrap()
            .map(|row| row.unwrap().get::<Option<i64>>(0).unwrap())
            .collect();
        values.sort();
        values
    };
    let read = "SELECT DISTINCT g FROM t";
    assert_eq!(values(&mut tx, read), vec![None, Some(1), Some(2)]);
    assert_eq!(distinct_paths_taken(), ["values"], "before its writes");
    tx.execute("INSERT INTO t VALUES (6, 9, 'z', 3)", ())
        .unwrap();
    tx.execute("DELETE FROM t WHERE g = 2", ()).unwrap();
    assert_eq!(values(&mut tx, read), vec![None, Some(1), Some(9)]);
    assert_eq!(distinct_paths_taken(), ["rows"], "after its writes");
    tx.rollback().unwrap();
}

#[test]
fn a_distinct_of_columns_groups_and_reads_a_transaction_s_own_writes() {
    let db = open(
        Database::open("memory://distinct_path_grouped_transaction").unwrap(),
        false,
    );
    let plan: Vec<String> = db
        .query("EXPLAIN SELECT DISTINCT g, s FROM t", ())
        .unwrap()
        .map(|row| row.unwrap().get::<String>(0).unwrap())
        .collect();
    assert_eq!(
        plan,
        [
            "Aggregate g, s by g, s",
            "  StorageGrouped t (g, s)",
            "  else SeqScan t"
        ]
    );
    let mut tx = db.begin().unwrap();
    let rows = |tx: &mut stoolap::api::Transaction| -> Vec<String> {
        reset_distinct_paths();
        let mut rows: Vec<String> = tx
            .query("SELECT DISTINCT g, s FROM t", ())
            .unwrap()
            .map(|row| {
                let row = row.unwrap();
                format!(
                    "{}|{}",
                    render(row.get_value(0).unwrap()),
                    row.get_value(1).unwrap()
                )
            })
            .collect();
        rows.sort();
        rows
    };
    tx.execute("INSERT INTO t VALUES (6, 9, 'z', 3)", ())
        .unwrap();
    tx.execute("DELETE FROM t WHERE g = 2", ()).unwrap();
    assert_eq!(rows(&mut tx), ["NULL|y", "i:1|x", "i:9|z"]);
    assert_eq!(distinct_paths_taken(), ["grouped"]);
    tx.rollback().unwrap();
}

#[test]
fn a_distinct_with_a_limit_and_no_order_by_stops_its_read_instead_of_grouping() {
    let db = open(
        Database::open("memory://distinct_path_limit_no_order").unwrap(),
        false,
    );
    for sql in [
        "SELECT DISTINCT g, s FROM t LIMIT 2",
        "SELECT DISTINCT g, s FROM t WHERE id > 1 LIMIT 2 OFFSET 1",
    ] {
        let plan: Vec<String> = db
            .query(&format!("EXPLAIN {sql}"), ())
            .unwrap()
            .map(|row| row.unwrap().get::<String>(0).unwrap())
            .collect();
        assert!(
            plan.iter().any(|line| line.trim() == "Distinct"),
            "{sql}: {plan:?}"
        );
        let (answer, taken) = run(&db, sql);
        assert_eq!(answer.unwrap().1.len(), 2, "{sql}");
        assert!(!taken.contains(&"grouped"), "{sql}: took {taken:?}");
    }
}
