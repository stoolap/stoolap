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

//! A GROUP BY key that is an expression over one TEXT, INTEGER or TIMESTAMP
//! column is grouped by the table, in the hot rows and the volumes, and
//! answers as recorded, each answer confirmed by the hash grouping when it
//! was recorded; the key is computed only for the rows the statement reads

#![cfg(feature = "test-failpoints")]

use stoolap::core::Value;
use stoolap::functions::registry::global_registry;
use stoolap::functions::{
    FunctionDataType, FunctionInfo, FunctionSignature, FunctionType, ScalarFunction,
};
use stoolap::test_failpoints::{aggregate_paths_taken, reset_aggregate_paths, take_read_paths};
use stoolap::Database;

use crate::oracle;

/// A function an application registered, which may call back into the
/// database
#[derive(Default)]
struct KeyEcho;

impl ScalarFunction for KeyEcho {
    fn name(&self) -> &str {
        "COMPUTED_KEY_ECHO"
    }
    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "COMPUTED_KEY_ECHO",
            FunctionType::Scalar,
            "gives its argument",
            FunctionSignature::new(FunctionDataType::Any, vec![FunctionDataType::Any], 1, 1),
        )
    }
    fn evaluate(&self, args: &[Value]) -> stoolap::core::Result<Value> {
        Ok(args[0].clone())
    }
    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(KeyEcho)
    }
}

/// Rows with NULLs in each column, negative values, equal keys from
/// different values, and timestamps over several years
const ROWS: &str = "INSERT INTO g VALUES \
    (1, 'ab', 3, '2023-01-01 10:00:00', 1), (2, 'AB', 13, '2023-06-30 23:59:59', 2), \
    (3, 'abc', 17, '2024-01-01 00:00:00', 3), (4, NULL, 25, '2024-02-29 12:00:00', 4), \
    (5, 'x', -7, '2024-12-31 23:59:59', 5), (6, 'xyz', NULL, '2025-01-01 00:00:00', 6), \
    (7, 'Ab', 0, NULL, 7), (8, 'abcd', 99, '1969-12-31 23:59:59', 8), \
    (9, 'x', -13, '2023-03-03 03:03:03', NULL), (10, 'xy', 41, '2024-07-07 07:07:07', 10), \
    (11, 'ab', 9, '2025-05-05 05:05:05', 11), (12, '', 12, '2024-01-01 00:00:01', 12)";

/// The statements of every context, each with its twin the hash grouping
/// answers
const CASES: &[(&str, &str)] = &[
    (
        "SELECT a / 10, COUNT(*), SUM(v) FROM g GROUP BY a / 10",
        "SELECT a / 10, COUNT(*), SUM(v) FROM g WHERE COALESCE(id, id) + 0 = id GROUP BY a / 10",
    ),
    (
        "SELECT a / 10 AS b, COUNT(*), AVG(v) FROM g GROUP BY b ORDER BY b",
        "SELECT a / 10 AS b, COUNT(*), AVG(v) FROM g WHERE COALESCE(id, id) + 0 = id GROUP BY b ORDER BY b",
    ),
    (
        "SELECT LENGTH(k), COUNT(*), MIN(v) FROM g GROUP BY LENGTH(k)",
        "SELECT LENGTH(k), COUNT(*), MIN(v) FROM g WHERE COALESCE(id, id) + 0 = id GROUP BY LENGTH(k)",
    ),
    (
        "SELECT EXTRACT(YEAR FROM ts), COUNT(*), MAX(v) FROM g GROUP BY EXTRACT(YEAR FROM ts)",
        "SELECT EXTRACT(YEAR FROM ts), COUNT(*), MAX(v) FROM g WHERE COALESCE(id, id) + 0 = id \
         GROUP BY EXTRACT(YEAR FROM ts)",
    ),
    (
        "SELECT UPPER(k), COUNT(*), SUM(v) FROM g GROUP BY UPPER(k)",
        "SELECT UPPER(k), COUNT(*), SUM(v) FROM g WHERE COALESCE(id, id) + 0 = id GROUP BY UPPER(k)",
    ),
    (
        "SELECT TIME_TRUNC('1h', COALESCE(ts, ts)), COUNT(*) FROM g \
         GROUP BY TIME_TRUNC('1h', COALESCE(ts, ts))",
        "SELECT TIME_TRUNC('1h', COALESCE(ts, ts)), COUNT(*) FROM g WHERE COALESCE(id, id) + 0 = id \
         GROUP BY TIME_TRUNC('1h', COALESCE(ts, ts))",
    ),
    (
        "SELECT k, a % 3, COUNT(*), SUM(v) FROM g GROUP BY k, a % 3",
        "SELECT k, a % 3, COUNT(*), SUM(v) FROM g WHERE COALESCE(id, id) + 0 = id GROUP BY k, a % 3",
    ),
    (
        "SELECT LOWER(k), a / 10, COUNT(*) FROM g GROUP BY LOWER(k), a / 10",
        "SELECT LOWER(k), a / 10, COUNT(*) FROM g WHERE COALESCE(id, id) + 0 = id GROUP BY LOWER(k), a / 10",
    ),
    (
        "SELECT a / 10, COUNT(*) FROM g GROUP BY a / 10 HAVING a / 10 > 0",
        "SELECT a / 10, COUNT(*) FROM g WHERE COALESCE(id, id) + 0 = id GROUP BY a / 10 HAVING a / 10 > 0",
    ),
    (
        "SELECT a % 4, SUM(v) FROM g GROUP BY a % 4 HAVING COUNT(*) > 1 ORDER BY a % 4 DESC",
        "SELECT a % 4, SUM(v) FROM g WHERE COALESCE(id, id) + 0 = id GROUP BY a % 4 HAVING COUNT(*) > 1 \
         ORDER BY a % 4 DESC",
    ),
    (
        "SELECT COALESCE(k, 'none'), COUNT(*) FROM g GROUP BY 1 ORDER BY 1",
        "SELECT COALESCE(k, 'none'), COUNT(*) FROM g WHERE COALESCE(id, id) + 0 = id GROUP BY 1 ORDER BY 1",
    ),
    (
        "SELECT CASE WHEN a < 0 THEN 'neg' ELSE 'pos' END AS s, COUNT(*) FROM g GROUP BY s",
        "SELECT CASE WHEN a < 0 THEN 'neg' ELSE 'pos' END AS s, COUNT(*) FROM g \
         WHERE COALESCE(id, id) + 0 = id GROUP BY s",
    ),
    (
        "SELECT a / 100 FROM g GROUP BY a / 100",
        "SELECT a / 100 FROM g WHERE COALESCE(id, id) + 0 = id GROUP BY a / 100",
    ),
    (
        "SELECT c * 2, COUNT(*), SUM(v) FROM g GROUP BY c * 2",
        "SELECT c * 2, COUNT(*), SUM(v) FROM g WHERE COALESCE(id, id) + 0 = id GROUP BY c * 2",
    ),
];

/// The statements under a WHERE the table runs, which only a table with
/// volumes groups
const FILTERED: &[(&str, &str)] = &[
    (
        "SELECT a / 10, SUM(v) FROM g WHERE v > 2 GROUP BY a / 10",
        "SELECT a / 10, SUM(v) FROM g WHERE v > 2 AND COALESCE(id, id) + 0 = id GROUP BY a / 10",
    ),
    (
        "SELECT k, EXTRACT(YEAR FROM ts), COUNT(*) FROM g WHERE ts >= '2024-01-01' \
         GROUP BY k, EXTRACT(YEAR FROM ts)",
        "SELECT k, EXTRACT(YEAR FROM ts), COUNT(*) FROM g WHERE ts >= '2024-01-01' \
         AND COALESCE(id, id) + 0 = id GROUP BY k, EXTRACT(YEAR FROM ts)",
    ),
];

/// A table of `ROWS` and a column added after them: hot, sealed, or sealed
/// and then written to, a row added, one moved to another key and one
/// deleted
fn open(db: Database, context: &str) -> Database {
    db.execute(
        "CREATE TABLE g (id INTEGER PRIMARY KEY, k TEXT, a INTEGER, ts TIMESTAMP, v INTEGER)",
        (),
    )
    .unwrap();
    db.execute(ROWS, ()).unwrap();
    if context != "memory" {
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    db.execute("ALTER TABLE g ADD COLUMN c INTEGER DEFAULT 7", ())
        .unwrap();
    if context == "mixed" {
        db.execute(
            "INSERT INTO g VALUES (13, 'ab', 31, '2024-06-15 11:00:00', 13, 8)",
            (),
        )
        .unwrap();
        db.execute("UPDATE g SET a = 55, k = 'q' WHERE id = 3", ())
            .unwrap();
        db.execute("DELETE FROM g WHERE id = 10", ()).unwrap();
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

/// The column names and the rows in the order given, or the error, and
/// the paths that answered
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
            // Only an ORDER BY fixes the order of the groups
            if !sql.contains("ORDER BY") {
                body.sort();
            }
            out.extend(body);
            Ok(out)
        });
    (answer, aggregate_paths_taken())
}

const RECORDED: oracle::Answers = answers!("computed_group_keys");

#[test]
fn a_computed_key_groups_in_the_table_as_recorded() {
    let dir = tempfile::tempdir().unwrap();
    let file = |name: &str| {
        Database::open(&format!(
            "file://{}/{name}?checkpoint_interval=0",
            dir.path().display()
        ))
        .unwrap()
    };
    let contexts = [
        (
            "memory",
            open(
                Database::open("memory://computed_group_keys").unwrap(),
                "memory",
            ),
        ),
        ("sealed", open(file("sealed"), "sealed")),
        ("mixed", open(file("mixed"), "mixed")),
    ];
    let mut wrong = Vec::new();
    for (context, db) in &contexts {
        let filtered = FILTERED.iter().filter(|_| *context != "memory");
        for &(sql, reference) in CASES.iter().chain(filtered) {
            let (got, taken) = run(db, sql);
            if taken != ["storage_grouped"] {
                wrong.push(format!("{context}: {sql}: took {taken:?}"));
            }
            let confirm = || {
                let (want, reference_taken) = run(db, reference);
                assert_eq!(reference_taken, ["hash_groups"], "{context}: {reference}");
                want
            };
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

/// The answers of the tests below, each its own file, since each runs in a
/// process of its own
const READS: oracle::Answers = answers!("computed_group_keys_reads");
const PREPARED: oracle::Answers = answers!("computed_group_keys_prepared");
const PER_ROW: oracle::Answers = answers!("computed_group_keys_per_row");

/// `got` checked against the answer `answers` records for `key`, which the
/// statement's hash grouping, `twin`, confirms when it is recorded
fn recorded(
    answers: &oracle::Answers,
    key: &str,
    got: &Result<Vec<String>, String>,
    twin: impl FnOnce() -> Result<Vec<String>, String>,
) {
    if let Some(error) = oracle::check_confirmed(answers, key, got, twin) {
        panic!("{error}");
    }
}

/// `sql` with a WHERE the table cannot run, which the hash grouping reads
fn hashed(sql: &str) -> String {
    match sql.contains(" WHERE ") {
        true => sql.replacen("GROUP BY", "AND COALESCE(id, id) + 0 = id GROUP BY", 1),
        false => sql.replacen("GROUP BY", "WHERE COALESCE(id, id) + 0 = id GROUP BY", 1),
    }
}

/// The answer of `hashed(sql)`, which the hash grouping gives; a run that
/// fails names no path
fn hash_answer(db: &Database, sql: &str) -> Result<Vec<String>, String> {
    let (want, taken) = run(db, &hashed(sql));
    if want.is_ok() {
        assert_eq!(taken, ["hash_groups"], "{sql}");
    }
    want
}

/// A key that overflows on row 20's `a`
const OVERFLOW: &str = "SELECT a + 9223372036854775000, COUNT(*) FROM g \
                        GROUP BY a + 9223372036854775000";

#[test]
fn a_key_is_computed_only_for_the_rows_the_statement_reads() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(
        Database::open(&format!(
            "file://{}?checkpoint_interval=0",
            dir.path().display()
        ))
        .unwrap(),
        "memory",
    );
    // Sealed in the volume of the other rows, which no zone map skips
    db.execute(
        "INSERT INTO g VALUES (20, 'big', 1000, NULL, 20, 7), (21, 'big', 1000, NULL, 21, 7)",
        (),
    )
    .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();

    // A row the WHERE drops is never keyed
    let filtered = OVERFLOW.replacen("GROUP BY", "WHERE a < 1000 GROUP BY", 1);
    let (got, taken) = run(&db, &filtered);
    assert_eq!(taken, ["storage_grouped"], "{filtered}");
    assert!(got.is_ok(), "{got:?}");
    recorded(&READS, &filtered, &got, || hash_answer(&db, &filtered));

    // A row the statement reads fails as the statement's own path fails
    let (got, taken) = run(&db, OVERFLOW);
    assert!(!taken.contains(&"storage_grouped"), "took {taken:?}");
    assert!(got.is_err(), "{got:?}");
    recorded(&READS, OVERFLOW, &got, || hash_answer(&db, OVERFLOW));

    // A deleted row is never keyed, nor a row an update moved away
    db.execute("DELETE FROM g WHERE id = 20", ()).unwrap();
    db.execute("UPDATE g SET a = 1 WHERE id = 21", ()).unwrap();
    let (got, taken) = run(&db, OVERFLOW);
    assert_eq!(taken, ["storage_grouped"]);
    assert!(got.is_ok(), "{got:?}");
    let key = format!("after the writes: {OVERFLOW}");
    recorded(&READS, &key, &got, || hash_answer(&db, OVERFLOW));
}

#[test]
fn a_computed_key_answers_in_a_transaction_and_prepared() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(
        Database::open(&format!(
            "file://{}?checkpoint_interval=0",
            dir.path().display()
        ))
        .unwrap(),
        "mixed",
    );
    let answer = |rows: stoolap::Result<stoolap::api::Rows>| -> Result<Vec<String>, String> {
        let rows = rows.map_err(|e| e.to_string())?;
        let names = format!("columns: {}", rows.columns().join("|"));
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
        body.sort();
        body.insert(0, names);
        Ok(body)
    };
    // The answer of the hash grouping, which `run` must take
    let hash = |run: &mut dyn FnMut() -> stoolap::Result<stoolap::api::Rows>| {
        reset_aggregate_paths();
        let want = answer(run());
        assert_eq!(aggregate_paths_taken(), ["hash_groups"]);
        want
    };
    const SQL: &str = "SELECT a / 10, COUNT(*), SUM(v) FROM g GROUP BY a / 10";
    const FILTERED: &str = "SELECT a / 10, COUNT(*) FROM g WHERE v > $1 GROUP BY a / 10";

    let mut tx = db.begin().unwrap();
    tx.execute("INSERT INTO g VALUES (30, 'n', 47, NULL, 30, 7)", ())
        .unwrap();
    tx.execute("UPDATE g SET a = -21 WHERE id = 11", ())
        .unwrap();
    tx.execute("DELETE FROM g WHERE id = 1", ()).unwrap();
    let got = answer(tx.query(SQL, ()));
    assert_eq!(got.as_ref().map(Vec::len), Ok(11), "{got:?}");
    let key = format!("transaction: {SQL}");
    recorded(&PREPARED, &key, &got, || {
        hash(&mut || tx.query(&hashed(SQL), ()))
    });
    tx.rollback().unwrap();

    // A prepared statement keeps its program over writes and parameters
    let statement = db.prepare(SQL).unwrap();
    let filtered = db.prepare(FILTERED).unwrap();
    for (n, low) in [(40, 0), (41, 5), (42, 100)] {
        reset_aggregate_paths();
        let got = answer(statement.query(()));
        assert_eq!(aggregate_paths_taken(), ["storage_grouped"]);
        let key = format!("prepared, row {n} not yet written: {SQL}");
        recorded(&PREPARED, &key, &got, || {
            hash(&mut || db.query(&hashed(SQL), ()))
        });
        let got = answer(filtered.query((low,)));
        let key = format!("prepared, row {n} not yet written: {FILTERED} ${low}");
        let twin = || hash(&mut || db.query(&hashed(FILTERED), (low,)));
        recorded(&PREPARED, &key, &got, twin);
        db.execute(
            &format!("INSERT INTO g VALUES ({n}, 'p', {n}, NULL, {n}, 7)"),
            (),
        )
        .unwrap();
    }

    // A key reading a parameter binds each run's, as its literal twin reads
    // the value
    const KEYED: &str = "SELECT a / $1, COUNT(*) FROM g GROUP BY a / $1";
    let keyed = db.prepare(KEYED).unwrap();
    for divisor in [10, 100, 10] {
        reset_aggregate_paths();
        let got = answer(keyed.query((divisor,)));
        assert_eq!(aggregate_paths_taken(), ["storage_grouped"], "${divisor}");
        let key = format!("prepared: {KEYED} ${divisor}");
        let twin = || hash(&mut || db.query(&hashed(KEYED), (divisor,)));
        recorded(&PREPARED, &key, &got, twin);
    }
}

#[test]
fn a_key_the_table_cannot_compute_is_grouped_by_hash() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(
        Database::open(&format!(
            "file://{}?checkpoint_interval=0",
            dir.path().display()
        ))
        .unwrap(),
        "sealed",
    );
    let declined = [
        // Two columns, and a qualified one
        "SELECT a + v, COUNT(*) FROM g GROUP BY a + v",
        "SELECT g.a / 10, COUNT(*) FROM g GROUP BY g.a / 10",
        // A function whose answer changes between calls
        "SELECT a + RANDOM(), COUNT(*) FROM g GROUP BY a + RANDOM()",
        // A HAVING naming the column outside its key
        "SELECT a / 10, COUNT(*) FROM g GROUP BY a / 10 HAVING MAX(a) > a",
        // A registered function, which may call back into the database
        // while the table holds its rows
        "SELECT COMPUTED_KEY_ECHO(a), COUNT(*) FROM g GROUP BY COMPUTED_KEY_ECHO(a)",
    ];
    // A second registration of the same function replaces the first
    let _ = global_registry().register_scalar::<KeyEcho>();
    for sql in declined {
        let (_, taken) = run(&db, sql);
        assert!(!taken.contains(&"storage_grouped"), "{sql}: took {taken:?}");
    }
}

#[test]
fn a_key_of_more_values_than_a_volume_holds_is_computed_per_row() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=0",
        dir.path().display()
    ))
    .unwrap();
    db.execute(
        "CREATE TABLE m (id INTEGER PRIMARY KEY, k TEXT, a INTEGER)",
        (),
    )
    .unwrap();
    // Past the values a volume holds the groups of, each run of a thousand
    // one group, and a last row whose `(a + 1) / 1000` overflows
    db.execute(
        "INSERT INTO m SELECT value, 'k' || CAST(value % 3 AS TEXT), value \
         FROM generate_series(0, 99999)",
        (),
    )
    .unwrap();
    db.execute(
        "INSERT INTO m VALUES (100000, 'k0', 9223372036854775807)",
        (),
    )
    .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    for sql in [
        "SELECT a / 1000, COUNT(*), SUM(id) FROM m WHERE a < 100000 GROUP BY a / 1000",
        "SELECT k, a / 1000, COUNT(*) FROM m WHERE a < 100000 GROUP BY k, a / 1000",
        "SELECT (a + 1) / 1000, COUNT(*) FROM m WHERE a < 100000 GROUP BY (a + 1) / 1000",
    ] {
        let (got, taken) = run(&db, sql);
        assert_eq!(taken, ["storage_grouped"], "{sql}");
        assert!(got.is_ok(), "{sql}: {got:?}");
        recorded(&PER_ROW, sql, &got, || hash_answer(&db, sql));
    }
    // The last row's key fails after the volume keys each row
    for sql in [
        "SELECT (a + 1) / 1000, COUNT(*) FROM m GROUP BY (a + 1) / 1000",
        "SELECT k, (a + 1) / 1000, COUNT(*) FROM m GROUP BY k, (a + 1) / 1000",
    ] {
        let (got, taken) = run(&db, sql);
        assert!(!taken.contains(&"storage_grouped"), "{sql}: took {taken:?}");
        assert!(got.is_err(), "{sql}: {got:?}");
        recorded(&PER_ROW, sql, &got, || hash_answer(&db, sql));
    }
}

#[test]
fn a_key_whose_equal_values_may_differ_is_grouped_by_hash() {
    // The lowest ids' `a` is -2, the others' 2: their keys are equal and
    // differ, 0.0 and -0.0, 2.0 and 2, and a group shows the one the
    // statement reads first. In memory, the higher id written first; a hot
    // row after one volume; a second volume; and four volumes of more rows,
    // whose runs are made in parallel
    let few: &[(i64, i64, i64)] = &[(1, 2, -2), (3, 3, 2)];
    let many: &[(i64, i64, i64)] = &[
        (1, 30_000, -2),
        (30_001, 60_000, 2),
        (60_001, 90_000, 2),
        (90_001, 120_000, 2),
    ];
    let contexts = [
        ("memory", &[(2, 2, 2), (1, 1, -2)][..], None),
        ("hot", few, Some(false)),
        ("two volumes", few, Some(true)),
        ("four volumes", many, Some(true)),
    ];
    for (context, batches, last_sealed) in contexts {
        let dir = tempfile::tempdir().unwrap();
        let db = match last_sealed {
            None => Database::open("memory://computed_group_keys_equal").unwrap(),
            Some(_) => Database::open(&format!(
                "file://{}?checkpoint_interval=0",
                dir.path().display()
            ))
            .unwrap(),
        };
        db.execute("CREATE TABLE e (id INTEGER PRIMARY KEY, a INTEGER)", ())
            .unwrap();
        for (at, &(first, last, a)) in batches.iter().enumerate() {
            db.execute(
                &format!("INSERT INTO e SELECT value, {a} FROM generate_series({first}, {last})"),
                (),
            )
            .unwrap();
            let sealed = last_sealed.is_some_and(|last| at + 1 < batches.len() || last);
            if sealed {
                db.execute("PRAGMA CHECKPOINT", ()).unwrap();
            }
        }
        let rows = batches
            .iter()
            .map(|&(first, last, _)| last - first + 1)
            .sum::<i64>();
        for (sql, shown) in [
            (
                "SELECT a * -0.0 AS k, COUNT(*) FROM e GROUP BY a * -0.0",
                format!("f:0.0|i:{rows}"),
            ),
            (
                "SELECT CASE WHEN a > 0 THEN 2 ELSE 2.0 END AS k, COUNT(*) FROM e GROUP BY k",
                format!("f:2.0|i:{rows}"),
            ),
        ] {
            let (got, taken) = run(&db, sql);
            assert!(
                !taken.contains(&"storage_grouped"),
                "{context}: {sql}: took {taken:?}"
            );
            let want = Ok(vec!["columns: k|COUNT(*)".to_string(), shown]);
            assert_eq!(got, want, "{context}: {sql}");
        }
    }
}

/// A table with `sealed` rows in a volume and `hot` rows after it
fn sealed_then_hot(sealed: &str, hot: &str) -> (tempfile::TempDir, Database) {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=0",
        dir.path().display()
    ))
    .unwrap();
    db.execute("CREATE TABLE o (k INTEGER, v INTEGER)", ())
        .unwrap();
    db.execute(&format!("INSERT INTO o VALUES {sealed}"), ())
        .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db.execute(&format!("INSERT INTO o VALUES {hot}"), ())
        .unwrap();
    (dir, db)
}

#[test]
fn a_computed_key_under_a_limit_reads_only_the_groups_it_returns() {
    // The group of key 1 overflows its sum, and a LIMIT of one group
    // returns the group of key 0 before it is read
    let (_dir, db) = sealed_then_hot("(0, 1)", "(1, 9223372036854775807), (1, 1)");
    let sql = "SELECT k + 0, SUM(v) FROM o GROUP BY k + 0 LIMIT 1";
    let (got, taken) = run(&db, sql);
    assert!(!taken.contains(&"storage_grouped"), "took {taken:?}");
    let want = Ok(vec![
        "columns: k + 0|SUM(v)".to_string(),
        "i:0|i:1".to_string(),
    ]);
    assert_eq!(got, want);
}

/// The answer of `sql`, which the table's grouping reads and then leaves to
/// the hash grouping
fn declined_by_the_table(db: &Database, sql: &str) -> Result<Vec<String>, String> {
    take_read_paths();
    let (got, taken) = run(db, sql);
    let read = take_read_paths();
    let tried = read
        .iter()
        .any(|path| path.ends_with("compute_grouped_aggregates"));
    assert!(tried, "{sql}: the table's grouping did not read: {read:?}");
    assert!(!taken.contains(&"storage_grouped"), "{sql}: took {taken:?}");
    got
}

#[test]
fn a_computed_key_fails_on_the_row_the_statement_reads_first() {
    // The volume's key overflows; the hot row's aggregate argument
    // overflows, and is read after it
    let (_dir, db) = sealed_then_hot("(9223372036854775807, 0)", "(0, 9223372036854775807)");
    let sql = "SELECT k + 1, COUNT(v * 2) FROM o GROUP BY k + 1";
    let got = declined_by_the_table(&db, sql);
    let want = "type error: Integer overflow in arithmetic operation: 9223372036854775807 and 1";
    assert_eq!(got, Err(want.to_string()));

    // The same rows in two volumes, the newer read after the older
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let got = declined_by_the_table(&db, sql);
    assert_eq!(got, Err(want.to_string()), "two volumes");

    // Four volumes of more rows, whose runs are made in parallel: the
    // oldest holds the key that overflows, the newest the argument
    let (_dir, db) = sealed_then_hot("(9223372036854775807, 0)", "(0, 0)");
    for at in 0..3 {
        let last = if at == 2 { 9223372036854775807i64 } else { 0 };
        db.execute(
            "INSERT INTO o SELECT value % 7, 0 FROM generate_series(1, 35000)",
            (),
        )
        .unwrap();
        db.execute(&format!("INSERT INTO o VALUES (1, {last})"), ())
            .unwrap();
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    // As many volumes and rows as a parallel read takes
    let volumes = db.query("PRAGMA VOLUME_STATS", ()).unwrap().count();
    assert!(volumes >= 4, "{volumes} volumes");
    let rows = db.query("SELECT COUNT(*) FROM o", ()).unwrap();
    let rows: i64 = rows.map(|row| row.unwrap().get::<i64>(0).unwrap()).sum();
    assert!(rows >= 100_000, "{rows} rows");
    let got = declined_by_the_table(&db, sql);
    assert_eq!(got, Err(want.to_string()), "four volumes");
}

/// A table in memory with `rows`, written one statement each in the order
/// given, which its own read follows and the hash grouping's does not
fn written_in_order(name: &str, columns: &str, rows: &[&str]) -> Database {
    let db = Database::open(&format!("memory://computed_group_keys_{name}")).unwrap();
    db.execute(&format!("CREATE TABLE w ({columns})"), ())
        .unwrap();
    for row in rows {
        db.execute(&format!("INSERT INTO w VALUES {row}"), ())
            .unwrap();
    }
    db
}

#[test]
fn a_computed_key_beside_a_value_whose_equals_may_differ_is_grouped_by_hash() {
    // A FLOAT key column and a FLOAT MIN, -0.0 written before 0.0
    let db = written_in_order(
        "float",
        "id INTEGER PRIMARY KEY, k INTEGER, f FLOAT",
        &["(2, 1, -0.0)", "(1, 1, 0.0)"],
    );
    for (sql, want) in [
        (
            "SELECT k + 0, f, COUNT(*) FROM w GROUP BY k + 0, f",
            ["columns: k + 0|f|COUNT(*)", "i:1|f:0.0|i:2"],
        ),
        (
            "SELECT k + 0, MIN(f) FROM w GROUP BY k + 0",
            ["columns: k + 0|MIN(f)", "i:1|f:0.0"],
        ),
    ] {
        let (got, taken) = run(&db, sql);
        assert!(!taken.contains(&"storage_grouped"), "{sql}: took {taken:?}");
        assert_eq!(got, Ok(want.map(String::from).to_vec()), "{sql}");
    }
    // The plan names no grouping the table declines for every row it holds,
    // and does name it for a MIN the table may group
    let plan = |sql: &str| {
        let rows = db.query(&format!("EXPLAIN {sql}"), ()).unwrap();
        let lines = rows.map(|row| row.unwrap().get::<String>(0).unwrap());
        lines.collect::<Vec<_>>().join("\n")
    };
    let float = plan("SELECT k + 0, MIN(f) FROM w GROUP BY k + 0");
    assert!(!float.contains("StorageGrouped"), "{float}");
    let integer = plan("SELECT k + 0, MIN(id) FROM w GROUP BY k + 0");
    assert!(integer.contains("StorageGrouped"), "{integer}");
    // A qualified column is the one its bare name finds
    let float = plan("SELECT k + 0, MIN(a.f) FROM w AS a GROUP BY k + 0");
    assert!(!float.contains("StorageGrouped"), "{float}");
    let sql = "SELECT k + 0, MIN(a.id) FROM w AS a GROUP BY k + 0";
    let integer = plan(sql);
    assert!(integer.contains("StorageGrouped"), "{integer}");
    let (_, taken) = run(&db, sql);
    assert!(taken.contains(&"storage_grouped"), "took {taken:?}");

    // A MIN over an expression giving 2.0 in the volume and 2 in the hot rows
    let (_dir, db) = sealed_then_hot("(1, -1)", "(1, 1)");
    let sql = "SELECT k + 0, MIN(CASE WHEN v > 0 THEN 2 ELSE 2.0 END) AS m FROM o GROUP BY k + 0";
    let (got, taken) = run(&db, sql);
    assert!(!taken.contains(&"storage_grouped"), "took {taken:?}");
    let want = ["columns: k + 0|m", "i:1|f:2.0"];
    assert_eq!(got, Ok(want.map(String::from).to_vec()));
}

#[test]
fn a_computed_key_giving_nulls_of_two_types_is_grouped_by_hash() {
    // Row 2's key is a TEXT NULL, row 1's an untyped one, written after it
    let db = written_in_order(
        "nulls",
        "id INTEGER PRIMARY KEY, a INTEGER",
        &["(2, 1)", "(1, NULL)"],
    );
    let sql = "SELECT CASE WHEN a > 0 THEN CAST(NULL AS TEXT) END AS g, COUNT(*) FROM w \
               GROUP BY CASE WHEN a > 0 THEN CAST(NULL AS TEXT) END";
    reset_aggregate_paths();
    let shown: Vec<String> = db
        .query(sql, ())
        .unwrap()
        .map(|row| format!("{:?}", row.unwrap().get_value(0).unwrap()))
        .collect();
    let taken = aggregate_paths_taken();
    assert!(!taken.contains(&"storage_grouped"), "took {taken:?}");
    assert_eq!(shown, ["Null(Null)"]);
}

#[test]
fn a_computed_key_fails_on_the_call_the_statement_reads_first() {
    // Two rows' arguments overflow, the higher id written first
    let db = written_in_order(
        "argument",
        "id INTEGER PRIMARY KEY, k INTEGER, v INTEGER",
        &["(2, 1, 9223372036854775807)", "(1, 1, 9223372036854775000)"],
    );
    let sql = "SELECT k + 0, COUNT(v * 2) FROM w GROUP BY k + 0";
    let got = declined_by_the_table(&db, sql);
    let want = "expression evaluation failed: COUNT(v * 2): type error: Integer overflow in \
                arithmetic operation: 9223372036854775000 and 2";
    assert_eq!(got, Err(want.to_string()));

    // Two groups' sums pass the range only once each is added up
    let (_dir, db) = sealed_then_hot(
        "(1, 9223372036854775807), (1, 1)",
        "(2, 9223372036854775807), (2, 2)",
    );
    let sql = "SELECT k + 0, SUM(v) FROM o GROUP BY k + 0";
    let got = declined_by_the_table(&db, sql);
    let want = "type error: Integer overflow in SUM: 9223372036854775808 is outside the \
                INTEGER range";
    assert_eq!(got, Err(want.to_string()));
}

#[test]
fn a_computed_key_fails_where_the_statements_read_does() {
    // A WHERE whose left term is UNKNOWN runs its right one, which
    // overflows (#1372)
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=0",
        dir.path().display()
    ))
    .unwrap();
    db.execute(
        "CREATE TABLE u (id INTEGER PRIMARY KEY, a INTEGER, b INTEGER)",
        (),
    )
    .unwrap();
    db.execute("INSERT INTO u VALUES (1, NULL, 9223372036854775807)", ())
        .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let sql = "SELECT id + 1, COUNT(*) FROM u WHERE a * 2 > 0 AND b * 2 > 0 GROUP BY id + 1";
    let (got, taken) = run(&db, sql);
    assert!(!taken.contains(&"storage_grouped"), "took {taken:?}");
    let want = "type error: Integer overflow in arithmetic operation: 9223372036854775807 and 2";
    assert_eq!(got, Err(want.to_string()));

    // A FLOAT sum that passes the range in key order and not in the order
    // the rows were written (#1373)
    let db = written_in_order(
        "float_sum",
        "id INTEGER PRIMARY KEY, k INTEGER, v FLOAT",
        &["(1, 0, 1e308)", "(3, 0, -1e308)", "(2, 0, 1e308)"],
    );
    for sql in [
        "SELECT k + 0, SUM(v) FROM w GROUP BY k + 0",
        "SELECT k + 0, AVG(v) FROM w GROUP BY k + 0",
    ] {
        let (got, taken) = run(&db, sql);
        assert!(!taken.contains(&"storage_grouped"), "{sql}: took {taken:?}");
        assert!(
            got.as_ref()
                .is_err_and(|error| error.contains("Float overflow")),
            "{sql}: {got:?}"
        );
    }
}

#[test]
fn a_where_value_that_fails_is_raised_by_the_rows_it_reads() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=0",
        dir.path().display()
    ))
    .unwrap();
    for sql in [
        "CREATE TABLE u (id INTEGER PRIMARY KEY, a INTEGER)",
        "INSERT INTO u VALUES (1, NULL)",
        "PRAGMA CHECKPOINT",
    ] {
        db.execute(sql, ()).unwrap();
    }
    // The bound overflows; the table would drop row 1 on `a < id` first
    let want = "type error: Integer overflow in arithmetic operation: 9223372036854775807 and 1";
    for sql in [
        "SELECT id + 1, COUNT(*) FROM u WHERE id < (9223372036854775807 + 1) AND a < id \
         GROUP BY id + 1",
        "SELECT id, COUNT(*) FROM u WHERE id < (9223372036854775807 + 1) AND a < id GROUP BY id",
        "SELECT COUNT(*) FROM u WHERE id < (9223372036854775807 + 1) AND a < id",
    ] {
        let (got, taken) = run(&db, sql);
        assert_eq!(got, Err(want.to_string()), "{sql}: took {taken:?}");
    }
    // A bound that does not fail is the table's
    db.execute("INSERT INTO u VALUES (2, 1)", ()).unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    // and so is arithmetic on each row's values
    for sql in [
        "SELECT id + 1, COUNT(*) FROM u WHERE id < (100 + 1) AND a < id GROUP BY id + 1",
        "SELECT id + 1, COUNT(*) FROM u WHERE a * 2 > 0 GROUP BY id + 1",
    ] {
        let (got, taken) = run(&db, sql);
        let rows = ["columns: id + 1|COUNT(*)", "i:3|i:1"];
        assert_eq!(got, Ok(rows.map(String::from).to_vec()), "{sql}");
        assert_eq!(taken, ["storage_grouped"], "{sql}");
    }
    // With no row to read, no row raises it
    db.execute("DELETE FROM u", ()).unwrap();
    let sql = "SELECT id + 1, COUNT(*) FROM u WHERE id < (9223372036854775807 + 1) GROUP BY id + 1";
    let (got, _) = run(&db, sql);
    assert_eq!(got, Ok(vec!["columns: id + 1|COUNT(*)".to_string()]));
}
