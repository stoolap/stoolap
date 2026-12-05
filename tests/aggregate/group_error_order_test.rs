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

//! A grouping that fails on more than one group raises the error of the
//! group the statement's rows give first, whether the table groups the rows
//! or the scan does

use std::sync::atomic::{AtomicI64, Ordering};

use stoolap::core::Value;
use stoolap::functions::scalar::SleepFunction;
use stoolap::functions::{global_registry, FunctionInfo, ScalarFunction};
use stoolap::Database;

use crate::oracle;

fn rows(db: &Database, sql: &str) -> Result<Vec<String>, String> {
    let rows = db.query(sql, ()).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for row in rows {
        let row = row.map_err(|e| e.to_string())?;
        let cells = (0..row.len()).map(|i| format!("{:?}", row.get_value(i).unwrap()));
        out.push(cells.collect::<Vec<_>>().join("|"));
    }
    out.sort();
    Ok(out)
}

const RECORDED: oracle::Answers = answers!("group_error_order");

/// The first group in the rows' order is sealed, the other one hot and
/// first in the index's order
#[test]
fn a_failing_group_raises_the_error_of_the_first_group_read() {
    let mut wrong = Vec::new();
    for context in ["memory", "file"] {
        let dir = tempfile::tempdir().unwrap();
        let dsn = match context {
            "memory" => "memory://group_error_order".to_string(),
            _ => format!("file://{}?checkpoint_interval=0", dir.path().display()),
        };
        let db = Database::open(&dsn).unwrap();
        for sql in [
            "CREATE TABLE t (k INTEGER, v INTEGER)",
            "CREATE TABLE s (k INTEGER, v INTEGER)",
            "CREATE INDEX s_k ON s(k)",
            "INSERT INTO t VALUES (9223372036854775807, 9223372036854775807), \
             (9223372036854775807, 1)",
            "INSERT INTO s VALUES (9223372036854775807, 9223372036854775807), \
             (9223372036854775807, 1)",
            "CREATE TABLE u (k INTEGER, v INTEGER)",
            "INSERT INTO u VALUES (1, 1)",
            "PRAGMA CHECKPOINT",
            "INSERT INTO u VALUES (2, 9223372036854775807), (2, 1)",
            "INSERT INTO t VALUES (9223372036854775806, 9223372036854775807), \
             (9223372036854775806, 2)",
            "INSERT INTO s VALUES (9223372036854775806, 9223372036854775807), \
             (9223372036854775806, 2)",
        ] {
            db.execute(sql, ()).unwrap();
        }
        for sql in [
            "SELECT k, MAX(k) FROM t GROUP BY k HAVING MAX(k) * 2 > 0",
            "SELECT k, SUM(v) FROM t GROUP BY k",
            "SELECT k, COUNT(*) FROM s GROUP BY k HAVING k * 2 > 0",
            "SELECT k, COUNT(*) FROM s GROUP BY k HAVING k * 2 > 0 LIMIT 5",
            "SELECT k, SUM(v) FROM s GROUP BY k LIMIT 5",
            // The scan stops at the first group, before the one that fails
            "SELECT k, SUM(v) FROM u GROUP BY k LIMIT 1",
        ] {
            let got = rows(&db, sql);
            let confirm = || {
                let at = sql.find(" GROUP BY").unwrap();
                rows(
                    &db,
                    &format!("{} WHERE RANDOM() >= 0{}", &sql[..at], &sql[at..]),
                )
            };
            let key = format!("{context}: {sql}");
            if let Some(error) = oracle::check_confirmed(&RECORDED, &key, &got, confirm) {
                wrong.push(error);
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

static DRAWS: AtomicI64 = AtomicI64::new(0);

/// TEXT that reads as no INTEGER at its first call, then as 7
#[derive(Default)]
struct FirstBad;

impl ScalarFunction for FirstBad {
    fn name(&self) -> &str {
        "GROUP_ERROR_FIRST_BAD"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo {
            name: "GROUP_ERROR_FIRST_BAD".into(),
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

/// A statement drawing per call keeps the error of its first draw, as the
/// scan would draw again
#[test]
fn a_grouping_drawing_per_call_is_not_drawn_again_after_its_error() {
    let _ = global_registry().register_scalar::<FirstBad>();
    let db = Database::open("memory://group_error_order_per_call").unwrap();
    for sql in [
        "CREATE TABLE s (k INTEGER, v INTEGER)",
        "CREATE INDEX s_k ON s(k)",
        "INSERT INTO s VALUES (1, 1), (2, 2)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    // Called in the HAVING itself, and in a subquery, which the statement
    // holds as a prepared block
    for sql in [
        "SELECT k FROM s GROUP BY k HAVING CAST(GROUP_ERROR_FIRST_BAD() AS INTEGER) > 0",
        "SELECT k FROM s GROUP BY k \
         HAVING (SELECT CAST(GROUP_ERROR_FIRST_BAD() AS INTEGER) WHERE s.k > 0) > 0",
    ] {
        DRAWS.store(0, Ordering::Relaxed);
        let error = "type error: cannot cast TEXT 'bad' to INTEGER".to_string();
        assert_eq!(rows(&db, sql), Err(error), "{sql}");
        assert_eq!(DRAWS.load(Ordering::Relaxed), 1, "{sql}");
    }
}

/// A grouping the deadline stops is not read again by the scan, which
/// charges no deadline at the table's grouping and would answer
#[cfg(feature = "test-failpoints")]
#[test]
fn a_cancelled_grouping_is_not_read_again() {
    use stoolap::executor::DeadlineSite;
    use stoolap::test_failpoints::{keep_deadlines, pass_deadline_at, FailpointGuard};

    let _guard = FailpointGuard::new();
    let db = Database::open("memory://group_error_order_cancel").unwrap();
    for sql in [
        "PRAGMA QUERY_TIMEOUT = 60000",
        "CREATE TABLE t (k INTEGER, v INTEGER)",
        "INSERT INTO t VALUES (1, 1), (2, 2)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let sql = "SELECT k, SUM(v) FROM t GROUP BY k HAVING k > 0";
    pass_deadline_at(DeadlineSite::StorageAggregate);
    let answer = rows(&db, sql);
    keep_deadlines();
    assert_eq!(answer, Err("query cancelled".into()));
}
