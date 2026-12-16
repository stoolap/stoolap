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

//! A table function read by a join side or by a subquery's LIMIT cut,
//! registered again with its columns in another order, fails as a changed
//! schema, never reading a column by its old position, also when the
//! subquery's WHERE holds for no row. The only test of
//! this binary: it registers a function process-wide

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use stoolap::core::{Result, Row, Value};
use stoolap::functions::global_registry;
use stoolap::functions::tvf::{HeldRows, TableValuedFunction, TvfRows};
use stoolap::Database;

/// The calls of [`MyRows::generate`]
static GENERATED: AtomicUsize = AtomicUsize::new(0);

/// One row, `n` = 1 and `v` = 99, its columns swapped when `.0`
struct MyRows(bool);

impl TableValuedFunction for MyRows {
    fn name(&self) -> &str {
        "MY_ROWS"
    }

    fn column_names(&self) -> Vec<String> {
        match self.0 {
            false => vec!["n".into(), "v".into()],
            true => vec!["v".into(), "n".into()],
        }
    }

    fn generate(&self, _args: &[Value], _limit: Option<usize>) -> Result<Box<dyn TvfRows>> {
        GENERATED.fetch_add(1, Ordering::Relaxed);
        let (n, v) = (Value::Integer(1), Value::Integer(99));
        let values = match self.0 {
            false => vec![n, v],
            true => vec![v, n],
        };
        Ok(Box::new(HeldRows::new(vec![Row::from_values(values)])))
    }
}

#[test]
fn a_table_function_registered_again_reads_no_column_by_its_old_place() {
    global_registry()
        .register_tvf("MY_ROWS", Arc::new(|| Box::new(MyRows(false))))
        .unwrap();
    let db = Database::open("memory://join_side_function_columns").unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (1)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    // A join side, then subqueries whose table function is cut by their
    // LIMIT, each answering 1 while `n` is read from its own column; a
    // WHERE that holds for no row answers NULL, its function making no row
    let sqls = [
        ("SELECT s.n FROM MY_ROWS() AS s JOIN t ON t.id = s.n LIMIT 1", Some(1)),
        ("SELECT (SELECT n FROM MY_ROWS() LIMIT 1) FROM t", Some(1)),
        ("SELECT (SELECT n FROM MY_ROWS() WHERE n = t.id LIMIT 1) FROM t", Some(1)),
        ("SELECT (SELECT n FROM MY_ROWS() WHERE n <> t.id + 5 LIMIT 1) FROM t", Some(1)),
        ("SELECT CASE WHEN EXISTS (SELECT 1 FROM MY_ROWS() WHERE n = 1 LIMIT 1) THEN 1 END FROM t", Some(1)),
        ("SELECT CASE WHEN t.id IN (SELECT n FROM MY_ROWS() LIMIT 1) THEN 1 END FROM t", Some(1)),
        ("SELECT (SELECT n FROM MY_ROWS() WHERE FALSE LIMIT 1) FROM t", None),
        ("SELECT (SELECT n FROM MY_ROWS() WHERE NULL AND n = t.id LIMIT 1) FROM t", None),
    ];
    let statements: Vec<_> = sqls
        .iter()
        .map(|(sql, _)| db.prepare(sql).unwrap())
        .collect();
    let run = |statement: &stoolap::Statement| -> std::result::Result<Vec<Option<i64>>, String> {
        let rows = statement.query(()).map_err(|e| e.to_string())?;
        rows.map(|row| {
            row.map_err(|e| e.to_string())?
                .get::<Option<i64>>(0)
                .map_err(|e| e.to_string())
        })
        .collect()
    };
    let first: Vec<_> = statements
        .iter()
        .map(|statement| {
            let before = GENERATED.load(Ordering::Relaxed);
            (run(statement), GENERATED.load(Ordering::Relaxed) - before)
        })
        .collect();
    global_registry()
        .register_tvf("MY_ROWS", Arc::new(|| Box::new(MyRows(true))))
        .unwrap();
    for (((sql, want), statement), (first, generated)) in sqls.iter().zip(&statements).zip(first) {
        let again = run(statement);
        let changed = again.as_ref().is_err_and(|e| e.contains("schema changed"));
        assert!(
            first == Ok(vec![*want]) && changed && (want.is_some() || generated == 0),
            "{sql}: {first:?} after {generated} calls, then with its columns swapped {again:?}"
        );
    }
}
