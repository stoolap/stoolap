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

//! Closing a table function's rows releases the function's cursor and
//! gives no row after it

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use stoolap::core::{Result, Row, Value};
use stoolap::functions::global_registry;
use stoolap::functions::tvf::{TableValuedFunction, TvfRows};
use stoolap::Database;

#[derive(Default)]
struct Counts {
    reads: AtomicUsize,
    released: AtomicUsize,
}

/// The values 1, 2, 3, with reads and cursor drops counted by the test.
struct Counted(&'static str, Arc<Counts>);

struct CountedRows(i64, Arc<Counts>);

impl TvfRows for CountedRows {
    fn next_into(&mut self, row: &mut Row) -> Result<bool> {
        self.1.reads.fetch_add(1, Ordering::SeqCst);
        if self.0 == 3 {
            return Ok(false);
        }
        self.0 += 1;
        *row = Row::from_values(vec![Value::Integer(self.0)]);
        Ok(true)
    }
}

impl Drop for CountedRows {
    fn drop(&mut self) {
        self.1.released.fetch_add(1, Ordering::SeqCst);
    }
}

impl TableValuedFunction for Counted {
    fn name(&self) -> &str {
        self.0
    }

    fn column_names(&self) -> Vec<String> {
        vec!["n".into()]
    }

    fn generate(&self, _args: &[Value], _limit: Option<usize>) -> Result<Box<dyn TvfRows>> {
        Ok(Box::new(CountedRows(0, Arc::clone(&self.1))))
    }
}

fn register_counted(name: &'static str) -> Arc<Counts> {
    let counts = Arc::new(Counts::default());
    let factory = Arc::clone(&counts);
    global_registry()
        .register_tvf(
            name,
            Arc::new(move || Box::new(Counted(name, Arc::clone(&factory)))),
        )
        .unwrap();
    counts
}

#[test]
fn closing_a_table_functions_rows_releases_its_cursor() {
    let counts = register_counted("CLOSE_COUNTED_ROWS");
    let db = Database::open("memory://table_function_close").unwrap();
    let sql = "SELECT * FROM CLOSE_COUNTED_ROWS()";

    let mut rows = db.query(sql, ()).unwrap();
    assert!(rows.next().is_some());
    let before = counts.released.load(Ordering::SeqCst);
    rows.close();
    assert_eq!(
        counts.released.load(Ordering::SeqCst),
        before + 1,
        "the cursor outlived Rows::close"
    );
    drop(rows);

    let executor = stoolap::Executor::new(Arc::clone(db.engine()));
    let mut result = executor.execute(sql).unwrap();
    assert!(result.next());
    result.close().unwrap();
    assert!(!result.next(), "a closed result gave a row");
}

#[test]
fn a_join_does_not_read_a_cursor_that_ignores_a_zero_limit_hint() {
    let counts = register_counted("ZERO_JOIN_COUNTED_ROWS");
    let db = Database::open("memory://table_function_zero_join_cursor").unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1)", ()).unwrap();
    for sql in [
        "SELECT s.n FROM ZERO_JOIN_COUNTED_ROWS() s CROSS JOIN t ORDER BY s.n LIMIT 0",
        "SELECT s.n FROM ZERO_JOIN_COUNTED_ROWS() s CROSS JOIN t CROSS JOIN t AS u LIMIT 0",
        "SELECT s.n FROM ZERO_JOIN_COUNTED_ROWS((SELECT 1)) s CROSS JOIN t ORDER BY s.n LIMIT 0",
    ] {
        let before = counts.released.load(Ordering::SeqCst);
        let mut rows = db.query(sql, ()).unwrap();
        assert!(rows.next().is_none(), "{sql}");
        assert_eq!(counts.reads.load(Ordering::SeqCst), 0, "{sql}");
        assert_eq!(counts.released.load(Ordering::SeqCst), before + 1, "{sql}");
    }
    let sql = "SELECT s.n FROM ZERO_JOIN_COUNTED_ROWS() s CROSS JOIN t ORDER BY s.n LIMIT 1";
    let mut rows = db.query(sql, ()).unwrap();
    assert_eq!(rows.next().unwrap().unwrap().get::<i64>(0).unwrap(), 1);
    assert!(rows.next().is_none());
    assert!(counts.reads.load(Ordering::SeqCst) > 0, "{sql}");
}
