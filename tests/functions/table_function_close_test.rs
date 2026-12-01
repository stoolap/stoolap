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

static RELEASED: AtomicUsize = AtomicUsize::new(0);

/// The values 1, 2, 3, counting its cursors dropped in RELEASED
struct Counted;

struct CountedRows(i64);

impl TvfRows for CountedRows {
    fn next_into(&mut self, row: &mut Row) -> Result<bool> {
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
        RELEASED.fetch_add(1, Ordering::SeqCst);
    }
}

impl TableValuedFunction for Counted {
    fn name(&self) -> &str {
        "CLOSE_COUNTED_ROWS"
    }

    fn column_names(&self) -> Vec<String> {
        vec!["n".into()]
    }

    fn generate(&self, _args: &[Value], _limit: Option<usize>) -> Result<Box<dyn TvfRows>> {
        Ok(Box::new(CountedRows(0)))
    }
}

#[test]
fn closing_a_table_functions_rows_releases_its_cursor() {
    global_registry()
        .register_tvf("CLOSE_COUNTED_ROWS", Arc::new(|| Box::new(Counted)))
        .unwrap();
    let db = Database::open("memory://table_function_close").unwrap();
    let sql = "SELECT * FROM CLOSE_COUNTED_ROWS()";

    let mut rows = db.query(sql, ()).unwrap();
    assert!(rows.next().is_some());
    let before = RELEASED.load(Ordering::SeqCst);
    rows.close();
    assert_eq!(
        RELEASED.load(Ordering::SeqCst),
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
