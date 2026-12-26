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
use crate::core::{Error, Value};
use crate::executor::context::ExecutionContext;
use crate::executor::Executor;
use crate::parser::ast::*;
use crate::storage::mvcc::engine::MVCCEngine;
use std::sync::Arc;

fn create_test_executor() -> Executor {
    let engine = MVCCEngine::in_memory();
    engine.open_engine().unwrap();
    Executor::new(Arc::new(engine))
}

#[test]
fn every_listed_pragma_and_set_name_is_one_the_statement_takes() {
    let executor = create_test_executor();
    let statements = (Executor::PRAGMA_NAMES
        .iter()
        .map(|name| format!("PRAGMA {name}")))
    .chain(
        Executor::SET_NAMES
            .iter()
            .map(|name| format!("SET {name} = 'SNAPSHOT'")),
    );
    for sql in statements {
        if let Err(error) = executor.execute(&sql) {
            assert!(!error.to_string().contains("unknown"), "{sql}: {error}");
        }
    }
}

#[test]
fn test_show_tables() {
    let executor = create_test_executor();

    executor
        .execute("CREATE TABLE test (id INTEGER PRIMARY KEY)")
        .unwrap();

    let mut result = executor.execute("SHOW TABLES").unwrap();
    assert_eq!(result.columns().len(), 1);

    let mut found = false;
    while result.next() {
        let row = result.row();
        if let Some(Value::Text(name)) = row.get(0)
            && &**name == "test"
        {
            found = true;
        }
    }
    assert!(found);
}

/// `last_error` is the last `next`'s: the error of a row a streaming read
/// judged in the call is not told before the rows that come first, and once
#[test]
fn an_error_met_in_the_call_is_told_at_the_row_that_raised_it() {
    let executor = create_test_executor();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, note TEXT)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (1, '1'), (2, '1'), (3, 'bad'), (4, '1')",
        "INSERT INTO u VALUES (1)",
    ] {
        executor.execute(sql).unwrap();
    }
    for item in ["t.id", "t.*", "DISTINCT t.id", "DISTINCT t.*"] {
        // No row needs the set, so the call reads on to the third row's cast
        let sql = format!(
            "SELECT {item} FROM t \
             WHERE CAST(t.note AS INTEGER) = 1 OR t.id IN (SELECT id + 10 FROM u)"
        );
        let mut rows = executor.execute(&sql).unwrap();
        for id in [1, 2] {
            assert!(rows.next(), "{sql}");
            assert!(rows.last_error().is_none(), "row {id}: {sql}");
            assert_eq!(rows.row().get(0), Some(&Value::Integer(id)), "{sql}");
        }
        assert!(!rows.next(), "{sql}");
        let error = rows.last_error().map(|error| error.to_string());
        assert!(error.is_some_and(|error| error.contains("bad")), "{sql}");
        assert!(rows.last_error().is_none() && !rows.next(), "{sql}");
        assert!(rows.last_error().is_none(), "{sql}");
    }
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_statement_snapshot_is_protected_with_its_sequence() {
    let engine = Arc::new(MVCCEngine::in_memory());
    engine.open_engine().unwrap();
    let executor = Executor::new(Arc::clone(&engine));
    executor
        .execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)")
        .unwrap();
    executor.execute("INSERT INTO t VALUES (1, 0)").unwrap();
    let writer = Executor::new(Arc::clone(&engine));
    crate::storage::failpoints::mvcc::after_transaction_begun(move || {
        writer.execute("UPDATE t SET v = 10 WHERE id = 1").unwrap();
    });
    let snapshot = executor
        .new_statement_snapshot(crate::core::IsolationLevel::SnapshotIsolation, None)
        .unwrap();
    let rows = snapshot
        .get_table("t")
        .unwrap()
        .collect_rows_by_ids(&[1])
        .unwrap();
    let seen: Vec<Value> = rows
        .iter()
        .map(|(_, row)| row.get(1).cloned().unwrap())
        .collect();
    assert_eq!(
        seen,
        vec![Value::Integer(0)],
        "the statement snapshot saw a commit made after its sequence"
    );
}

#[test]
fn a_view_named_for_a_run_runs_under_the_call_deadline() {
    let engine = Arc::new(MVCCEngine::in_memory());
    engine.open_engine().unwrap();
    let executor = Executor::new(Arc::clone(&engine));
    executor
        .execute("CREATE TABLE big (id INTEGER PRIMARY KEY, k INTEGER)")
        .unwrap();
    let view = "SELECT k, COUNT(*) AS c FROM big GROUP BY k".to_string();
    engine.create_view("v", view, None, false).unwrap();
    let Statement::Select(select) = crate::parser::parse_sql(
        "WITH w AS (SELECT * FROM v) SELECT * FROM w JOIN w AS x ON w.k = x.k",
    )
    .unwrap()
    .remove(0) else {
        panic!("not a SELECT");
    };
    let with = select.with.as_ref().unwrap();
    let mut passed = ExecutionContext::new();
    passed.set_deadline(Some(crate::common::time_compat::Instant::now()));
    let run = executor.named_ctes(with, Some(&passed));
    assert!(
        matches!(run, Err(Error::QueryCancelled)),
        "a view run to name its columns outlived the deadline: {:?}",
        run.map(|_| ())
    );
    assert!(executor.named_ctes(with, None).is_ok());
}
