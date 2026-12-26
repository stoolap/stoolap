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

use super::*;
use crate::core::{Row, RowVec, Value};
use crate::executor::context::ExecutionContext;
use crate::expr::subquery::has_subqueries;
use crate::parser::ast::*;
use crate::parser::expr_key::ExprKey;
use crate::parser::reads::is_aggregate_function;
use crate::storage::mvcc::engine::MVCCEngine;
use std::sync::Arc;

fn create_test_executor() -> Executor {
    let engine = MVCCEngine::in_memory();
    engine.open_engine().unwrap();
    Executor::new(Arc::new(engine))
}

fn setup_test_data(executor: &Executor) {
    executor
        .execute("CREATE TABLE sales (id INTEGER PRIMARY KEY, category TEXT, amount INTEGER)")
        .unwrap();
    executor
        .execute("INSERT INTO sales VALUES (1, 'electronics', 100)")
        .unwrap();
    executor
        .execute("INSERT INTO sales VALUES (2, 'electronics', 200)")
        .unwrap();
    executor
        .execute("INSERT INTO sales VALUES (3, 'clothing', 50)")
        .unwrap();
    executor
        .execute("INSERT INTO sales VALUES (4, 'clothing', 75)")
        .unwrap();
}

#[test]
fn a_group_value_a_hidden_item_carries_is_not_carried_again_for_the_sort() {
    let executor = create_test_executor();
    let carried = |sql: &str| {
        let mut statements = crate::parser::parse_sql(sql).unwrap();
        let Statement::Select(stmt) = statements.remove(0) else {
            panic!("{sql} is no SELECT");
        };
        let classification = crate::executor::query_classification::get_classification(&stmt);
        let keyed = Executor::with_distinct_on_items(&stmt, &classification);
        let stmt = keyed.as_ref().unwrap_or(&stmt);
        let columns = ["id", "a"].map(String::from);
        let items = executor.parse_group_by(stmt, &columns).unwrap();
        let (aggregations, _) = executor.parse_aggregations(stmt, None).unwrap();
        let slots = aggregate_slot_keys(&items, &aggregations, &[]);
        let hidden = (stmt.columns.iter())
            .filter(|item| {
                matches!(item, Expression::Aliased(aliased)
                        if ExprKey::from_hidden_column_name(&aliased.alias.value).is_some())
            })
            .count();
        (hidden, sort_key_call_slots(stmt, &slots).len())
    };
    for (sql, want) in [
        // The key's a % 4 rides as a hidden item, once
        (
            "SELECT DISTINCT ON (r + a % 4) COUNT(*) % 5 AS r FROM t GROUP BY a % 4",
            (1, 0),
        ),
        (
            "SELECT DISTINCT ON (r + SUM(a)) COUNT(*) % 5 AS r FROM t GROUP BY a % 4",
            (1, 0),
        ),
        // No item carries what only the ORDER BY key reads
        (
            "SELECT COUNT(*) % 5 AS r FROM t GROUP BY a % 4 ORDER BY r + a % 4",
            (0, 1),
        ),
    ] {
        assert_eq!(carried(sql), want, "{sql}");
    }
}

/// How often the rows the sort reads hold the value of each group item
/// and aggregate of `sql`, by its name
fn held_for_the_sort(executor: &Executor, sql: &str) -> Vec<(String, usize)> {
    let mut statements = crate::parser::parse_sql(sql).unwrap();
    let Statement::Select(stmt) = statements.remove(0) else {
        panic!("{sql} is no SELECT");
    };
    let classification = crate::executor::query_classification::get_classification(&stmt);
    let keyed = Executor::with_distinct_on_items(&stmt, &classification);
    let mut stmt = keyed.unwrap_or(stmt);
    // A key's subquery that rides as an item gives its value there
    for item in &mut stmt.columns {
        if let Expression::Aliased(aliased) = item
            && has_subqueries(&aliased.expression)
        {
            *aliased.expression = Expression::NullLiteral(NullLiteral {
                token: aliased.token.clone(),
            });
        }
    }
    let stmt = &stmt;
    let from = ["id", "a"].map(String::from);
    let items = executor.parse_group_by(stmt, &from).unwrap();
    let (aggregations, _) = executor.parse_aggregations(stmt, None).unwrap();
    let names = items.iter().map(|item| match item {
        GroupByItem::Column(name) => name.clone(),
        GroupByItem::Expression { display_name, .. } => display_name.to_string(),
    });
    let columns: Vec<String> = names
        .chain(aggregations.iter().map(|agg| agg.get_column_name()))
        .collect();
    // Values no item computes from another
    let values: Vec<Value> = (0..columns.len() as i64)
        .map(|at| Value::Integer(1001 + at))
        .collect();
    let row = Row::from_values(values.clone());
    let ctx = ExecutionContext::new();
    let mut result = if classification.has_window_functions {
        let mut slots = aggregate_slot_keys(&items, &aggregations, &stmt.columns);
        let item_names = &columns[..items.len()];
        Executor::bind_group_columns(stmt, &from, &items, item_names, &mut slots);
        let groups = [(0, row)];
        executor
            .execute_select_with_window_functions_over_groups(
                stmt,
                &ctx,
                (&groups, &columns),
                &slots,
                (None, None),
            )
            .unwrap()
            .0
    } else {
        let slots = AggregateSlots {
            stmt,
            written_stmt: stmt,
            aggregations: &aggregations,
            group_by_count: items.len(),
            source_columns: &from,
            blocks: None,
            alone: None,
            held: None,
        };
        let mut groups = RowVec::new();
        groups.push((0, row));
        executor
            .finish_aggregation(AggregatePath::General, slots, &ctx, columns.clone(), groups)
            .unwrap()
    };
    assert!(result.next(), "{sql}");
    let held = result.row();
    let copies = values
        .iter()
        .map(|value| held.iter().filter(|v| *v == value).count());
    columns.into_iter().zip(copies).collect()
}

#[test]
fn a_sort_that_reads_every_slot_holds_each_value_once() {
    let executor = create_test_executor();
    let mut wrong = Vec::new();
    for value in ["a", "a % 4", "COUNT(*)", "SUM(id)"] {
        for grouped in [" GROUP BY a, a % 4", " GROUP BY a % 4, a", ""] {
            if grouped.is_empty() && value.starts_with('a') {
                continue;
            }
            // What has the sort read every slot, and whether windows run
            for (every, window) in [
                ("(SELECT 1)", ""),
                ("(SELECT 1)", ", ROW_NUMBER() OVER () AS n"),
                ("ROW_NUMBER() OVER ()", ", ROW_NUMBER() OVER () AS n"),
            ] {
                let rest = format!("{window} FROM t{grouped} ORDER BY {every}");
                for sql in [
                    // A hidden item holds the value, a listed one or none
                    format!("SELECT DISTINCT ON (r + {value}) COUNT(*) % 5 AS r{rest}"),
                    format!(
                        "SELECT DISTINCT ON (r + {value}, {every}) COUNT(*) % 5 AS r{window} \
                             FROM t{grouped}"
                    ),
                    format!("SELECT {value} AS x{rest}"),
                    format!("SELECT {value}{rest}"),
                    format!("SELECT COUNT(*) % 5 AS r{rest}, r + {value}"),
                    format!("SELECT COUNT(*) % 5 AS r{rest}, {value}"),
                ] {
                    for (name, copies) in held_for_the_sort(&executor, &sql) {
                        if copies != 1 {
                            wrong.push(format!("{copies} of {name}: {sql}"));
                        }
                    }
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}:\n{}", wrong.len(), wrong.join("\n"));
}

#[test]
fn test_count_star() {
    let executor = create_test_executor();
    setup_test_data(&executor);

    let mut result = executor.execute("SELECT COUNT(*) FROM sales").unwrap();
    assert!(result.next());
    let row = result.row();
    assert_eq!(row.get(0), Some(&Value::Integer(4)));
}

#[test]
fn test_sum_column() {
    let executor = create_test_executor();
    setup_test_data(&executor);

    let mut result = executor.execute("SELECT SUM(amount) FROM sales").unwrap();
    assert!(result.next());
    let row = result.row();
    // SUM(100 + 200 + 50 + 75) = 425
    let value = row.get(0).unwrap();
    match value {
        Value::Integer(n) => assert_eq!(*n, 425),
        Value::Float(f) => assert!((f - 425.0).abs() < 0.01),
        _ => panic!("Expected numeric value, got {:?}", value),
    }
}

#[test]
fn test_avg_column() {
    let executor = create_test_executor();
    setup_test_data(&executor);

    let mut result = executor.execute("SELECT AVG(amount) FROM sales").unwrap();
    assert!(result.next());
    let row = result.row();
    // AVG = 425 / 4 = 106.25
    let value = row.get(0).unwrap();
    match value {
        Value::Float(f) => assert!((f - 106.25).abs() < 0.01),
        Value::Integer(n) => assert_eq!(*n, 106), // Might truncate
        _ => panic!("Expected numeric value, got {:?}", value),
    }
}

#[test]
fn test_min_max() {
    let executor = create_test_executor();
    setup_test_data(&executor);

    let mut result = executor
        .execute("SELECT MIN(amount), MAX(amount) FROM sales")
        .unwrap();
    assert!(result.next());
    let row = result.row();
    assert_eq!(row.get(0), Some(&Value::Integer(50)));
    assert_eq!(row.get(1), Some(&Value::Integer(200)));
}

#[test]
fn test_group_by_simple() {
    let executor = create_test_executor();
    setup_test_data(&executor);

    let mut result = executor
        .execute("SELECT category, SUM(amount) FROM sales GROUP BY category")
        .unwrap();

    let mut found = ahash::AHashMap::new();
    while result.next() {
        let row = result.row();
        if let Some(Value::Text(cat)) = row.get(0) {
            let sum = row.get(1).cloned().unwrap();
            found.insert(cat.clone(), sum);
        }
    }

    // electronics: 100 + 200 = 300
    // clothing: 50 + 75 = 125
    assert_eq!(found.len(), 2);
}

#[test]
fn test_aggregate_with_alias() {
    let executor = create_test_executor();
    setup_test_data(&executor);

    let mut result = executor
        .execute("SELECT COUNT(*) AS cnt FROM sales")
        .unwrap();
    let columns = result.columns();
    assert!(columns.contains(&"cnt".to_string()));

    assert!(result.next());
    assert_eq!(result.row().get(0), Some(&Value::Integer(4)));
}

#[test]
fn test_multiple_aggregates() {
    let executor = create_test_executor();
    setup_test_data(&executor);

    let mut result = executor
        .execute("SELECT COUNT(*), SUM(amount), AVG(amount), MIN(amount), MAX(amount) FROM sales")
        .unwrap();

    assert!(result.next());
    let row = result.row();
    assert_eq!(row.get(0), Some(&Value::Integer(4))); // COUNT
}

#[test]
fn test_is_aggregate_function() {
    assert!(is_aggregate_function("COUNT"));
    assert!(is_aggregate_function("count"));
    assert!(is_aggregate_function("SUM"));
    assert!(is_aggregate_function("AVG"));
    assert!(is_aggregate_function("MIN"));
    assert!(is_aggregate_function("MAX"));
    assert!(!is_aggregate_function("UPPER"));
    assert!(!is_aggregate_function("CONCAT"));
}

#[test]
fn test_min_max_with_index_optimization() {
    // Test that MIN/MAX queries can use index optimization
    let executor = create_test_executor();

    // Create table with an index
    executor
        .execute("CREATE TABLE indexed_values (id INTEGER PRIMARY KEY, value INTEGER)")
        .unwrap();

    // Create index on the value column
    executor
        .execute("CREATE INDEX idx_value ON indexed_values (value)")
        .unwrap();

    // Insert some data
    executor
        .execute("INSERT INTO indexed_values VALUES (1, 100)")
        .unwrap();
    executor
        .execute("INSERT INTO indexed_values VALUES (2, 50)")
        .unwrap();
    executor
        .execute("INSERT INTO indexed_values VALUES (3, 200)")
        .unwrap();
    executor
        .execute("INSERT INTO indexed_values VALUES (4, 75)")
        .unwrap();
    executor
        .execute("INSERT INTO indexed_values VALUES (5, 150)")
        .unwrap();

    // Test MIN with index
    let mut result = executor
        .execute("SELECT MIN(value) FROM indexed_values")
        .unwrap();
    assert!(result.next());
    assert_eq!(result.row().get(0), Some(&Value::Integer(50)));

    // Test MAX with index
    let mut result = executor
        .execute("SELECT MAX(value) FROM indexed_values")
        .unwrap();
    assert!(result.next());
    assert_eq!(result.row().get(0), Some(&Value::Integer(200)));

    // Test MIN with alias
    let mut result = executor
        .execute("SELECT MIN(value) AS min_val FROM indexed_values")
        .unwrap();
    let columns = result.columns();
    assert!(columns.contains(&"min_val".to_string()));
    assert!(result.next());
    assert_eq!(result.row().get(0), Some(&Value::Integer(50)));

    // Test MAX with alias
    let mut result = executor
        .execute("SELECT MAX(value) AS max_val FROM indexed_values")
        .unwrap();
    let columns = result.columns();
    assert!(columns.contains(&"max_val".to_string()));
    assert!(result.next());
    assert_eq!(result.row().get(0), Some(&Value::Integer(200)));
}
