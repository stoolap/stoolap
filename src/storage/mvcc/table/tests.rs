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

use super::index::count_column;
use super::*;
use crate::core::SchemaBuilder;

fn test_schema() -> Schema {
    SchemaBuilder::new("test_table")
        .column("id", DataType::Integer, false, true)
        .column("name", DataType::Text, true, false)
        .build()
}

fn simple_schema() -> Schema {
    SchemaBuilder::new("test_table")
        .column("id", DataType::Integer, false, true)
        .build()
}

#[test]
fn test_mvcc_table_creation() {
    let schema = test_schema();

    let version_store = Arc::new(VersionStore::new("test_table".to_string(), schema));
    let txn_id = 1;

    let txn_versions = TransactionVersionStore::new(Arc::clone(&version_store), txn_id);

    let table = MVCCTable::new(txn_id, version_store, txn_versions);

    assert_eq!(table.name(), "test_table");
    assert_eq!(table.schema().columns.len(), 2);
}

#[test]
fn an_added_column_whose_default_no_table_stores_is_refused() {
    let version_store = Arc::new(VersionStore::new("test_table".to_string(), test_schema()));
    let txn_versions = TransactionVersionStore::new(Arc::clone(&version_store), 1);
    let mut table = MVCCTable::new(1, version_store, txn_versions);
    let far = crate::core::parse_timestamp("1453-05-29 10:00:00.1234567").unwrap();
    let added = table.create_column_with_default_value(
        "far",
        DataType::Timestamp,
        true,
        Some("'1453-05-29 10:00:00.1234567'".to_string()),
        Some(Value::Timestamp(far)),
    );
    assert!(
        added.is_err_and(|e| e.to_string().contains("below a microsecond")),
        "the default was accepted"
    );
    assert_eq!(table.schema().columns.len(), 2, "the column was added");
}

#[test]
fn test_mvcc_table_insert_and_scan() {
    let schema = test_schema();

    let version_store = Arc::new(VersionStore::new("test_table".to_string(), schema));
    let txn_id = 1;

    let txn_versions = TransactionVersionStore::new(Arc::clone(&version_store), txn_id);

    let mut table = MVCCTable::new(txn_id, version_store, txn_versions);

    // Insert a row
    let row = Row::from_values(vec![Value::Integer(1), Value::text("Alice")]);
    table.insert(row).unwrap();

    // Scan to verify
    let mut scanner = table.scan(&[0, 1], None, Deadline::NONE).unwrap();

    assert!(scanner.next());
    let row = scanner.row();
    assert_eq!(row.get(0), Some(&Value::Integer(1)));
    assert_eq!(row.get(1), Some(&Value::text("Alice")));

    assert!(!scanner.next());
    scanner.close().unwrap();
}

/// A NULL handed to the table without its column's type is stored as
/// the column's NULL
#[test]
fn a_null_is_stored_as_its_column_s() {
    let version_store = Arc::new(VersionStore::new("test_table".to_string(), test_schema()));
    let txn_versions = TransactionVersionStore::new(Arc::clone(&version_store), 1);
    let mut table = MVCCTable::new(1, version_store, txn_versions);
    for (id, name) in [
        (1, Value::null_unknown()),
        (2, Value::null(DataType::Integer)),
    ] {
        table
            .insert(Row::from_values(vec![Value::Integer(id), name]))
            .unwrap();
    }
    let mut scanner = table.scan(&[0, 1], None, Deadline::NONE).unwrap();
    let mut seen = 0;
    while scanner.next() {
        let cell = scanner.row().get(1).cloned();
        assert!(
            matches!(cell, Some(Value::Null(DataType::Text))),
            "{cell:?}"
        );
        seen += 1;
    }
    scanner.close().unwrap();
    assert_eq!(seen, 2);
}

/// A table of `rows` committed rows with an index on `k`, read by a
/// later transaction of the same registry
fn indexed_table(rows: i64) -> (Arc<VersionStore>, MVCCTable) {
    let (registry, version_store) = indexed_store(rows);
    let (reader_txn, _) = registry.begin_transaction();
    let reader = MVCCTable::new(
        reader_txn,
        Arc::clone(&version_store),
        TransactionVersionStore::new(Arc::clone(&version_store), reader_txn),
    );
    (version_store, reader)
}

/// `rows` committed rows `(i, i * 10)` of a table indexed on `k`
fn indexed_store(
    rows: i64,
) -> (
    Arc<crate::storage::mvcc::registry::TransactionRegistry>,
    Arc<VersionStore>,
) {
    let schema = SchemaBuilder::new("t")
        .column("id", DataType::Integer, false, true)
        .column("k", DataType::Integer, true, false)
        .build();
    let registry = Arc::new(crate::storage::mvcc::registry::TransactionRegistry::new());
    let version_store = Arc::new(VersionStore::with_visibility_checker(
        "t".to_string(),
        schema,
        Arc::clone(&registry) as Arc<dyn crate::storage::mvcc::version_store::VisibilityChecker>,
    ));
    let (writer_txn, _) = registry.begin_transaction();
    let mut writer = MVCCTable::new(
        writer_txn,
        Arc::clone(&version_store),
        TransactionVersionStore::new(Arc::clone(&version_store), writer_txn),
    );
    writer.create_index("idx_k", &["k"], false).unwrap();
    for i in 1..=rows {
        writer
            .insert(Row::from_values(vec![
                Value::Integer(i),
                Value::Integer(i * 10),
            ]))
            .unwrap();
    }
    writer.commit_published().unwrap();
    registry.commit_transaction(writer_txn);
    (registry, version_store)
}

fn equals(table: &MVCCTable, k: i64) -> crate::storage::expression::ComparisonExpr {
    let mut expr = crate::storage::expression::ComparisonExpr::new(
        "k",
        crate::core::Operator::Eq,
        Value::Integer(k),
    );
    expr.prepare_for_schema(table.schema());
    expr
}

/// `table`'s scan of `expr` by the access the rule decides for it
fn decided_scan(table: &MVCCTable, expr: &dyn Expression) -> Box<dyn Scanner> {
    let plan = table.index_plan(expr);
    let access = plan.as_ref().map_or(ScanAccess::Seq, ScanAccess::Index);
    table
        .scan_access(access, &[0, 1], None, Some(expr), Deadline::NONE)
        .unwrap()
}

#[test]
fn an_absent_key_is_answered_by_the_index_without_a_scan() {
    let (_store, table) = indexed_table(100);
    let mut scanner = decided_scan(&table, &equals(&table, 555));
    assert!(!scanner.next());
    assert_eq!(
        table.full_scans(),
        0,
        "an empty probe must not fall through to a scan"
    );
    let mut scanner = decided_scan(&table, &equals(&table, 70));
    assert!(scanner.next());
    assert_eq!(scanner.row().get(0), Some(&Value::Integer(7)));
    assert!(!scanner.next());
    assert_eq!(table.full_scans(), 0);
}

#[test]
fn a_transaction_with_local_writes_finds_its_row_for_a_key_the_index_lacks() {
    let (_store, mut table) = indexed_table(100);
    table
        .insert(Row::from_values(vec![
            Value::Integer(1000),
            Value::Integer(555),
        ]))
        .unwrap();
    let mut scanner = decided_scan(&table, &equals(&table, 555));
    assert!(scanner.next());
    assert_eq!(scanner.row().get(0), Some(&Value::Integer(1000)));
    assert!(!scanner.next());
    assert_eq!(
        table.full_scans(),
        0,
        "the empty probe and the local rows answer without a scan"
    );
}

/// The rows of `table` holding 1 in the column `x` added after the
/// transaction wrote 64 rows, read by key once before when `read_first`
fn rows_with_an_added_default(read_first: bool) -> usize {
    let (_store, mut table) = indexed_table(0);
    for i in 1..=64 {
        table
            .insert(Row::from_values(vec![
                Value::Integer(i),
                Value::Integer(i * 10),
            ]))
            .unwrap();
    }
    if read_first {
        assert!(decided_scan(&table, &equals(&table, 10)).next());
    }
    table
        .create_column_with_default_value(
            "x",
            DataType::Integer,
            true,
            Some("1".to_string()),
            Some(Value::Integer(1)),
        )
        .unwrap();
    table.create_index("idx_x", &["x"], false).unwrap();
    let mut expr = crate::storage::expression::ComparisonExpr::new(
        "x",
        crate::core::Operator::Eq,
        Value::Integer(1),
    );
    expr.prepare_for_schema(table.schema());
    let mut scanner = decided_scan(&table, &expr);
    let mut found = 0;
    while scanner.next() {
        found += 1;
    }
    found
}

#[test]
fn a_read_by_key_finds_rows_written_before_a_column_was_added() {
    assert_eq!(rows_with_an_added_default(false), 64);
    assert_eq!(rows_with_an_added_default(true), 64, "keys read before");
}

#[test]
fn a_key_read_through_a_view_reads_its_keys_where_an_index_read_declines() {
    use crate::core::{IsolationLevel, Operator};
    use crate::storage::expression::{ComparisonExpr, InListExpr};
    let (registry, store) = indexed_store(100);
    let (txn, _) = registry.begin_transaction_at(IsolationLevel::SnapshotIsolation);
    let table = MVCCTable::new(
        txn,
        Arc::clone(&store),
        TransactionVersionStore::new(Arc::clone(&store), txn),
    )
    .with_view(Some(registry.capture_view()));
    let ids = |scanner: &mut Box<dyn Scanner>| {
        let mut ids = Vec::new();
        while scanner.next() {
            ids.push(scanner.current_row_id());
        }
        ids
    };
    assert_eq!(ids(&mut decided_scan(&table, &equals(&table, 70))), vec![7]);
    assert_eq!(
        table.full_scans(),
        1,
        "an index read under the snapshot scans"
    );
    let mut key = ComparisonExpr::new("id", Operator::Eq, Value::Integer(7));
    key.prepare_for_schema(table.schema());
    assert_eq!(ids(&mut decided_scan(&table, &key)), vec![7]);
    let mut keys = InListExpr::new("id", vec![Value::Integer(3), Value::Integer(7)]);
    keys.prepare_for_schema(table.schema());
    let mut read = ids(&mut decided_scan(&table, &keys));
    read.sort_unstable();
    assert_eq!(read, vec![3, 7]);
    assert_eq!(table.full_scans(), 1, "a key read scanned");
}

#[test]
fn a_limited_key_read_in_a_transaction_with_local_writes_reads_its_keys() {
    use crate::core::Operator;
    use crate::storage::expression::{ComparisonExpr, InListExpr};
    let (_store, mut table) = indexed_table(100);
    table
        .insert(Row::from_values(vec![
            Value::Integer(1000),
            Value::Integer(555),
        ]))
        .unwrap();
    let limited = |table: &MVCCTable, expr: &dyn Expression| {
        let plan = table.index_plan(expr).unwrap();
        let rows = table
            .collect_access_rows_with_limit_unordered(
                ScanAccess::Index(&plan),
                Some(expr),
                5,
                0,
                Deadline::NONE,
            )
            .unwrap();
        let mut ids: Vec<i64> = rows.into_iter().map(|(id, _)| id).collect();
        ids.sort_unstable();
        ids
    };
    let mut key = ComparisonExpr::new("id", Operator::Eq, Value::Integer(7));
    key.prepare_for_schema(table.schema());
    assert_eq!(limited(&table, &key), vec![7]);
    let mut keys = InListExpr::new("id", vec![Value::Integer(7), Value::Integer(1000)]);
    keys.prepare_for_schema(table.schema());
    assert_eq!(limited(&table, &keys), vec![7, 1000]);
    assert_eq!(table.full_scans(), 0, "a limited key read scanned");
}

#[test]
fn test_mvcc_table_duplicate_key_error() {
    let schema = simple_schema();

    let version_store = Arc::new(VersionStore::new("test_table".to_string(), schema));
    let txn_id = 1;

    let txn_versions = TransactionVersionStore::new(Arc::clone(&version_store), txn_id);

    let mut table = MVCCTable::new(txn_id, version_store, txn_versions);

    // Insert first row
    let row1 = Row::from_values(vec![Value::Integer(1)]);
    table.insert(row1).unwrap();

    // Try to insert duplicate
    let row2 = Row::from_values(vec![Value::Integer(1)]);
    let result = table.insert(row2);

    assert!(result.is_err());
}

#[test]
fn test_mvcc_table_delete() {
    let schema = simple_schema();

    let version_store = Arc::new(VersionStore::new("test_table".to_string(), schema));
    let txn_id = 1;

    let txn_versions = TransactionVersionStore::new(Arc::clone(&version_store), txn_id);

    let mut table = MVCCTable::new(txn_id, version_store, txn_versions);

    // Insert rows
    table
        .insert(Row::from_values(vec![Value::Integer(1)]))
        .unwrap();
    table
        .insert(Row::from_values(vec![Value::Integer(2)]))
        .unwrap();
    table
        .insert(Row::from_values(vec![Value::Integer(3)]))
        .unwrap();

    // Delete all rows (no filter)
    let deleted = table.delete(ScanAccess::Seq, None, Deadline::NONE).unwrap();
    assert_eq!(deleted, 3);

    // Verify no rows remain
    let mut scanner = table.scan(&[0], None, Deadline::NONE).unwrap();
    assert!(!scanner.next());
    scanner.close().unwrap();
}

#[test]
fn test_mvcc_table_update() {
    let schema = SchemaBuilder::new("test_table")
        .column("id", DataType::Integer, false, true)
        .column("value", DataType::Integer, true, false)
        .build();

    let version_store = Arc::new(VersionStore::new("test_table".to_string(), schema));
    let txn_id = 1;

    let txn_versions = TransactionVersionStore::new(Arc::clone(&version_store), txn_id);

    let mut table = MVCCTable::new(txn_id, version_store, txn_versions);

    // Insert row
    table
        .insert(Row::from_values(vec![
            Value::Integer(1),
            Value::Integer(10),
        ]))
        .unwrap();

    // Update the row
    let updated = table
        .update(
            ScanAccess::Seq,
            None,
            &mut |_, row| {
                let mut new_row = row.clone();
                let _ = new_row.set(1, Value::Integer(20));
                Ok((new_row, true))
            },
            Deadline::NONE,
        )
        .unwrap();

    assert_eq!(updated, 1);

    // Verify update
    let mut scanner = table.scan(&[0, 1], None, Deadline::NONE).unwrap();
    assert!(scanner.next());
    let row = scanner.row();
    assert_eq!(row.get(1), Some(&Value::Integer(20)));
    scanner.close().unwrap();
}

#[test]
fn test_mvcc_table_validation_error() {
    let schema = SchemaBuilder::new("test_table")
        .column("id", DataType::Integer, false, false)
        .column("name", DataType::Text, false, false) // NOT NULL
        .build();

    let version_store = Arc::new(VersionStore::new("test_table".to_string(), schema));
    let txn_id = 1;

    let txn_versions = TransactionVersionStore::new(Arc::clone(&version_store), txn_id);

    let mut table = MVCCTable::new(txn_id, version_store, txn_versions);

    // Try to insert with NULL in non-nullable column
    let row = Row::from_values(vec![Value::Integer(1), Value::Null(DataType::Text)]);
    let result = table.insert(row);

    assert!(result.is_err());
}

#[test]
fn test_mvcc_table_row_count() {
    let schema = simple_schema();

    let version_store = Arc::new(VersionStore::new("test_table".to_string(), schema));
    let txn_id = 1;

    let txn_versions = TransactionVersionStore::new(Arc::clone(&version_store), txn_id);

    let mut table = MVCCTable::new(txn_id, version_store, txn_versions);

    assert_eq!(table.row_count(Deadline::NONE).unwrap(), 0);

    table
        .insert(Row::from_values(vec![Value::Integer(1)]))
        .unwrap();
    table
        .insert(Row::from_values(vec![Value::Integer(2)]))
        .unwrap();

    assert_eq!(table.row_count(Deadline::NONE).unwrap(), 2);
}

#[test]
fn test_validate_coerce_integer_to_float() {
    let schema = SchemaBuilder::new("test_table")
        .column("id", DataType::Integer, false, true)
        .column("score", DataType::Float, true, false)
        .build();

    let version_store = Arc::new(VersionStore::new("test_table".to_string(), schema));
    let txn_id = 1;
    let txn_versions = TransactionVersionStore::new(Arc::clone(&version_store), txn_id);
    let mut table = MVCCTable::new(txn_id, version_store, txn_versions);

    // Insert Integer into Float column — should coerce
    let row = Row::from_values(vec![Value::Integer(1), Value::Integer(42)]);
    table.insert(row).unwrap();

    let mut scanner = table.scan(&[0, 1], None, Deadline::NONE).unwrap();
    assert!(scanner.next());
    assert_eq!(scanner.row().get(1), Some(&Value::Float(42.0)));
    scanner.close().unwrap();
}

#[test]
fn test_validate_coerce_float_to_integer() {
    let schema = SchemaBuilder::new("test_table")
        .column("id", DataType::Integer, false, true)
        .column("count", DataType::Integer, true, false)
        .build();

    let version_store = Arc::new(VersionStore::new("test_table".to_string(), schema));
    let txn_id = 1;
    let txn_versions = TransactionVersionStore::new(Arc::clone(&version_store), txn_id);
    let mut table = MVCCTable::new(txn_id, version_store, txn_versions);

    // Insert Float into Integer column — should truncate
    let row = Row::from_values(vec![Value::Integer(1), Value::Float(9.7)]);
    table.insert(row).unwrap();

    let mut scanner = table.scan(&[0, 1], None, Deadline::NONE).unwrap();
    assert!(scanner.next());
    assert_eq!(scanner.row().get(1), Some(&Value::Integer(9)));
    scanner.close().unwrap();

    let row = Row::from_values(vec![Value::Integer(2), Value::Float(1e30)]);
    assert!(table.insert(row).is_err());
}

#[test]
fn test_validate_coerce_integer_to_boolean() {
    let schema = SchemaBuilder::new("test_table")
        .column("id", DataType::Integer, false, true)
        .column("active", DataType::Boolean, true, false)
        .build();

    let version_store = Arc::new(VersionStore::new("test_table".to_string(), schema));
    let txn_id = 1;
    let txn_versions = TransactionVersionStore::new(Arc::clone(&version_store), txn_id);
    let mut table = MVCCTable::new(txn_id, version_store, txn_versions);

    // 0 -> false
    let row = Row::from_values(vec![Value::Integer(1), Value::Integer(0)]);
    table.insert(row).unwrap();

    // non-zero -> true
    let row = Row::from_values(vec![Value::Integer(2), Value::Integer(5)]);
    table.insert(row).unwrap();

    let mut results: Vec<(i64, bool)> = Vec::new();
    let mut scanner = table.scan(&[0, 1], None, Deadline::NONE).unwrap();
    while scanner.next() {
        let id = match scanner.row().get(0) {
            Some(Value::Integer(v)) => *v,
            _ => panic!("expected integer id"),
        };
        let active = match scanner.row().get(1) {
            Some(Value::Boolean(v)) => *v,
            _ => panic!("expected boolean active"),
        };
        results.push((id, active));
    }
    scanner.close().unwrap();

    results.sort_by_key(|(id, _)| *id);
    assert_eq!(results, vec![(1, false), (2, true)]);
}

#[test]
fn test_validate_coerce_type_mismatch_error() {
    let schema = SchemaBuilder::new("test_table")
        .column("id", DataType::Integer, false, true)
        .column("name", DataType::Text, true, false)
        .build();

    let version_store = Arc::new(VersionStore::new("test_table".to_string(), schema));
    let txn_id = 1;
    let txn_versions = TransactionVersionStore::new(Arc::clone(&version_store), txn_id);
    let mut table = MVCCTable::new(txn_id, version_store, txn_versions);

    // Boolean into Text column — not a supported coercion, should error
    let row = Row::from_values(vec![Value::Integer(1), Value::Boolean(true)]);
    assert!(table.insert(row).is_err());
}

#[test]
fn a_not_equal_counts_no_further_than_its_value_holds() {
    use crate::core::Operator;
    use crate::storage::expression::ComparisonExpr;
    let index = BTreeIndex::new(
        "t_a".to_string(),
        "t".to_string(),
        0,
        "a".to_string(),
        DataType::Integer,
        false,
    );
    // 1..=1000 once each, and 7 held by 2000 more rows
    for id in 1..=1000 {
        index.add(&[Value::Integer(id)], id, 0).unwrap();
    }
    for id in 1001..=3000 {
        index.add(&[Value::Integer(7)], id, 0).unwrap();
    }
    let count = |value: i64, max: usize| {
        let apart = ComparisonExpr::new("a", Operator::Ne, Value::Integer(value));
        let scope: [&dyn Expression; 1] = [&apart];
        count_column(&index, Read::NotEqual, &scope, max)
    };
    // A value no row holds: no run reads the ranges, so none are counted
    assert_eq!(count(0, usize::MAX), None);
    // A value one row holds, 2999 around it: refused as well
    assert_eq!(count(500, usize::MAX), None);
    // 7 holds 2001 rows, 999 around it: counted, and capped
    assert_eq!(count(7, usize::MAX), Some(999));
    assert_eq!(count(7, 100), Some(101));
}
