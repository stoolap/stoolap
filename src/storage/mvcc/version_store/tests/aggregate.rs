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

//! Aggregates computed inside the store, over all rows and by group.

use super::*;

/// `compute_grouped_aggregates` is public and its signature allows an
/// empty aggregate list. The executor never asks for one, but the contract
/// does, and it used to answer with a group per distinct key and no
/// aggregate values.
#[test]
fn test_grouped_aggregates_with_no_aggregates() {
    use crate::core::DataType;

    let schema = crate::core::SchemaBuilder::new("no_aggs")
        .column("id", DataType::Integer, false, true)
        .column("k", DataType::Integer, true, false)
        .build();

    let store = Arc::new(VersionStore::with_visibility_checker(
        "no_aggs".to_string(),
        schema,
        Arc::new(ReadCommittedChecker),
    ));

    let mut txn = TransactionVersionStore::new(Arc::clone(&store), 1);
    for (id, k) in [(1i64, 10i64), (2, 10), (3, 20)] {
        txn.put(id, Row::from(vec![Value::from(id), Value::from(k)]), false)
            .unwrap();
    }
    txn.commit().unwrap();

    let results = store
        .compute_grouped_aggregates(2.into(), &[GroupBy::column(1)], &[], Deadline::NONE)
        .unwrap()
        .expect("arena path should handle an empty aggregate list")
        .into_rows()
        .unwrap();

    let mut keys: Vec<i64> = results
        .iter()
        .map(|(_, row)| match row.get(0) {
            Some(Value::Integer(k)) => *k,
            other => panic!("unexpected group value {other:?}"),
        })
        .collect();
    keys.sort();

    assert_eq!(keys, vec![10, 20]);
    assert!(results.iter().all(|(_, row)| row.len() == 1));
}

#[cfg(feature = "test-failpoints")]
#[test]
fn test_multi_column_grouped_pass_stops_soon_after_a_commit_begins_publishing() {
    use crate::core::DataType;

    let schema = crate::core::SchemaBuilder::new("multi_stop")
        .column("id", DataType::Integer, false, true)
        .column("a", DataType::Integer, true, false)
        .column("b", DataType::Integer, true, false)
        .build();
    let store = Arc::new(VersionStore::with_visibility_checker(
        "multi_stop".to_string(),
        schema,
        Arc::new(ReadCommittedChecker),
    ));
    let mut txn = TransactionVersionStore::new(Arc::clone(&store), 1);
    for id in 1..=5000i64 {
        let row = Row::from(vec![
            Value::from(id),
            Value::from(id % 3),
            Value::from(id % 5),
        ]);
        txn.put(id, row, false).unwrap();
    }
    txn.commit().unwrap();

    let hold = std::rc::Rc::new(std::cell::RefCell::new(None));
    let (publisher, handle) = (Arc::clone(&store), std::rc::Rc::clone(&hold));
    crate::storage::failpoints::mvcc::on_grouped_slot(100, move || {
        *handle.borrow_mut() = Some(publisher.begin_publish(0));
    });
    let results = store
        .compute_grouped_aggregates(
            2.into(),
            &[GroupBy::column(1), GroupBy::column(2)],
            &[(AggregateOp::CountStar, AggregateInput::Column(0))],
            Deadline::NONE,
        )
        .unwrap();
    let after = crate::storage::failpoints::mvcc::grouped_slots_after_hook();
    drop(hold.borrow_mut().take().expect("the pass reached the slot"));
    assert!(results.is_none(), "a pass a commit published into answers");
    let after = after.expect("the multi-column pass reached the slot");
    assert!(
        after <= 1024,
        "the pass went on for {after} slots after the commit began publishing"
    );
}

#[test]
fn test_aggregate_op() {
    // Test equality
    assert_eq!(AggregateOp::Count, AggregateOp::Count);
    assert_ne!(AggregateOp::Count, AggregateOp::Sum);

    // Test all variants
    let ops = [
        AggregateOp::Count,
        AggregateOp::Sum,
        AggregateOp::Min,
        AggregateOp::Max,
        AggregateOp::Avg,
    ];

    for op in ops {
        let debug = format!("{:?}", op);
        assert!(!debug.is_empty());

        // Test Clone and Copy
        let copied = op;
        #[allow(clippy::clone_on_copy)]
        let cloned = op.clone();
        assert_eq!(copied, cloned);
    }
}

#[test]
fn test_version_store_sum_column() {
    let checker = Arc::new(TestVisibilityChecker::new());
    let store =
        VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

    // Add rows with integer values
    for i in 1..=5 {
        let row = Row::from(vec![Value::from(i * 10)]);
        let version = RowVersion::new(1, row);
        store.add_version(i, version);
    }

    let sum = store.sum_column(2.into(), 0, Deadline::NONE).unwrap();
    assert_eq!(sum.sum().unwrap(), Value::Integer(150)); // 10 + 20 + 30 + 40 + 50
    assert_eq!(sum.count(), 5);
}

#[test]
fn test_arena_sum_counts_values_of_another_type_than_the_column_declares() {
    use crate::core::DataType;

    let schema = crate::core::SchemaBuilder::new("mixed_sum")
        .column("id", DataType::Integer, false, true)
        .column("f", DataType::Float, true, false)
        .column("i", DataType::Integer, true, false)
        .build();
    let store = Arc::new(VersionStore::with_visibility_checker(
        "mixed_sum".to_string(),
        schema,
        Arc::new(ReadCommittedChecker),
    ));
    let mut txn = TransactionVersionStore::new(Arc::clone(&store), 1);
    let rows = [
        (Value::Integer(5), Value::Float(2.5)),
        (Value::Float(1.5), Value::Integer(4)),
        (Value::Null(DataType::Float), Value::Float(1.0)),
        (Value::Integer(1), Value::Null(DataType::Integer)),
    ];
    for (id, (f, i)) in rows.into_iter().enumerate() {
        let row = Row::from(vec![Value::from(id as i64 + 1), f, i]);
        txn.put(id as i64 + 1, row, false).unwrap();
    }
    txn.commit().unwrap();

    for (col, what) in [(1, "a FLOAT column"), (2, "an INTEGER column")] {
        let sum = store.sum_column(2.into(), col, Deadline::NONE).unwrap();
        assert_eq!(sum.sum().unwrap(), Value::Float(7.5), "{what}");
        assert_eq!(sum.count(), 3, "{what}");
    }
}

#[test]
fn test_version_store_sum_column_with_floats() {
    let checker = Arc::new(TestVisibilityChecker::new());
    let store =
        VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

    // Add rows with float values
    let values = [1.5, 2.5, 3.5];
    for (i, v) in values.iter().enumerate() {
        let row = Row::from(vec![Value::from(*v)]);
        let version = RowVersion::new(1, row);
        store.add_version((i + 1) as i64, version);
    }

    let sum = store.sum_column(2.into(), 0, Deadline::NONE).unwrap();
    assert_eq!(sum.sum().unwrap(), Value::Float(7.5));
    assert_eq!(sum.count(), 3);
}

#[test]
fn test_version_store_min_max_column() {
    let checker = Arc::new(TestVisibilityChecker::new());
    let store =
        VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

    // Add rows
    for i in [30, 10, 50, 20, 40] {
        let row = Row::from(vec![Value::from(i)]);
        let version = RowVersion::new(1, row);
        store.add_version(i, version);
    }

    let min = store.min_column(2.into(), 0, Deadline::NONE).unwrap();
    assert_eq!(min, Some(Value::from(10)));

    let max = store.max_column(2.into(), 0, Deadline::NONE).unwrap();
    assert_eq!(max, Some(Value::from(50)));
}

#[test]
fn test_version_store_min_max_empty() {
    let store = VersionStore::new("test_table".to_string(), test_schema());

    let min = store.min_column(1.into(), 0, Deadline::NONE).unwrap();
    assert!(min.is_none());

    let max = store.max_column(1.into(), 0, Deadline::NONE).unwrap();
    assert!(max.is_none());
}

#[test]
fn test_version_store_global_aggregates() {
    let checker = Arc::new(TestVisibilityChecker::new());
    let store =
        VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

    // Add rows
    for i in 1..=5 {
        let row = Row::from(vec![Value::from(i * 10)]);
        let version = RowVersion::new(1, row);
        store.add_version(i, version);
    }

    // Compute multiple aggregates at once
    let ops = [
        AggregateOp::Count,
        AggregateOp::Sum,
        AggregateOp::Min,
        AggregateOp::Max,
        AggregateOp::Avg,
    ]
    .map(|op| (op, AggregateInput::Column(0)));

    let rows = store
        .compute_grouped_aggregates(2.into(), &[], &ops, Deadline::NONE)
        .unwrap()
        .expect("the arena answers")
        .into_rows()
        .unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].1.as_slice(),
        &[
            Value::Integer(5),
            Value::Integer(150),
            Value::Integer(10),
            Value::Integer(50),
            Value::Float(30.0),
        ]
    );
}
