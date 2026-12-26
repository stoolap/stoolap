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

//! Reads of visible rows: by id, in order, counted, and the ids a reader sees.

use super::*;
use crate::common::deadline::CHARGE_BEAT;

#[test]
fn collecting_hot_ids_into_a_set_holding_them_does_not_grow_it() {
    let store = VersionStore::with_visibility_checker(
        "t".to_string(),
        test_schema(),
        Arc::new(TestVisibilityChecker::new()) as Arc<dyn VisibilityChecker>,
    );
    for row_id in 1..=10_000 {
        store.add_version(
            row_id,
            RowVersion::new(1, Row::from(vec![Value::from(row_id)])),
        );
    }
    let mut dest: crate::common::KeySet<i64> = (1..=10_000).collect();
    let capacity = dest.capacity();
    store.collect_decided_row_ids_into(Reader::from(5), &mut dest);
    assert_eq!(dest.capacity(), capacity, "decided ids");
    store.collect_seen_row_ids_into(Reader::from(5), &mut dest);
    assert_eq!(dest.capacity(), capacity, "seen ids");
    assert_eq!(dest.len(), 10_000);
}

/// The ids a reader sees are gathered from the version root, read
/// under the lock and walked with it let go: a writer of the same
/// store goes on while the set fills, and its version is not gathered
#[test]
fn gathering_seen_ids_holds_no_lock_a_writer_waits_on() {
    let store = Arc::new(VersionStore::with_visibility_checker(
        "t".to_string(),
        test_schema(),
        Arc::new(TestVisibilityChecker::new()) as Arc<dyn VisibilityChecker>,
    ));
    for row_id in 1..=1_000 {
        store.add_version(
            row_id,
            RowVersion::new(1, Row::from(vec![Value::from(row_id)])),
        );
    }
    let wrote = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (writer, done) = (Arc::clone(&store), Arc::clone(&wrote));
    crate::storage::failpoints::mvcc::after_version_root(move || {
        assert!(writer.versions.try_write().is_some(), "lock held");
        writer.add_version(5_000, RowVersion::new(1, Row::from(vec![Value::from(0)])));
        done.store(true, Ordering::SeqCst);
    });
    let mut dest = crate::common::KeySet::<i64>::default();
    store
        .insert_seen_row_ids(Reader::from(5), &mut dest, Deadline::NONE)
        .unwrap();
    assert!(wrote.load(Ordering::SeqCst), "no writer went on");
    assert_eq!(dest.len(), 1_000);
    assert!(!dest.contains(&5_000));
}

#[test]
fn collecting_ids_a_reader_does_not_see_leaves_the_set_as_it_was() {
    let store = VersionStore::with_visibility_checker(
        "t".to_string(),
        test_schema(),
        Arc::new(TestVisibilityChecker::new()) as Arc<dyn VisibilityChecker>,
    );
    for row_id in 1..=10_000 {
        store.add_version(
            row_id,
            RowVersion::new(9, Row::from(vec![Value::from(row_id)])),
        );
    }
    assert_eq!(store.seen_row_ids(Reader::from(5)).capacity(), 0, "buffer");
    let mut dest = crate::common::KeySet::<i64>::default();
    store.collect_seen_row_ids_into(Reader::from(5), &mut dest);
    assert_eq!((dest.len(), dest.capacity()), (0, 0), "set");
}

#[test]
fn test_version_store_add_and_get() {
    let checker = Arc::new(TestVisibilityChecker::new());
    let store =
        VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

    let row = Row::from(vec![Value::from(42)]);
    let version = RowVersion::new(1, row);

    store.add_version(100, version);

    // Transaction 2 should see version from transaction 1
    let visible = store.get_visible_version(100, 2.into());
    assert!(visible.is_some());
    assert_eq!(visible.unwrap().txn_id, 1);
}

#[test]
fn a_timed_read_of_ids_charges_the_versions_a_chain_passes() {
    // The head, of transaction 5, is unseen by transaction 3: reaching
    // the version of transaction 1 passes one version, the last of a beat
    let checker = Arc::new(TestVisibilityChecker::new());
    let store = Arc::new(VersionStore::with_visibility_checker(
        "test_table".to_string(),
        test_schema(),
        checker,
    ));
    store.add_version(100, RowVersion::new(1, Row::from(vec![Value::from(1)])));
    store.add_version(100, RowVersion::new(5, Row::from(vec![Value::from(5)])));
    let mut ids = crate::core::RowIdVec::new();
    ids.push(100);
    let mut read = store.hot_ids(ids).unwrap();
    read.unpaid = CHARGE_BEAT - 1;
    let mut out = RowVec::new();
    let deadline = Deadline::after_ms(3_600_000);
    let schema = test_schema();
    read.fill(3.into(), &schema, &mut out, 1, deadline, |_| Ok(true))
        .unwrap();
    assert_eq!(out.iter().map(|(id, _)| *id).collect::<Vec<_>>(), [100]);
    assert_eq!(read.unpaid, 0);
}

#[test]
fn test_version_store_visibility() {
    let checker = Arc::new(TestVisibilityChecker::new());
    let store =
        VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

    // Add version from transaction 5
    let row = Row::from(vec![Value::from(42)]);
    let version = RowVersion::new(5, row);
    store.add_version(100, version);

    // Transaction 3 should NOT see version from transaction 5
    let visible = store.get_visible_version(100, 3.into());
    assert!(visible.is_none());

    // Transaction 5 should see its own version
    let visible = store.get_visible_version(100, 5.into());
    assert!(visible.is_some());

    // Transaction 10 should see version from transaction 5
    let visible = store.get_visible_version(100, 10.into());
    assert!(visible.is_some());
}

#[test]
fn test_version_store_deleted_row() {
    let checker = Arc::new(TestVisibilityChecker::new());
    let store =
        VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

    // Add version from transaction 1
    let row = Row::from(vec![Value::from(42)]);
    let version = RowVersion::new(1, row.clone());
    store.add_version(100, version);

    // Delete in transaction 2
    let deleted_version = RowVersion::new_deleted(2, row);
    store.add_version(100, deleted_version);

    // Transaction 1 should still see the row (delete not visible)
    let visible = store.get_visible_version(100, 1.into());
    assert!(visible.is_some());

    // Transaction 3 should NOT see the deleted row
    let visible = store.get_visible_version(100, 3.into());
    assert!(visible.is_none());
}

#[test]
fn test_version_store_row_ids() {
    let store = VersionStore::new("test_table".to_string(), test_schema());

    let row = Row::from(vec![Value::from(1)]);
    store.add_version(100, RowVersion::new(1, row.clone()));
    store.add_version(200, RowVersion::new(1, row.clone()));
    store.add_version(300, RowVersion::new(1, row));

    let row_ids = store.get_all_row_ids();
    assert_eq!(row_ids.len(), 3);
    assert!(row_ids.contains(&100));
    assert!(row_ids.contains(&200));
    assert!(row_ids.contains(&300));
}

#[test]
fn test_version_store_quick_check_row_existence() {
    let store = VersionStore::new("test_table".to_string(), test_schema());

    // Row doesn't exist
    assert!(!store.quick_check_row_existence(100));

    // Add a row
    let row = Row::from(vec![Value::from(42)]);
    let version = RowVersion::new(1, row);
    store.add_version(100, version);

    // Row exists
    assert!(store.quick_check_row_existence(100));
    assert!(!store.quick_check_row_existence(200));
}

#[test]
fn test_version_store_get_visible_versions_batch() {
    let checker = Arc::new(TestVisibilityChecker::new());
    let store =
        VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

    // Add rows
    for i in 1..=5 {
        let row = Row::from(vec![Value::from(i * 10)]);
        let version = RowVersion::new(1, row);
        store.add_version(i, version);
    }

    // Batch query
    let row_ids = vec![1, 3, 5, 99]; // 99 doesn't exist
    let results = store.get_visible_versions_batch(&row_ids, 2.into());

    assert_eq!(results.len(), 3); // Only 1, 3, 5 exist
}

#[test]
fn test_version_store_count_visible_versions_batch() {
    let checker = Arc::new(TestVisibilityChecker::new());
    let store =
        VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

    // Add rows
    for i in 1..=5 {
        let row = Row::from(vec![Value::from(i)]);
        let version = RowVersion::new(1, row);
        store.add_version(i, version);
    }

    let count = store.count_visible_versions_batch(&[1, 2, 3, 99, 100], 2.into());
    assert_eq!(count, 3); // Only 1, 2, 3 exist
}

#[test]
fn test_version_store_count_visible_rows() {
    let checker = Arc::new(TestVisibilityChecker::new());
    let store =
        VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

    assert_eq!(
        store.count_visible_rows(1.into(), Deadline::NONE).unwrap(),
        0
    );

    // Add rows
    for i in 1..=10 {
        let row = Row::from(vec![Value::from(i)]);
        let version = RowVersion::new(1, row);
        store.add_version(i, version);
    }

    assert_eq!(
        store.count_visible_rows(2.into(), Deadline::NONE).unwrap(),
        10
    );
}

#[test]
fn test_version_store_get_visible_rows_with_limit() {
    let checker = Arc::new(TestVisibilityChecker::new());
    let store =
        VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

    // Add 20 rows
    for i in 1..=20 {
        let row = Row::from(vec![Value::from(i)]);
        let version = RowVersion::new(1, row);
        store.add_version(i, version);
    }

    // Get with limit (txn_id, limit, offset)
    let none = Deadline::NONE;
    let results = store
        .get_visible_rows_with_limit(2.into(), 5, 0, none)
        .unwrap();
    assert_eq!(results.len(), 5);

    // Test with offset
    let results_offset = store
        .get_visible_rows_with_limit(2.into(), 5, 10, none)
        .unwrap();
    assert_eq!(results_offset.len(), 5);
}

#[test]
fn test_get_all_visible_rows() {
    let checker = Arc::new(TestVisibilityChecker::new());
    let store =
        VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

    // Add rows
    for i in 1..=5 {
        let row = Row::from(vec![Value::from(i * 10)]);
        let version = RowVersion::new(1, row);
        store.add_version(i, version);
    }

    let rows = store
        .get_all_visible_rows_cached(2.into(), Deadline::NONE)
        .unwrap();
    assert_eq!(rows.len(), 5);

    // Verify values
    let values: Vec<i64> = rows
        .iter()
        .map(|(_, row)| match row.get(0) {
            Some(Value::Integer(i)) => *i,
            _ => panic!("Expected integer"),
        })
        .collect();

    assert!(values.contains(&10));
    assert!(values.contains(&50));
}

#[test]
fn test_get_all_visible_row_ids() {
    let checker = Arc::new(TestVisibilityChecker::new());
    let store =
        VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

    // Add rows
    for i in 1..=5 {
        let row = Row::from(vec![Value::from(i)]);
        let version = RowVersion::new(1, row);
        store.add_version(i, version);
    }

    let row_ids = store.get_all_visible_row_ids(2.into());
    assert_eq!(row_ids.len(), 5);
    assert!(row_ids.contains(&1));
    assert!(row_ids.contains(&5));
}

#[test]
fn test_collect_rows_pk_ordered() {
    let checker = Arc::new(TestVisibilityChecker::new());
    let store =
        VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

    // Add rows in non-sequential order
    for i in [5, 3, 1, 4, 2] {
        let row = Row::from(vec![Value::from(i * 10)]);
        let version = RowVersion::new(1, row);
        store.add_version(i, version);
    }

    // Get rows in ascending PK order
    let rows = store.collect_rows_pk_ordered(2.into(), true, 3, 0);
    assert!(rows.is_some());
    let rows = rows.unwrap();
    assert_eq!(rows.len(), 3);

    // First 3 rows in ascending PK order should be row_ids 1, 2, 3
    // With values 10, 20, 30
    assert_eq!(rows[0].1.get(0), Some(&Value::from(10)));
    assert_eq!(rows[1].1.get(0), Some(&Value::from(20)));
    assert_eq!(rows[2].1.get(0), Some(&Value::from(30)));

    // Test descending order
    let rows_desc = store.collect_rows_pk_ordered(2.into(), false, 3, 0);
    assert!(rows_desc.is_some());
    let rows_desc = rows_desc.unwrap();
    assert_eq!(rows_desc.len(), 3);

    // First 3 rows in descending PK order should be row_ids 5, 4, 3
    // With values 50, 40, 30
    assert_eq!(rows_desc[0].1.get(0), Some(&Value::from(50)));
    assert_eq!(rows_desc[1].1.get(0), Some(&Value::from(40)));
    assert_eq!(rows_desc[2].1.get(0), Some(&Value::from(30)));

    // Test with offset
    let rows_offset = store.collect_rows_pk_ordered(2.into(), true, 2, 2);
    assert!(rows_offset.is_some());
    let rows_offset = rows_offset.unwrap();
    assert_eq!(rows_offset.len(), 2);
    // Skip first 2 (values 10, 20), get next 2 (values 30, 40)
    assert_eq!(rows_offset[0].1.get(0), Some(&Value::from(30)));
    assert_eq!(rows_offset[1].1.get(0), Some(&Value::from(40)));
}

#[test]
fn test_count_visible() {
    let checker = Arc::new(TestVisibilityChecker::new());
    let store =
        VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

    assert_eq!(
        store.count_visible_rows(1.into(), Deadline::NONE).unwrap(),
        0
    );

    // Add rows
    for i in 1..=10 {
        let row = Row::from(vec![Value::from(i)]);
        let version = RowVersion::new(1, row);
        store.add_version(i, version);
    }

    assert_eq!(
        store.count_visible_rows(2.into(), Deadline::NONE).unwrap(),
        10
    );
}

#[test]
fn test_descending_order_returns_correct_version_under_snapshot_isolation() {
    let checker = Arc::new(TestVisibilityChecker::new());
    let store =
        VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

    // Tx 1: insert row_id=1 with value=100, row_id=2 with value=200
    let row1 = Row::from(vec![Value::from(100)]);
    store.add_version(1, RowVersion::new(1, row1));
    let row2 = Row::from(vec![Value::from(200)]);
    store.add_version(2, RowVersion::new(1, row2));

    // Tx 3: update row_id=1 with new value=999
    // This creates a version chain: HEAD(txn=3, val=999) -> prev(txn=1, val=100)
    let updated_row = Row::from(vec![Value::from(999)]);
    store.add_version(1, RowVersion::new(3, updated_row));

    // Viewer txn_id=2: sees txn<=2, so sees txn=1 but NOT txn=3
    // Expected: row_id=1 should have value=100, row_id=2 should have value=200

    // Ascending order — materializes during iteration (should be correct)
    let asc = store
        .collect_rows_pk_ordered(2.into(), true, 100, 0)
        .unwrap();
    assert_eq!(asc.len(), 2, "Should see 2 rows ascending");
    // row_id=1 should have the original value (100), NOT the update (999)
    let (rid1, data1) = &asc[0];
    assert_eq!(*rid1, 1);
    assert_eq!(
        data1.get(0),
        Some(&Value::from(100)),
        "Ascending: row_id=1 should have original value 100, not updated 999"
    );

    // Descending order
    let desc = store
        .collect_rows_pk_ordered(2.into(), false, 100, 0)
        .unwrap();
    assert_eq!(desc.len(), 2, "Should see 2 rows descending");
    // row_id=1 is at index 1 in descending order (row_id=2 comes first)
    let (rid1_desc, data1_desc) = &desc[1];
    assert_eq!(*rid1_desc, 1);
    assert_eq!(
        data1_desc.get(0),
        Some(&Value::from(100)),
        "Descending: row_id=1 should have original value 100, not updated 999"
    );
}
