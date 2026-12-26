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

//! Unique keys, the index entries of rows, and the record of removed entries.

use super::*;
use crate::storage::mvcc::version_store::removals::HASHED_REMOVALS;
use crate::storage::mvcc::version_store::transaction::key_hash;

/// Answers the current sequence, counting the questions asked while the
/// store's removal history was not locked
struct LockWatchingChecker {
    store: std::sync::OnceLock<std::sync::Weak<VersionStore>>,
    asked: std::sync::atomic::AtomicUsize,
    asked_unlocked: std::sync::atomic::AtomicUsize,
}

impl VisibilityChecker for LockWatchingChecker {
    fn is_visible(&self, version_txn_id: i64, viewing_txn_id: i64) -> bool {
        version_txn_id <= viewing_txn_id
    }

    fn get_current_sequence(&self) -> i64 {
        if let Some(store) = self.store.get().and_then(std::sync::Weak::upgrade) {
            self.asked.fetch_add(1, Ordering::Relaxed);
            if store.removal_history.try_write().is_some() {
                self.asked_unlocked.fetch_add(1, Ordering::Relaxed);
            }
        }
        7
    }
}

#[test]
fn an_ended_removal_is_stamped_under_the_history_lock() {
    let checker = Arc::new(LockWatchingChecker {
        store: std::sync::OnceLock::new(),
        asked: std::sync::atomic::AtomicUsize::new(0),
        asked_unlocked: std::sync::atomic::AtomicUsize::new(0),
    });
    let store = Arc::new(VersionStore::with_visibility_checker(
        "t".to_string(),
        test_schema(),
        Arc::clone(&checker) as Arc<dyn VisibilityChecker>,
    ));
    assert!(checker.store.set(Arc::downgrade(&store)).is_ok());
    let mut removals = Removals::new(5);
    removals.push_row(1, 1, smallvec::smallvec![Value::from(1)]);
    let removals = Arc::new(removals);
    store.publish_removals(&removals);
    store.end_removals(&removals);
    assert_eq!(
        (
            checker.asked.load(Ordering::Relaxed),
            checker.asked_unlocked.load(Ordering::Relaxed)
        ),
        (1, 0),
        "the stamp is read under the lock that orders the ended records"
    );
}

/// A record past the hashed size finds a key's row by the hash as a
/// small one finds it by a scan, in its own index only, past a row the
/// batch names under the key and the index never held
#[test]
fn a_removed_key_is_found_by_its_index_in_small_and_hashed_records() {
    for rows in [3i64, HASHED_REMOVALS as i64 * 4] {
        let mut removals = Removals::new(5);
        let list: Vec<(i64, Vec<Value>)> = std::iter::once((0, vec![Value::from(20)]))
            .chain((1..=rows).map(|row_id| (row_id, vec![Value::from(row_id * 10)])))
            .collect();
        // The index never held the row the list names first
        removals.push_batch(7, Arc::new(list), std::slice::from_ref(&(0..1)));
        removals.push_row(8, 99, smallvec::smallvec![Value::from(20)]);
        for (identity, key, row) in [
            (7, 20, Some(2)),
            (7, rows * 10, Some(rows)),
            (8, 20, Some(99)),
            (8, 30, None),
            (7, 25, None),
            (9, 20, None),
        ] {
            assert_eq!(
                removals.row_of_key(identity, &[Value::from(key)]),
                row,
                "{rows} rows, index {identity}, key {key}"
            );
        }
    }
}

#[test]
fn a_key_taken_and_given_up_again_keeps_one_row_entered() {
    use crate::core::types::DataType;
    use crate::storage::index::HashIndex;
    let store = Arc::new(VersionStore::new("t".to_string(), test_schema()));
    let index = Arc::new(HashIndex::new(
        "t_u".to_string(),
        "t".to_string(),
        vec!["u".to_string()],
        vec![1],
        vec![DataType::Integer],
        true,
        0,
    ));
    store.add_index("t_u".to_string(), index.clone());
    let mut txn = TransactionVersionStore::new(Arc::clone(&store), 1);
    txn.track_keys();
    let key = [Value::from(1i64)];
    for row_id in 1..=50 {
        assert_eq!(txn.claim_key(&*index, &key, row_id).unwrap(), None);
        let row = Row::from(vec![Value::from(row_id), Value::from(1i64)]);
        txn.put(row_id, row.clone(), false).unwrap();
        txn.put(row_id, row, true).unwrap();
    }
    let tracking = txn.tracking.as_deref().unwrap();
    let entered: usize = (tracking.local_keys[0].1.by_hash.values())
        .map(|rows| rows.len())
        .sum();
    assert_eq!(entered, 1, "rows entered for the key");
}

#[test]
fn a_row_moved_off_a_key_and_back_stays_entered_once() {
    use crate::core::types::DataType;
    use crate::storage::index::HashIndex;
    let store = Arc::new(VersionStore::new("t".to_string(), test_schema()));
    let index = Arc::new(HashIndex::new(
        "t_u".to_string(),
        "t".to_string(),
        vec!["u".to_string()],
        vec![1],
        vec![DataType::Integer],
        true,
        0,
    ));
    store.add_index("t_u".to_string(), index.clone());
    let mut txn = TransactionVersionStore::new(Arc::clone(&store), 1);
    txn.track_keys();
    let row = |id: i64, u: i64| Row::from(vec![Value::from(id), Value::from(u)]);
    txn.put(1, row(1, -1), false).unwrap();
    txn.put(2, row(2, 2), false).unwrap();
    for _ in 0..50 {
        for (id, u) in [(1, 1), (2, -1), (2, 2), (1, -1)] {
            txn.put(id, row(id, u), false).unwrap();
        }
        for (id, u) in [(1, -1), (2, 2)] {
            assert_eq!(txn.claim_key(&*index, &[Value::from(u)], id).unwrap(), None);
        }
    }
    let tracking = txn.tracking.as_deref().unwrap();
    let held = tracking.local_keys[0].1.by_hash[&key_hash(&[Value::from(-1i64)])].len();
    assert_eq!(held, 1, "rows entered for key -1");
}

#[test]
fn a_holder_met_again_after_moving_back_stays_entered_once() {
    use crate::core::types::DataType;
    use crate::storage::index::HashIndex;
    let store = Arc::new(VersionStore::new("t".to_string(), test_schema()));
    let index = Arc::new(HashIndex::new(
        "t_u".to_string(),
        "t".to_string(),
        vec!["u".to_string()],
        vec![1],
        vec![DataType::Integer],
        true,
        0,
    ));
    store.add_index("t_u".to_string(), index.clone());
    let mut txn = TransactionVersionStore::new(Arc::clone(&store), 1);
    txn.track_keys();
    let row = |id: i64, u: i64| Row::from(vec![Value::from(id), Value::from(u)]);
    txn.put(1, row(1, 1), false).unwrap();
    txn.put(2, row(2, 2), false).unwrap();
    for new_row in 101..151 {
        for (id, u) in [(1, 1), (2, -1), (2, 2), (1, -1)] {
            txn.put(id, row(id, u), false).unwrap();
        }
        let met = txn.claim_key(&*index, &[Value::from(-1i64)], new_row);
        assert_eq!(met.unwrap(), Some(1), "holder of -1");
    }
    let tracking = txn.tracking.as_deref().unwrap();
    let held = tracking.local_keys[0].1.by_hash[&key_hash(&[Value::from(-1i64)])].len();
    assert_eq!(held, 1, "rows entered for key -1");
}

#[test]
fn statements_that_fail_on_one_key_leave_each_row_entered_once() {
    use crate::core::types::DataType;
    use crate::storage::index::HashIndex;
    let store = Arc::new(VersionStore::new("t".to_string(), test_schema()));
    let index = Arc::new(HashIndex::new(
        "t_u".to_string(),
        "t".to_string(),
        vec!["u".to_string()],
        vec![1],
        vec![DataType::Integer],
        true,
        0,
    ));
    store.add_index("t_u".to_string(), index.clone());
    let mut txn = TransactionVersionStore::new(Arc::clone(&store), 1);
    txn.track_keys();
    let row = |id: i64, u: i64| Row::from(vec![Value::from(id), Value::from(u)]);
    for id in 1..=3 {
        txn.put(id, row(id, id), false).unwrap();
    }
    for _ in 0..50 {
        let cut = crate::storage::mvcc::timestamp::last_write_order();
        for id in 1..=3 {
            txn.put(id, row(id, -1), false).unwrap();
        }
        let met = txn.claim_key(&*index, &[Value::from(-1i64)], 1).unwrap();
        assert!(met.is_some(), "a holder of -1 besides row 1");
        txn.rollback_to_timestamp_with_pending(cut, &[]);
    }
    let tracking = txn.tracking.as_deref().unwrap();
    let entered: usize = (tracking.local_keys[0].1.by_hash.values())
        .map(|rows| rows.len())
        .sum();
    assert!(entered <= 3, "rows entered: {entered}");
}

#[test]
fn test_delete_in_a_store_without_a_checker_commits() {
    checkerless_delete_releases_unique_key(|store| {
        let mut second = TransactionVersionStore::new(Arc::clone(store), 2);
        second.put(1, Row::new(), true).unwrap();
        second.commit().unwrap();
        1
    });
}

#[test]
fn batch_delete_without_a_checker_releases_the_unique_key() {
    checkerless_delete_releases_unique_key(|store| {
        let mut second = TransactionVersionStore::new(Arc::clone(store), 2);
        second
            .put_batch_deleted([(1, Row::new()), (2, Row::new())].into_iter().collect())
            .unwrap();
        second.commit().unwrap();
        2
    });
}

#[test]
fn mark_deleted_without_a_checker_releases_the_unique_key() {
    checkerless_delete_releases_unique_key(|store| {
        store.mark_deleted(1, 2);
        1
    });
}

fn checkerless_delete_releases_unique_key(delete: impl FnOnce(&Arc<VersionStore>) -> i32) {
    let schema = SchemaBuilder::new("test_table")
        .column("id", DataType::Integer, false, true)
        .column("k", DataType::Integer, false, false)
        .build();
    let store = Arc::new(VersionStore::new("test_table", schema));
    let index = Arc::new(crate::storage::index::BTreeIndex::new(
        "k_unique".to_string(),
        "test_table".to_string(),
        1,
        "k".to_string(),
        DataType::Integer,
        true,
    ));
    store.add_index("k_unique".to_string(), index.clone());
    let row = |id| Row::from(vec![Value::from(id), Value::from(7i64)]);
    let key = [Value::from(7i64)];
    let mut first = TransactionVersionStore::new(Arc::clone(&store), 1);
    first.put(1, row(1i64), false).unwrap();
    first
        .put(
            2,
            Row::from(vec![Value::from(2i64), Value::from(8i64)]),
            false,
        )
        .unwrap();
    first.commit().unwrap();
    assert_eq!(index.get_row_ids_equal(&key).as_slice(), &[1]);

    let cleaned = delete(&store);
    let before_gc = index.get_row_ids_equal(&key);
    assert_eq!(
        store.cleanup_deleted_rows(std::time::Duration::ZERO),
        cleaned
    );
    let after_gc = index.get_row_ids_equal(&key);
    let mut third = TransactionVersionStore::new(Arc::clone(&store), 3);
    third.put(3, row(3i64), false).unwrap();
    let reinsert = third.commit();
    assert!(
            before_gc.is_empty() && after_gc.is_empty() && reinsert.is_ok(),
            "old membership before GC: {before_gc:?}, after GC: {after_gc:?}; new PK commit: {reinsert:?}"
        );
    assert_eq!(index.get_row_ids_equal(&key).as_slice(), &[3]);
}

/// A delete added straight to the store leaves the indexes to its caller:
/// reclaiming the row keeps its UNIQUE entry, and taking the delete back
/// finds the row by its key again
#[test]
fn a_delete_added_directly_leaves_its_index_entry_to_the_caller() {
    let schema = SchemaBuilder::new("test_table")
        .column("id", DataType::Integer, false, true)
        .column("k", DataType::Integer, false, false)
        .build();
    let deleted = || RowVersion {
        txn_id: 2,
        deleted_at_txn_id: 2,
        data: Row::new(),
        create_time: 0,
    };
    type Delete = fn(&VersionStore, RowVersion) -> Option<Applied>;
    let deletes: [(&str, Delete); 3] = [
        ("add_version", |store, version| {
            store.add_version(1, version);
            None
        }),
        ("add_version_single", |store, version| {
            Some(store.add_version_single(1, version, None).unwrap())
        }),
        ("add_versions_batch", |store, version| {
            store
                .add_versions_batch(vec![(1, version)], None)
                .unwrap()
                .pop()
        }),
    ];
    for (name, delete) in deletes {
        let store = Arc::new(VersionStore::new("test_table", schema.clone()));
        let index = Arc::new(crate::storage::index::BTreeIndex::new(
            "k_unique".to_string(),
            "test_table".to_string(),
            1,
            "k".to_string(),
            DataType::Integer,
            true,
        ));
        store.add_index("k_unique".to_string(), index.clone());
        let key = [Value::from(7i64)];
        let mut first = TransactionVersionStore::new(Arc::clone(&store), 1);
        first
            .put(
                1,
                Row::from(vec![Value::from(1i64), Value::from(7i64)]),
                false,
            )
            .unwrap();
        first.commit().unwrap();

        let applied = delete(&store, deleted());
        assert_eq!(index.get_row_ids_equal(&key).as_slice(), &[1], "{name}");
        if let Some(applied) = applied {
            store.unpublish_version(&applied, 2);
            let head = store.head_for_delete(1, crate::common::deadline::Deadline::NONE);
            assert!(
                matches!(head, Ok(Some(ref v)) if v.txn_id == 1 && !v.is_deleted()),
                "{name}: undone to {head:?}"
            );
            assert_eq!(index.get_row_ids_equal(&key).as_slice(), &[1], "{name}");
            delete(&store, deleted());
        }
        assert_eq!(
            store.cleanup_deleted_rows(std::time::Duration::ZERO),
            1,
            "{name}"
        );
        assert_eq!(index.get_row_ids_equal(&key).as_slice(), &[1], "{name}");
    }
}

#[test]
fn test_a_met_key_in_a_store_without_a_checker_stays_a_violation() {
    let store = Arc::new(VersionStore::new("test_table", test_schema()));
    let mut first = TransactionVersionStore::new(Arc::clone(&store), 1);
    first
        .put(1, Row::from(vec![Value::from(42)]), false)
        .unwrap();
    first.commit().unwrap();
    let second = TransactionVersionStore::new(Arc::clone(&store), 2);
    assert!(second.open_holder(1, None).is_none());
}

#[test]
fn test_version_store_index_operations() {
    use crate::core::types::DataType;
    use crate::storage::index::HashIndex;

    let store = VersionStore::new("test_table".to_string(), test_schema());

    // No indexes initially
    assert!(!store.index_exists("idx_test"));
    assert!(store.list_indexes().is_empty());

    // Add an index with all required parameters
    let index = Arc::new(HashIndex::new(
        "idx_test".to_string(),
        "test_table".to_string(),
        vec!["test_col".to_string()],
        vec![0],
        vec![DataType::Integer],
        false,
        0,
    ));
    store.add_index("idx_test".to_string(), index);

    assert!(store.index_exists("idx_test"));
    assert_eq!(store.list_indexes().len(), 1);

    // Get index
    assert!(store.get_index("idx_test").is_some());
    assert!(store.get_index("nonexistent").is_none());

    // Get by column
    assert!(store.get_index_by_column("test_col").is_some());

    // Remove index
    let removed = store.remove_index("idx_test");
    assert!(removed.is_some());
    assert!(!store.index_exists("idx_test"));
}

#[test]
fn test_unique_constraint_swap() {
    use crate::core::DataType;
    use crate::storage::index::HashIndex;

    // Setup: Table with unique index on column 'u' (index 1)
    let schema = crate::core::SchemaBuilder::new("test_swap")
        .column("id", DataType::Integer, false, true) // nullable=false, pk=true
        .column("u", DataType::Integer, true, false) // nullable=true, pk=false
        .build();

    let checker = Arc::new(TestVisibilityChecker::new());
    let store = Arc::new(VersionStore::with_visibility_checker(
        "test_swap".to_string(),
        schema.clone(),
        checker,
    ));

    // Create Unique Hash Index on 'u'
    let index = Arc::new(HashIndex::new(
        "idx_u".to_string(),
        "test_swap".to_string(),
        vec!["u".to_string()],
        vec![1],
        vec![DataType::Integer],
        true, // is_unique
        0,
    ));
    store.add_index("idx_u".to_string(), index);

    // Initial data: (1, 10), (2, 20)
    let mut txn1 = TransactionVersionStore::new(Arc::clone(&store), 1);
    txn1.put(1, Row::from(vec![Value::from(1), Value::from(10)]), false)
        .unwrap();
    txn1.put(2, Row::from(vec![Value::from(2), Value::from(20)]), false)
        .unwrap();
    txn1.commit().unwrap();

    // Swap: (1, 20), (2, 10) in Single Transaction
    let mut txn2 = TransactionVersionStore::new(Arc::clone(&store), 2);

    // Update row 1: 10 -> 20 (conflict with row 2's old value)
    txn2.put(1, Row::from(vec![Value::from(1), Value::from(20)]), false)
        .unwrap();

    // Update row 2: 20 -> 10 (taking row 1's old value)
    txn2.put(2, Row::from(vec![Value::from(2), Value::from(10)]), false)
        .unwrap();

    // Commit should succeed
    let result = txn2.commit();
    assert!(result.is_ok(), "Commit failed: {:?}", result.err());

    // Verify values
    let v1_new = store.get_visible_version(1, 3.into()).unwrap();
    assert_eq!(v1_new.data.get(1).unwrap(), &Value::from(20));

    let v2_new = store.get_visible_version(2, 3.into()).unwrap();
    assert_eq!(v2_new.data.get(1).unwrap(), &Value::from(10));
}

#[test]
fn test_unique_constraint_performance_bulk_update() {
    use crate::core::DataType;
    use crate::storage::index::HashIndex;
    use std::time::Instant;

    // Setup: Table with unique index on column 'u' (index 1)
    let schema = crate::core::SchemaBuilder::new("test_perf")
        .column("id", DataType::Integer, false, true) // nullable=false, pk=true
        .column("u", DataType::Integer, true, false) // nullable=true, pk=false
        .build();

    let checker = Arc::new(TestVisibilityChecker::new());
    let store = Arc::new(VersionStore::with_visibility_checker(
        "test_perf".to_string(),
        schema.clone(),
        checker,
    ));

    // Create Unique Hash Index on 'u'
    let index = Arc::new(HashIndex::new(
        "idx_u".to_string(),
        "test_perf".to_string(),
        vec!["u".to_string()],
        vec![1],
        vec![DataType::Integer],
        true, // is_unique
        0,
    ));
    store.add_index("idx_u".to_string(), index);

    let row_count = 30000;
    let mut txn1 = TransactionVersionStore::new(Arc::clone(&store), 1);
    for i in 0..row_count {
        txn1.put(
            i as i64,
            Row::from(vec![Value::from(i), Value::from(i)]),
            false,
        )
        .unwrap();
    }
    txn1.commit().unwrap();

    let mut txn2 = TransactionVersionStore::new(Arc::clone(&store), 2);
    // Bulk update: shift every value by 1 (e.g., 0->1, 1->2, ... 4999->5000)
    // This will cause every row to conflict with the next one's old value
    for i in 0..row_count {
        txn2.put(
            i as i64,
            Row::from(vec![Value::from(i), Value::from(i + 1)]),
            false,
        )
        .unwrap();
    }

    let start = Instant::now();
    txn2.commit().unwrap();
    let duration = start.elapsed();
    println!("Commit time for {} rows: {:?}", row_count, duration);

    // If it's O(N^2), 30000 rows would take several seconds.
    // If it's O(N), it should be < 200ms normally.
    // Coverage instrumentation (llvm-cov) adds ~2-3x overhead, so use 2000ms.
    assert!(
        duration.as_millis() < 2000,
        "Performance regression detected! Commit took {:?}",
        duration
    );
}
