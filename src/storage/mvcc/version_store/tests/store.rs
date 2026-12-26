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

//! The store itself: its records, map pools, layout, counters, schema, close, recovery and truncate.

use super::*;
use crate::common::new_i64_map_with_capacity;
use crate::storage::mvcc::version_store::map_pool::{pool_map, MAP_POOL_MAX_SIZE};

#[test]
fn a_pool_keeps_a_small_map_and_frees_a_large_one() {
    fn pooled<V>(what: &str) {
        let pool = Mutex::new(Vec::new());
        let large = new_i64_map_with_capacity::<V>(700);
        let small = new_i64_map_with_capacity::<V>(96);
        assert_eq!((large.capacity(), small.capacity()), (1_024, 128));
        pool_map(&pool, large);
        pool_map(&pool, small);
        let capacities: Vec<usize> = pool.lock().iter().map(I64Map::capacity).collect();
        assert_eq!(capacities, [128], "{what}");
        for _ in 1..MAP_POOL_MAX_SIZE + 1 {
            pool_map(&pool, new_i64_map_with_capacity::<V>(96));
        }
        assert_eq!(pool.lock().len(), MAP_POOL_MAX_SIZE, "{what}: a full pool");
    }
    pooled::<VersionList>("versions");
    pooled::<WriteSetEntry>("write set");
}

#[test]
fn test_row_version_creation() {
    let row = Row::from(vec![Value::from(1), Value::from("test")]);
    let version = RowVersion::new(1, row);

    assert_eq!(version.txn_id, 1);
    assert!(!version.is_deleted());
    assert!(version.create_time > 0);
}

#[test]
fn test_row_version_deleted() {
    let row = Row::from(vec![Value::from(1)]);
    let version = RowVersion::new_deleted(1, row);

    assert!(version.is_deleted());
    assert_eq!(version.deleted_at_txn_id, 1);
}

/// The layout admission sees is the one the transaction's rows are held
/// in, whatever handle holds the store: a handle under another layout
/// that takes it, as a commit does, and a store filled before its cell
#[test]
fn admission_sees_the_layout_the_rows_are_held_in() {
    let store = Arc::new(VersionStore::new("t".to_string(), test_schema()));
    let cell = TxnTableStore::new(TransactionVersionStore::new(Arc::clone(&store), 1));
    cell.write_for(0)
        .put(1, Row::from(vec![Value::from(1i64)]), false)
        .unwrap();
    let newer = cell.write_for(1);
    assert!(cell.admit(&store, 1).is_err(), "held by a newer handle");
    drop(newer);
    let settling = cell.write_store();
    assert!(
        cell.admit(&store, 1).is_err(),
        "held to commit or roll back"
    );
    drop(settling);

    let mut filled = TransactionVersionStore::new(Arc::clone(&store), 2);
    filled
        .put(2, Row::from(vec![Value::from(2i64)]), false)
        .unwrap();
    let cell = TxnTableStore::new(filled);
    assert!(cell.admit(&store, 1).is_err(), "filled before its cell");
}

#[test]
fn test_version_store_auto_increment() {
    let store = VersionStore::new("test_table".to_string(), test_schema());

    assert_eq!(store.get_auto_increment_counter(), 0);
    assert_eq!(store.try_next_auto_increment_id(), Some(1));
    assert_eq!(store.try_next_auto_increment_id(), Some(2));
    assert_eq!(store.get_auto_increment_counter(), 2);
}

#[test]
fn test_version_store_set_auto_increment() {
    let store = VersionStore::new("test_table".to_string(), test_schema());

    assert!(store.set_auto_increment_counter(10));
    assert_eq!(store.get_auto_increment_counter(), 10);

    // Should not go backwards
    assert!(!store.set_auto_increment_counter(5));
    assert_eq!(store.get_auto_increment_counter(), 10);

    // Should update if higher
    assert!(store.set_auto_increment_counter(20));
    assert_eq!(store.get_auto_increment_counter(), 20);
}

#[test]
fn test_version_store_close() {
    let store = VersionStore::new("test_table".to_string(), test_schema());

    assert!(!store.is_closed());
    store.close();
    assert!(store.is_closed());

    // Operations should be no-ops when closed
    let row = Row::from(vec![Value::from(1)]);
    store.add_version(100, RowVersion::new(1, row));
    assert_eq!(store.row_count(), 0);
}

#[test]
fn test_row_version_with_timestamp() {
    let row = Row::from(vec![Value::from(1)]);
    let timestamp = 12345678;
    let version = RowVersion::new_with_timestamp(1, row, timestamp);

    assert_eq!(version.txn_id, 1);
    assert_eq!(version.create_time, timestamp);
    assert!(!version.is_deleted());
}

#[test]
fn test_row_version_debug_display() {
    let row = Row::from(vec![Value::from(42)]);
    let version = RowVersion::new(1, row);

    let debug = format!("{:?}", version);
    assert!(debug.contains("RowVersion"));
    assert!(debug.contains("txn_id: 1"));
    assert!(debug.contains("create_time"));

    let display = format!("{}", version);
    assert!(display.contains("TxnID: 1"));
    assert!(display.contains("CreateTime"));
}

#[test]
fn test_write_set_entry_clone() {
    let row = Row::from(vec![Value::from(1)]);
    let version = RowVersion::new(1, row);

    let entry = WriteSetEntry {
        read_version: Some(version),
        sealed: false,
        shared: false,
    };

    let cloned = entry.clone();
    assert!(cloned.read_version.is_some());

    // Test with None
    let empty_entry = WriteSetEntry {
        read_version: None,
        sealed: false,
        shared: false,
    };
    let cloned_empty = empty_entry.clone();
    assert!(cloned_empty.read_version.is_none());
}

#[test]
fn test_version_store_with_capacity() {
    let store = VersionStore::with_capacity("test_table".to_string(), test_schema(), None, 100);

    assert_eq!(store.table_name(), "test_table");
    assert_eq!(store.row_count(), 0);
}

#[test]
fn test_version_store_apply_recovered_version() {
    let store = VersionStore::new("test_table".to_string(), test_schema());

    // Apply a recovered version
    let row = Row::from(vec![Value::from(42)]);
    let version = RowVersion::new(1, row);
    store.apply_recovered_version(100, version);

    assert_eq!(store.row_count(), 1);
    assert!(store.quick_check_row_existence(100));
}

#[test]
fn test_version_store_schema_operations() {
    let store = VersionStore::new("test_table".to_string(), test_schema());

    // Get schema
    let schema = store.schema();
    assert_eq!(schema.table_name, "test_table");

    // Modify schema through mutable reference
    {
        let schema_guard = store.schema_mut();
        // Just verify we can get mutable access
        assert_eq!(schema_guard.table_name, "test_table");
    }
}

#[test]
fn test_version_store_visibility_checker_setter() {
    let mut store = VersionStore::new("test_table".to_string(), test_schema());

    // Set a new visibility checker
    let checker = Arc::new(TestVisibilityChecker::new());
    store.set_visibility_checker(checker);

    // Verify it works with the new checker
    let row = Row::from(vec![Value::from(42)]);
    let version = RowVersion::new(1, row);
    store.add_version(100, version);

    let visible = store.get_visible_version(100, 2.into());
    assert!(visible.is_some());
}

#[test]
fn test_pack_arena_idx_no_overflow() {
    // Verify that NonZeroU64 handles all valid indices correctly without overflow

    // Case 1: Small index
    let small = 100usize;
    let packed = pack_arena_idx(small);
    assert!(packed.is_some());
    assert_eq!(unpack_arena_idx(packed), Some(small));

    // Case 2: Max u32 value (previously caused issues with NonZeroU32)
    let max_u32 = u32::MAX as usize;
    let packed_u32 = pack_arena_idx(max_u32);
    assert!(packed_u32.is_some());
    assert_eq!(unpack_arena_idx(packed_u32), Some(max_u32));

    // Case 3: Beyond u32::MAX (previously caused corruption with NonZeroU32)
    let beyond_u32 = u32::MAX as usize + 1;
    let packed_beyond = pack_arena_idx(beyond_u32);
    assert!(packed_beyond.is_some());
    assert_eq!(unpack_arena_idx(packed_beyond), Some(beyond_u32)); // Now correct!

    // Case 4: Large index (5 billion - would have corrupted with u32)
    let large = 5_000_000_000usize;
    let packed_large = pack_arena_idx(large);
    assert!(packed_large.is_some());
    assert_eq!(unpack_arena_idx(packed_large), Some(large)); // Now correct!

    // Case 5: Zero index
    let zero = 0usize;
    let packed_zero = pack_arena_idx(zero);
    assert!(packed_zero.is_some());
    assert_eq!(unpack_arena_idx(packed_zero), Some(zero));

    assert_eq!(unpack_arena_idx(None), None);
}

/// Verify that truncate_all() holds uncommitted_writes(W) during the
/// entire check-and-clear sequence, preventing the TOCTOU race where
/// a concurrent try_claim_row() could add a claim between the check
/// and the clear.
///
/// With the fix, truncate_all() holds uncommitted_writes(W) for the
/// entire duration, so any concurrent try_claim_row() blocks until
/// truncate completes — at which point truncate has already cleared
/// the table and the UPDATE will operate on a clean state.
#[test]
fn test_truncate_blocks_concurrent_claims() {
    use std::sync::{Arc, Barrier};
    use std::thread;

    let checker = Arc::new(TestVisibilityChecker::new());
    let store = Arc::new(VersionStore::with_visibility_checker(
        "test_table".to_string(),
        test_schema(),
        checker,
    ));

    // Setup: 10 committed rows
    for i in 1..=10 {
        let row = Row::from(vec![Value::from(i)]);
        store.add_version(i, RowVersion::new(1, row));
    }
    assert_eq!(store.committed_row_count.load(Ordering::Relaxed), 10);

    // Pre-claim a row to simulate an in-progress UPDATE
    store
        .try_claim_row(5, 99)
        .expect("claim should succeed on fresh store");

    // truncate_all must fail because uncommitted_writes is not empty
    let result = store.truncate_all();
    assert!(
        result.is_err(),
        "truncate must fail when uncommitted writes exist"
    );

    // Verify data was NOT destroyed
    assert_eq!(
        store.committed_row_count.load(Ordering::Relaxed),
        10,
        "row count must be unchanged after failed truncate"
    );
    assert_eq!(store.versions.read().len(), 10);

    // Release the claim, then truncate should succeed
    store.release_row_claim(5, 99);
    let count = store.truncate_all().expect("truncate should succeed now");
    assert_eq!(count, 10);
    assert!(store.versions.read().is_empty());
    assert!(store.uncommitted_writes.read().is_empty());

    // Concurrent test: truncate holds the lock, blocking try_claim_row
    // Insert fresh data for next round
    for i in 1..=5 {
        let row = Row::from(vec![Value::from(i)]);
        store.add_version(i, RowVersion::new(1, row));
    }
    // Force committed_row_count to reflect the 5 rows
    store.committed_row_count.store(5, Ordering::Relaxed);

    let barrier = Arc::new(Barrier::new(2));
    let store2 = Arc::clone(&store);
    let barrier2 = Arc::clone(&barrier);

    // Thread: try to claim a row concurrently with truncate
    let handle = thread::spawn(move || {
        barrier2.wait();
        // This will either:
        // a) Execute BEFORE truncate's lock → claim succeeds, truncate sees
        //    non-empty uncommitted_writes → truncate fails (correct!)
        // b) Execute AFTER truncate's lock → claim succeeds on empty store
        //    (correct, no data to corrupt)
        store2.try_claim_row(3, 200)
    });

    barrier.wait();
    let truncate_result = store.truncate_all();
    let claim_result = handle.join().unwrap();

    // Both operations complete without panic.
    // Either truncate succeeded (claim was after) or failed (claim was before).
    // In no case should a ghost row appear.
    if truncate_result.is_ok() {
        // Truncate completed first — table is empty, claim is on empty store
        assert!(store.versions.read().is_empty() || store.versions.read().len() <= 1);
    } else {
        // Claim was first — truncate correctly rejected
        assert!(claim_result.is_ok());
    }
}
