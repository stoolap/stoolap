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

//! The versions behind a row's head: their limit, their cleanup, and the ones a view still reads.

use super::*;

#[test]
fn test_version_history_limit_drop() {
    let checker = Arc::new(TestVisibilityChecker::new());
    let mut store =
        VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

    // Set a small limit for testing
    store.set_max_version_history(3);

    let row_id = 100;

    // Add 5 versions to the same row
    // v1: depth=1, v2: depth=2, v3: depth=3
    // v4: depth=4 > 3, triggers drop -> depth=2
    // v5: depth=3
    for txn_id in 1..=5 {
        let row = Row::from(vec![Value::from(txn_id)]);
        let version = RowVersion::new(txn_id, row);
        store.add_version(row_id, version);
    }

    // After 5 versions with limit 3:
    // v4 triggered drop (4 > 3), so chain was: v4 -> v3 -> None (depth=2)
    // v5 added: v5 -> v4 -> v3 -> None (depth=3)
    let versions = store.versions.read().clone();
    let entry = versions.get(row_id).expect("Row should exist");

    // Count actual chain length
    let chain_depth = count_chain_depth(entry);

    // Chain depth should be at most limit + 1 (oscillates between 2 and limit+1)
    assert!(
        chain_depth <= 4,
        "Chain depth {} exceeds limit+1",
        chain_depth
    );
}

#[test]
fn test_version_history_drop_cycles() {
    let checker = Arc::new(TestVisibilityChecker::new());
    let mut store =
        VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

    // Set limit to 5
    store.set_max_version_history(5);

    let row_id = 100;

    // Add 20 versions - drop should happen multiple times
    // Pattern: 1,2,3,4,5,6(drop->2),3,4,5,6(drop->2),...
    for txn_id in 1..=20 {
        let row = Row::from(vec![Value::from(txn_id)]);
        let version = RowVersion::new(txn_id, row);
        store.add_version(row_id, version);
    }

    // Verify chain is bounded (between 2 and limit+1)
    let versions = store.versions.read().clone();
    let entry = versions.get(row_id).expect("Row should exist");

    let mut count = 1;
    let mut current = entry.prev.as_ref();
    while let Some(prev) = current {
        count += 1;
        current = prev.prev.as_ref();
    }

    assert!(
        count <= 6,
        "Chain length {} exceeds limit+1 (6) after 20 updates",
        count
    );
    assert!(count >= 2, "Chain length {} should be at least 2", count);
}

#[test]
fn test_version_history_unlimited() {
    let checker = Arc::new(TestVisibilityChecker::new());
    let mut store =
        VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

    // Set to unlimited (0)
    store.set_max_version_history(0);

    let row_id = 100;

    // Add 15 versions
    for txn_id in 1..=15 {
        let row = Row::from(vec![Value::from(txn_id)]);
        let version = RowVersion::new(txn_id, row);
        store.add_version(row_id, version);
    }

    // Count chain length - should be 15 (unlimited)
    let versions = store.versions.read().clone();
    let entry = versions.get(row_id).expect("Row should exist");

    let mut count = 1;
    let mut current = entry.prev.as_ref();
    while let Some(prev) = current {
        count += 1;
        current = prev.prev.as_ref();
    }

    assert_eq!(count, 15, "Unlimited mode should keep all 15 versions");
}

#[test]
fn test_version_history_batch_drop() {
    let checker = Arc::new(TestVisibilityChecker::new());
    let mut store =
        VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

    // Set limit to 3
    store.set_max_version_history(3);

    let row_id = 100;

    // First add some versions individually (depth reaches 3)
    for txn_id in 1..=3 {
        let row = Row::from(vec![Value::from(txn_id)]);
        let version = RowVersion::new(txn_id, row);
        store.add_version(row_id, version);
    }

    // Now add more via batch - each will trigger drop when exceeding limit
    let batch: Vec<(i64, RowVersion)> = (4..=7)
        .map(|txn_id| {
            let row = Row::from(vec![Value::from(txn_id)]);
            (row_id, RowVersion::new(txn_id, row))
        })
        .collect();

    store.add_versions_batch(batch, None).unwrap();

    // Verify chain is bounded (at most limit+1)
    // Chain can be as short as 1 right after pruning (when new_depth > limit)
    let versions = store.versions.read().clone();
    let entry = versions.get(row_id).expect("Row should exist");

    let mut count = 1;
    let mut current = entry.prev.as_ref();
    while let Some(prev) = current {
        count += 1;
        current = prev.prev.as_ref();
    }

    assert!(
        count <= 4,
        "Chain length {} exceeds limit+1 (4) after batch",
        count
    );
    // With consistent logic: after 7 versions with limit 3,
    // the 7th version triggers pruning (depth 4 > 3), resulting in depth = 1
    assert!(count >= 1, "Chain length {} should be at least 1", count);
}

// =========================================================================
// Cleanup Tests
// =========================================================================

#[test]
fn test_cleanup_deleted_rows_basic() {
    let checker = Arc::new(TestVisibilityChecker::new());
    let store =
        VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

    // Add 10 rows from transaction 1
    for i in 1..=10 {
        let row = Row::from(vec![Value::from(i)]);
        let version = RowVersion::new(1, row);
        store.add_version(i, version);
    }

    // Delete all rows in transaction 2
    for i in 1..=10 {
        let row = Row::from(vec![Value::from(i)]);
        let mut version = RowVersion::new(1, row);
        version.deleted_at_txn_id = 2;
        store.add_version(i, version);
    }

    // Cleanup with 0 retention (immediate)
    let cleaned = store.cleanup_deleted_rows(std::time::Duration::from_secs(0));

    // All 10 rows should be cleaned
    assert_eq!(cleaned, 10, "Expected 10 rows to be cleaned");

    // Verify versions map is empty
    assert_eq!(
        store.versions.read().len(),
        0,
        "Versions map should be empty"
    );
}

#[test]
fn test_cleanup_respects_retention_period() {
    // Retention keeps history for AS OF, which the registry's log times
    let checker = Arc::new(crate::storage::mvcc::TransactionRegistry::new());
    let store =
        VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

    // Add and delete a row
    let row = Row::from(vec![Value::from(1)]);
    let version = RowVersion::new(1, row.clone());
    store.add_version(1, version);

    let mut deleted_version = RowVersion::new(1, row);
    deleted_version.deleted_at_txn_id = 2;
    store.add_version(1, deleted_version);

    // Cleanup with very long retention - should not clean
    let cleaned = store.cleanup_deleted_rows(std::time::Duration::from_secs(3600));
    assert_eq!(cleaned, 0, "Should not clean rows within retention period");

    // Verify row still exists
    assert_eq!(
        store.versions.read().len(),
        1,
        "Row should still exist in versions"
    );
}

#[test]
fn test_cleanup_only_deleted_rows() {
    let checker = Arc::new(TestVisibilityChecker::new());
    let store =
        VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

    // Add 5 rows, delete only 3
    for i in 1..=5 {
        let row = Row::from(vec![Value::from(i)]);
        let version = RowVersion::new(1, row);
        store.add_version(i, version);
    }

    // Delete rows 1, 3, 5
    for i in [1, 3, 5] {
        let row = Row::from(vec![Value::from(i)]);
        let mut version = RowVersion::new(1, row);
        version.deleted_at_txn_id = 2;
        store.add_version(i, version);
    }

    // Cleanup
    let cleaned = store.cleanup_deleted_rows(std::time::Duration::from_secs(0));

    assert_eq!(cleaned, 3, "Should clean only 3 deleted rows");
    assert_eq!(
        store.versions.read().len(),
        2,
        "2 non-deleted rows should remain"
    );
}

#[test]
fn test_cleanup_arena_memory_released() {
    let checker = Arc::new(TestVisibilityChecker::new());
    let store =
        VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

    // Add rows with data
    for i in 1..=5 {
        let row = Row::from(vec![Value::from(i), Value::text(format!("data_{}", i))]);
        let version = RowVersion::new(1, row);
        store.add_version(i, version);
    }

    // Record initial arena length
    let initial_arena_len = store.arena.len();
    assert_eq!(initial_arena_len, 5);

    // Delete all rows
    for i in 1..=5 {
        let row = Row::from(vec![Value::from(i), Value::text(format!("data_{}", i))]);
        let mut version = RowVersion::new(1, row);
        version.deleted_at_txn_id = 2;
        store.add_version(i, version);
    }

    // Cleanup
    let cleaned = store.cleanup_deleted_rows(std::time::Duration::from_secs(0));
    assert_eq!(cleaned, 5);

    // Arena slots should be cleared (data replaced with empty)
    // The slots remain but data is released
    let guard = store.arena.read_guard();
    for i in 0..5 {
        // Cleared slots have row_id = 0
        assert_eq!(guard.meta()[i].row_id, 0, "Slot {} should be cleared", i);
        // Data should be empty
        assert!(
            guard.data()[i].is_empty(),
            "Slot {} data should be empty",
            i
        );
    }
}

#[test]
fn test_cleanup_does_not_remove_reinserted_row() {
    // Regression test for race condition: if a deleted row_id gets a new live
    // version committed between the cleanup snapshot and the removal pass,
    // cleanup must NOT remove the new live version.
    let checker = Arc::new(TestVisibilityChecker::new());
    let store =
        VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

    // Tx 1: insert row_id=100
    let row = Row::from(vec![Value::from(42)]);
    let version = RowVersion::new(1, row);
    store.add_version(100, version);

    // Tx 2: delete row_id=100
    let row = Row::from(vec![Value::from(42)]);
    let mut deleted = RowVersion::new(1, row);
    deleted.deleted_at_txn_id = 2;
    store.add_version(100, deleted);

    // Simulate the cleanup's first pass: snapshot and identify row for deletion
    assert!(store.versions.read().get(100).unwrap().version.is_deleted());

    // Now, BEFORE cleanup's removal pass, tx 3 re-inserts a live version at row_id=100
    let row = Row::from(vec![Value::from(99)]);
    let live_version = RowVersion::new(3, row);
    store.add_version(100, live_version);

    // The row should now be live (not deleted)
    assert!(!store.versions.read().get(100).unwrap().version.is_deleted());

    // Run cleanup — it should see the row is no longer deleted and skip it
    let cleaned = store.cleanup_deleted_rows(std::time::Duration::from_secs(0));
    assert_eq!(cleaned, 0, "Should not clean a row that was re-inserted");

    // Row must still exist with the new live value
    let versions = store.versions.read();
    let entry = versions.get(100);
    assert!(entry.is_some(), "Row 100 must still exist");
    let version = &entry.unwrap().version;
    assert!(!version.is_deleted(), "Row 100 must be live, not deleted");
    assert_eq!(
        version.data.get(0),
        Some(&Value::from(99)),
        "Row 100 must have the re-inserted value"
    );
}

#[test]
fn test_cleanup_mixed_reinserted_and_deleted() {
    // Some rows are still deleted (should be cleaned), some were re-inserted (should be kept).
    let checker = Arc::new(TestVisibilityChecker::new());
    let store =
        VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

    // Insert and delete rows 1..=4
    for i in 1..=4 {
        let row = Row::from(vec![Value::from(i)]);
        store.add_version(i, RowVersion::new(1, row));
    }
    for i in 1..=4 {
        let row = Row::from(vec![Value::from(i)]);
        let mut del = RowVersion::new(1, row);
        del.deleted_at_txn_id = 2;
        store.add_version(i, del);
    }

    // Re-insert rows 2 and 4 with new values (simulating concurrent commit)
    for &i in &[2, 4] {
        let row = Row::from(vec![Value::from(i * 100)]);
        store.add_version(i, RowVersion::new(3, row));
    }

    // Cleanup should only remove rows 1 and 3 (still deleted)
    let cleaned = store.cleanup_deleted_rows(std::time::Duration::from_secs(0));
    assert_eq!(cleaned, 2, "Should clean only rows 1 and 3");

    let versions = store.versions.read();
    assert!(versions.get(1).is_none(), "Row 1 should be removed");
    assert!(versions.get(3).is_none(), "Row 3 should be removed");
    assert!(versions.get(2).is_some(), "Row 2 should still exist");
    assert!(versions.get(4).is_some(), "Row 4 should still exist");

    // Verify re-inserted values
    assert_eq!(
        versions.get(2).unwrap().version.data.get(0),
        Some(&Value::from(200))
    );
    assert_eq!(
        versions.get(4).unwrap().version.data.get(0),
        Some(&Value::from(400))
    );
}

fn registry_store(
    history: usize,
) -> (
    Arc<crate::storage::mvcc::registry::TransactionRegistry>,
    VersionStore,
) {
    let registry = Arc::new(crate::storage::mvcc::registry::TransactionRegistry::new());
    let mut store = VersionStore::with_visibility_checker(
        "t".to_string(),
        test_schema(),
        Arc::clone(&registry) as Arc<dyn VisibilityChecker>,
    );
    store.set_max_version_history(history);
    (registry, store)
}

/// Row 1's version by a new transaction, published and left committing
fn publish(
    registry: &crate::storage::mvcc::registry::TransactionRegistry,
    store: &VersionStore,
    deleted: bool,
) -> i64 {
    let (txn_id, _) = registry.begin_transaction();
    registry.start_commit(txn_id);
    let version = RowVersion {
        txn_id,
        deleted_at_txn_id: if deleted { txn_id } else { 0 },
        data: Row::from(vec![Value::from(txn_id)]),
        create_time: 0,
    };
    store.add_version_single(1, version, None).unwrap();
    txn_id
}

#[test]
fn a_trim_keeps_the_version_a_view_reads_below_a_commit_it_excludes() {
    let (registry, mut store) = registry_store(10);
    let first = publish(&registry, &store, false);
    registry.complete_commit(first);
    let excluded = publish(&registry, &store, false);
    let view = registry.capture_view();
    registry.complete_commit(excluded);
    store.set_max_version_history(1);
    store.trim_history_past_limit();
    assert_eq!(store.chain_entries(), 1, "the view's version was trimmed");
    drop(view);
    store.trim_history_past_limit();
    assert_eq!(store.chain_entries(), 0, "the trim keeps it after the view");
}

#[test]
fn a_retention_cleanup_keeps_the_version_a_view_reads_below_a_commit_it_excludes() {
    let (registry, store) = registry_store(10);
    let first = publish(&registry, &store, false);
    registry.complete_commit(first);
    let excluded = publish(&registry, &store, false);
    let view = registry.capture_view();
    registry.complete_commit(excluded);
    store.cleanup_old_previous_versions_with_retention(std::time::Duration::ZERO);
    assert_eq!(store.chain_entries(), 1, "the view's version was removed");
    drop(view);
    store.cleanup_old_previous_versions_with_retention(std::time::Duration::ZERO);
    assert_eq!(
        store.chain_entries(),
        0,
        "the cleanup keeps it after the view"
    );
}

#[test]
fn a_new_head_keeps_the_history_a_view_reads_past_the_head_it_replaces() {
    let (registry, store) = registry_store(2);
    let first = publish(&registry, &store, false);
    registry.complete_commit(first);
    let excluded = publish(&registry, &store, false);
    let view = registry.capture_view();
    registry.complete_commit(excluded);
    let newer = publish(&registry, &store, false);
    registry.complete_commit(newer);
    assert_eq!(store.chain_entries(), 2, "the view's version was cut");
    drop(view);
    let last = publish(&registry, &store, false);
    registry.complete_commit(last);
    assert_eq!(store.chain_entries(), 1, "past the limit with no reader");
}

#[test]
fn a_deleted_row_stays_while_its_delete_commits() {
    let (registry, store) = registry_store(10);
    let first = publish(&registry, &store, false);
    registry.complete_commit(first);
    let delete = publish(&registry, &store, true);
    store.cleanup_deleted_rows(std::time::Duration::ZERO);
    assert!(
        store.has_committed_row(1),
        "removed while its delete commits"
    );
    registry.complete_commit(delete);
    store.cleanup_deleted_rows(std::time::Duration::ZERO);
    assert!(
        !store.has_committed_row(1),
        "kept after its delete completed"
    );
}

#[test]
fn a_deleted_row_stays_while_a_view_excludes_its_delete() {
    let (registry, store) = registry_store(10);
    let first = publish(&registry, &store, false);
    registry.complete_commit(first);
    let delete = publish(&registry, &store, true);
    let view = registry.capture_view();
    registry.complete_commit(delete);
    store.cleanup_deleted_rows(std::time::Duration::ZERO);
    assert!(
        store.has_committed_row(1),
        "removed while the view reads it"
    );
    drop(view);
    store.cleanup_deleted_rows(std::time::Duration::ZERO);
    assert!(!store.has_committed_row(1), "kept after the view");
}

#[test]
fn gc_clears_a_slots_identity_under_the_versions_lock() {
    let checker = Arc::new(TestVisibilityChecker::new());
    let store = Arc::new(VersionStore::with_visibility_checker(
        "test_table".to_string(),
        test_schema(),
        checker,
    ));
    store.add_version(1, RowVersion::new(1, Row::from(vec![Value::from(1)])));
    let mut deleted = RowVersion::new(1, Row::from(vec![Value::from(1)]));
    deleted.deleted_at_txn_id = 2;
    store.add_version(1, deleted);

    let held = Arc::new(std::sync::Mutex::new(None));
    let (seen, gc_store) = (held.clone(), store.clone());
    crate::storage::failpoints::mvcc::after_arena_meta_cleared(move || {
        *seen.lock().unwrap() = Some(gc_store.versions.try_write().is_none());
    });
    assert_eq!(store.cleanup_deleted_rows(std::time::Duration::ZERO), 1);
    assert_eq!(
        *held.lock().unwrap(),
        Some(true),
        "cleared after the unlock"
    );
}

#[test]
fn gc_releases_no_slot_a_truncate_gave_a_new_row() {
    let checker = Arc::new(TestVisibilityChecker::new());
    let store = Arc::new(VersionStore::with_visibility_checker(
        "test_table".to_string(),
        test_schema(),
        checker,
    ));
    store.add_version(1, RowVersion::new(1, Row::from(vec![Value::from(1)])));
    let mut deleted = RowVersion::new(1, Row::from(vec![Value::from(1)]));
    deleted.deleted_at_txn_id = 2;
    store.add_version(1, deleted);

    // The new row takes the reclaimed row's slot between the versions
    // lock and the release of the slots
    let gc_store = store.clone();
    crate::storage::failpoints::mvcc::after_gc_rows_removed(move || {
        gc_store.truncate_all().unwrap();
        gc_store.add_version(5, RowVersion::new(3, Row::from(vec![Value::from(5)])));
    });
    assert_eq!(store.cleanup_deleted_rows(std::time::Duration::ZERO), 1);
    store.add_version(6, RowVersion::new(3, Row::from(vec![Value::from(6)])));

    let arena = store.arena.read_guard();
    let rows: Vec<(i64, usize)> = arena
        .meta()
        .iter()
        .zip(arena.data())
        .map(|(meta, data)| (meta.row_id, data.len()))
        .collect();
    assert_eq!(rows, [(5, 1), (6, 1)], "a new row's slot was released");
}
