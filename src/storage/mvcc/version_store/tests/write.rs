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

//! A transaction's own writes, deletes, and the claims on rows.

use super::*;

#[test]
fn test_transaction_version_store_basic() {
    let checker = Arc::new(TestVisibilityChecker::new());
    let store = Arc::new(VersionStore::with_visibility_checker(
        "test_table".to_string(),
        test_schema(),
        checker,
    ));

    let mut tvs = TransactionVersionStore::new(store, 1);

    // Put a new row
    let row = Row::from(vec![Value::from(42)]);
    tvs.put(100, row, false).unwrap();

    // Should see it locally
    assert!(tvs.has_locally_seen(100));
    let got = tvs.get(100);
    assert!(got.is_some());
}

#[test]
fn test_transaction_version_store_commit() {
    let checker = Arc::new(TestVisibilityChecker::new());
    let store = Arc::new(VersionStore::with_visibility_checker(
        "test_table".to_string(),
        test_schema(),
        checker,
    ));

    let mut tvs = TransactionVersionStore::new(Arc::clone(&store), 1);

    // Put a new row
    let row = Row::from(vec![Value::from(42)]);
    tvs.put(100, row, false).unwrap();

    // Commit
    tvs.commit().unwrap();

    // Should be visible in parent store now
    let visible = store.get_visible_version(100, 2.into());
    assert!(visible.is_some());
}

#[test]
fn test_transaction_version_store_rollback() {
    let checker = Arc::new(TestVisibilityChecker::new());
    let store = Arc::new(VersionStore::with_visibility_checker(
        "test_table".to_string(),
        test_schema(),
        checker,
    ));

    let mut tvs = TransactionVersionStore::new(Arc::clone(&store), 1);

    // Put a new row
    let row = Row::from(vec![Value::from(42)]);
    tvs.put(100, row, false).unwrap();

    // Rollback
    tvs.rollback();

    // Should NOT be visible in parent store
    let visible = store.get_visible_version(100, 2.into());
    assert!(visible.is_none());
}

#[test]
fn delete_batch_keeps_the_local_prefix_and_aligns_visible_writers() {
    let store = VersionStore::with_visibility_checker(
        "test_table".to_string(),
        test_schema(),
        Arc::new(TestVisibilityChecker::new()),
    );
    let mut rows = RowVec::from_vec(vec![(5, Row::from(vec![Value::from(5)]))]);
    let mut writers = vec![1, 99, -4];
    store
        .read_delete_batch::<false>(&mut writers, 9.into(), &mut rows, Deadline::NONE)
        .unwrap();
    assert!(writers.is_empty());
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].0, 5);

    for (id, writer) in [(1, 3), (-4, 7)] {
        store.add_version(
            id,
            RowVersion::new(writer, Row::from(vec![Value::from(id)])),
        );
    }
    for timed in [false, true] {
        let mut rows = RowVec::from_vec(vec![(5, Row::from(vec![Value::from(5)]))]);
        let mut writers = vec![1, 99, -4];
        if timed {
            store
                .read_delete_batch::<true>(
                    &mut writers,
                    9.into(),
                    &mut rows,
                    Deadline::after_ms(3_600_000),
                )
                .unwrap();
        } else {
            store
                .read_delete_batch::<false>(&mut writers, 9.into(), &mut rows, Deadline::NONE)
                .unwrap();
        }
        assert_eq!(writers, [3, 7]);
        assert_eq!(
            rows.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            [5, 1, -4]
        );
    }
}

#[test]
fn test_version_store_mark_deleted() {
    let checker = Arc::new(TestVisibilityChecker::new());
    let store =
        VersionStore::with_visibility_checker("test_table".to_string(), test_schema(), checker);

    // Add a row
    let row = Row::from(vec![Value::from(42)]);
    let version = RowVersion::new(1, row);
    store.add_version(100, version);

    // Mark it deleted
    store.mark_deleted(100, 2);

    // Transaction 1 should still see it
    assert!(store.get_visible_version(100, 1.into()).is_some());

    // Transaction 3 should not see deleted row
    assert!(store.get_visible_version(100, 3.into()).is_none());

    // Mark non-existent row as deleted (no-op)
    store.mark_deleted(999, 2);
}

#[test]
fn test_version_store_row_claim() {
    let store = VersionStore::new("test_table".to_string(), test_schema());

    // Claim a row
    assert!(store.try_claim_row(100, 1).is_ok());

    // Same transaction can claim again
    assert!(store.try_claim_row(100, 1).is_ok());

    // Different transaction should fail
    assert!(store.try_claim_row(100, 2).is_err());

    // Release and another transaction can claim
    store.release_row_claim(100, 1);
    assert!(store.try_claim_row(100, 2).is_ok());
}

/// The head a delete reads is the row in the arena and the row a reader
/// sees, after a publication is taken back and after a column cast
#[test]
fn a_delete_reads_the_head_the_arena_holds() {
    use crate::core::DataType;

    let schema = |v| {
        crate::core::SchemaBuilder::new("head")
            .column("id", DataType::Integer, false, true)
            .column("v", v, true, false)
            .build()
    };
    let store = Arc::new(VersionStore::with_visibility_checker(
        "head".to_string(),
        schema(DataType::Integer),
        Arc::new(ReadCommittedChecker),
    ));
    let same = |id: i64, v: Value| {
        let head = store.head_for_delete(id, Deadline::NONE).unwrap().unwrap();
        let idx = unpack_arena_idx(store.versions.read().get(id).unwrap().arena_idx).unwrap();
        let slot = store.arena.get_arc(idx).unwrap();
        let seen = store.get_visible_version(id, 99.into()).unwrap();
        assert_eq!(head.data.as_slice(), &slot[..], "row {id}");
        assert_eq!(head.data.as_slice(), seen.data.as_slice(), "row {id}");
        assert_eq!(head.data.get(1), Some(&v), "row {id}");
    };
    let mut seed = TransactionVersionStore::new(Arc::clone(&store), 1);
    for (id, v) in [(1i64, 10i64), (2, 20)] {
        seed.put(id, Row::from(vec![Value::from(id), Value::from(v)]), false)
            .unwrap();
    }
    seed.commit().unwrap();

    let mut txn = TransactionVersionStore::new(Arc::clone(&store), 2);
    txn.put(
        2,
        Row::from(vec![Value::from(2i64), Value::from(99i64)]),
        false,
    )
    .unwrap();
    txn.note_commit_seq(1);
    txn.commit_published().unwrap();
    same(2, Value::from(99i64));
    txn.undo_publication();
    same(2, Value::from(20i64));

    store.close_for_column_change();
    let cast = store
        .prepare_cast(1, CompactArc::new(schema(DataType::Float)), true, false)
        .unwrap();
    store.publish_cast(cast);
    store.open_after_column_change();
    same(1, Value::Float(10.0));
    same(2, Value::Float(20.0));
}

#[test]
fn delete_checks_the_read_writer_before_the_claim() {
    let store = VersionStore::new("test_table".to_string(), test_schema());
    let check = |writer| store.verify_delete_version(1, 9, writer, Deadline::NONE);
    let rejected = |writer, expected| match check(writer) {
        Err(Error::WriteConflict { row_id, holder, .. }) => {
            assert_eq!(row_id, Some(1));
            assert_eq!(holder, expected);
        }
        other => panic!("expected a write conflict, got {other:?}"),
    };

    rejected(7, None);
    store.add_version(1, RowVersion::new(7, Row::from(vec![Value::from(1)])));
    rejected(7, None);

    store.try_claim_row(1, 11).unwrap();
    rejected(5, Some(7));
    rejected(7, Some(11));

    store.release_row_claim(1, 11);
    store.try_claim_row(1, 9).unwrap();
    check(7).unwrap();

    // A delete on the head is its newest change
    let deleted = RowVersion {
        deleted_at_txn_id: 8,
        ..RowVersion::new(7, Row::from(vec![Value::from(1)]))
    };
    store.add_version(1, deleted);
    rejected(7, Some(8));
}

/// A delete refused for a writer other than the one it read leaves no
/// entry, version or claim for that row; the rows the call wrote before
/// it and the transaction's earlier writes stay
#[test]
fn a_refused_delete_row_leaves_nothing_of_itself() {
    let store = Arc::new(VersionStore::with_visibility_checker(
        "test_table".to_string(),
        test_schema(),
        Arc::new(TestVisibilityChecker::new()),
    ));
    let row = |id: i64| Row::from(vec![Value::from(id)]);
    for id in 1..=3 {
        store.add_version(id, RowVersion::new(3, row(id)));
    }
    type State = (Vec<i64>, Vec<(i64, usize)>, Vec<(i64, i64)>);
    let state = |txn: &TransactionVersionStore| -> State {
        let mut entries: Vec<i64> =
            (txn.write_set.as_ref()).map_or_else(Vec::new, |set| set.keys().collect());
        entries.sort_unstable();
        let mut local: Vec<(i64, usize)> =
            (txn.local_versions.as_ref()).map_or_else(Vec::new, |all| {
                all.iter()
                    .map(|(id, versions)| (id, versions.len()))
                    .collect()
            });
        local.sort_unstable();
        let mut claims: Vec<(i64, i64)> = (store.uncommitted_writes.read().iter())
            .map(|(id, owner)| (id, *owner))
            .collect();
        claims.sort_unstable();
        (entries, local, claims)
    };
    let conflict = |refused: Result<(), Error>| match refused {
        Err(Error::WriteConflict { row_id, holder, .. }) => (row_id, holder),
        other => panic!("expected a write conflict, got {other:?}"),
    };

    // Earlier writes: row 1 updated, row 5 a sealed row's claim
    let mut txn = TransactionVersionStore::new(Arc::clone(&store), 9);
    txn.put(1, row(1), false).unwrap();
    txn.track_external_claim(5);
    let before = state(&txn);
    assert_eq!(before.2, [(1, 9)]);

    // A scanned row read from writer 5 whose head is writer 3: refused
    // before its entry or version is written, its claim let go
    let refused = txn.put_deleted_read(2, row(2), 5, Deadline::NONE);
    assert_eq!(conflict(refused), (Some(2), Some(3)));
    assert_eq!(state(&txn), before);

    // A batch refused at its last row keeps the local row 1 and the hot
    // row 2 it wrote before; row 3 gets nothing
    let rows = [(1, row(1)), (2, row(2)), (3, row(3))].into_iter();
    let refused = txn.put_batch_deleted_iter(rows, Some((1, &[3, 5], Deadline::NONE)));
    assert_eq!(conflict(refused), (Some(3), Some(3)));
    let after: State = (vec![1, 2, 5], vec![(1, 2), (2, 1)], vec![(1, 9), (2, 9)]);
    assert_eq!(state(&txn), after);
    txn.rollback();

    // A row changed early is not written, nor are the rows after it,
    // which are only probed: a claim refused later is the error, else
    // the change
    for later_held in [true, false] {
        if later_held {
            store.try_claim_row(3, 11).unwrap();
        }
        let mut txn = TransactionVersionStore::new(Arc::clone(&store), 9);
        let rows = [(2, row(2)), (3, row(3))].into_iter();
        let refused = txn.put_batch_deleted_iter(rows, Some((0, &[5, 3], Deadline::NONE)));
        let expected = match later_held {
            true => (Some(3), Some(11)),
            false => (Some(2), Some(3)),
        };
        assert_eq!(conflict(refused), expected);
        let held = match later_held {
            true => vec![(3, 11)],
            false => vec![],
        };
        assert_eq!(state(&txn), (vec![], vec![], held));
        store.release_row_claim(3, 11);
    }

    // A newer version the delete cannot see yet is a change too: the
    // newest version is checked, not the one visible
    store.add_version(3, RowVersion::new(20, row(3)));
    let mut txn = TransactionVersionStore::new(Arc::clone(&store), 9);
    let rows = [(3, row(3))].into_iter();
    let refused = txn.put_batch_deleted_iter(rows, Some((0, &[3], Deadline::NONE)));
    assert_eq!(conflict(refused), (Some(3), Some(20)));
    assert_eq!(state(&txn), (vec![], vec![], vec![]));
}

#[test]
fn delete_read_lock_respects_an_expired_deadline() {
    let lock = RwLock::new(());
    let _held = lock.write();
    let deadline = Deadline::at(Some(crate::common::time_compat::Instant::now()));
    assert!(matches!(
        read_for_delete(&lock, deadline),
        Err(Error::QueryCancelled)
    ));
}

#[test]
fn test_transaction_version_store_update() {
    let checker = Arc::new(TestVisibilityChecker::new());
    let store = Arc::new(VersionStore::with_visibility_checker(
        "test_table".to_string(),
        test_schema(),
        checker,
    ));

    // Add a row first
    let row = Row::from(vec![Value::from(42)]);
    let version = RowVersion::new(1, row);
    store.add_version(100, version);

    // Start a new transaction and update
    let mut tvs = TransactionVersionStore::new(Arc::clone(&store), 2);

    // Update the row (is_delete = false for updates)
    let new_row = Row::from(vec![Value::from(99)]);
    tvs.put(100, new_row, false).unwrap();

    // Should see updated value locally
    let got = tvs.get(100);
    assert!(got.is_some());
    let data = got.unwrap();
    assert_eq!(data.get(0), Some(&Value::from(99)));

    // Commit
    tvs.commit().unwrap();

    // Updated value should be visible
    let visible = store.get_visible_version(100, 3.into());
    assert!(visible.is_some());
    assert_eq!(visible.unwrap().data.get(0), Some(&Value::from(99)));
}

#[test]
fn test_transaction_version_store_delete() {
    let checker = Arc::new(TestVisibilityChecker::new());
    let store = Arc::new(VersionStore::with_visibility_checker(
        "test_table".to_string(),
        test_schema(),
        checker,
    ));

    // Add a row first
    let row = Row::from(vec![Value::from(42)]);
    let version = RowVersion::new(1, row);
    store.add_version(100, version);

    // Start a new transaction and delete
    let mut tvs = TransactionVersionStore::new(Arc::clone(&store), 2);

    // Delete the row by using put with is_delete=true
    let delete_row = Row::from(vec![Value::from(42)]);
    tvs.put(100, delete_row, true).unwrap(); // is_delete = true

    // Should see it as deleted locally
    let got = tvs.get(100);
    assert!(got.is_none());

    // Commit
    tvs.commit().unwrap();

    // Should not be visible after commit
    let visible = store.get_visible_version(100, 3.into());
    assert!(visible.is_none());
}
