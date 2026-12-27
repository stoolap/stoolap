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

//! Publishing a transaction's rows, and taking back a commit that failed.

use super::*;
use crate::storage::mvcc::version_store::removals::RESTORE_WAIT;
use crate::storage::traits::PlannedUpdate;

#[test]
fn a_publish_keeps_what_an_earlier_claim_left_in_an_entry() {
    use crate::core::DataType;
    use crate::storage::traits::ColdChange;

    let schema = crate::core::SchemaBuilder::new("keep")
        .column("id", DataType::Integer, false, true)
        .column("v", DataType::Integer, true, false)
        .build();
    let store = Arc::new(VersionStore::with_visibility_checker(
        "keep".to_string(),
        schema,
        Arc::new(ReadCommittedChecker),
    ));
    let row = |id: i64, v: i64| Row::from(vec![Value::from(id), Value::from(v)]);
    let mut txn = TransactionVersionStore::new(Arc::clone(&store), 5);
    // Each row claimed twice, so its entry is shared
    for id in [1, 2] {
        txn.track_external_claim(id);
        txn.track_external_claim(id);
    }
    let mut plan = PlannedUpdate::default();
    plan.cold.push(ColdChange {
        row_id: 1,
        old_row: row(1, 0),
        new_row: row(1, 7),
    });
    plan.hot.push((2, row(2, 8), RowVersion::new(3, row(2, 0))));
    let layout = txn.check_planned(&plan).unwrap();
    txn.publish_planned(&mut plan, layout);

    let ws = txn.write_set.as_ref().unwrap();
    let sealed = ws.get(1).unwrap();
    assert_eq!(
        (sealed.shared, sealed.sealed),
        (true, true),
        "the sealed row's entry lost its sharing"
    );
    assert_eq!(
        sealed.read_version.as_ref().map(|version| &version.data),
        Some(&row(1, 0)),
        "the sealed row's entry does not hold the volume's copy"
    );
    let hot = ws.get(2).unwrap();
    assert_eq!(
        (hot.shared, hot.sealed),
        (true, false),
        "the hot row's entry was replaced"
    );
    assert!(
        hot.read_version.is_none(),
        "the hot row's entry was replaced"
    );
}

/// A unique index of its own kind that adds a batch one entry at a time,
/// in order or, with `.2`, from its end, fails its second add, and
/// refuses to remove an entry it does not hold
struct RefusingIndex(crate::storage::index::BTreeIndex, AtomicUsize, bool);

impl Index for RefusingIndex {
    fn name(&self) -> &str {
        self.0.name()
    }
    fn add(&self, values: &[Value], row_id: i64, ref_id: i64) -> Result<(), Error> {
        if self.1.fetch_add(1, Ordering::Relaxed) == 1 {
            return Err(Error::internal("refused"));
        }
        self.0.add(values, row_id, ref_id)
    }
    fn add_batch_slice(&self, entries: &[(i64, &[Value])]) -> Result<(), Error> {
        let mut add = |&(row_id, values): &(i64, &[Value])| self.add(values, row_id, row_id);
        if self.2 {
            entries.iter().rev().try_for_each(&mut add)
        } else {
            entries.iter().try_for_each(&mut add)
        }
    }
    fn remove(&self, values: &[Value], row_id: i64, ref_id: i64) -> Result<(), Error> {
        if !self.0.get_row_ids_equal(values).contains(&row_id) {
            return Err(Error::internal("not held"));
        }
        self.0.remove(values, row_id, ref_id)
    }
    fn column_ids(&self) -> &[i32] {
        self.0.column_ids()
    }
    fn column_names(&self) -> &[String] {
        self.0.column_names()
    }
    fn data_types(&self) -> &[crate::core::DataType] {
        self.0.data_types()
    }
    fn rebound(&self, column_names: &[String], column_ids: &[i32]) -> Arc<dyn Index> {
        self.0.rebound(column_names, column_ids)
    }
    fn index_type(&self) -> crate::core::IndexType {
        self.0.index_type()
    }
    fn is_unique(&self) -> bool {
        true
    }
    fn find(&self, values: &[Value]) -> Result<Vec<crate::core::IndexEntry>, Error> {
        self.0.find(values)
    }
    fn find_range(
        &self,
        min: &[Value],
        max: &[Value],
        min_inclusive: bool,
        max_inclusive: bool,
    ) -> Result<Vec<crate::core::IndexEntry>, Error> {
        self.0.find_range(min, max, min_inclusive, max_inclusive)
    }
    fn find_with_operator(
        &self,
        op: crate::core::Operator,
        values: &[Value],
    ) -> Result<Vec<crate::core::IndexEntry>, Error> {
        self.0.find_with_operator(op, values)
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// A commit whose batch an index refuses part way takes out the entries
/// that batch added before the refusal
#[test]
fn a_batch_an_index_refuses_part_way_leaves_none_of_its_entries() {
    use crate::core::DataType;

    for from_end in [false, true] {
        let schema = crate::core::SchemaBuilder::new("refused")
            .column("id", DataType::Integer, false, true)
            .column("v", DataType::Integer, true, false)
            .build();
        let store = Arc::new(VersionStore::with_visibility_checker(
            "refused".to_string(),
            schema,
            Arc::new(ReadCommittedChecker),
        ));
        let index = Arc::new(RefusingIndex(
            crate::storage::index::BTreeIndex::new(
                "v_refusing".to_string(),
                "refused".to_string(),
                1,
                "v".to_string(),
                DataType::Integer,
                true,
            ),
            AtomicUsize::new(0),
            from_end,
        ));
        store.add_index(
            "v_refusing".to_string(),
            Arc::clone(&index) as Arc<dyn Index>,
        );
        let mut txn = TransactionVersionStore::new(Arc::clone(&store), 1);
        for (id, v) in [(1i64, 10i64), (2, 20)] {
            txn.put(id, Row::from(vec![Value::from(id), Value::from(v)]), false)
                .unwrap();
        }
        assert!(txn.commit().is_err());
        for v in [10i64, 20] {
            assert!(
                index.find(&[Value::from(v)]).unwrap().is_empty(),
                "from the end: {from_end}, {v}"
            );
        }
    }
}

/// A put-back refused by an entry no commit takes out (an index that
/// failed to remove it) gives up instead of waiting for it
#[test]
fn a_put_back_refused_by_an_entry_left_behind_gives_up() {
    use crate::core::DataType;

    let schema = crate::core::SchemaBuilder::new("left")
        .column("id", DataType::Integer, false, true)
        .column("v", DataType::Integer, true, false)
        .build();
    let store = VersionStore::with_visibility_checker(
        "left".to_string(),
        schema,
        Arc::new(ReadCommittedChecker),
    );
    let index: Arc<dyn Index> = Arc::new(crate::storage::index::BTreeIndex::new(
        "v_left".to_string(),
        "left".to_string(),
        1,
        "v".to_string(),
        DataType::Integer,
        true,
    ));
    store.add_index("v_left".to_string(), Arc::clone(&index));
    store.set_index_identity("v_left", 7);
    let key = [Value::from(70)];
    index.add(&key, 4, 4).unwrap();
    let mut removals = Removals::new(5);
    removals.push_row(7, 3, smallvec::smallvec![Value::from(70)]);
    let started = std::time::Instant::now();
    store.restore_removed_key(&*index, &key, 3, Some(&removals));
    assert!(started.elapsed() >= RESTORE_WAIT);
    assert_eq!(index.get_row_ids_equal(&key).as_slice(), [4]);
}

/// A commit that applied its versions and then failed its marker takes
/// them back: a delete leaves the row visible and counted, an update
/// leaves the version before, a created row leaves the store
#[test]
fn a_failed_commit_takes_its_versions_back() {
    use crate::core::DataType;

    let schema = crate::core::SchemaBuilder::new("undo")
        .column("id", DataType::Integer, false, true)
        .column("v", DataType::Integer, true, false)
        .build();
    let store = Arc::new(VersionStore::with_visibility_checker(
        "undo".to_string(),
        schema,
        Arc::new(ReadCommittedChecker),
    ));
    let mut seed = TransactionVersionStore::new(Arc::clone(&store), 1);
    for (id, v) in [(1i64, 10i64), (2, 20)] {
        seed.put(id, Row::from(vec![Value::from(id), Value::from(v)]), false)
            .unwrap();
    }
    seed.commit().unwrap();
    assert_eq!(store.committed_row_count(), 2);

    let row = |id: i64| {
        store
            .get_visible_version(id, 99.into())
            .map(|version| version.data.get(1).cloned())
    };

    // Delete row 1 and update row 2, then take it back
    let mut txn = TransactionVersionStore::new(Arc::clone(&store), 2);
    txn.put(1, Row::new(), true).unwrap();
    txn.put(
        2,
        Row::from(vec![Value::from(2i64), Value::from(99i64)]),
        false,
    )
    .unwrap();
    // A transaction's commit, which gives the store its sequence first
    txn.note_commit_seq(1);
    txn.commit_published().unwrap();
    assert_eq!(store.committed_row_count(), 1, "one deleted");
    txn.undo_publication();
    assert_eq!(store.committed_row_count(), 2, "the count is what it was");
    assert_eq!(
        row(1),
        Some(Some(Value::from(10i64))),
        "the delete is undone"
    );
    assert_eq!(
        row(2),
        Some(Some(Value::from(20i64))),
        "the update is undone"
    );
    assert_eq!(
        store
            .get_all_visible_rows_cached(99.into(), Deadline::NONE)
            .unwrap()
            .len(),
        2,
        "the arena agrees"
    );

    // A created row leaves with its commit
    let mut txn = TransactionVersionStore::new(Arc::clone(&store), 3);
    txn.put(
        3,
        Row::from(vec![Value::from(3i64), Value::from(30i64)]),
        false,
    )
    .unwrap();
    txn.note_commit_seq(2);
    txn.commit_published().unwrap();
    assert_eq!(store.committed_row_count(), 3);
    txn.undo_publication();
    assert_eq!(
        store.committed_row_count(),
        2,
        "the created row is not counted"
    );
    assert_eq!(row(3), None, "the created row is gone");

    // At every chain depth, past the history limit included, a failed
    // delete restores the last committed update
    let mut txn_id = 10;
    for update in 1..=25i64 {
        let mut txn = TransactionVersionStore::new(Arc::clone(&store), txn_id);
        txn.put(
            2,
            Row::from(vec![Value::from(2i64), Value::from(100 + update)]),
            false,
        )
        .unwrap();
        txn.commit().unwrap();
        txn_id += 1;
        let mut txn = TransactionVersionStore::new(Arc::clone(&store), txn_id);
        txn.put(2, Row::new(), true).unwrap();
        txn.note_commit_seq(txn_id);
        txn.commit_published().unwrap();
        txn_id += 1;
        assert_eq!(store.committed_row_count(), 1);
        txn.undo_publication();
        assert_eq!(store.committed_row_count(), 2, "after update {update}");
        assert_eq!(
            row(2),
            Some(Some(Value::from(100 + update))),
            "after update {update} the last committed update is the head again"
        );
    }
}

/// The row a store claims after its undo let the claims go is let go
/// at its end, held or written, as is the one the undo released already
#[test]
fn a_claim_taken_after_an_undo_goes_at_the_end() {
    use crate::core::DataType;

    let schema = crate::core::SchemaBuilder::new("undo_claims")
        .column("id", DataType::Integer, false, true)
        .column("v", DataType::Integer, true, false)
        .build();
    let store = Arc::new(VersionStore::with_visibility_checker(
        "undo_claims".to_string(),
        schema,
        Arc::new(ReadCommittedChecker),
    ));
    let mut seed = TransactionVersionStore::new(Arc::clone(&store), 1);
    for id in 1..=3i64 {
        seed.put(id, Row::from(vec![Value::from(id), Value::from(id)]), false)
            .unwrap();
    }
    seed.commit().unwrap();
    let row = |id: i64| Row::from(vec![Value::from(id), Value::from(id * 10)]);

    // Each by a transaction of its own: a hold and a write clear the
    // undo's mark at a place of their own
    for (txn_id, held) in [(2, true), (4, false)] {
        let mut txn = TransactionVersionStore::new(Arc::clone(&store), txn_id);
        txn.put(1, row(1), false).unwrap();
        txn.undo_publication();
        if held {
            assert!(txn.hold_claim(2, false).unwrap());
        } else {
            txn.put(2, row(2), false).unwrap();
        }
        assert!(store.try_claim_row(2, 9).is_err(), "held: {held}");
        txn.rollback();
        drop(txn);
        for id in 1..=3 {
            assert!(store.try_claim_row(id, 9).is_ok(), "held: {held}, row {id}");
            store.release_row_claim(id, 9);
        }
    }
}
