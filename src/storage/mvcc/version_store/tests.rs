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

use super::map_pool::{pool_map, MAP_POOL_MAX_SIZE};
use super::removals::{HASHED_REMOVALS, RESTORE_WAIT};
use super::seal::{SEAL_WALKS, SEAL_WALK_SKIPS};
use super::transaction::key_hash;
use super::*;
use crate::common::deadline::CHARGE_BEAT;
use crate::common::new_i64_map_with_capacity;
use crate::core::{DataType, RowVec, Value};
use crate::storage::traits::PlannedUpdate;
use std::sync::atomic::AtomicI64;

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

/// Simple visibility checker for testing
struct TestVisibilityChecker {
    current_seq: AtomicI64,
}

impl TestVisibilityChecker {
    fn new() -> Self {
        Self {
            current_seq: AtomicI64::new(0),
        }
    }
}

impl VisibilityChecker for TestVisibilityChecker {
    fn is_visible(&self, version_txn_id: i64, viewing_txn_id: i64) -> bool {
        // Simple rule: a version is visible if it was created by a transaction
        // with a lower or equal ID (simplified for testing)
        version_txn_id <= viewing_txn_id
    }

    fn get_current_sequence(&self) -> i64 {
        self.current_seq.fetch_add(1, Ordering::AcqRel)
    }
}

/// A visibility checker that does not force snapshot isolation, so the
/// arena-backed grouped aggregation path is reachable.
struct ReadCommittedChecker;

impl VisibilityChecker for ReadCommittedChecker {
    fn is_visible(&self, version_txn_id: i64, viewing_txn_id: i64) -> bool {
        version_txn_id <= viewing_txn_id
    }

    fn get_current_sequence(&self) -> i64 {
        0
    }

    fn needs_snapshot_isolation(&self, _txn_id: i64) -> bool {
        false
    }
}

/// Every txn committed; odd txns below 200 committed before any
/// snapshot, and each such question is counted
struct CountingChecker {
    asked: std::sync::atomic::AtomicUsize,
}

impl VisibilityChecker for CountingChecker {
    fn is_visible(&self, _version_txn_id: i64, _viewing_txn_id: i64) -> bool {
        true
    }

    fn get_current_sequence(&self) -> i64 {
        0
    }

    fn is_committed_before(&self, txn_id: i64, _cutoff_commit_seq: i64) -> bool {
        self.asked.fetch_add(1, Ordering::Relaxed);
        txn_id % 2 == 1 && txn_id < 200
    }
}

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

/// Rows 1.. written by `txns` in order, classified under a snapshot:
/// (moved, deferred, questions asked)
fn recheck(txns: &[i64]) -> (Vec<i64>, Vec<i64>, usize) {
    let checker = Arc::new(CountingChecker {
        asked: std::sync::atomic::AtomicUsize::new(0),
    });
    let store = VersionStore::with_visibility_checker(
        "t".to_string(),
        test_schema(),
        Arc::clone(&checker) as Arc<dyn VisibilityChecker>,
    );
    for (row_id, &txn_id) in (1i64..).zip(txns) {
        store.add_version(
            row_id,
            RowVersion::new(txn_id, Row::from(vec![Value::from(row_id)])),
        );
    }
    let (rows, root) = store.extract_for_seal(i64::MAX);
    let ids: Vec<i64> = rows.iter().map(|(id, _)| *id).collect();
    let outcome = store.classify_sealed_rows(&ids, &root, Some(10));
    let asked = checker.asked.load(Ordering::Relaxed);
    (outcome.moved, outcome.deferred, asked)
}

#[test]
fn a_seal_classifies_the_same_in_id_order_and_out_of_it() {
    let store = VersionStore::with_visibility_checker(
        "t".to_string(),
        test_schema(),
        Arc::new(TestVisibilityChecker::new()) as Arc<dyn VisibilityChecker>,
    );
    for row_id in (1..=10_000).filter(|id| matches!(id % 5, 1..=3)) {
        store.add_version(
            row_id,
            RowVersion::new(1, Row::from(vec![Value::from(row_id)])),
        );
    }
    let (rows, root) = store.extract_for_seal(i64::MAX);
    // Newer heads, a head gone, and two rows the extraction never saw
    for row_id in [3, 4, 5, 17, 7_001] {
        store.add_version(row_id, RowVersion::new(2, Row::from(vec![Value::from(0)])));
    }
    store.remove_moved_rows(&[8]);
    let mut ids: Vec<i64> = rows.iter().map(|(id, _)| *id).collect();
    ids.push(20_000);
    let expected_dead = vec![3, 8, 17, 7_001, 20_000];
    let expected_moved: Vec<i64> = ids
        .iter()
        .copied()
        .filter(|id| !expected_dead.contains(id))
        .collect();
    let walks = || SEAL_WALKS.with(|w| w.get());
    let before = walks();
    let sorted = store.classify_sealed_rows(&ids, &root, None);
    assert_eq!(
        walks() - before,
        ids.len().div_ceil(2_000),
        "one walk per chunk in id order"
    );
    assert_eq!(
        (&sorted.moved, &sorted.dead),
        (&expected_moved, &expected_dead),
        "in id order"
    );
    ids.reverse();
    let before = walks();
    let reversed = store.classify_sealed_rows(&ids, &root, None);
    assert_eq!(walks() - before, 0, "no walk out of id order");
    let (mut moved, mut dead) = (reversed.moved, reversed.dead);
    moved.sort_unstable();
    dead.sort_unstable();
    assert_eq!(
        (moved, dead),
        (expected_moved, expected_dead),
        "out of id order"
    );
}

#[test]
fn a_seal_walks_past_a_bounded_number_of_entries_between_sparse_candidates() {
    let store = VersionStore::with_visibility_checker(
        "t".to_string(),
        test_schema(),
        Arc::new(TestVisibilityChecker::new()) as Arc<dyn VisibilityChecker>,
    );
    for row_id in (100..=200_000).step_by(100) {
        store.add_version(
            row_id,
            RowVersion::new(1, Row::from(vec![Value::from(row_id)])),
        );
    }
    let (rows, root) = store.extract_for_seal(i64::MAX);
    for row_id in (1..=200_000).filter(|id| id % 100 != 0) {
        store.add_version(
            row_id,
            RowVersion::new(2, Row::from(vec![Value::from(row_id)])),
        );
    }
    let ids: Vec<i64> = rows.iter().map(|(id, _)| *id).collect();
    let skips = || SEAL_WALK_SKIPS.with(|s| s.get());
    let before = skips();
    let outcome = store.classify_sealed_rows(&ids, &root, None);
    assert_eq!((outcome.moved, outcome.dead), (ids.clone(), vec![]));
    let skipped = skips() - before;
    assert!(
        skipped <= ids.len() * 4 + 1,
        "walked past {skipped} entries"
    );
}

#[test]
fn a_seal_recheck_asks_each_txn_once() {
    assert_eq!(recheck(&[1, 1, 2, 2, 1]), (vec![1, 2, 5], vec![3, 4], 2));
}

#[test]
fn a_seal_recheck_remembers_interleaved_txns() {
    let txns: Vec<i64> = (0..100).map(|row| row % 10 + 1).collect();
    let (moved, deferred, asked) = recheck(&txns);
    assert_eq!((moved.len(), deferred.len()), (50, 50));
    assert!(moved.iter().all(|&row| txns[row as usize - 1] % 2 == 1));
    assert_eq!(asked, 10, "one question per txn");
}

#[test]
fn a_seal_recheck_asks_again_when_a_slot_is_taken() {
    assert_eq!(
        recheck(&[3, 259, 4, 260, 3, 259]),
        (vec![1, 5], vec![2, 3, 4, 6], 6)
    );
}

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
    txn.commit().unwrap();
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
    txn.commit().unwrap();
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
        txn.commit().unwrap();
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

use crate::core::SchemaBuilder;

fn test_schema() -> Schema {
    SchemaBuilder::new("test_table").build()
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
fn test_version_store_with_capacity() {
    let store = VersionStore::with_capacity("test_table".to_string(), test_schema(), None, 100);

    assert_eq!(store.table_name(), "test_table");
    assert_eq!(store.row_count(), 0);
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
    txn.commit().unwrap();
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
