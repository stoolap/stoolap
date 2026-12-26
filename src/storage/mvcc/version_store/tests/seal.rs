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

//! Which rows a seal takes, and the walk and questions it takes them with.

use super::*;
use crate::storage::mvcc::version_store::seal::{SEAL_WALKS, SEAL_WALK_SKIPS};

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
