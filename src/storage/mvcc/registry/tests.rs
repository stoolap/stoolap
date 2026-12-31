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

use super::status::{BASE_WORK, STATUS_SEGMENTS, STATUS_SEGMENT_LEN};
use super::*;
use crate::common::deadline::Deadline;
use crate::storage::mvcc::commit_log::HistoricalCut;
use crate::storage::VisibilityChecker;

#[test]
fn test_begin_transaction() {
    let registry = TransactionRegistry::new();

    let (txn_id1, seq1) = registry.begin_transaction();
    assert!(txn_id1 > 0);
    assert!(seq1 > 0);

    let (txn_id2, seq2) = registry.begin_transaction();
    assert!(txn_id2 > txn_id1);
    assert!(seq2 > seq1);
}

#[test]
fn test_commit_transaction() {
    let registry = TransactionRegistry::new();

    let (txn_id, _) = registry.begin_transaction();
    assert!(registry.is_active(txn_id));
    assert!(!registry.is_committed(txn_id));

    registry.commit_transaction(txn_id);
    assert!(!registry.is_active(txn_id));
    assert!(registry.is_committed(txn_id));
}

#[test]
fn test_two_phase_commit() {
    let registry = TransactionRegistry::new();

    let (txn_id, _) = registry.begin_transaction();

    let commit_seq = registry.start_commit(txn_id);
    assert!(commit_seq > 0);
    assert!(!registry.is_active(txn_id));
    assert!(registry.is_committing(txn_id));

    registry.complete_commit(txn_id);
    assert!(!registry.is_committing(txn_id));
    assert!(registry.is_committed(txn_id));
}

#[test]
fn test_abort_transaction() {
    let registry = TransactionRegistry::new();

    let (txn_id, _) = registry.begin_transaction();
    assert!(registry.is_active(txn_id));

    registry.abort_transaction(txn_id);
    assert!(!registry.is_active(txn_id));
    assert!(!registry.is_committed(txn_id));

    // Verify aborted status
    let state = registry.transactions.lock().get(txn_id).copied();
    assert!(state.map(|s| s.is_aborted()).unwrap_or(false));
}

#[test]
fn test_visibility_own_writes() {
    let registry = TransactionRegistry::new();

    let (txn_id, _) = registry.begin_transaction();
    assert!(registry.is_visible(txn_id, txn_id));
}

#[test]
fn test_visibility_recovery_transaction() {
    let registry = TransactionRegistry::new();

    let (viewer_id, _) = registry.begin_transaction();
    assert!(registry.is_visible(RECOVERY_TRANSACTION_ID, viewer_id));
}

#[test]
fn test_visibility_read_committed() {
    let registry = TransactionRegistry::new();
    registry.set_global_isolation_level(IsolationLevel::ReadCommitted);

    let (txn1, _) = registry.begin_transaction();
    let (txn2, _) = registry.begin_transaction();

    // Active transaction not visible
    assert!(!registry.is_visible(txn1, txn2));

    // After commit, visible
    registry.commit_transaction(txn1);
    assert!(registry.is_visible(txn1, txn2));
}

#[test]
fn test_visibility_snapshot_isolation() {
    let registry = TransactionRegistry::new();
    registry.set_global_isolation_level(IsolationLevel::SnapshotIsolation);

    let (txn1, _) = registry.begin_transaction();
    registry.commit_transaction(txn1);

    let (txn2, _) = registry.begin_transaction_at(IsolationLevel::SnapshotIsolation);

    // txn1 committed before txn2 began - visible
    assert!(registry.is_visible(txn1, txn2));

    let (txn3, _) = registry.begin_transaction();
    registry.commit_transaction(txn3);

    // txn3 committed after txn2 began - NOT visible
    assert!(!registry.is_visible(txn3, txn2));
}

#[test]
fn test_stop_accepting() {
    let registry = TransactionRegistry::new();
    assert!(registry.is_accepting());

    registry.stop_accepting_transactions();
    assert!(!registry.is_accepting());

    let (txn_id, _) = registry.begin_transaction();
    assert_eq!(txn_id, INVALID_TRANSACTION_ID);
}

#[test]
fn test_isolation_level_override() {
    let registry = TransactionRegistry::new();
    registry.set_global_isolation_level(IsolationLevel::ReadCommitted);

    let (txn_id, _) = registry.begin_transaction();

    assert_eq!(
        registry.get_isolation_level(txn_id),
        IsolationLevel::ReadCommitted
    );

    registry.set_transaction_isolation_level(txn_id, IsolationLevel::SnapshotIsolation);
    assert_eq!(
        registry.get_isolation_level(txn_id),
        IsolationLevel::SnapshotIsolation
    );

    let (writer, _) = registry.begin_transaction();
    registry.commit_transaction(writer);
    assert!(
        !registry.is_visible(writer, txn_id),
        "a commit after the SET"
    );

    registry.remove_transaction_isolation_level(txn_id);
    assert_eq!(
        registry.get_isolation_level(txn_id),
        IsolationLevel::ReadCommitted
    );
    assert!(
        registry.is_visible(writer, txn_id),
        "the transaction kept its snapshot after its override was removed"
    );
    assert_eq!(
        registry.min_reader_seq(),
        None,
        "its snapshot still holds maintenance"
    );
}

#[test]
fn test_get_commit_sequence() {
    let registry = TransactionRegistry::new();
    registry.set_global_isolation_level(IsolationLevel::SnapshotIsolation);

    let (txn_id, _) = registry.begin_transaction();
    assert!(registry.get_commit_sequence(txn_id).is_none());

    let commit_seq = registry.commit_transaction(txn_id);
    assert_eq!(registry.get_commit_sequence(txn_id), Some(commit_seq));
}

#[test]
fn test_recover_committed_transaction() {
    let registry = TransactionRegistry::new();

    registry.recover_committed_transaction(1000, 500);

    assert!(registry.is_committed(1000));
    assert_eq!(registry.get_commit_sequence(1000), Some(500));

    let (new_id, _) = registry.begin_transaction();
    assert!(new_id > 1000);
}

#[test]
fn test_gc() {
    let registry = TransactionRegistry::new();
    registry.set_global_isolation_level(IsolationLevel::SnapshotIsolation);

    for _ in 0..10 {
        let (txn_id, _) = registry.begin_transaction();
        registry.commit_transaction(txn_id);
    }

    assert_eq!(registry.snapshot_seqs.lock().len(), 10);

    let (active_txn, _) = registry.begin_transaction();

    for _ in 0..5 {
        let (txn_id, _) = registry.begin_transaction();
        registry.commit_transaction(txn_id);
    }

    let removed = registry.run_gc();
    assert!(removed > 0);

    registry.commit_transaction(active_txn);
}

#[test]
fn test_aborted_not_visible() {
    let registry = TransactionRegistry::new();

    let (txn1, _) = registry.begin_transaction();
    let (txn2, _) = registry.begin_transaction();

    registry.abort_transaction(txn1);

    assert!(!registry.is_visible(txn1, txn2));
    assert!(!registry.is_committed(txn1));
}

#[test]
fn test_per_transaction_snapshot_isolation() {
    let registry = TransactionRegistry::new();
    // Global is READ COMMITTED
    registry.set_global_isolation_level(IsolationLevel::ReadCommitted);

    let (txn1, _) = registry.begin_transaction();
    registry.commit_transaction(txn1);

    // txn2 uses SNAPSHOT ISOLATION override
    let (txn2, _) = registry.begin_transaction();
    registry.set_transaction_isolation_level(txn2, IsolationLevel::SnapshotIsolation);

    // txn1 committed before txn2 began - visible
    assert!(registry.is_visible(txn1, txn2));

    let (txn3, _) = registry.begin_transaction();
    registry.commit_transaction(txn3);

    // txn3 committed after txn2 began - NOT visible (snapshot isolation)
    assert!(!registry.is_visible(txn3, txn2));

    // But txn4 (READ COMMITTED) should see txn3
    let (txn4, _) = registry.begin_transaction();
    assert!(registry.is_visible(txn3, txn4));
}

// === commit_transaction: line 371 override_count > 0 ===

#[test]
fn test_commit_read_committed_skips_snapshot_seqs() {
    let registry = TransactionRegistry::new();
    registry.set_global_isolation_level(IsolationLevel::ReadCommitted);

    let (txn_id, _) = registry.begin_transaction();
    registry.commit_transaction(txn_id);

    // override_count == 0, global != snapshot => snapshot_seqs NOT populated
    assert!(registry.snapshot_seqs.lock().is_empty());
}

// === recover_committed_transaction: lines 416, 432 ===

#[test]
fn test_recover_committed_advances_next_txn_id() {
    let registry = TransactionRegistry::new();

    // Recover txn 100 with commit_seq 50
    registry.recover_committed_transaction(100, 50);
    // next_txn_id must advance past 100
    let (new_id, _) = registry.begin_transaction();
    assert!(new_id > 100);
}

#[test]
fn test_recover_committed_advances_next_sequence() {
    let registry = TransactionRegistry::new();

    registry.recover_committed_transaction(10, 200);
    // next_sequence must advance past 200
    let (_, begin_seq) = registry.begin_transaction();
    assert!(begin_seq > 200);
}

#[test]
fn test_recover_committed_descending_order() {
    let registry = TransactionRegistry::new();

    // Recover in descending order — next_txn_id must still track the max
    registry.recover_committed_transaction(100, 50);
    registry.recover_committed_transaction(50, 30);

    let (new_id, _) = registry.begin_transaction();
    assert!(new_id > 100, "next_txn_id should be >= 100, got {}", new_id);
}

// === recover_aborted_transaction: lines 448, 455 ===

#[test]
fn test_recover_aborted_marks_aborted() {
    let registry = TransactionRegistry::new();

    registry.recover_aborted_transaction(42);

    // Must be aborted, not committed, not active
    assert!(!registry.is_committed(42));
    assert!(!registry.is_active(42));
    let state = registry.transactions.lock().get(42).copied();
    assert!(state.is_some());
    assert!(state.unwrap().is_aborted());
}

#[test]
fn test_recover_aborted_advances_next_txn_id() {
    let registry = TransactionRegistry::new();

    registry.recover_aborted_transaction(100);
    // next_txn_id must advance past 100
    let (new_id, _) = registry.begin_transaction();
    assert!(new_id > 100);
}

#[test]
fn test_recover_aborted_descending_order() {
    let registry = TransactionRegistry::new();

    registry.recover_aborted_transaction(200);
    registry.recover_aborted_transaction(100);

    // next_txn_id must still be >= 200
    let (new_id, _) = registry.begin_transaction();
    assert!(new_id > 200, "next_txn_id should be > 200, got {}", new_id);
}

#[test]
fn test_recover_aborted_not_visible() {
    let registry = TransactionRegistry::new();

    registry.recover_aborted_transaction(5);

    let (viewer, _) = registry.begin_transaction();
    // Aborted txn must never be visible
    assert!(!registry.is_visible(5, viewer));
}

// === check_committed: line 512 ===

#[test]
fn test_check_committed_negative_txn_id_not_committed() {
    let registry = TransactionRegistry::new();

    // Start a real transaction so next_txn_id > 0
    let (txn_id, _) = registry.begin_transaction();
    registry.commit_transaction(txn_id);

    // Negative txn_id must NOT be committed.
    // Catches && -> || mutation: (-5 > 0 || -5 <= next) would wrongly be true
    assert!(!registry.check_committed(-5));
    assert!(!registry.check_committed(-100));
}

#[test]
fn test_check_committed_future_txn_id() {
    let registry = TransactionRegistry::new();

    // No transactions started yet, so txn_id 1 is beyond next_txn_id
    assert!(!registry.check_committed(1));
}

#[test]
fn test_check_committed_valid_committed() {
    let registry = TransactionRegistry::new();
    registry.set_global_isolation_level(IsolationLevel::SnapshotIsolation);

    let (txn_id, _) = registry.begin_transaction();
    registry.commit_transaction(txn_id);

    assert!(registry.check_committed(txn_id));
}

#[test]
fn test_check_committed_boundary_next_txn_id() {
    let registry = TransactionRegistry::new();

    let (txn_id, _) = registry.begin_transaction();
    registry.commit_transaction(txn_id);

    // txn_id == next_txn_id should be committed (boundary: <= next)
    assert!(registry.check_committed(txn_id));
    // txn_id + 1 > next_txn_id should NOT be committed
    assert!(!registry.check_committed(txn_id + 1));
}

// === is_directly_visible: line 523 ===

#[test]
fn test_is_directly_visible_recovery() {
    let registry = TransactionRegistry::new();

    // RECOVERY_TRANSACTION_ID is always directly visible
    assert!(registry.is_directly_visible(RECOVERY_TRANSACTION_ID));
}

#[test]
fn test_is_directly_visible_normal_txn() {
    let registry = TransactionRegistry::new();
    registry.set_global_isolation_level(IsolationLevel::SnapshotIsolation);

    let (txn_id, _) = registry.begin_transaction();
    // Active txn is NOT directly visible
    assert!(!registry.is_directly_visible(txn_id));

    registry.commit_transaction(txn_id);
    // Committed txn IS directly visible
    assert!(registry.is_directly_visible(txn_id));
}

#[test]
fn test_is_directly_visible_non_recovery_negative() {
    let registry = TransactionRegistry::new();

    // A negative txn_id that is NOT RECOVERY_TRANSACTION_ID should not be visible
    assert!(!registry.is_directly_visible(-99));
}

// === is_visible_snapshot: lines 541, 570 ===

#[test]
fn test_snapshot_committed_viewer_fallback() {
    // When the viewer has already committed, the match guard
    // `is_active_or_committing()` fails → falls back to check_committed.
    let registry = TransactionRegistry::new();
    registry.set_global_isolation_level(IsolationLevel::SnapshotIsolation);

    let (txn1, _) = registry.begin_transaction();
    registry.commit_transaction(txn1);

    let (txn2, _) = registry.begin_transaction_at(IsolationLevel::SnapshotIsolation);
    registry.commit_transaction(txn2);

    // txn1 is committed → visible to committed viewer txn2
    assert!(registry.is_visible(txn1, txn2));
}

#[test]
fn test_snapshot_invalid_version_txn_zero() {
    let registry = TransactionRegistry::new();
    registry.set_global_isolation_level(IsolationLevel::SnapshotIsolation);

    let (viewer, _) = registry.begin_transaction_at(IsolationLevel::SnapshotIsolation);

    // version_txn_id 0 is invalid — not visible
    // Catches || → && mutation: (0 <= 0 && 0 > next) = (true && false) = false
    // but || → && would never return false for valid-looking IDs
    assert!(!registry.is_visible(0, viewer));
}

#[test]
fn test_snapshot_invalid_version_txn_negative() {
    let registry = TransactionRegistry::new();
    registry.set_global_isolation_level(IsolationLevel::SnapshotIsolation);

    let (viewer, _) = registry.begin_transaction_at(IsolationLevel::SnapshotIsolation);

    // Negative txn_id (not RECOVERY_TRANSACTION_ID) is invalid
    assert!(!registry.is_visible(-50, viewer));
}

#[test]
fn test_snapshot_future_version_txn_not_visible() {
    let registry = TransactionRegistry::new();
    registry.set_global_isolation_level(IsolationLevel::SnapshotIsolation);

    let (viewer, _) = registry.begin_transaction_at(IsolationLevel::SnapshotIsolation);

    // version_txn_id beyond next_txn_id is invalid
    // Catches > → == mutation: 9999 == next would be false (not caught),
    // but next+1 is immediately beyond
    let next = registry.next_txn_id.load(Ordering::Acquire);
    assert!(!registry.is_visible(next + 1, viewer));
    assert!(!registry.is_visible(next + 100, viewer));
}

#[test]
fn test_snapshot_boundary_version_equals_next() {
    // version_txn_id == next_txn_id should be valid (it's an assigned ID)
    // Catches > → >= mutation at line 570
    let registry = TransactionRegistry::new();
    registry.set_global_isolation_level(IsolationLevel::SnapshotIsolation);

    let (txn1, _) = registry.begin_transaction();
    registry.commit_transaction(txn1);

    // txn1 == next_txn_id at this point
    let (viewer, _) = registry.begin_transaction_at(IsolationLevel::SnapshotIsolation);
    // txn1 committed before viewer — should be visible
    assert!(registry.is_visible(txn1, viewer));
}

// === get_commit_sequence: line 608 ===

#[test]
fn test_get_commit_sequence_invalid_txn_id() {
    let registry = TransactionRegistry::new();

    // txn_id 0 is invalid
    assert_eq!(registry.get_commit_sequence(0), None);
    // Negative is invalid
    assert_eq!(registry.get_commit_sequence(-1), None);
}

#[test]
fn test_get_commit_sequence_future_txn_id() {
    let registry = TransactionRegistry::new();

    // No transactions started, txn_id 1 is beyond next_txn_id
    assert_eq!(registry.get_commit_sequence(1), None);
}

#[test]
fn test_get_commit_sequence_active() {
    let registry = TransactionRegistry::new();

    let (txn_id, _) = registry.begin_transaction();
    // Active transaction has no commit_seq
    assert_eq!(registry.get_commit_sequence(txn_id), None);
}

#[test]
fn test_get_commit_sequence_aborted() {
    let registry = TransactionRegistry::new();

    let (txn_id, _) = registry.begin_transaction();
    registry.abort_transaction(txn_id);
    // Aborted transaction has no commit_seq
    assert_eq!(registry.get_commit_sequence(txn_id), None);
}

#[test]
fn test_get_commit_sequence_committed_with_snapshot() {
    let registry = TransactionRegistry::new();
    registry.set_global_isolation_level(IsolationLevel::SnapshotIsolation);

    let (txn_id, _) = registry.begin_transaction();
    let commit_seq = registry.commit_transaction(txn_id);

    // With snapshot isolation, exact commit_seq is stored
    assert_eq!(registry.get_commit_sequence(txn_id), Some(commit_seq));
    assert!(commit_seq > 0);
}

#[test]
fn an_abort_the_base_passes_stays_invisible() {
    let registry = TransactionRegistry::new();
    let (older, _) = registry.begin_transaction();
    let (aborted, _) = registry.begin_transaction();
    let (committed, _) = registry.begin_transaction();
    registry.abort_transaction(aborted);
    registry.commit_transaction(committed);
    registry.commit_transaction(older);
    assert!(registry.base.load(Ordering::Relaxed) > committed);
    assert!(!registry.is_directly_visible(aborted));
    assert!(registry.is_directly_visible(committed));
    assert!(registry.is_directly_visible(older));
}

#[test]
fn ids_whose_segment_was_reused_keep_their_status() {
    let registry = TransactionRegistry::new();
    let (aborted, _) = registry.begin_transaction();
    registry.abort_transaction(aborted);
    let (committed, _) = registry.begin_transaction();
    registry.commit_transaction(committed);
    for _ in 0..3 * STATUS_SEGMENT_LEN {
        let (id, _) = registry.begin_transaction();
        registry.forget_transaction(id);
    }
    assert_eq!(
        registry.status.get(committed),
        None,
        "the segment was reused"
    );
    assert!(registry.is_directly_visible(committed));
    assert!(!registry.is_directly_visible(aborted));
}

#[test]
fn a_published_transaction_is_aborted_not_forgotten() {
    let registry = TransactionRegistry::new();
    let (id, _) = registry.begin_transaction();
    assert!(registry.admit_publication(id));
    registry.forget_transaction(id);
    assert!(!registry.is_directly_visible(id));
    assert!(registry
        .transactions
        .lock()
        .get(id)
        .is_some_and(|s| s.is_aborted()));
}

#[test]
fn a_forgotten_transaction_cannot_publish() {
    let registry = TransactionRegistry::new();
    let (id, _) = registry.begin_transaction();
    registry.forget_transaction(id);
    assert!(!registry.admit_publication(id));
}

#[test]
fn a_committing_transaction_may_publish() {
    let registry = TransactionRegistry::new();
    let (id, _) = registry.begin_transaction();
    registry.start_commit(id);
    assert!(registry.admit_publication(id));
    registry.complete_commit(id);
    assert!(
        !registry.admit_publication(id),
        "a committed transaction published again"
    );
}

#[test]
fn closing_a_long_transaction_does_not_walk_every_later_id() {
    let registry = TransactionRegistry::new();
    let (long, _) = registry.begin_transaction();
    let mut last = long;
    for _ in 0..100_000 {
        let (id, _) = registry.begin_transaction();
        registry.commit_transaction(id);
        last = id;
    }
    let before = BASE_WORK.with(|work| work.get());
    registry.commit_transaction(long);
    let work = BASE_WORK.with(|work| work.get()) - before;
    assert!(work < 100, "closing it took {work} steps");
    assert!(registry.base.load(Ordering::Relaxed) > last);
    assert!(registry.is_directly_visible(last));
}

/// Drops the status segment holding `txn_id`'s run, as a reuse would
fn drop_status_segment(registry: &TransactionRegistry, txn_id: i64) {
    let run = TxnStatusTable::run_of(txn_id);
    registry.status.directory[run as usize % STATUS_SEGMENTS].store(0, Ordering::Release);
}

#[test]
fn a_view_is_overtaken_by_a_destruction_begun_after_it_or_running_when_taken() {
    let registry = Arc::new(TransactionRegistry::new());
    let before = registry.capture_view();
    assert!(!before.overtaken(), "nothing destroyed yet");
    let first = registry.begin_destruction();
    assert!(before.overtaken(), "a destruction begun after the view");
    let during = registry.capture_view();
    assert!(
        during.overtaken(),
        "taken while rows are going, before the epoch moves again"
    );
    let second = registry.begin_destruction();
    drop(first);
    let overlapped = registry.capture_view();
    drop(second);
    assert!(during.overtaken(), "taken while rows were going");
    assert!(overlapped.overtaken(), "taken while the second still ran");
    assert!(
        before.overtaken(),
        "stays overtaken after the destruction ends"
    );
    let after = registry.capture_view();
    assert!(!after.overtaken(), "taken once both ended");
    let failed = || -> Result<(), ()> {
        let _destruction = registry.begin_destruction();
        Err(())
    };
    assert!(failed().is_err());
    assert!(
        after.overtaken(),
        "a destruction that failed still moved the epoch"
    );
    assert!(
        !registry.capture_view().overtaken(),
        "a failed destruction ends its window on the error exit"
    );
}

#[test]
fn a_view_memory_taken_again_keeps_its_room_for_more_commits_in_flight_than_fit_inline() {
    let registry = Arc::new(TransactionRegistry::new());
    for _ in 0..6 {
        let (txn, _) = registry.begin_transaction();
        registry.start_commit(txn);
    }
    let view = registry.capture_view();
    assert!(
        view.state.in_flight.spilled(),
        "six commits in flight spill"
    );
    assert_eq!(view.state.in_flight.len(), 6);
    let room = view.state.in_flight.as_ptr();
    let spare = view.spare();
    drop(view);
    let again = registry.capture_view_reusing(Some(spare));
    assert_eq!(again.state.in_flight.len(), 6);
    assert_eq!(
        again.state.in_flight.as_ptr(),
        room,
        "the memory taken again keeps its spilled room"
    );
}

#[test]
fn a_view_copied_across_threads_unregisters_once_when_its_last_copy_goes() {
    let registry = Arc::new(TransactionRegistry::new());
    let other = registry.capture_view();
    let view = registry.capture_view();
    let mut copies: Vec<StatementView> = (0..8).map(|_| view.clone()).collect();
    drop(view);
    let last = copies.pop().unwrap();
    let start = Arc::new(std::sync::Barrier::new(copies.len()));
    let threads: Vec<_> = copies
        .into_iter()
        .map(|copy| {
            let start = Arc::clone(&start);
            std::thread::spawn(move || {
                start.wait();
                drop(copy);
            })
        })
        .collect();
    for thread in threads {
        thread.join().unwrap();
    }
    let listed = || registry.transactions.lock().views.len();
    assert_eq!(listed(), 2, "a view one copy still holds is registered");
    std::thread::spawn(move || drop(last)).join().unwrap();
    assert_eq!(listed(), 1, "the view went, the other stayed");
    assert_eq!(registry.live_views.load(Ordering::Acquire), 1);
    drop(other);
    assert_eq!(
        (listed(), registry.live_views.load(Ordering::Acquire)),
        (0, 0)
    );
}

#[test]
fn a_view_hides_a_commit_in_flight_and_shows_one_completed_above_it() {
    let registry = Arc::new(TransactionRegistry::new());
    let (a, _) = registry.begin_transaction();
    let (b, _) = registry.begin_transaction();
    let (viewer, _) = registry.begin_transaction();
    let a_seq = registry.start_commit(a);
    let b_seq = registry.start_commit(b);
    registry.complete_commit(b);
    assert!(b_seq > a_seq);
    let view = registry.capture_view();
    assert!(
        registry.is_visible_at(b, viewer, &view),
        "b completed before the view"
    );
    assert!(
        !registry.is_visible_at(a, viewer, &view),
        "a was in flight at the view"
    );
    registry.complete_commit(a);
    assert!(
        !registry.is_visible_at(a, viewer, &view),
        "a completed after the view"
    );
    let (c, _) = registry.begin_transaction();
    registry.commit_transaction(c);
    assert!(
        !registry.is_visible_at(c, viewer, &view),
        "c began after the view"
    );
    let later = registry.capture_view();
    assert!(registry.is_visible_at(a, viewer, &later));
    assert!(registry.is_visible_at(c, viewer, &later));
    assert_eq!(view.floor(), a_seq - 1);
}

#[test]
fn a_read_of_many_commits_leaves_out_the_one_in_flight_below_a_complete_one() {
    let registry = Arc::new(TransactionRegistry::new());
    let (first, _) = registry.begin_transaction();
    registry.commit_transaction(first);
    let (a, _) = registry.begin_transaction();
    let (b, _) = registry.begin_transaction();
    let a_seq = registry.start_commit(a) as u64;
    let b_seq = registry.start_commit(b) as u64;
    registry.complete_commit(b);
    let (cut, view) = (registry.commit_cut(), registry.capture_view());
    registry.complete_commit(a);
    let (every, later) = (CommitCut::every(), registry.commit_cut());
    // The commit in flight is one the cut, the view or both leave out
    let reads = [(&cut, None), (&every, Some(&view)), (&later, Some(&view))];
    for (cut, view) in reads {
        let shows = cut.shows_each(view);
        let shown = [1, a_seq - 1, a_seq, b_seq, b_seq + 1].map(shows);
        assert_eq!(shown, [true, true, false, true, false]);
    }
    assert!(later.shows_each(None)(a_seq));
}

#[test]
fn a_commit_sequence_is_taken_under_the_lock_views_are_taken_in() {
    let registry = Arc::new(TransactionRegistry::new());
    let (a, _) = registry.begin_transaction();
    let held = std::rc::Rc::new(std::cell::Cell::new(None));
    let (hook_registry, hook_held) = (Arc::clone(&registry), std::rc::Rc::clone(&held));
    crate::storage::failpoints::mvcc::after_commit_seq_taken(move || {
        hook_held.set(Some(hook_registry.transactions.try_lock().is_none()));
    });
    registry.start_commit(a);
    assert_eq!(
            held.get(),
            Some(true),
            "the sequence was taken with the lock free, so a view could be taken before the commit is marked"
        );
}

#[test]
fn a_live_view_keeps_the_status_segment_a_new_run_would_reuse() {
    let registry = Arc::new(TransactionRegistry::new());
    let (old, _) = registry.begin_transaction();
    let (x, _) = registry.begin_transaction();
    let x_seq = registry.commit_transaction(x);
    let (viewer, _) = registry.begin_transaction();
    let view = registry.capture_view();
    registry.commit_transaction(old);
    registry.commit_transaction(viewer);
    // The next ids start a run past x's, whose hold may take x's segment
    registry.reserve_txn_ids_through(3 * STATUS_SEGMENT_LEN as i64);
    let x_run = TxnStatusTable::run_of(x);
    assert!(TxnStatusTable::run_of(registry.base.load(Ordering::Relaxed)) > x_run);
    let (z, _) = registry.begin_transaction();
    assert!(TxnStatusTable::run_of(z) > x_run);
    assert_eq!(
        registry.status.get(x),
        Some(x_seq),
        "a new run took x's segment while a view below it lived"
    );
    assert!(registry.is_visible_at(x, viewer, &view));

    // With no view left, the next new run reuses that segment as before
    drop(view);
    registry.commit_transaction(z);
    registry.reserve_txn_ids_through(5 * STATUS_SEGMENT_LEN as i64);
    registry.begin_transaction();
    assert_eq!(registry.status.get(x), None);
}

#[test]
fn a_commit_without_a_slot_before_any_view_is_seen_by_a_later_one() {
    let registry = Arc::new(TransactionRegistry::new());
    let (old, _) = registry.begin_transaction();
    let (x, _) = registry.begin_transaction();
    drop_status_segment(&registry, x);
    let x_seq = registry.start_commit(x);
    registry.complete_commit(x);
    let (y, _) = registry.begin_transaction();
    drop_status_segment(&registry, y);
    let y_seq = registry.commit_transaction(y);
    let (viewer, _) = registry.begin_transaction();
    let view = registry.capture_view();
    assert!(
        view.state.base <= x,
        "the old transaction holds the base below x"
    );
    assert!(
        registry.is_visible_at(x, viewer, &view),
        "x completed at {x_seq}"
    );
    assert!(
        registry.is_visible_at(y, viewer, &view),
        "y committed at {y_seq}"
    );
    assert!(registry.is_committed_before(x, x_seq));
    assert!(!registry.is_committed_before(x, x_seq - 1));

    // The old transaction ends and the base passes x while the view lives
    registry.commit_transaction(old);
    registry.commit_transaction(viewer);
    assert!(registry.base.load(Ordering::Relaxed) > x);
    registry.run_gc();
    assert!(
        registry.is_visible_at(x, viewer, &view),
        "run_gc removed x's record while a view below it lived"
    );
    drop(view);
    registry.run_gc();
    assert!(registry.transactions.lock().slotless.is_empty());
}

#[test]
fn a_view_reads_an_open_transaction_as_invisible_through_its_commit() {
    let registry = Arc::new(TransactionRegistry::new());
    let (viewer, _) = registry.begin_transaction();
    let (a, _) = registry.begin_transaction();
    let view = registry.capture_view();
    assert!(!registry.is_visible_at(a, viewer, &view));
    registry.start_commit(a);
    assert!(!registry.is_visible_at(a, viewer, &view));
    registry.complete_commit(a);
    assert!(!registry.is_visible_at(a, viewer, &view));
    assert!(registry.is_visible_at(viewer, viewer, &view), "own writes");
}

#[test]
fn the_maintenance_limit_stays_below_commits_in_flight_and_view_floors() {
    let registry = Arc::new(TransactionRegistry::new());
    let (a, _) = registry.begin_transaction();
    let a_seq = registry.start_commit(a);
    let (b, _) = registry.begin_transaction();
    registry.commit_transaction(b);
    assert_eq!(registry.maintenance_limit(), a_seq, "a is still committing");
    let view = registry.capture_view();
    registry.complete_commit(a);
    assert_eq!(
        registry.maintenance_limit(),
        view.floor() + 1,
        "the view excludes a"
    );
    assert_eq!(view.floor(), a_seq - 1);
    drop(view);
    assert_eq!(
        registry.maintenance_limit(),
        registry.get_current_sequence() + 1,
        "nothing in flight and no view"
    );
    assert_eq!(
        registry.safe_snapshot_cutoff(),
        registry.get_current_sequence()
    );
}

#[test]
fn a_failed_commit_leaves_no_sequence_in_flight() {
    let registry = Arc::new(TransactionRegistry::new());
    let (a, _) = registry.begin_transaction();
    registry.start_commit(a);
    registry.abort_transaction(a);
    assert!(registry.transactions.lock().committing.is_empty());
    assert_eq!(
        registry.safe_snapshot_cutoff(),
        registry.get_current_sequence()
    );
}

#[test]
fn committed_before_compares_a_read_committed_commit_with_its_sequence() {
    let registry = TransactionRegistry::new();
    let (x, _) = registry.begin_transaction();
    let x_seq = registry.commit_transaction(x);
    assert!(registry.is_committed_before(x, x_seq));
    assert!(
        !registry.is_committed_before(x, x_seq - 1),
        "a commit at {x_seq} was taken as before {}",
        x_seq - 1
    );
}

#[test]
fn a_snapshot_never_sees_a_commit_in_flight_at_its_begin() {
    let registry = Arc::new(TransactionRegistry::new());
    let (a, _) = registry.begin_transaction();
    let a_seq = registry.start_commit(a);
    let (b, _) = registry.begin_transaction();
    registry.commit_transaction(b);
    let (reader, _) = registry.begin_transaction_at(IsolationLevel::SnapshotIsolation);
    assert!(!registry.is_visible(a, reader), "a is in flight");
    assert!(
        registry.is_visible(b, reader),
        "b completed before the begin"
    );
    registry.complete_commit(a);
    assert!(
        !registry.is_visible(a, reader),
        "a completed after the begin"
    );
    assert!(
        registry.maintenance_limit() <= a_seq,
        "maintenance may act on a commit the snapshot does not see"
    );
    assert!(registry.min_reader_seq().is_some_and(|seq| seq < a_seq));
    registry.run_gc();
    assert!(
        !registry.is_visible(a, reader),
        "run_gc forgot a's sequence"
    );
    assert!(registry.is_visible(b, reader));
    let (later, _) = registry.begin_transaction_at(IsolationLevel::SnapshotIsolation);
    assert!(registry.is_visible(a, later));
}

/// A versioned commit taken up to its stamp: its transaction and the stamp
fn stamped(registry: &TransactionRegistry) -> (i64, i64) {
    let (txn, _) = registry.begin_transaction();
    let (_, stamp) = registry.start_versioned_commit(txn);
    (txn, stamp.timestamp_nanos_opt().expect("a time of today"))
}

/// Whether a statement of both kinds of table is refused at `time`
fn refused(registry: &TransactionRegistry, time: i64, cut: &HistoricalCut) -> Option<String> {
    (registry.check_mixed_time(time, cut).err()).map(|error| error.to_string())
}

#[test]
fn a_mixed_time_is_refused_from_the_stamp_to_the_completion() {
    let registry = TransactionRegistry::new();
    let empty = registry.historical_cut();
    assert_eq!(empty.stamp_in_flight_at(empty.now()), None);
    assert_eq!(refused(&registry, empty.now(), &empty), None);

    let (txn, stamp) = stamped(&registry);
    let during = registry.historical_cut();
    assert_eq!(during.stamp_in_flight_at(during.now()), Some(stamp));
    assert_eq!(during.stamp_in_flight_at(stamp - 1), None);
    assert_eq!(refused(&registry, stamp - 1, &during), None);
    let error = refused(&registry, stamp, &during).expect("in flight at the cut");
    assert!(
        error.contains("read at or before") && error.contains("still completing"),
        "{error}"
    );

    registry.complete_commit(txn);
    let completed = registry.commit_log.latest_time();
    assert!(stamp < completed);
    assert!(
        refused(&registry, during.now(), &during).is_some(),
        "the cut was taken before the completion"
    );
    let after = registry.historical_cut();
    assert_eq!(after.stamp_in_flight_at(after.now()), None);
    assert_eq!(refused(&registry, stamp - 1, &after), None);
    let error = refused(&registry, stamp, &after).expect("inside the span");
    let bound = chrono::DateTime::from_timestamp_nanos(completed).to_rfc3339();
    assert!(error.contains(&format!("at or after {bound}")), "{error}");
    assert!(refused(&registry, completed - 1, &after).is_some());
    assert_eq!(refused(&registry, completed, &after), None);
}

#[test]
fn a_commit_undone_or_unversioned_takes_no_span() {
    let registry = TransactionRegistry::new();
    let (txn, stamp) = stamped(&registry);
    let (other, _) = registry.begin_transaction();
    registry.commit_transaction(other);
    let during = registry.historical_cut();
    assert_eq!(
        during.stamp_in_flight_at(during.now()),
        Some(stamp),
        "another commit's completion ended it"
    );
    registry.abort_transaction(txn);
    let after = registry.historical_cut();
    assert_eq!(after.stamp_in_flight_at(after.now()), None);
    assert_eq!(refused(&registry, stamp, &after), None);
}

#[test]
fn a_database_without_versioned_commits_makes_no_room_for_spans() {
    let registry = TransactionRegistry::new();
    for _ in 0..100 {
        let (txn, _) = registry.begin_transaction();
        registry.start_commit(txn);
        registry.complete_commit(txn);
    }
    let room = |registry: &TransactionRegistry| registry.transactions.lock().spans.room();
    assert_eq!(room(&registry), 0);
    let (txn, _) = stamped(&registry);
    registry.complete_commit(txn);
    assert!(room(&registry) > 0);
}

#[test]
fn a_wait_ends_with_the_commit_or_the_deadline() {
    let registry = TransactionRegistry::new();
    let (txn, stamp) = stamped(&registry);
    assert!(
        (registry.wait_for_stamp(stamp - 1, Deadline::NONE)).is_ok(),
        "no such commit is in flight"
    );
    assert!(matches!(
        registry.wait_for_stamp(stamp, Deadline::after_ms(10)),
        Err(crate::core::Error::QueryCancelled)
    ));
    registry.complete_commit(txn);
    assert!(registry.wait_for_stamp(stamp, Deadline::NONE).is_ok());

    let (undone, stamp) = stamped(&registry);
    let registry = Arc::new(registry);
    let (told, tells) = std::sync::mpsc::channel();
    let waiter = {
        let registry = Arc::clone(&registry);
        std::thread::spawn(move || {
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::mvcc::before_stamp_wait(move || {
                told.send(()).expect("the test waits for it")
            });
            #[cfg(not(feature = "test-failpoints"))]
            told.send(()).expect("the test waits for it");
            registry.wait_for_stamp(stamp, Deadline::NONE)
        })
    };
    tells.recv().expect("the waiter is about to wait");
    registry.abort_transaction(undone);
    assert!(waiter.join().expect("the waiter ends").is_ok());
}

#[test]
fn a_restore_lets_every_earlier_span_go() {
    let registry = TransactionRegistry::new();
    let (txn, stamp) = stamped(&registry);
    registry.complete_commit(txn);
    registry.forget_stamp_spans();
    let after = registry.historical_cut();
    assert!(refused(&registry, stamp - 1, &after).is_some_and(|e| e.contains("commit log")));
    assert_eq!(refused(&registry, after.now(), &after), None);
}
