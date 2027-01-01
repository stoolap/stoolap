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

//! A commit the log acknowledged stays committed when a later write or
//! sync fails, a commit reported as failed does not replay, and a log
//! that failed does not close or checkpoint as a success.

#![cfg(feature = "test-failpoints")]

use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::{mpsc, Arc};
use std::time::Duration;

use super::synced_copy::synced_copy;
use super::wal_torn_tail_test::{records, wal_file, whole_records};
use stoolap::common::time_compat::Instant;
use stoolap::core::Error;
use stoolap::storage::config::PersistenceConfig;
use stoolap::storage::mvcc::wal_manager::{WALEntry, WALManager, WALOperationType, WalFlags};
use stoolap::storage::SyncMode;
use stoolap::test_failpoints as fp;
use stoolap::Database;

/// No interval sync during a test: Normal commits stay written, unsynced
const LONG_INTERVAL_MS: u32 = 3_600_000;

fn wal(dir: &std::path::Path, mode: SyncMode) -> WALManager {
    let config = PersistenceConfig {
        sync_interval_ms: LONG_INTERVAL_MS,
        ..PersistenceConfig::default()
    };
    WALManager::with_config(dir, mode, Some(&config)).unwrap()
}

fn insert(wal: &WALManager, id: i64) {
    wal.append_entry(WALEntry::new(
        id,
        "t".to_string(),
        id,
        WALOperationType::Insert,
        vec![1, 2, 3],
    ))
    .unwrap();
}

/// A transaction's row and its marker; the marker's result is the commit's
fn commit(wal: &WALManager, id: i64) -> bool {
    insert(wal, id);
    wal.write_commit_marker(id).is_ok()
}

fn commit_on_thread(wal: &Arc<WALManager>, id: i64) -> bool {
    let wal = Arc::clone(wal);
    std::thread::spawn(move || commit(&wal, id)).join().unwrap()
}

fn replayed(dir: &std::path::Path) -> Vec<i64> {
    let reopened = WALManager::new(dir, SyncMode::Full).unwrap();
    let mut rows = Vec::new();
    reopened
        .replay_two_phase(0, |entry| {
            if entry.operation == WALOperationType::Insert {
                rows.push(entry.row_id);
            }
            Ok(())
        })
        .unwrap();
    rows.sort_unstable();
    rows
}

/// Two acknowledged Normal commits, written and not synced
fn normal_wal_with_two_commits(dir: &std::path::Path) -> WALManager {
    let wal = wal(dir, SyncMode::Normal);
    assert!(commit(&wal, 1));
    assert!(commit(&wal, 2));
    wal
}

#[test]
fn a_refused_write_keeps_the_commits_acknowledged_before_it() {
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let wal = normal_wal_with_two_commits(dir.path());
    fp::WAL_WRITE_FAIL.store(true, Ordering::SeqCst);
    let third = commit(&wal, 3);
    fp::WAL_WRITE_FAIL.store(false, Ordering::SeqCst);
    assert!(!third, "the refused write fails its commit");
    drop(wal);
    assert_eq!(replayed(dir.path()), [1, 2]);
}

/// The failed batch holds A's complete marker before the torn bytes of B
#[test]
fn a_partial_write_removes_the_complete_marker_it_carried() {
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let wal = Arc::new(normal_wal_with_two_commits(dir.path()));
    insert(&wal, 3);
    let other = Arc::clone(&wal);
    let (sent, received) = mpsc::channel();
    fp::after_record_buffered(move || {
        fp::WAL_WRITE_PARTIAL.store(true, Ordering::SeqCst);
        let b = commit_on_thread(&other, 4);
        fp::WAL_WRITE_PARTIAL.store(false, Ordering::SeqCst);
        sent.send(b).unwrap();
    });
    let a = wal.write_commit_marker(3).is_ok();
    let b = received.recv_timeout(Duration::from_secs(10)).unwrap();
    assert!(
        !a && !b,
        "both commits of the failed write fail (A {a}, B {b})"
    );
    drop(wal);
    assert_eq!(replayed(dir.path()), [1, 2]);
}

/// A's marker is in the buffer when B's flush writes it; a later write
/// fails the log before A flushes itself
#[test]
fn a_commit_whose_marker_another_flush_wrote_succeeds() {
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let wal = Arc::new(wal(dir.path(), SyncMode::Normal));
    assert!(commit(&wal, 1));
    insert(&wal, 10);
    let others = Arc::clone(&wal);
    let (sent, received) = mpsc::channel();
    fp::after_record_buffered(move || {
        let b = commit_on_thread(&others, 20);
        fp::WAL_WRITE_FAIL.store(true, Ordering::SeqCst);
        let c = commit_on_thread(&others, 30);
        fp::WAL_WRITE_FAIL.store(false, Ordering::SeqCst);
        sent.send((b, c)).unwrap();
    });
    let a = wal.write_commit_marker(10).is_ok();
    let (b, c) = received.recv_timeout(Duration::from_secs(10)).unwrap();
    assert!(b, "B's commit was acknowledged");
    assert!(!c, "C's write failed");
    assert!(a, "B's write carried A's marker: A succeeds");
    drop(wal);
    assert_eq!(replayed(dir.path()), [1, 10, 20]);
}

#[test]
fn a_normal_commit_acknowledged_before_a_failed_rotation_survives() {
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let config = PersistenceConfig {
        wal_max_size: 1,
        sync_interval_ms: LONG_INTERVAL_MS,
        ..PersistenceConfig::default()
    };
    let wal = WALManager::with_config(dir.path(), SyncMode::Normal, Some(&config)).unwrap();
    assert!(commit(&wal, 1));
    assert!(commit(&wal, 2));
    fp::RETIRED_WAL_SYNC_FAIL.store(true, Ordering::SeqCst);
    let rotated = wal.maybe_rotate();
    fp::RETIRED_WAL_SYNC_FAIL.store(false, Ordering::SeqCst);
    assert!(rotated.is_err(), "the retired file's sync failed");
    drop(wal);
    assert_eq!(replayed(dir.path()), [1, 2]);
}

#[test]
fn two_full_commits_wait_for_the_same_sync() {
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    fp::note_synced_files_under(Some(dir.path()));
    let wal = wal(dir.path(), SyncMode::Full);
    assert!(commit(&wal, 1));
    let log = fp::synced_files().into_keys().next().unwrap();
    let (a, b, at_a_return) = share_full_sync(&wal, &log, None);
    assert!(marker_end(&log, a) < marker_end(&log, b));
    assert_eq!(
        at_a_return,
        marker_end(&log, b),
        "A returns at B's sync boundary"
    );
    check_synced_prefix(dir.path(), &[1, 10, 20]);
    check_short_prefix(dir.path(), &log, b, &[1, 10]);
    check_short_prefix(dir.path(), &log, a, &[1]);
}

fn marker_end(log: &Path, lsn: u64) -> u64 {
    let bytes = std::fs::read(log).unwrap();
    assert!(whole_records(&bytes), "the live WAL holds whole frames");
    records(&bytes)
        .into_iter()
        .find_map(|(start, len, flags)| {
            let sequence = u64::from_le_bytes(bytes[start + 8..start + 16].try_into().unwrap());
            (sequence == lsn && WalFlags::from_byte(flags).contains(WalFlags::COMMIT_MARKER))
                .then_some((start + len) as u64)
        })
        .unwrap_or_else(|| panic!("missing commit marker LSN {lsn}"))
}

fn check_synced_prefix(live: &Path, expected: &[i64]) {
    let copy = tempfile::tempdir().unwrap();
    synced_copy(live, copy.path());
    assert_eq!(replayed(copy.path()), expected);
}

fn check_short_prefix(live: &Path, log: &Path, lsn: u64, expected: &[i64]) {
    let copy = tempfile::tempdir().unwrap();
    synced_copy(live, copy.path());
    let file = std::fs::OpenOptions::new()
        .write(true)
        .open(copy.path().join(log.file_name().unwrap()))
        .unwrap();
    let end = marker_end(log, lsn);
    assert!(file.metadata().unwrap().len() >= end);
    file.set_len(end - 1).unwrap();
    drop(file);
    assert_eq!(replayed(copy.path()), expected);
}

fn share_full_sync(wal: &WALManager, log: &Path, before_c: Option<&Path>) -> (u64, u64, u64) {
    insert(wal, 10);
    insert(wal, 20);
    if before_c.is_some() {
        insert(wal, 30);
    }

    std::thread::scope(|scope| {
        let (a_buffered, marker_buffered) = mpsc::channel();
        let (flush_a, a_can_flush) = mpsc::channel();
        let (a_waiting, a_registered) = mpsc::channel();
        let (a_done, a_outcome) = mpsc::channel();
        let (b_syncing, b_drained) = mpsc::channel();
        let (sync_b, b_can_sync) = mpsc::channel();
        let (b_done, b_outcome) = mpsc::channel();
        let timeout = Duration::from_secs(10);
        scope.spawn(move || {
            fp::after_record_buffered(move || {
                a_buffered.send(()).unwrap();
                a_can_flush.recv_timeout(timeout).unwrap();
            });
            fp::on_full_wal_wait(move || a_waiting.send(()).unwrap());
            fp::before_retired_wait(|| panic!("A must not sync its already durable marker"));
            let a = wal.write_commit_marker(10).unwrap();
            let synced = fp::synced_files()[log];
            a_done.send((a, synced)).unwrap();
        });
        marker_buffered.recv_timeout(timeout).unwrap();
        scope.spawn(move || {
            fp::before_retired_wait(move || {
                fp::before_retired_wait(|| panic!("B must sync exactly once"));
                b_syncing.send(()).unwrap();
                b_can_sync.recv_timeout(timeout).unwrap();
            });
            b_done.send(wal.write_commit_marker(20)).unwrap();
        });
        b_drained.recv_timeout(timeout).unwrap();
        let late_commit = before_c.map(|before_c| {
            let (c_buffered, marker_buffered) = mpsc::channel();
            let (flush_c, c_can_flush) = mpsc::channel();
            let (c_syncing, c_sync) = mpsc::channel();
            let c = scope.spawn(move || {
                fp::after_record_buffered(move || {
                    c_buffered.send(()).unwrap();
                    c_can_flush.recv_timeout(timeout).unwrap();
                });
                let path = log.to_owned();
                fp::before_retired_wait(move || {
                    fp::before_retired_wait(|| panic!("C must sync exactly once"));
                    c_syncing.send(fp::synced_files()[&path]).unwrap();
                });
                let c = wal.write_commit_marker(30).unwrap();
                (c, fp::synced_files()[log])
            });
            marker_buffered.recv_timeout(timeout).unwrap();
            (before_c, flush_c, c_sync, c)
        });
        flush_a.send(()).unwrap();
        a_registered.recv_timeout(timeout).unwrap();
        assert!(matches!(
            a_outcome.recv_timeout(Duration::from_millis(50)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ));
        assert!(matches!(
            b_outcome.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));
        sync_b.send(()).unwrap();
        let b = b_outcome.recv_timeout(timeout).unwrap().unwrap();
        let (a, at_a_return) = a_outcome.recv_timeout(timeout).unwrap();
        if let Some((before_c, flush_c, c_sync, c)) = late_commit {
            let written = marker_end(log, b + 1);
            assert_eq!(std::fs::metadata(log).unwrap().len(), written);
            assert_eq!(at_a_return, marker_end(log, b));
            assert!(
                at_a_return < written,
                "A wrote C's marker without syncing it"
            );
            synced_copy(log.parent().unwrap(), before_c);
            flush_c.send(()).unwrap();
            let (c, at_c_return) = c.join().unwrap();
            assert_eq!(c, b + 1);
            assert_eq!(at_c_return, written, "C returns at its own sync boundary");
            assert_eq!(c_sync.try_recv().unwrap(), at_a_return);
        }
        (a, b, at_a_return)
    })
}

#[test]
fn a_marker_written_after_the_shared_sync_needs_its_own_sync() {
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let live = dir.path().join("live");
    let before_c = dir.path().join("before_c");
    fp::note_synced_files_under(Some(&live));
    let wal = wal(&live, SyncMode::Full);
    assert!(commit(&wal, 1));
    let log = fp::synced_files().into_keys().next().unwrap();
    let (_, b, _) = share_full_sync(&wal, &log, Some(&before_c));
    assert_eq!(replayed(&before_c), [1, 10, 20]);
    check_synced_prefix(&live, &[1, 10, 20, 30]);
    check_short_prefix(&live, &log, b + 1, &[1, 10, 20]);
}

const ROUND_TIMEOUT: Duration = Duration::from_secs(10);

fn in_full_round_child() -> bool {
    const CHILD: &str = "STOOLAP_FULL_WAL_ROUND_TEST";
    let thread = std::thread::current();
    let name = thread.name().unwrap();
    if std::env::var(CHILD).as_deref() == Ok(name) {
        return true;
    }
    let tmp = tempfile::tempdir().unwrap();
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", name, "--nocapture"])
        .env(CHILD, name)
        .env("TMPDIR", tmp.path())
        .env("TEMP", tmp.path())
        .spawn()
        .unwrap();
    // A channel timeout cannot join a worker stuck in the WAL condition.
    let deadline = Instant::now() + ROUND_TIMEOUT + Duration::from_secs(5);
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            assert!(status.success(), "Full WAL round child failed: {status}");
            return false;
        }
        if Instant::now() >= deadline {
            child.kill().unwrap();
            child.wait().unwrap();
            panic!("Full WAL round child did not exit; a waiter may be stranded");
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn round_gate(register: impl FnOnce(Box<dyn FnOnce()>)) -> (mpsc::Receiver<()>, mpsc::Sender<()>) {
    let (at_gate, arrived) = mpsc::channel();
    let (release, proceed) = mpsc::channel();
    register(Box::new(move || {
        at_gate.send(()).unwrap();
        proceed.recv_timeout(ROUND_TIMEOUT).unwrap();
    }));
    (arrived, release)
}

fn transaction_marker_end(log: &Path, txn: i64, flag: WalFlags) -> Option<(u64, u64)> {
    let bytes = std::fs::read(log).unwrap();
    assert!(whole_records(&bytes), "the live WAL holds whole frames");
    records(&bytes).into_iter().find_map(|(start, len, flags)| {
        let flags = WalFlags::from_byte(flags);
        if !flags.contains(flag) {
            return None;
        }
        let lsn = u64::from_le_bytes(bytes[start + 8..start + 16].try_into().unwrap());
        let prev = u64::from_le_bytes(bytes[start + 16..start + 24].try_into().unwrap());
        let end = start + len;
        let entry = WALEntry::decode(lsn, prev, flags, &bytes[start + 32..end]).unwrap();
        if entry.txn_id != txn {
            return None;
        }
        assert_eq!(
            entry.operation,
            if flag.contains(WalFlags::ABORT_MARKER) {
                WALOperationType::Rollback
            } else {
                WALOperationType::Commit
            }
        );
        Some((lsn, end as u64))
    })
}

#[test]
fn close_drains_an_admitted_normal_marker_and_refuses_a_late_one() {
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let wal = &wal(dir.path(), SyncMode::Normal);
    assert!(commit(wal, 1));
    insert(wal, 10);
    insert(wal, 20);
    let (a, b) = std::thread::scope(|scope| {
        let (send, recv) = mpsc::channel();
        let a = scope.spawn(move || {
            send.send(round_gate(fp::after_record_buffered)).unwrap();
            wal.write_commit_marker(10)
        });
        let (buffered, finish_a) = recv.recv_timeout(ROUND_TIMEOUT).unwrap();
        buffered.recv_timeout(ROUND_TIMEOUT).unwrap();

        let (send, recv) = mpsc::channel();
        let close = scope.spawn(move || {
            send.send(round_gate(fp::before_retired_wait)).unwrap();
            wal.close().unwrap();
        });
        let (drained, finish_close) = recv.recv_timeout(ROUND_TIMEOUT).unwrap();
        drained.recv_timeout(ROUND_TIMEOUT).unwrap();
        let b = scope
            .spawn(|| {
                fp::after_record_buffered(|| panic!("a late marker entered the buffer"));
                wal.write_commit_marker(20)
            })
            .join()
            .unwrap();
        finish_close.send(()).unwrap();
        close.join().unwrap();
        finish_a.send(()).unwrap();
        (a.join().unwrap(), b)
    });
    let rows = replayed(dir.path());
    assert_eq!(rows, [1, 10]);
    assert!(
        a.is_ok() && matches!(b, Err(Error::WalNotRunning)),
        "A={a:?}, B={b:?}, replay={rows:?}"
    );
}

/// Closes the log while `append` waits just before the buffer lock, and
/// checks that the append is then refused and takes no LSN
fn refused_by_a_close_before_its_lock<T: std::fmt::Debug + Send>(
    wal: &WALManager,
    append: impl FnOnce() -> stoolap::Result<T> + Send,
) {
    let before = wal.current_lsn();
    let result = std::thread::scope(|scope| {
        let (send, recv) = mpsc::channel();
        let writer = scope.spawn(move || {
            send.send(round_gate(fp::before_wal_append_lock)).unwrap();
            append()
        });
        let (at_lock, take_lock) = recv.recv_timeout(ROUND_TIMEOUT).unwrap();
        at_lock
            .recv_timeout(ROUND_TIMEOUT)
            .expect("the writer stops before the buffer lock");
        wal.close().unwrap();
        take_lock.send(()).unwrap();
        writer.join().unwrap()
    });
    let after = wal.current_lsn();
    assert!(
        matches!(result, Err(Error::WalNotRunning)) && after == before,
        "append={result:?}, LSN {before} -> {after}"
    );
}

#[test]
fn a_commit_waiting_for_the_buffer_lock_is_refused_after_close() {
    let _guard = fp::FailpointGuard::new();
    for mode in [SyncMode::None, SyncMode::Normal, SyncMode::Full] {
        let dir = tempfile::tempdir().unwrap();
        let wal = wal(dir.path(), mode);
        assert!(commit(&wal, 1));
        insert(&wal, 2);
        refused_by_a_close_before_its_lock(&wal, || wal.write_commit_marker(2));
        drop(wal);
        assert_eq!(replayed(dir.path()), [1], "{mode:?}");
    }
}

#[test]
fn a_none_schema_change_waiting_for_the_buffer_lock_is_refused_after_close() {
    use stoolap::storage::mvcc::persistence::DDL_TXN_ID;
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let wal = wal(dir.path(), SyncMode::None);
    let unit = |op| vec![ddl_record(op), WALEntry::commit_marker(DDL_TXN_ID)];
    wal.append_unit(unit(WALOperationType::CreateTable), false)
        .unwrap();
    refused_by_a_close_before_its_lock(&wal, || {
        wal.append_unit(unit(WALOperationType::AlterTable), false)
    });
    drop(wal);
    let operations = replayed_operations(dir.path());
    assert!(
        operations.contains(&WALOperationType::CreateTable)
            && !operations.contains(&WALOperationType::AlterTable),
        "{operations:?}"
    );
}

#[test]
fn close_does_not_leave_a_rejected_full_commit_marker() {
    if !in_full_round_child() {
        return;
    }
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    fp::note_synced_files_under(Some(dir.path()));
    let wal = &wal(dir.path(), SyncMode::Full);
    assert!(commit(wal, 1));
    let log = fp::synced_files().into_keys().next().unwrap();
    insert(wal, 10);
    insert(wal, 20);

    let (a, b) = std::thread::scope(|scope| {
        let (close_gate, at_close) = mpsc::channel();
        let close = scope.spawn(move || {
            close_gate
                .send(round_gate(fp::after_wal_close_sync))
                .unwrap();
            wal.close().unwrap();
        });
        let (closed_sync, finish_close) = at_close.recv_timeout(ROUND_TIMEOUT).unwrap();
        closed_sync.recv_timeout(ROUND_TIMEOUT).unwrap();

        let (a_event, at_a) = mpsc::channel();
        let a = scope.spawn(move || {
            let synced = a_event.clone();
            fp::after_full_wal_sync(move || {
                let (release, proceed) = mpsc::channel();
                synced.send(Some(release)).unwrap();
                proceed.recv_timeout(ROUND_TIMEOUT).unwrap();
            });
            let result = wal.write_commit_marker(10);
            if result.is_err() {
                a_event.send(None).unwrap();
            }
            result
        });
        if let Some(finish_a) = at_a.recv_timeout(ROUND_TIMEOUT).unwrap() {
            let (b_gate, at_b) = mpsc::channel();
            let b = scope.spawn(move || {
                b_gate.send(round_gate(fp::on_full_wal_wait)).unwrap();
                wal.write_commit_marker(20)
            });
            let (waiting, finish_b) = at_b.recv_timeout(ROUND_TIMEOUT).unwrap();
            waiting.recv_timeout(ROUND_TIMEOUT).unwrap();
            finish_a.send(()).unwrap();
            let a = a.join().unwrap();
            let (_, end) = transaction_marker_end(&log, 20, WalFlags::COMMIT_MARKER).unwrap();
            assert!(
                fp::synced_files()[&log] < end,
                "A wrote B's late marker without syncing it"
            );
            finish_close.send(()).unwrap();
            close.join().unwrap();
            finish_b.send(()).unwrap();
            (a, b.join().unwrap())
        } else {
            let b = wal.write_commit_marker(20);
            finish_close.send(()).unwrap();
            close.join().unwrap();
            (a.join().unwrap(), b)
        }
    });

    let reopened = tempfile::tempdir().unwrap();
    std::fs::copy(&log, reopened.path().join(log.file_name().unwrap())).unwrap();
    let rows = replayed(reopened.path());
    let mut expected = vec![1];
    for (txn, result) in [(10, a), (20, b)] {
        let marker = transaction_marker_end(&log, txn, WalFlags::COMMIT_MARKER);
        match result {
            Ok(lsn) => {
                let (record_lsn, end) = marker.unwrap();
                assert_eq!(record_lsn, lsn);
                assert!(end <= fp::synced_files()[&log]);
                expected.push(txn);
            }
            Err(error) => assert!(
                marker.is_none(),
                "commit {txn} returned {error:?}, but marker {marker:?} remains and replay gave {rows:?}"
            ),
        }
    }
    assert_eq!(rows, expected);
    check_synced_prefix(dir.path(), &expected);
}

#[test]
fn before_wal_sync_can_commit_on_the_same_wal() {
    if !in_full_round_child() {
        return;
    }
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    fp::note_synced_files_under(Some(dir.path()));
    let wal = Arc::new(wal(dir.path(), SyncMode::Full));
    assert!(commit(&wal, 1));
    insert(&wal, 10);
    insert(&wal, 20);
    let (done, nested) = mpsc::channel();
    let same_wal = Arc::clone(&wal);
    fp::before_wal_sync(move || done.send(same_wal.write_commit_marker(20)).unwrap());
    let a = wal.write_commit_marker(10).unwrap();
    let b = nested.try_recv().unwrap().unwrap();
    let log = fp::synced_files().into_keys().next().unwrap();
    assert!(marker_end(&log, a) < marker_end(&log, b));
    check_synced_prefix(dir.path(), &[1, 10, 20]);
    check_short_prefix(dir.path(), &log, b, &[1, 10]);
}

fn full_round_with_a_late_commit(fail: Option<&std::sync::atomic::AtomicBool>) {
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    fp::note_synced_files_under(Some(dir.path()));
    let wal = wal(dir.path(), SyncMode::Full);
    assert!(commit(&wal, 1));
    let log = fp::synced_files().into_keys().next().unwrap();
    for id in [10, 20, 30] {
        insert(&wal, id);
    }

    std::thread::scope(|scope| {
        let (leader_ready, leader_gate) = mpsc::channel();
        let (synced, sync_gate) = mpsc::channel();
        let (cleaning, cleanup_gate) = mpsc::channel();
        let (a_done, a_result) = mpsc::channel();
        let wal = &wal;
        scope.spawn(move || {
            leader_ready
                .send(round_gate(fp::before_full_wal_leader_flush))
                .unwrap();
            synced.send(round_gate(fp::after_full_wal_sync)).unwrap();
            if fail.is_some() {
                cleaning
                    .send(round_gate(fp::before_wal_failure_cleanup))
                    .unwrap();
            }
            a_done.send(wal.write_commit_marker(10)).unwrap();
        });
        let (arrived, flush_a) = leader_gate.recv_timeout(ROUND_TIMEOUT).unwrap();
        arrived.recv_timeout(ROUND_TIMEOUT).unwrap();

        let (b_waiting, b_registered) = mpsc::channel();
        let (b_done, b_result) = mpsc::channel();
        scope.spawn(move || {
            fp::on_full_wal_wait(move || b_waiting.send(()).unwrap());
            fp::before_full_wal_leader_flush(|| panic!("covered B must not take the file lock"));
            b_done.send(wal.write_commit_marker(20)).unwrap();
        });
        b_registered.recv_timeout(ROUND_TIMEOUT).unwrap();
        flush_a.send(()).unwrap();
        let (arrived, finish_a) = sync_gate.recv_timeout(ROUND_TIMEOUT).unwrap();
        arrived.recv_timeout(ROUND_TIMEOUT).unwrap();

        let (c_waiting, c_registered) = mpsc::channel();
        let (c_flushing, c_gate) = mpsc::channel();
        let (c_done, c_result) = mpsc::channel();
        scope.spawn(move || {
            fp::on_full_wal_wait(move || c_waiting.send(()).unwrap());
            c_flushing
                .send(round_gate(fp::before_full_wal_leader_flush))
                .unwrap();
            c_done.send(wal.write_commit_marker(30)).unwrap();
        });
        c_registered.recv_timeout(ROUND_TIMEOUT).unwrap();
        let (c_leading, flush_c) = c_gate.recv_timeout(ROUND_TIMEOUT).unwrap();
        assert!(matches!(
            b_result.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));
        assert!(matches!(
            c_result.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));
        if let Some(flag) = fail {
            flag.store(true, Ordering::Release);
        }
        finish_a.send(()).unwrap();
        if fail.is_some() {
            let (arrived, finish_cleanup) = cleanup_gate.recv_timeout(ROUND_TIMEOUT).unwrap();
            arrived.recv_timeout(ROUND_TIMEOUT).unwrap();
            assert!(matches!(
                c_leading.try_recv(),
                Err(mpsc::TryRecvError::Empty)
            ));
            assert!(matches!(
                c_result.try_recv(),
                Err(mpsc::TryRecvError::Empty)
            ));
            finish_cleanup.send(()).unwrap();
        }

        let a = a_result.recv_timeout(ROUND_TIMEOUT).unwrap().unwrap();
        let b = b_result.recv_timeout(ROUND_TIMEOUT).unwrap().unwrap();
        c_leading.recv_timeout(ROUND_TIMEOUT).unwrap();
        assert_eq!(fp::synced_files()[&log], marker_end(&log, b));
        check_synced_prefix(dir.path(), &[1, 10, 20]);
        check_short_prefix(dir.path(), &log, b, &[1, 10]);
        check_short_prefix(dir.path(), &log, a, &[1]);

        if let Some(flag) = fail {
            flag.store(false, Ordering::Release);
            assert_eq!(std::fs::metadata(&log).unwrap().len(), marker_end(&log, b));
            flush_c.send(()).unwrap();
            let error = c_result.recv_timeout(ROUND_TIMEOUT).unwrap().unwrap_err();
            assert!(error.to_string().contains("poisoned"), "{error}");
        } else {
            let c_marker = b + 1;
            assert_eq!(
                std::fs::metadata(&log).unwrap().len(),
                marker_end(&log, c_marker)
            );
            flush_c.send(()).unwrap();
            let c = c_result.recv_timeout(ROUND_TIMEOUT).unwrap().unwrap();
            assert_eq!(c, c_marker);
            assert_eq!(fp::synced_files()[&log], marker_end(&log, c));
            check_synced_prefix(dir.path(), &[1, 10, 20, 30]);
            check_short_prefix(dir.path(), &log, c, &[1, 10, 20]);
        }
    });
    drop(wal);
    if fail.is_some() {
        assert_eq!(replayed(dir.path()), [1, 10, 20]);
    }
}

#[test]
fn a_full_round_releases_covered_waiters_but_not_a_late_marker() {
    if in_full_round_child() {
        full_round_with_a_late_commit(None);
    }
}

#[test]
fn a_failed_post_sync_drain_keeps_covered_commits_and_wakes_waiters() {
    if !in_full_round_child() {
        return;
    }
    for flag in [&fp::WAL_WRITE_FAIL, &fp::WAL_WRITE_PARTIAL] {
        full_round_with_a_late_commit(Some(flag));
    }
}

fn while_full_follower_waits(
    wal: &WALManager,
    work: impl FnOnce() + Send,
) -> [stoolap::Result<u64>; 2] {
    insert(wal, 10);
    insert(wal, 20);
    std::thread::scope(|scope| {
        let (leader_ready, leader_gate) = mpsc::channel();
        let (a_done, a_result) = mpsc::channel();
        scope.spawn(move || {
            fp::before_retired_wait(|| panic!("A did a sync instead of using the round's outcome"));
            leader_ready
                .send(round_gate(fp::before_full_wal_leader_flush))
                .unwrap();
            a_done.send(wal.write_commit_marker(10)).unwrap();
        });
        let (arrived, flush_a) = leader_gate.recv_timeout(ROUND_TIMEOUT).unwrap();
        arrived.recv_timeout(ROUND_TIMEOUT).unwrap();
        let (b_waiting, b_registered) = mpsc::channel();
        let (b_done, b_result) = mpsc::channel();
        scope.spawn(move || {
            fp::on_full_wal_wait(move || b_waiting.send(()).unwrap());
            fp::before_retired_wait(|| panic!("B did a sync instead of using the round's outcome"));
            b_done.send(wal.write_commit_marker(20)).unwrap();
        });
        b_registered.recv_timeout(ROUND_TIMEOUT).unwrap();
        let (done, outcome) = mpsc::channel();
        scope.spawn(move || {
            fp::on_full_wal_wait(|| {
                panic!("independent WAL operation must not wait for a Full round")
            });
            work();
            done.send(()).unwrap();
        });
        outcome.recv_timeout(ROUND_TIMEOUT).unwrap();
        assert!(matches!(
            a_result.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));
        assert!(matches!(
            b_result.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));
        flush_a.send(()).unwrap();
        [
            a_result.recv_timeout(ROUND_TIMEOUT).unwrap(),
            b_result.recv_timeout(ROUND_TIMEOUT).unwrap(),
        ]
    })
}

#[test]
fn full_rollback_bypasses_a_waiting_commit_round() {
    if !in_full_round_child() {
        return;
    }
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    fp::note_synced_files_under(Some(dir.path()));
    let wal = wal(dir.path(), SyncMode::Full);
    assert!(commit(&wal, 1));
    let log = fp::synced_files().into_keys().next().unwrap();
    insert(&wal, 30);
    let [a, b] = while_full_follower_waits(&wal, || {
        let lsn = wal.write_abort_marker(30).unwrap();
        let (record_lsn, end) = transaction_marker_end(&log, 30, WalFlags::ABORT_MARKER).unwrap();
        assert_eq!(record_lsn, lsn);
        assert!(
            end <= fp::synced_files()[&log],
            "the abort marker is durable on return"
        );
        check_synced_prefix(dir.path(), &[1, 10, 20]);
    });
    let (a, b) = (a.unwrap(), b.unwrap());
    check_short_prefix(dir.path(), &log, b, &[1, 10]);
    check_short_prefix(dir.path(), &log, a, &[1]);
}

#[test]
fn a_retired_file_sync_covers_a_waiting_full_round() {
    if !in_full_round_child() {
        return;
    }
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    fp::note_synced_files_under(Some(dir.path()));
    let wal = rotating_full_wal(dir.path());
    assert!(commit(&wal, 1));
    let retired = fp::synced_files().into_keys().next().unwrap();
    let [a, b] = while_full_follower_waits(&wal, || {
        assert!(wal.maybe_rotate().unwrap());
        assert_ne!(dir.path().join(wal.current_wal_file()), retired);
        check_synced_prefix(dir.path(), &[1, 10, 20]);
    });
    let (a, b) = (a.unwrap(), b.unwrap());
    assert_eq!(fp::synced_files()[&retired], marker_end(&retired, b));
    check_short_prefix(dir.path(), &retired, b, &[1, 10]);
    check_short_prefix(dir.path(), &retired, a, &[1]);
}

fn independent_wal_sync_covers_a_waiting_full_round(sync: fn(&WALManager) -> stoolap::Result<()>) {
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    fp::note_synced_files_under(Some(dir.path()));
    let wal = wal(dir.path(), SyncMode::Full);
    assert!(commit(&wal, 1));
    let log = fp::synced_files().into_keys().next().unwrap();
    let [a, b] = while_full_follower_waits(&wal, || {
        sync(&wal).unwrap();
        check_synced_prefix(dir.path(), &[1, 10, 20]);
    });
    let (a, b) = (a.unwrap(), b.unwrap());
    assert_eq!(fp::synced_files()[&log], marker_end(&log, b));
    check_short_prefix(dir.path(), &log, b, &[1, 10]);
    check_short_prefix(dir.path(), &log, a, &[1]);
}

#[test]
fn checkpoint_sync_bypasses_a_waiting_full_round() {
    if in_full_round_child() {
        independent_wal_sync_covers_a_waiting_full_round(WALManager::sync_for_checkpoint);
    }
}

#[test]
fn close_sync_bypasses_a_waiting_full_round() {
    if in_full_round_child() {
        independent_wal_sync_covers_a_waiting_full_round(WALManager::close);
    }
}

#[test]
fn a_full_round_sync_failure_reports_the_cut_outcome_to_every_waiter() {
    if !in_full_round_child() {
        return;
    }
    let _guard = fp::FailpointGuard::new();
    for cut_fails in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        fp::note_synced_files_under(Some(dir.path()));
        let wal = wal(dir.path(), SyncMode::Full);
        assert!(commit(&wal, 1));
        let [a, b] = while_full_follower_waits(&wal, || {
            fp::WAL_CUT_FAIL.store(cut_fails, Ordering::Release);
            fp::WAL_SYNC_FAIL.store(true, Ordering::Release);
        });
        fp::WAL_SYNC_FAIL.store(false, Ordering::Release);
        fp::WAL_CUT_FAIL.store(false, Ordering::Release);
        for result in [a, b] {
            let error = result.unwrap_err();
            assert_eq!(
                matches!(error, Error::WalOutcomeUnknown { .. }),
                cut_fails,
                "{error}"
            );
        }
        check_synced_prefix(dir.path(), &[1]);
        drop(wal);
        if !cut_fails {
            assert_eq!(replayed(dir.path()), [1]);
        }
    }
}

#[test]
fn an_exit_after_both_shared_commits_leaves_both_in_the_log() {
    const NAME: &str =
        "wal_acknowledged_commit_test::an_exit_after_both_shared_commits_leaves_both_in_the_log";
    const CHILD: &str = "STOOLAP_SHARED_COMMIT_EXIT_DIR";
    const RETURNED: i32 = 42;
    if let Some(dir) = std::env::var_os(CHILD) {
        let dir = std::path::PathBuf::from(dir);
        fp::note_synced_files_under(Some(&dir));
        let wal = wal(&dir, SyncMode::Full);
        assert!(commit(&wal, 1));
        let log = fp::synced_files().into_keys().next().unwrap();
        share_full_sync(&wal, &log, None);
        let length = std::fs::metadata(log).unwrap().len();
        std::fs::write(dir.with_extension("returned"), length.to_string()).unwrap();
        // Process exit bypasses close but does not discard the page cache.
        std::process::exit(RETURNED);
    }

    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let live = dir.path().join("live");
    let exit = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", NAME])
        .env(CHILD, &live)
        .status()
        .unwrap();
    assert_eq!(exit.code(), Some(RETURNED));
    let returned = std::fs::read_to_string(live.with_extension("returned")).unwrap();
    let log = std::fs::read_dir(&live)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| path.extension().is_some_and(|ext| ext == "log"))
        .unwrap();
    assert_eq!(std::fs::metadata(log).unwrap().len().to_string(), returned);
    assert_eq!(replayed(&live), [1, 10, 20]);
}

/// Full mode keeps its cut at the synced floor: the synced commit stays,
/// the one only written fails and does not replay
#[test]
fn a_full_commit_written_by_a_failed_flush_fails_and_does_not_replay() {
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let wal = Arc::new(wal(dir.path(), SyncMode::Full));
    assert!(commit(&wal, 1));
    insert(&wal, 10);
    let others = Arc::clone(&wal);
    let (sent, received) = mpsc::channel();
    fp::after_record_buffered(move || {
        fp::WAL_SYNC_FAIL.store(true, Ordering::SeqCst);
        let b = commit_on_thread(&others, 20);
        fp::WAL_SYNC_FAIL.store(false, Ordering::SeqCst);
        sent.send(b).unwrap();
    });
    let a = wal.write_commit_marker(10).is_ok();
    let b = received.recv_timeout(Duration::from_secs(10)).unwrap();
    assert!(!a && !b, "neither marker was synced (A {a}, B {b})");
    drop(wal);
    assert_eq!(replayed(dir.path()), [1]);
}

#[test]
fn a_failed_log_closes_with_an_error_and_stops() {
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let wal = normal_wal_with_two_commits(dir.path());
    fp::WAL_WRITE_FAIL.store(true, Ordering::SeqCst);
    assert!(!commit(&wal, 3));
    fp::WAL_WRITE_FAIL.store(false, Ordering::SeqCst);
    assert!(wal.close().is_err());
    assert!(
        matches!(wal.flush(), Err(Error::WalNotRunning)),
        "the log stopped"
    );
}

// --- Through the database --------------------------------------------------

fn dsn(dir: &tempfile::TempDir, options: &str) -> String {
    format!(
        "file://{}?checkpoint_interval=0&sync_interval_ms={LONG_INTERVAL_MS}{options}",
        dir.path().display()
    )
}

fn count(db: &Database) -> i64 {
    db.query_one("SELECT COUNT(*) FROM t", ()).unwrap()
}

fn columns(db: &Database) -> usize {
    db.query("SELECT * FROM t", ()).unwrap().columns().len()
}

fn two_rows(db: &Database) {
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1, 10)", ()).unwrap();
    db.execute("INSERT INTO t VALUES (2, 20)", ()).unwrap();
}

/// Two acknowledged rows, then `refused` with the log failing
fn refuse_after_two_rows(db: &Database, refused: &str) {
    two_rows(db);
    fp::WAL_WRITE_FAIL.store(true, Ordering::SeqCst);
    let refused = db.execute(refused, ());
    fp::WAL_WRITE_FAIL.store(false, Ordering::SeqCst);
    assert!(refused.is_err());
}

fn reopen(dsn: &str, db: Database) -> Database {
    let _ = db.close();
    drop(db);
    Database::open(dsn).unwrap()
}

#[test]
fn close_does_not_acknowledge_a_late_none_commit() {
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let dsn = dsn(
        &dir,
        "&sync_mode=none&checkpoint_on_close=off&wal_flush_trigger=65536",
    );
    let db = Database::open(&dsn).unwrap();
    two_rows(&db);
    let writer = db.clone();
    let commit = std::thread::scope(|scope| {
        let (gate, gates) = mpsc::channel();
        let (completed, result) = mpsc::channel();
        scope.spawn(move || {
            writer.execute("BEGIN", ()).unwrap();
            writer.execute("INSERT INTO t VALUES (3, 30)", ()).unwrap();
            gate.send(round_gate(fp::before_commit_marker)).unwrap();
            completed.send(writer.execute("COMMIT", ())).unwrap();
        });
        let (at_marker, append_marker) = gates.recv_timeout(ROUND_TIMEOUT).unwrap();
        at_marker.recv_timeout(ROUND_TIMEOUT).unwrap();

        let (report, reports) = mpsc::channel();
        fp::before_retired_wait(move || {
            append_marker.send(()).unwrap();
            report
                .send(result.recv_timeout(ROUND_TIMEOUT).unwrap())
                .unwrap();
        });
        db.close().unwrap();
        reports.recv_timeout(ROUND_TIMEOUT).unwrap()
    });

    let log = wal_file(dir.path());
    let bytes = std::fs::read(&log).unwrap();
    assert!(whole_records(&bytes));
    let insert = records(&bytes).into_iter().find_map(|(start, len, flags)| {
        let entry = WALEntry::decode(
            0,
            0,
            WalFlags::from_byte(flags),
            &bytes[start + 32..start + len],
        )
        .unwrap();
        (entry.operation == WALOperationType::Insert && entry.row_id == 3).then_some(entry)
    });
    let insert = insert.expect("the last drain wrote the late transaction's INSERT");
    assert!(transaction_marker_end(&log, insert.txn_id, WalFlags::COMMIT_MARKER).is_none());

    let reopened = Database::open(&dsn).unwrap();
    let ids: Vec<i64> = reopened
        .query("SELECT id FROM t ORDER BY id", ())
        .unwrap()
        .map(|row| row.unwrap().get(0).unwrap())
        .collect();
    assert_eq!(ids, [1, 2], "replay after COMMIT={commit:?}");
    assert!(
        matches!(commit, Err(Error::WalNotRunning)),
        "COMMIT={commit:?}, replay={ids:?}"
    );
}

#[test]
fn acknowledged_rows_survive_a_refused_statement_and_a_reopen() {
    let _guard = fp::FailpointGuard::new();
    for close_checkpoint in ["", "&checkpoint_on_close=off"] {
        for refused in [
            "INSERT INTO t VALUES (3, 30)",
            "ALTER TABLE t ADD COLUMN c INTEGER",
        ] {
            let dir = tempfile::tempdir().unwrap();
            let dsn = dsn(&dir, close_checkpoint);
            let db = Database::open(&dsn).unwrap();
            refuse_after_two_rows(&db, refused);
            let db = reopen(&dsn, db);
            let stage = format!("{refused} {close_checkpoint}");
            assert_eq!(count(&db), 2, "{stage}");
            assert_eq!(columns(&db), 2, "the refused ADD COLUMN stays out: {stage}");
        }
    }
}

/// A Normal DDL needs its sync. A failed sync, or a write that tore its
/// marker, fails the DDL, keeps the rows acknowledged before it, and
/// leaves no record an earlier DDL's marker id could commit at replay
#[test]
fn a_normal_ddl_that_fails_in_the_log_leaves_no_record_and_keeps_earlier_rows() {
    let _guard = fp::FailpointGuard::new();
    let mut seen = Vec::new();
    for (failure, flag) in [
        ("sync", &fp::WAL_SYNC_FAIL),
        ("partial write", &fp::WAL_WRITE_PARTIAL),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let dsn = dsn(&dir, "&checkpoint_on_close=off");
        let db = Database::open(&dsn).unwrap();
        two_rows(&db);
        flag.store(true, Ordering::SeqCst);
        let added = db.execute("ALTER TABLE t ADD COLUMN c INTEGER", ()).is_ok();
        flag.store(false, Ordering::SeqCst);
        let live = columns(&db);
        let db = reopen(&dsn, db);
        seen.push((failure, added, live, count(&db), columns(&db)));
    }
    assert_eq!(
        seen,
        [("sync", false, 2, 2, 2), ("partial write", false, 2, 2, 2)],
        "(failure, DDL succeeded, live columns, rows after reopen, columns after reopen)"
    );
}

/// Normal mode's interval sync is not a commit's requirement: its failure
/// keeps the written commit and stops the log
#[test]
fn a_normal_commit_whose_interval_sync_fails_stays_and_the_log_refuses_more() {
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let config = PersistenceConfig {
        sync_interval_ms: 0,
        ..PersistenceConfig::default()
    };
    let wal = WALManager::with_config(dir.path(), SyncMode::Normal, Some(&config)).unwrap();
    assert!(commit(&wal, 1));
    fp::WAL_SYNC_FAIL.store(true, Ordering::SeqCst);
    let second = commit(&wal, 2);
    fp::WAL_SYNC_FAIL.store(false, Ordering::SeqCst);
    assert!(second, "the written commit is acknowledged");
    let more = wal.append_entry(WALEntry::new(
        3,
        "t".to_string(),
        3,
        WALOperationType::Insert,
        vec![1],
    ));
    assert!(more.is_err(), "the failed log refuses further writes");
    drop(wal);
    assert_eq!(replayed(dir.path()), [1, 2]);
}

#[test]
fn a_failed_cut_reports_an_unknown_outcome() {
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let wal = normal_wal_with_two_commits(dir.path());
    insert(&wal, 3);
    fp::WAL_WRITE_PARTIAL.store(true, Ordering::SeqCst);
    fp::WAL_CUT_FAIL.store(true, Ordering::SeqCst);
    let marked = wal.write_commit_marker(3);
    fp::WAL_CUT_FAIL.store(false, Ordering::SeqCst);
    fp::WAL_WRITE_PARTIAL.store(false, Ordering::SeqCst);
    let error = marked.expect_err("the torn write fails").to_string();
    assert!(error.contains("unknown"), "{error}");
}

fn rotating_full_wal(dir: &std::path::Path) -> Arc<WALManager> {
    let config = PersistenceConfig {
        wal_max_size: 1,
        sync_interval_ms: LONG_INTERVAL_MS,
        ..PersistenceConfig::default()
    };
    Arc::new(WALManager::with_config(dir, SyncMode::Full, Some(&config)).unwrap())
}

#[test]
fn a_full_commit_whose_marker_the_retired_sync_covers_does_not_sync_again() {
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    fp::note_synced_files_under(Some(dir.path()));
    let wal = rotating_full_wal(dir.path());
    assert!(commit(&wal, 1));
    let retired = fp::synced_files().into_keys().next().unwrap();
    insert(&wal, 10);
    let rotating = Arc::clone(&wal);
    fp::after_record_buffered(move || {
        std::thread::spawn(move || {
            let (settling, took_retired) = mpsc::channel();
            fp::before_retired_settle(move || settling.send(()).unwrap());
            rotating.maybe_rotate().unwrap();
            took_retired.recv_timeout(Duration::from_secs(10)).unwrap();
        })
        .join()
        .unwrap();
    });
    fp::WAL_SYNC_FAIL.store(true, Ordering::SeqCst);
    let marker = wal.write_commit_marker(10);
    fp::WAL_SYNC_FAIL.store(false, Ordering::SeqCst);
    let marker = marker.expect("the retired sync made the marker durable");
    assert_eq!(fp::synced_files()[&retired], marker_end(&retired, marker));
    check_synced_prefix(dir.path(), &[1, 10]);
    check_short_prefix(dir.path(), &retired, marker, &[1]);
    assert!(commit(&wal, 20), "the new file still accepts commits");
    drop(wal);
    assert_eq!(replayed(dir.path()), [1, 10, 20]);
}

/// A's Full marker is drained into the old file by a rotation; a write
/// into the new file fails before the old file's sync starts
#[test]
fn a_full_marker_in_a_retired_file_is_cut_when_a_later_write_fails() {
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let wal = rotating_full_wal(dir.path());
    assert!(commit(&wal, 1));
    insert(&wal, 10);
    let others = Arc::clone(&wal);
    let (sent, received) = mpsc::channel();
    fp::after_record_buffered(move || {
        let writer = Arc::clone(&others);
        let rotating = Arc::clone(&others);
        let b = std::thread::spawn(move || {
            let (failed, outcome) = mpsc::channel();
            fp::after_wal_swap(move || {
                fp::WAL_WRITE_FAIL.store(true, Ordering::SeqCst);
                let b = commit_on_thread(&writer, 20);
                fp::WAL_WRITE_FAIL.store(false, Ordering::SeqCst);
                failed.send(b).unwrap();
            });
            let _ = rotating.maybe_rotate();
            outcome.recv().unwrap()
        })
        .join()
        .unwrap();
        sent.send(b).unwrap();
    });
    let a = wal.write_commit_marker(10).is_ok();
    let b = received.recv_timeout(Duration::from_secs(10)).unwrap();
    assert!(!a && !b, "neither marker was synced (A {a}, B {b})");
    drop(wal);
    assert_eq!(replayed(dir.path()), [1]);
}

/// The old file's sync is running when a write into the new file fails:
/// A's outcome waits for that sync, which succeeds
#[test]
fn a_running_settlement_decides_a_commit_waiting_on_a_failure() {
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let wal = rotating_full_wal(dir.path());
    assert!(commit(&wal, 1));
    insert(&wal, 10);
    let others = Arc::clone(&wal);
    let (sent, received) = mpsc::channel();
    fp::after_record_buffered(move || {
        let writer = Arc::clone(&others);
        let rotating = Arc::clone(&others);
        let b = std::thread::spawn(move || {
            let (b_sent, b_received) = mpsc::channel();
            fp::before_retired_settle(move || {
                let (said, heard) = mpsc::channel();
                let waits = said.clone();
                std::thread::spawn(move || {
                    fp::before_wal_failure_cleanup(move || {
                        let _ = waits.send("cleanup waits for the settlement");
                    });
                    fp::WAL_WRITE_FAIL.store(true, Ordering::SeqCst);
                    let b = commit(&writer, 20);
                    fp::WAL_WRITE_FAIL.store(false, Ordering::SeqCst);
                    let _ = said.send("B returned");
                    b_sent.send(b).unwrap();
                });
                heard
                    .recv_timeout(Duration::from_secs(10))
                    .expect("B failed its write");
            });
            let _ = rotating.maybe_rotate();
            b_received.recv_timeout(Duration::from_secs(10)).unwrap()
        })
        .join()
        .unwrap();
        sent.send(b).unwrap();
    });
    let a = wal.write_commit_marker(10).is_ok();
    let b = received.recv_timeout(Duration::from_secs(10)).unwrap();
    assert!(!b, "B's write failed");
    assert!(a, "the settlement made A's marker durable: A succeeds");
    drop(wal);
    assert_eq!(replayed(dir.path()), [1, 10]);
}

#[test]
fn a_checkpoint_whose_sync_fails_reports_it_and_keeps_the_recovery_boundary() {
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let dsn = dsn(&dir, "&checkpoint_on_close=off");
    let db = Database::open(&dsn).unwrap();
    two_rows(&db);
    let meta = dir.path().join("wal").join("checkpoint.meta");
    let boundary = std::fs::read(&meta).ok();
    fp::WAL_SYNC_FAIL.store(true, Ordering::SeqCst);
    let checkpointed = db.execute("PRAGMA CHECKPOINT", ());
    fp::WAL_SYNC_FAIL.store(false, Ordering::SeqCst);
    assert!(checkpointed.is_err(), "the failed sync is reported");
    assert_eq!(
        std::fs::read(&meta).ok(),
        boundary,
        "the boundary did not move"
    );
    let db = reopen(&dsn, db);
    assert_eq!(count(&db), 2);
}

#[test]
fn a_checkpoint_over_a_failed_log_reports_it() {
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&dsn(&dir, "")).unwrap();
    refuse_after_two_rows(&db, "INSERT INTO t VALUES (3, 30)");
    assert!(db.execute("PRAGMA CHECKPOINT", ()).is_err());
}

/// The old handle stays alive: the open succeeds only if the close
/// released the file lock and the registry
#[test]
fn a_close_after_a_failed_log_reports_it_and_releases_the_database() {
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let dsn = dsn(&dir, "");
    let db = Database::open(&dsn).unwrap();
    refuse_after_two_rows(&db, "INSERT INTO t VALUES (3, 30)");
    assert!(db.close().is_err(), "the failed log is reported at close");
    let again = Database::open(&dsn).expect("the database opens again in this process");
    assert_eq!(count(&again), 2);
    drop(db);
}

// --- Schema records, explicit syncs and sync_mode=none ------------------------

fn ddl_record(op: WALOperationType) -> WALEntry {
    WALEntry::new(
        stoolap::storage::mvcc::persistence::DDL_TXN_ID,
        "t".to_string(),
        0,
        op,
        vec![1, 2, 3],
    )
}

fn replayed_operations(dir: &std::path::Path) -> Vec<WALOperationType> {
    let reopened = WALManager::new(dir, SyncMode::Full).unwrap();
    let mut operations = Vec::new();
    reopened
        .replay_two_phase(0, |entry| {
            operations.push(entry.operation);
            Ok(())
        })
        .unwrap();
    operations
}

/// Every schema change commits under one marker id, so a record or a
/// marker of it written alone could commit a change that failed
#[test]
fn a_schema_record_or_marker_outside_a_unit_is_refused() {
    use stoolap::storage::mvcc::persistence::DDL_TXN_ID;
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let wal = wal(dir.path(), SyncMode::Normal);
    wal.append_unit(
        vec![
            ddl_record(WALOperationType::CreateTable),
            WALEntry::commit_marker(DDL_TXN_ID),
        ],
        false,
    )
    .unwrap();
    assert!(
        wal.write_commit_marker(DDL_TXN_ID).is_err(),
        "a schema marker alone is refused"
    );
    fp::WAL_SYNC_FAIL.store(true, Ordering::SeqCst);
    let alone = wal.append_entry(ddl_record(WALOperationType::AlterTable));
    fp::WAL_SYNC_FAIL.store(false, Ordering::SeqCst);
    assert!(alone.is_err(), "a schema record alone is refused");
    drop(wal);
    let operations = replayed_operations(dir.path());
    assert!(
        operations.contains(&WALOperationType::CreateTable)
            && !operations.contains(&WALOperationType::AlterTable),
        "{operations:?}"
    );
}

/// The commit exception never hides the failure of a sync the caller
/// asked for
#[test]
fn an_explicit_sync_that_fails_is_an_error_with_everything_synced() {
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let wal = wal(dir.path(), SyncMode::Full);
    assert!(commit(&wal, 1));
    fp::WAL_SYNC_FAIL.store(true, Ordering::SeqCst);
    let synced = wal.sync();
    fp::WAL_SYNC_FAIL.store(false, Ordering::SeqCst);
    assert!(synced.is_err());
}

#[test]
fn a_checkpoint_whose_wal_sync_fails_publishes_no_boundary() {
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let wal = wal(dir.path(), SyncMode::Full);
    assert!(commit(&wal, 1));
    fp::WAL_SYNC_FAIL.store(true, Ordering::SeqCst);
    let checkpointed = wal.create_checkpoint(vec![]);
    fp::WAL_SYNC_FAIL.store(false, Ordering::SeqCst);
    assert!(checkpointed.is_err());
    assert!(!dir.path().join("checkpoint.meta").exists());
}

/// sync_mode=none syncs no schema change; a checkpoint still syncs
#[test]
fn schema_changes_under_sync_mode_none_do_not_sync() {
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&dsn(&dir, "&sync_mode=none")).unwrap();
    fp::WAL_SYNC_FAIL.store(true, Ordering::SeqCst);
    let changed = [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER)",
        "ALTER TABLE t ADD COLUMN c INTEGER",
        "CREATE INDEX ia ON t(a)",
    ]
    .map(|sql| (sql, db.execute(sql, ()).is_ok()));
    fp::WAL_SYNC_FAIL.store(false, Ordering::SeqCst);
    assert!(changed.iter().all(|(_, ok)| *ok), "{changed:?}");
    db.execute("INSERT INTO t VALUES (1, 10, 100)", ()).unwrap();
    fp::WAL_SYNC_FAIL.store(true, Ordering::SeqCst);
    let checkpointed = db.execute("PRAGMA CHECKPOINT", ());
    fp::WAL_SYNC_FAIL.store(false, Ordering::SeqCst);
    assert!(
        checkpointed.is_err(),
        "the checkpoint's sync is not optional"
    );
}

/// Under sync_mode=none a schema change is buffered whole, and the buffer
/// is written, never synced, once it reaches the flush trigger
#[test]
fn schema_changes_under_sync_mode_none_are_written_at_the_flush_trigger() {
    use stoolap::storage::mvcc::persistence::DDL_TXN_ID;
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let config = PersistenceConfig {
        wal_flush_trigger: 64,
        sync_interval_ms: LONG_INTERVAL_MS,
        ..PersistenceConfig::default()
    };
    let wal = WALManager::with_config(dir.path(), SyncMode::None, Some(&config)).unwrap();
    fp::WAL_SYNC_FAIL.store(true, Ordering::SeqCst);
    let changed: Vec<bool> = (0..8)
        .map(|_| {
            wal.append_unit(
                vec![
                    ddl_record(WALOperationType::CreateTable),
                    WALEntry::commit_marker(DDL_TXN_ID),
                ],
                false,
            )
            .is_ok()
        })
        .collect();
    fp::WAL_SYNC_FAIL.store(false, Ordering::SeqCst);
    assert!(
        changed.iter().all(|ok| *ok),
        "no sync was attempted: {changed:?}"
    );
    assert!(
        wal.current_file_size() > 0,
        "the buffer past the trigger was written"
    );
}
