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

use parking_lot::Mutex;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64};

use super::mvcc::run_hook;

/// Fail WAL `write_to_file()` with an I/O error
pub static WAL_WRITE_FAIL: AtomicBool = AtomicBool::new(false);

thread_local! {
    static WAL_WRITE_FAIL_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Fail WAL writes on the calling thread alone until cleared.
pub fn fail_wal_writes_here(fail: bool) {
    WAL_WRITE_FAIL_HERE.set(fail);
}

pub(crate) fn wal_write_fails() -> bool {
    WAL_WRITE_FAIL_HERE.get() || WAL_WRITE_FAIL.load(std::sync::atomic::Ordering::Acquire)
}

/// Nanoseconds added to the wall clock the commit log reads: a negative
/// shift steps the clock back
pub static COMMIT_CLOCK_SHIFT: AtomicI64 = AtomicI64::new(0);

pub(crate) fn commit_clock_shift() -> i64 {
    COMMIT_CLOCK_SHIFT.load(std::sync::atomic::Ordering::Acquire)
}

/// Slots of the commit log a registry created from now on keeps; 0 keeps
/// the default
pub static COMMIT_LOG_CAPACITY: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

pub(crate) fn commit_log_capacity() -> Option<usize> {
    match COMMIT_LOG_CAPACITY.load(std::sync::atomic::Ordering::Acquire) {
        0 => None,
        slots => Some(slots),
    }
}

thread_local! {
    static COMMIT_LOG_READ_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next search of the commit log has
/// taken the ring's bounds and not yet read a slot
pub fn before_commit_log_slots_read(hook: impl FnOnce() + 'static) {
    COMMIT_LOG_READ_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn commit_log_slots_read() {
    let hook = COMMIT_LOG_READ_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Write the WAL buffer but its last 5 bytes, then fail the write
pub static WAL_WRITE_PARTIAL: AtomicBool = AtomicBool::new(false);

/// Fail the cut of a WAL file back to a length after a failure
pub static WAL_CUT_FAIL: AtomicBool = AtomicBool::new(false);

thread_local! {
    static PARTIAL_WAL_AND_FAILED_CUT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Fail both the WAL write partway through and its cleanup on this thread.
pub fn fail_partial_wal_and_cut_here(fail: bool) {
    PARTIAL_WAL_AND_FAILED_CUT.set(fail);
}

pub(crate) fn wal_write_is_partial() -> bool {
    PARTIAL_WAL_AND_FAILED_CUT.get() || WAL_WRITE_PARTIAL.load(std::sync::atomic::Ordering::Acquire)
}

pub(crate) fn wal_cut_fails() -> bool {
    PARTIAL_WAL_AND_FAILED_CUT.get() || WAL_CUT_FAIL.load(std::sync::atomic::Ordering::Acquire)
}

/// Fail WAL `sync_locked()` (fsync) with an I/O error
pub static WAL_SYNC_FAIL: AtomicBool = AtomicBool::new(false);

/// The directory whose databases alone fail their WAL syncs, so tests
/// beside the one failing them keep theirs
static WAL_SYNC_FAIL_UNDER: Mutex<Option<std::path::PathBuf>> = Mutex::new(None);

/// Fail the WAL syncs of the databases under `dir` from now on; None stops it
pub fn fail_wal_syncs_under(dir: Option<&std::path::Path>) {
    *WAL_SYNC_FAIL_UNDER.lock() = dir.map(std::path::Path::to_path_buf);
}

pub(crate) fn wal_sync_fails_at(wal: &std::path::Path) -> bool {
    WAL_SYNC_FAIL_UNDER
        .lock()
        .as_deref()
        .is_some_and(|dir| wal.starts_with(dir))
}

/// The directory whose synced files are noted, and the length of each its
/// last successful sync covered
static SYNCED_FILES: Mutex<Option<(PathBuf, BTreeMap<PathBuf, u64>)>> = Mutex::new(None);

/// Note each successful sync of a WAL file under `dir` from now on; None
/// stops it. Called before the database opens, it misses no sync
pub fn note_synced_files_under(dir: Option<&Path>) {
    *SYNCED_FILES.lock() = dir.map(|dir| (dir.to_path_buf(), BTreeMap::new()));
}

/// Each noted file with the length its last successful sync covered
pub fn synced_files() -> BTreeMap<PathBuf, u64> {
    let noted = SYNCED_FILES.lock();
    noted
        .as_ref()
        .map_or_else(BTreeMap::new, |(_, files)| files.clone())
}

/// The length a sync of `file` starting now covers
pub(crate) fn length_to_sync(file: Option<&File>) -> Option<u64> {
    Some(file?.metadata().ok()?.len())
}

/// The file at `path` is durable up to `length`
pub(crate) fn file_synced(path: PathBuf, length: Option<u64>) {
    if let (Some(length), Some((dir, files))) = (length, SYNCED_FILES.lock().as_mut())
        && path.starts_with(dir)
    {
        files.insert(path, length);
    }
}

/// Fail the search for the next WAL record past a damaged one with an I/O error
pub static WAL_SCAN_READ_FAIL: AtomicBool = AtomicBool::new(false);

/// Fail snapshot `append_row()` write with an I/O error
pub static SNAPSHOT_WRITE_FAIL: AtomicBool = AtomicBool::new(false);

/// Fail snapshot `finalize()` sync with an I/O error
pub static SNAPSHOT_SYNC_FAIL: AtomicBool = AtomicBool::new(false);

/// Fail checkpoint metadata write
pub static CHECKPOINT_WRITE_FAIL: AtomicBool = AtomicBool::new(false);

/// The sync of a WAL file retired by a file start fails.
pub static RETIRED_WAL_SYNC_FAIL: AtomicBool = AtomicBool::new(false);

thread_local! {
    static WAL_SYNC_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once before the next WAL sync request on this thread, outside its locks.
pub fn before_wal_sync(hook: impl FnOnce() + 'static) {
    WAL_SYNC_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn wal_sync_starting() {
    let hook = WAL_SYNC_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static FULL_WAL_LEADER_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static FULL_WAL_WAITER_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static FULL_WAL_SYNCED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread after it claims a Full round, before taking the file lock.
pub fn before_full_wal_leader_flush(hook: impl FnOnce() + 'static) {
    FULL_WAL_LEADER_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn full_wal_leader_flushing() {
    run_hook(&FULL_WAL_LEADER_HOOK);
}

/// Run once after this thread registers to wait for a Full round, outside the state lock.
pub fn on_full_wal_wait(hook: impl FnOnce() + 'static) {
    FULL_WAL_WAITER_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn full_wal_waiting() {
    run_hook(&FULL_WAL_WAITER_HOOK);
}

/// Run once after this thread syncs a Full round, before its write-only drain.
pub fn after_full_wal_sync(hook: impl FnOnce() + 'static) {
    FULL_WAL_SYNCED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn full_wal_synced() {
    run_hook(&FULL_WAL_SYNCED_HOOK);
}

thread_local! {
    static WAL_CLOSE_SYNCED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread after the final WAL sync in close succeeds.
pub fn after_wal_close_sync(hook: impl FnOnce() + 'static) {
    WAL_CLOSE_SYNCED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn wal_close_synced() {
    run_hook(&WAL_CLOSE_SYNCED_HOOK);
}

thread_local! {
    static WAL_SWAP_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next WAL file start has the new file
/// ready, before the swap takes the locks.
pub fn before_wal_swap(hook: impl FnOnce() + 'static) {
    WAL_SWAP_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn wal_swap_starting() {
    let hook = WAL_SWAP_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static MANIFESTS_PERSISTED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static CHECKPOINT_CUT_TAKEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static CHECKPOINT_MANAGERS_TAKEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static WAL_LISTING_FAILS_FOR: RefCell<Option<String>> = const { RefCell::new(None) };
    static CATALOG_COPIES_TAKEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static CATALOG_COPIES_WRITTEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static COLUMN_PINS_NEXT_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next checkpoint wrote the manifests,
/// before it truncates the log and compacts
pub fn after_checkpoint_manifests_persisted(hook: impl FnOnce() + 'static) {
    MANIFESTS_PERSISTED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn checkpoint_manifests_persisted() {
    let hook = MANIFESTS_PERSISTED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next checkpoint took the cut it will
/// publish, with the seal fence let go
pub fn after_checkpoint_cut_taken(hook: impl FnOnce() + 'static) {
    CHECKPOINT_CUT_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn checkpoint_cut_taken() {
    let hook = CHECKPOINT_CUT_TAKEN_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next checkpoint took the managers whose
/// manifests it persists, before it writes any of them
pub fn after_checkpoint_managers_taken(hook: impl FnOnce() + 'static) {
    CHECKPOINT_MANAGERS_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn checkpoint_managers_taken() {
    run_hook(&CHECKPOINT_MANAGERS_TAKEN_HOOK);
}

/// On this thread, the listing of the log files fails for each entry whose
/// name holds `part`, as a directory read that errs at it would; None ends it
pub fn fail_wal_listing_of(part: Option<&str>) {
    WAL_LISTING_FAILS_FOR.with(|slot| *slot.borrow_mut() = part.map(str::to_string));
}

pub(crate) fn wal_listing_fails_for(name: &str) -> bool {
    WAL_LISTING_FAILS_FOR
        .with(|slot| (slot.borrow().as_deref()).is_some_and(|part| name.contains(part)))
}

/// Run once on this thread when its next checkpoint took the catalog it
/// copies into the log, before it writes the copies
pub fn after_catalog_copies_taken(hook: impl FnOnce() + 'static) {
    CATALOG_COPIES_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn catalog_copies_taken() {
    run_hook(&CATALOG_COPIES_TAKEN_HOOK);
}

/// Run once on this thread when its next checkpoint wrote the catalog
/// copies and let the DDL guard go, before it takes the seal fence
pub fn after_catalog_copies_written(hook: impl FnOnce() + 'static) {
    CATALOG_COPIES_WRITTEN_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn catalog_copies_written() {
    run_hook(&CATALOG_COPIES_WRITTEN_HOOK);
}

/// Run once on this thread when its next open is about to pin column
/// names, before it takes the DDL guard
pub fn before_column_pins(hook: impl FnOnce() + 'static) {
    COLUMN_PINS_NEXT_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn column_pins_next() {
    let hook = COLUMN_PINS_NEXT_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static WAL_SWAPPED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

thread_local! {
    static FAILURE_CLEANUP_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next WAL failure cleanup has the file
/// lock and is about to take the retired file
pub fn before_wal_failure_cleanup(hook: impl FnOnce() + 'static) {
    FAILURE_CLEANUP_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn wal_failure_cleanup_starting() {
    let hook = FAILURE_CLEANUP_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static WAL_APPEND_LOCK_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next WAL append is about to take the
/// buffer lock
pub fn before_wal_append_lock(hook: impl FnOnce() + 'static) {
    WAL_APPEND_LOCK_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn wal_append_locking() {
    run_hook(&WAL_APPEND_LOCK_HOOK);
}

thread_local! {
    static RECORD_BUFFERED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next WAL record that flushes is in the
/// buffer and the buffer lock is released, before its own flush
pub fn after_record_buffered(hook: impl FnOnce() + 'static) {
    RECORD_BUFFERED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn record_buffered() {
    let hook = RECORD_BUFFERED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread right after its next WAL file swap releases the
/// locks, before the retired file is settled.
pub fn after_wal_swap(hook: impl FnOnce() + 'static) {
    WAL_SWAPPED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn wal_swapped() {
    let hook = WAL_SWAPPED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static RETIRED_SETTLING_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static RETIRED_AWAITED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next settlement of a retired WAL file
/// has taken the debt, before its syncs.
pub fn before_retired_settle(hook: impl FnOnce() + 'static) {
    RETIRED_SETTLING_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn retired_settling() {
    let hook = RETIRED_SETTLING_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next WAL sync, under the file lock
/// with its records drained, is about to wait for a retired file.
pub fn before_retired_wait(hook: impl FnOnce() + 'static) {
    RETIRED_AWAITED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn retired_awaited() {
    let hook = RETIRED_AWAITED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static WAL_DIRECTORY_SYNC_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when it next syncs the WAL directory.
pub fn on_wal_directory_sync(hook: impl FnOnce() + 'static) {
    WAL_DIRECTORY_SYNC_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn wal_directory_syncing() {
    let hook = WAL_DIRECTORY_SYNC_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

pub(super) fn reset() {
    use std::sync::atomic::Ordering::Release;
    COMMIT_CLOCK_SHIFT.store(0, Release);
    COMMIT_LOG_CAPACITY.store(0, Release);
    WAL_WRITE_FAIL.store(false, Release);
    fail_wal_writes_here(false);
    WAL_WRITE_PARTIAL.store(false, Release);
    WAL_CUT_FAIL.store(false, Release);
    fail_partial_wal_and_cut_here(false);
    WAL_SYNC_FAIL.store(false, Release);
    fail_wal_syncs_under(None);
    note_synced_files_under(None);
    WAL_SCAN_READ_FAIL.store(false, Release);
    SNAPSHOT_WRITE_FAIL.store(false, Release);
    SNAPSHOT_SYNC_FAIL.store(false, Release);
    CHECKPOINT_WRITE_FAIL.store(false, Release);
    RETIRED_WAL_SYNC_FAIL.store(false, Release);
    WAL_SYNC_HOOK.with(|slot| *slot.borrow_mut() = None);
    FULL_WAL_LEADER_HOOK.with(|slot| *slot.borrow_mut() = None);
    FULL_WAL_WAITER_HOOK.with(|slot| *slot.borrow_mut() = None);
    FULL_WAL_SYNCED_HOOK.with(|slot| *slot.borrow_mut() = None);
    WAL_CLOSE_SYNCED_HOOK.with(|slot| *slot.borrow_mut() = None);
    WAL_SWAP_HOOK.with(|slot| *slot.borrow_mut() = None);
    WAL_SWAPPED_HOOK.with(|slot| *slot.borrow_mut() = None);
    WAL_APPEND_LOCK_HOOK.with(|slot| *slot.borrow_mut() = None);
    RECORD_BUFFERED_HOOK.with(|slot| *slot.borrow_mut() = None);
    FAILURE_CLEANUP_HOOK.with(|slot| *slot.borrow_mut() = None);
    RETIRED_SETTLING_HOOK.with(|slot| *slot.borrow_mut() = None);
    RETIRED_AWAITED_HOOK.with(|slot| *slot.borrow_mut() = None);
    WAL_DIRECTORY_SYNC_HOOK.with(|slot| *slot.borrow_mut() = None);
    MANIFESTS_PERSISTED_HOOK.with(|slot| *slot.borrow_mut() = None);
    CHECKPOINT_CUT_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    CHECKPOINT_MANAGERS_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    WAL_LISTING_FAILS_FOR.with(|slot| *slot.borrow_mut() = None);
    CATALOG_COPIES_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    CATALOG_COPIES_WRITTEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    COLUMN_PINS_NEXT_HOOK.with(|slot| *slot.borrow_mut() = None);
    COMMIT_LOG_READ_HOOK.with(|slot| *slot.borrow_mut() = None);
}
