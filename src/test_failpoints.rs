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

//! Test failpoints for I/O errors and deterministic reader/writer rendezvous.
//! Flags and hooks are enabled by unit tests or the `test-failpoints` feature.
//! Normal builds without that feature compile out the failpoints and their calls.

use parking_lot::{Mutex, MutexGuard};
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicI64};

/// Fail WAL `write_to_file()` with an I/O error
pub static WAL_WRITE_FAIL: AtomicBool = AtomicBool::new(false);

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
    static AS_OF_HOT_READ_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

thread_local! {
    static READ_ONLY_AT_OPEN: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    static READ_ONLY_AT_OPEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// The next database this thread opens leaves `tables` read-only
pub fn read_only_at_next_open(tables: &[&str]) {
    READ_ONLY_AT_OPEN.with(|slot| {
        *slot.borrow_mut() = tables.iter().map(|table| table.to_lowercase()).collect();
    });
}

/// Run once on this thread when its next open reaches the point where
/// tables are left read-only, the log replayed and the open not yet done
pub fn before_read_only_at_next_open(hook: impl FnOnce() + 'static) {
    READ_ONLY_AT_OPEN_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn read_only_at_open() -> Vec<(String, String)> {
    let hook = READ_ONLY_AT_OPEN_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
    let tables = READ_ONLY_AT_OPEN.with(|slot| std::mem::take(&mut *slot.borrow_mut()));
    let reason = || "a failpoint left it so".to_string();
    tables.into_iter().map(|table| (table, reason())).collect()
}

/// Run once on this thread when its next read AS OF of a table with
/// volumes has read the hot rows and not yet the volumes
pub fn after_as_of_hot_read(hook: impl FnOnce() + 'static) {
    AS_OF_HOT_READ_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn as_of_hot_read() {
    let hook = AS_OF_HOT_READ_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static AS_OF_RESOLVING_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next AS OF value is about to resolve
/// to a point, after the statement it belongs to started
pub fn before_as_of_resolved(hook: impl FnOnce() + 'static) {
    AS_OF_RESOLVING_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn as_of_resolving() {
    let hook = AS_OF_RESOLVING_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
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

thread_local! {
    static GC_ROWS_CHOSEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next deleted-row cleanup has chosen
/// its rows and not yet taken the versions lock
pub fn after_gc_rows_chosen(hook: impl FnOnce() + 'static) {
    GC_ROWS_CHOSEN_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn gc_rows_chosen() {
    let hook = GC_ROWS_CHOSEN_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Write the WAL buffer but its last 5 bytes, then fail the write
pub static WAL_WRITE_PARTIAL: AtomicBool = AtomicBool::new(false);

/// Fail the cut of a WAL file back to a length after a failure
pub static WAL_CUT_FAIL: AtomicBool = AtomicBool::new(false);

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

/// Run every text by its own plan, none shared by its literals
pub static LITERAL_SHARING_OFF: AtomicBool = AtomicBool::new(false);

/// Fail the search for the next WAL record past a damaged one with an I/O error
pub static WAL_SCAN_READ_FAIL: AtomicBool = AtomicBool::new(false);

/// Fail snapshot `append_row()` write with an I/O error
pub static SNAPSHOT_WRITE_FAIL: AtomicBool = AtomicBool::new(false);

/// Fail snapshot `finalize()` sync with an I/O error
pub static SNAPSHOT_SYNC_FAIL: AtomicBool = AtomicBool::new(false);

/// The n-th file a backup snapshot renames into place fails to rename;
/// zero leaves the renames alone
pub static SNAPSHOT_RENAMES_BEFORE_FAIL: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Fail checkpoint metadata write
pub static CHECKPOINT_WRITE_FAIL: AtomicBool = AtomicBool::new(false);

/// The sync of a WAL file retired by a file start fails.
pub static RETIRED_WAL_SYNC_FAIL: AtomicBool = AtomicBool::new(false);

/// A table manifest's write fails.
pub static MANIFEST_WRITE_FAIL: AtomicBool = AtomicBool::new(false);

/// The copy of a snapshot's volume file into volumes/ fails, after its
/// table directory was made
pub static SNAPSHOT_VOLUME_COPY_FAIL: AtomicBool = AtomicBool::new(false);

/// The n-th volume a column type change reads fails to read; zero leaves
/// the reads alone
pub static RETYPE_READS_BEFORE_FAIL: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

pub(crate) fn retype_read_fails() -> bool {
    counted_down(&RETYPE_READS_BEFORE_FAIL)
}

thread_local! {
    static PIN_WRITES_BEFORE_FAIL: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static PIN_MANIFEST_FAILS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Makes the n-th volume this thread's pins of column names write fail to
/// write; zero leaves the writes alone
pub fn fail_pin_write(n: usize) {
    PIN_WRITES_BEFORE_FAIL.with(|slot| slot.set(n));
}

pub(crate) fn pin_write_fails() -> bool {
    PIN_WRITES_BEFORE_FAIL.with(|slot| match slot.get() {
        0 => false,
        left => {
            slot.set(left - 1);
            left == 1
        }
    })
}

/// Makes this thread's pins of column names fail where they would write
/// their manifest, the outputs written and the manager holding them
pub fn fail_pin_manifest(fails: bool) {
    PIN_MANIFEST_FAILS.with(|slot| slot.set(fails));
}

pub(crate) fn pin_manifest_fails() -> bool {
    PIN_MANIFEST_FAILS.with(|slot| slot.get())
}

pub(crate) fn snapshot_rename_fails() -> bool {
    counted_down(&SNAPSHOT_RENAMES_BEFORE_FAIL)
}

/// The n-th table a restore loads fails to load; zero leaves the loads alone
pub static RESTORE_LOADS_BEFORE_FAIL: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

pub(crate) fn restore_load_fails() -> bool {
    counted_down(&RESTORE_LOADS_BEFORE_FAIL)
}

/// Whether this call is the one `counter` counts down to, zero for none
// fetch_update is deprecated in 1.99; try_update is stable only from 1.95, above the 1.89 MSRV
#[allow(deprecated)]
fn counted_down(counter: &std::sync::atomic::AtomicUsize) -> bool {
    use std::sync::atomic::Ordering::AcqRel;
    let mut fails = false;
    let _ = counter.fetch_update(
        AcqRel,
        std::sync::atomic::Ordering::Acquire,
        |left| match left {
            0 => None,
            1 => {
                fails = true;
                Some(0)
            }
            n => Some(n - 1),
        },
    );
    fails
}

/// The next this many seal registrations find their preparation stale
pub static SEAL_REGISTRATION_STALE_ROUNDS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

// fetch_update is deprecated in 1.99; try_update is stable only from 1.95, above the 1.89 MSRV
#[allow(deprecated)]
pub(crate) fn seal_registration_forced_stale() -> bool {
    SEAL_REGISTRATION_STALE_ROUNDS
        .fetch_update(
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Acquire,
            |left| left.checked_sub(1),
        )
        .is_ok()
}

/// Serializes failpoint tests so that only one can run at a time.
/// Global AtomicBool flags are process-wide; concurrent tests would
/// interfere with each other without this lock.
static FAILPOINT_LOCK: Mutex<()> = Mutex::new(());

thread_local! {
    static VERSION_ROOT_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread immediately after its next version root is copied.
pub fn after_version_root(hook: impl FnOnce() + 'static) {
    VERSION_ROOT_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn version_root_captured() {
    let hook = VERSION_ROOT_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static TRIM_LOCK_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread after a history trim picks its rows, before it locks the versions.
pub fn before_trim_lock(hook: impl FnOnce() + 'static) {
    TRIM_LOCK_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn trim_lock_starting() {
    let hook = TRIM_LOCK_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static CASCADE_TARGETS_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread after an ON UPDATE or ON DELETE cascade reads its child rows, before it writes them.
pub fn after_cascade_targets_read(hook: impl FnOnce() + 'static) {
    CASCADE_TARGETS_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn cascade_targets_read() {
    let hook = CASCADE_TARGETS_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static TRANSACTION_BEGUN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next transaction has its begin sequence
/// in the registry, before the transaction is built.
pub fn after_transaction_begun(hook: impl FnOnce() + 'static) {
    TRANSACTION_BEGUN_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn transaction_begun() {
    let hook = TRANSACTION_BEGUN_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static STATEMENT_INDEXES_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when a statement's end next has read a table's
/// unique indexes, before it checks they are of the layout it read.
pub fn after_statement_indexes(hook: impl FnOnce() + 'static) {
    STATEMENT_INDEXES_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn statement_indexes_read() {
    let hook = STATEMENT_INDEXES_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static STATEMENT_VOLUMES_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when a statement's end next reads a table's
/// volumes for its unique keys, before it takes their snapshot.
pub fn before_statement_volumes(hook: impl FnOnce() + 'static) {
    STATEMENT_VOLUMES_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn statement_volumes_reading() {
    let hook = STATEMENT_VOLUMES_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static COMMIT_VISIBLE_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next commit has published its versions,
/// before it makes them visible.
pub fn before_commit_visible(hook: impl FnOnce() + 'static) {
    COMMIT_VISIBLE_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn commit_becoming_visible() {
    let hook = COMMIT_VISIBLE_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static WAL_SYNC_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread right before its next WAL fsync takes the file lock.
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
    static MAINTENANCE_SCHEMA_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once after seal or compaction captures a table schema on this thread.
pub fn after_maintenance_schema_taken(hook: impl FnOnce() + 'static) {
    MAINTENANCE_SCHEMA_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn maintenance_schema_taken() {
    let hook = MAINTENANCE_SCHEMA_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static SEAL_CUTOFF_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once after a seal on this thread read the oldest snapshot for its
/// cutoff, before it captures the version root.
pub fn after_seal_cutoff_read(hook: impl FnOnce() + 'static) {
    SEAL_CUTOFF_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn seal_cutoff_read() {
    let hook = SEAL_CUTOFF_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

type FlagHook = Box<dyn FnOnce(bool)>;

thread_local! {
    static COMPACTION_TOMBSTONES_HOOK: RefCell<Option<FlagHook>> = RefCell::new(None);
}

/// Run once after a compaction on this thread took the tombstones it
/// applies, with whether the DDL guard was held at that point.
pub fn after_compaction_tombstones_taken(hook: impl FnOnce(bool) + 'static) {
    COMPACTION_TOMBSTONES_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn compaction_tombstones_taken(ddl_held: bool) {
    let hook = COMPACTION_TOMBSTONES_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook(ddl_held);
    }
}

thread_local! {
    static UNSTORED_DEFAULT_ROWS: RefCell<Vec<i64>> = const { RefCell::new(Vec::new()) };
}

/// Makes a rewrite on this thread judge the TIMESTAMP DEFAULT that each of
/// `rows` reads as a time no table stores, until called again
pub fn treat_default_time_as_unstored(rows: &[i64]) {
    UNSTORED_DEFAULT_ROWS.with(|slot| *slot.borrow_mut() = rows.to_vec());
}

pub(crate) fn default_time_unstored(row_id: i64) -> bool {
    UNSTORED_DEFAULT_ROWS.with(|slot| slot.borrow().contains(&row_id))
}

type CountHook = Box<dyn FnOnce(usize)>;

thread_local! {
    static COMPACTION_DEDUP_HOOK: RefCell<Option<CountHook>> = RefCell::new(None);
}

/// Run once after a compaction on this thread decided which rows it keeps,
/// before it writes any output, with the number of tombstone pairs it took.
pub fn after_compaction_dedup(hook: impl FnOnce(usize) + 'static) {
    COMPACTION_DEDUP_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn compaction_deduped(applied_pairs: usize) {
    let hook = COMPACTION_DEDUP_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook(applied_pairs);
    }
}

thread_local! {
    static SIDE_FILES_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once after a seal or compaction on this thread built its side
/// files, before it takes the DDL guard to compare them with the catalog.
pub fn after_side_files_built(hook: impl FnOnce() + 'static) {
    SIDE_FILES_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn side_files_built() {
    let hook = SIDE_FILES_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static SEAL_VOLUMES_BUILT_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static COMPACTION_OUTPUTS_BUILT_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static COMPACTION_PLANNED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static COMPACTION_CANDIDATES_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static SEAL_CANDIDATES_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static SEAL_MANAGER_TAKEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static COMPACTION_PUBLISHED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static MANIFESTS_PERSISTED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static BETWEEN_COUNT_CAPTURES_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static SEGMENTS_CLEARING_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static TRUNCATE_COLD_CLEARED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static DESTRUCTION_WAIT_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static HOT_COLD_READS_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static COLD_VIEW_BEGUN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static COLD_VIEW_TAKEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static UNSEALED_READ_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static CLEAR_GENERATION_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static TRUNCATE_MARKED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static COUNT_CAPTURED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static KEY_DELETE_READ_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static MISREAD_DELETE_WRITER: std::cell::Cell<Option<i64>> = const { std::cell::Cell::new(None) };
    static GC_ROWS_REMOVED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static ARENA_META_CLEARED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static SAME_ROWS_HOLDING_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static COLUMN_CHANGE_WAITING_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static CHECKPOINT_CUT_TAKEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static CHECKPOINT_MANAGERS_TAKEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static INDEX_GET_IDS_TAKEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static INDEX_GET_MANAGER_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static INDEX_GET_NAME_CHECKED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static BLOOM_READ_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static EQUALITY_READER_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static INDEX_GET_MANAGER_TAKEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static KEY_READS_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static WAL_LISTING_FAILS_FOR: RefCell<Option<String>> = const { RefCell::new(None) };
    static CATALOG_COPIES_TAKEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static CATALOG_COPIES_WRITTEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static ADOPTION_MANIFEST_WRITTEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static ADOPTION_DIRECTORY_MOVED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static RETYPE_OUTPUTS_WRITTEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static RETYPE_MANIFEST_WRITTEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static PIN_MANIFEST_WRITTEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static PIN_MANIFEST_NEXT_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static COLUMN_PINS_NEXT_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static ROLLBACK_LEFT_REGISTRY_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static PIN_SOURCES_READ_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static ANALYZE_ROWS_COLLECTED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static SEAL_PASSED_CHANGING_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static COMMIT_COUNTED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

static STALE_PUBLICATIONS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Run once on this thread when its next seal built its volumes, before it
/// takes the DDL guard to publish them
pub fn after_seal_volumes_built(hook: impl FnOnce() + 'static) {
    SEAL_VOLUMES_BUILT_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn seal_volumes_built() {
    let hook = SEAL_VOLUMES_BUILT_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next compaction built its outputs,
/// before it takes the DDL guard to publish them
pub fn after_compaction_outputs_built(hook: impl FnOnce() + 'static) {
    COMPACTION_OUTPUTS_BUILT_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn compaction_outputs_built() {
    let hook = COMPACTION_OUTPUTS_BUILT_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next compaction settled its batch,
/// before it loads the members and reads the tombstones it applies
pub fn after_compaction_planned(hook: impl FnOnce() + 'static) {
    COMPACTION_PLANNED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn compaction_planned() {
    let hook = COMPACTION_PLANNED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next compaction chose the tables it
/// rewrites, before it takes the first one's manager and schema
pub fn after_compaction_candidates_chosen(hook: impl FnOnce() + 'static) {
    COMPACTION_CANDIDATES_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn compaction_candidates_chosen() {
    let hook = COMPACTION_CANDIDATES_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next seal chose the tables it seals,
/// before it takes the first one's manager and schema
pub fn after_seal_candidates_chosen(hook: impl FnOnce() + 'static) {
    SEAL_CANDIDATES_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn seal_candidates_chosen() {
    let hook = SEAL_CANDIDATES_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next seal took a table's manager,
/// before it reads the table's schema
pub fn after_seal_manager_taken(hook: impl FnOnce() + 'static) {
    SEAL_MANAGER_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn seal_manager_taken() {
    let hook = SEAL_MANAGER_TAKEN_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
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

/// Run once on this thread when its next compaction published its
/// outputs, before it removes the tombstones it applied
pub fn after_compaction_published(hook: impl FnOnce() + 'static) {
    COMPACTION_PUBLISHED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn compaction_published() {
    let hook = COMPACTION_PUBLISHED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next live row recount captured both
/// maps it counts, before it counts them
pub fn after_count_captured(hook: impl FnOnce() + 'static) {
    COUNT_CAPTURED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn count_captured() {
    let hook = COUNT_CAPTURED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next delete by a primary key is about
/// to read the version it deletes
pub fn before_key_delete_read(hook: impl FnOnce() + 'static) {
    KEY_DELETE_READ_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn key_delete_read() {
    let hook = KEY_DELETE_READ_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// The next filtered delete on this thread by an index or a scan takes hot
/// row `row_id` as read from a writer that is not its head's, once
pub fn misread_delete_writer(row_id: i64) {
    MISREAD_DELETE_WRITER.with(|slot| slot.set(Some(row_id)));
}

/// The writer a filtered delete read for hot row `row_id`: `writer`,
/// unless [`misread_delete_writer`] named the row
pub(crate) fn delete_writer_read(row_id: i64, writer: i64) -> i64 {
    match MISREAD_DELETE_WRITER.with(|slot| slot.get()) == Some(row_id) {
        true => {
            MISREAD_DELETE_WRITER.with(|slot| slot.set(None));
            -1
        }
        false => writer,
    }
}

thread_local! {
    static DELETE_ROWS_PASSED_HOOK: HookSlot = RefCell::new(None);
}

/// Run once on this thread when its next filtered delete by an index or a
/// scan found a hot row that passes its WHERE and has not written it yet
pub fn after_delete_rows_passed(hook: impl FnOnce() + 'static) {
    DELETE_ROWS_PASSED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn delete_rows_passed() {
    run_hook(&DELETE_ROWS_PASSED_HOOK);
}

/// Run once on this thread when its next segment set clearing emptied
/// everything and has not moved the generation yet
pub fn before_clear_generation_moves(hook: impl FnOnce() + 'static) {
    CLEAR_GENERATION_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn clear_before_generation() {
    let hook = CLEAR_GENERATION_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next hot-only read ran, before it
/// checks that no truncate moved under it
pub fn after_unsealed_read(hook: impl FnOnce() + 'static) {
    UNSEALED_READ_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn unsealed_read() {
    let hook = UNSEALED_READ_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next truncate marked rows as leaving,
/// before anything decides whether it may go ahead
pub fn after_truncate_marked(hook: impl FnOnce() + 'static) {
    TRUNCATE_MARKED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn truncate_marked() {
    let hook = TRUNCATE_MARKED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next read that takes the hot and the
/// sealed rows in two steps has taken the first of them
pub fn between_hot_and_cold_reads(hook: impl FnOnce() + 'static) {
    HOT_COLD_READS_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn hot_and_cold_reads_split() {
    let hook = HOT_COLD_READS_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next aggregate over the volumes has
/// taken their tombstones, before their list
pub fn after_cold_view_begun(hook: impl FnOnce() + 'static) {
    COLD_VIEW_BEGUN_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn cold_view_begun() {
    let hook = COLD_VIEW_BEGUN_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next aggregate over the volumes has
/// taken their list, before it reads them
pub fn after_cold_view_taken(hook: impl FnOnce() + 'static) {
    COLD_VIEW_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn cold_view_taken() {
    let hook = COLD_VIEW_TAKEN_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next read waits for a truncate that
/// is taking rows away
pub fn on_destruction_wait(hook: impl FnOnce() + 'static) {
    DESTRUCTION_WAIT_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn destruction_waited() {
    let hook = DESTRUCTION_WAIT_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next truncate cleared the volumes and
/// not yet the hot rows, with the hot store's claims still shut out
pub fn after_truncate_cold_cleared(hook: impl FnOnce() + 'static) {
    TRUNCATE_COLD_CLEARED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn truncate_cold_cleared() {
    let hook = TRUNCATE_COLD_CLEARED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static HELD_VOLUME_CLOCK: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Reads the clock a new volume id is taken from as `micros` on this
/// thread, or as it is with None
pub fn hold_volume_clock(micros: Option<u64>) {
    HELD_VOLUME_CLOCK.with(|held| held.set(micros));
}

pub(crate) fn held_volume_clock() -> Option<u64> {
    HELD_VOLUME_CLOCK.with(|held| held.get())
}

/// Forgets the volume ids this process handed out, as a restart does
pub fn forget_volume_ids() {
    crate::storage::volume::io::forget_volume_ids();
}

/// Run once on this thread when its next segment set clearing is halfway:
/// one of its segments and its tombstones is emptied, the other not yet
pub fn during_segments_clearing(hook: impl FnOnce() + 'static) {
    SEGMENTS_CLEARING_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn segments_clearing() {
    let hook = SEGMENTS_CLEARING_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next live row recount took the first of
/// the two maps it counts and not yet the second
pub fn between_count_captures(hook: impl FnOnce() + 'static) {
    BETWEEN_COUNT_CAPTURES_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn between_count_captures_reached() {
    let hook = BETWEEN_COUNT_CAPTURES_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next deleted-row cleanup let go of the
/// versions lock, before it runs index maintenance
pub fn after_gc_rows_removed(hook: impl FnOnce() + 'static) {
    GC_ROWS_REMOVED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn gc_rows_removed() {
    let hook = GC_ROWS_REMOVED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next arena slot identity clear let go
/// of the arena lock
pub fn after_arena_meta_cleared(hook: impl FnOnce() + 'static) {
    ARENA_META_CLEARED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn arena_meta_cleared() {
    let hook = ARENA_META_CLEARED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next UPDATE has read the hot rows it
/// leaves as they are and is about to check and claim them
pub fn before_same_rows_held(hook: impl FnOnce() + 'static) {
    SAME_ROWS_HOLDING_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn same_rows_holding() {
    let hook = SAME_ROWS_HOLDING_HOOK.with(|slot| slot.borrow_mut().take());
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

thread_local! {
    static CLOSE_BEGAN_HOOK: HookSlot = RefCell::new(None);
}

/// Run once on this thread when its next close has marked the engine
/// closed, before the close takes what it holds for the rest
pub fn after_close_began(hook: impl FnOnce() + 'static) {
    CLOSE_BEGAN_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn close_began() {
    run_hook(&CLOSE_BEGAN_HOOK);
}

/// Run once on this thread when its next index key read took the ids the
/// index holds for its key, before it reads their rows
pub fn after_index_get_ids_taken(hook: impl FnOnce() + 'static) {
    INDEX_GET_IDS_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn index_get_ids_taken() {
    run_hook(&INDEX_GET_IDS_TAKEN_HOOK);
}

/// Run once on this thread when its next index key read is about to take
/// its table's segment manager
pub fn before_index_get_manager_taken(hook: impl FnOnce() + 'static) {
    INDEX_GET_MANAGER_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn before_index_get_manager() {
    run_hook(&INDEX_GET_MANAGER_HOOK);
}

/// Run once on this thread when its next index key read took its table's
/// segment manager by name and is about to find its version store by it
pub fn after_index_get_manager_taken(hook: impl FnOnce() + 'static) {
    INDEX_GET_MANAGER_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn index_get_manager_taken() {
    run_hook(&INDEX_GET_MANAGER_TAKEN_HOOK);
}

/// Run once on this thread when its next index key read found its table's
/// store under its name and no rename across taking its manager
pub fn after_index_get_name_checked(hook: impl FnOnce() + 'static) {
    INDEX_GET_NAME_CHECKED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn index_get_name_checked() {
    run_hook(&INDEX_GET_NAME_CHECKED_HOOK);
}

thread_local! {
    static BLOOM_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The bloom filters this thread read from their volume files so far
pub fn bloom_filter_reads() -> usize {
    BLOOM_READS.with(std::cell::Cell::get)
}

/// Run once on this thread when it next read a bloom filter from its file
pub fn after_bloom_filter_read(hook: impl FnOnce() + 'static) {
    BLOOM_READ_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn bloom_filter_read() {
    BLOOM_READS.with(|n| n.set(n.get() + 1));
    run_hook(&BLOOM_READ_HOOK);
}

thread_local! {
    static THREAD_INDEX_READS:std::cell::Cell<[u64; 10]> = const { std::cell::Cell::new([0; 10]) };
}

/// What this thread added to `PRAGMA INDEX_READ_STATS` so far, by its
/// column names
pub fn thread_index_reads() -> std::collections::BTreeMap<&'static str, u64> {
    const NAMES: [&str; 10] = [
        "probes",
        "misses",
        "candidates",
        "rows",
        "windows",
        "refused",
        "ineligible",
        "cost_scans",
        "page_scans",
        "reloads",
    ];
    let counts = THREAD_INDEX_READS.with(std::cell::Cell::get);
    NAMES.into_iter().zip(counts).collect()
}

pub(crate) fn index_reads_counted(counts: [u64; 10]) {
    THREAD_INDEX_READS.with(|total| {
        let mut sum = total.get();
        for (at, by) in counts.into_iter().enumerate() {
            sum[at] += by;
        }
        total.set(sum);
    });
}

/// Plan the statements this thread plans from now on without a key read,
/// for a test of what the scan path does under a statement's view
pub fn plan_without_key_reads() {
    KEY_READS_OFF.with(|off| off.set(true));
}

pub(crate) fn key_reads_off() -> bool {
    KEY_READS_OFF.with(std::cell::Cell::get)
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

/// Run once on this thread when the next table from before ids it gives an
/// id has the id in its manifest, its directory still named after the table
pub fn after_adoption_manifest_written(hook: impl FnOnce() + 'static) {
    ADOPTION_MANIFEST_WRITTEN_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn adoption_manifest_written() {
    run_hook(&ADOPTION_MANIFEST_WRITTEN_HOOK);
}

/// Run once on this thread when the next table from before ids it gives an
/// id has its directory at the id's, before any record carries the id
pub fn after_adoption_directory_moved(hook: impl FnOnce() + 'static) {
    ADOPTION_DIRECTORY_MOVED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn adoption_directory_moved() {
    run_hook(&ADOPTION_DIRECTORY_MOVED_HOOK);
}

/// Run once on this thread when its next column type change wrote the
/// volumes it rewrote, before anything registers them
pub fn after_retype_outputs_written(hook: impl FnOnce() + 'static) {
    RETYPE_OUTPUTS_WRITTEN_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn retype_outputs_written() {
    let hook = RETYPE_OUTPUTS_WRITTEN_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next column type change wrote its
/// manifest, before the replaced volumes are retired
pub fn after_retype_manifest_written(hook: impl FnOnce() + 'static) {
    RETYPE_MANIFEST_WRITTEN_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn retype_manifest_written() {
    let hook = RETYPE_MANIFEST_WRITTEN_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next pin of a table's column names
/// wrote its manifest, before the replaced volumes are retired
pub fn after_pin_manifest_written(hook: impl FnOnce() + 'static) {
    PIN_MANIFEST_WRITTEN_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn pin_manifest_written() {
    let hook = PIN_MANIFEST_WRITTEN_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next pin of a table's column names is
/// about to write its manifest, the manager holding the outputs and the
/// DDL guard held
pub fn before_pin_manifest(hook: impl FnOnce() + 'static) {
    PIN_MANIFEST_NEXT_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn pin_manifest_next() {
    let hook = PIN_MANIFEST_NEXT_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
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

/// Run once on this thread when its next ROLLBACK has taken the
/// transaction out of the registry, before it undoes its table changes
pub fn after_rollback_left_registry(hook: impl FnOnce() + 'static) {
    ROLLBACK_LEFT_REGISTRY_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn rollback_left_registry() {
    let hook = ROLLBACK_LEFT_REGISTRY_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next pin of a table's column names has
/// read every source whole, before it writes the first output
pub fn after_pin_sources_read(hook: impl FnOnce() + 'static) {
    PIN_SOURCES_READ_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn pin_sources_read() {
    let hook = PIN_SOURCES_READ_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static TIMESTAMP_CHECK_READ_FAILS: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// Makes the next read of a volume's cells by this thread's check of
/// stored times at open fail
pub fn fail_next_timestamp_check_read() {
    TIMESTAMP_CHECK_READ_FAILS.with(|slot| slot.set(true));
}

pub(crate) fn timestamp_check_read_fails() -> bool {
    TIMESTAMP_CHECK_READ_FAILS.with(|slot| slot.replace(false))
}

/// Run once on this thread when its next ANALYZE collected a table's rows,
/// before it builds the zone maps
pub fn after_analyze_rows_collected(hook: impl FnOnce() + 'static) {
    ANALYZE_ROWS_COLLECTED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn analyze_rows_collected() {
    let hook = ANALYZE_ROWS_COLLECTED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next column change closed the table and
/// starts waiting for the publications counted before
pub fn on_column_change_waiting(hook: impl FnOnce() + 'static) {
    COLUMN_CHANGE_WAITING_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn column_change_waiting() {
    let hook = COLUMN_CHANGE_WAITING_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next seal passes a table by because a
/// column change is in progress on it
pub fn on_seal_passed_changing_table(hook: impl FnOnce() + 'static) {
    SEAL_PASSED_CHANGING_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn seal_passed_changing_table() {
    let hook = SEAL_PASSED_CHANGING_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next commit counted itself in the
/// tables it publishes into, before it applies any table's versions
pub fn after_commit_counted(hook: impl FnOnce() + 'static) {
    COMMIT_COUNTED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn commit_counted() {
    let hook = COMMIT_COUNTED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Seal, compaction and side file outputs discarded at their publication
/// because a column change moved the schema since they were prepared
pub fn stale_publications() -> usize {
    STALE_PUBLICATIONS.load(std::sync::atomic::Ordering::SeqCst)
}

pub(crate) fn stale_publication_discarded() {
    STALE_PUBLICATIONS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
}

thread_local! {
    static KEY_ORDER_MERGES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static ROW_ORDERS_BUILT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static COUNT_IDS_WALKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static COUNT_BOUNDS_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static WHERE_PUSHDOWNS_CONVERTED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static HOT_INDEX_IDS_READ: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static HOT_INDEX_ROWS_READ: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static COLD_UPDATE_ROWS_WALKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static COLD_DELETE_ROWS_WALKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static WRITE_HOT_ID_GATHERS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static COLUMNS_DECODED_WHOLE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static LOCAL_ROWS_ADDED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static DICTIONARY_SEARCHES_HERE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static WRITE_GROUPS_NARROWED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static WRITE_GROUP_CANDIDATES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static WRITE_GROUP_VISIBILITY_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static DICTIONARIES_BUILT_HERE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static DICTIONARY_TEXTS_VISITED_HERE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Raw dictionary entries read by searches on this thread
pub fn dictionary_texts_visited_here() -> usize {
    DICTIONARY_TEXTS_VISITED_HERE.with(std::cell::Cell::get)
}

pub(crate) fn dictionary_text_visited() {
    DICTIONARY_TEXTS_VISITED_HERE.with(|c| c.set(c.get() + 1));
}

/// Dictionaries this thread built from a volume file's text
pub fn dictionaries_built_here() -> usize {
    DICTIONARIES_BUILT_HERE.with(std::cell::Cell::get)
}

pub(crate) fn dictionary_built() {
    DICTIONARIES_BUILT_HERE.with(|c| c.set(c.get() + 1));
}

/// Dictionary lookups the filters built on this thread made
pub fn dictionary_searches_here() -> usize {
    DICTIONARY_SEARCHES_HERE.with(std::cell::Cell::get)
}

/// Row groups of a plain range an UPDATE's or a DELETE's sealed walk on
/// this thread narrowed through the dictionaries
pub fn write_groups_narrowed() -> usize {
    WRITE_GROUPS_NARROWED.with(std::cell::Cell::get)
}

/// Positions the dictionaries named in the row groups those walks narrowed
pub fn write_group_candidates() -> usize {
    WRITE_GROUP_CANDIDATES.with(std::cell::Cell::get)
}

pub(crate) fn write_group_narrowed(candidates: usize) {
    WRITE_GROUPS_NARROWED.with(|c| c.set(c.get() + 1));
    WRITE_GROUP_CANDIDATES.with(|c| c.set(c.get() + candidates));
}

/// Rows checked on this thread for visibility before decoding a write's filter blocks
pub fn write_group_visibility_probes() -> usize {
    WRITE_GROUP_VISIBILITY_PROBES.with(std::cell::Cell::get)
}

pub(crate) fn write_group_visibility_probed() {
    WRITE_GROUP_VISIBILITY_PROBES.with(|c| c.set(c.get() + 1));
}

/// The transaction's own rows indexed reads on this thread added to what
/// the committed indexes gave
pub fn local_rows_added() -> usize {
    LOCAL_ROWS_ADDED.with(std::cell::Cell::get)
}

pub(crate) fn local_rows_add(n: usize) {
    LOCAL_ROWS_ADDED.with(|c| c.set(c.get() + n));
}

/// Prepared WHEREs whose scan filter was converted from the AST on this thread
pub fn where_pushdowns_converted() -> usize {
    WHERE_PUSHDOWNS_CONVERTED.with(std::cell::Cell::get)
}

pub(crate) fn where_pushdown_converted() {
    WHERE_PUSHDOWNS_CONVERTED.with(|c| c.set(c.get() + 1));
}

/// Row ids the hot store's single-column index lookups returned on this thread
pub fn hot_index_ids_read() -> usize {
    HOT_INDEX_IDS_READ.with(std::cell::Cell::get)
}

pub(crate) fn hot_index_ids_add(n: usize) {
    HOT_INDEX_IDS_READ.with(|c| c.set(c.get() + n));
}

/// Ids of a hot index read whose rows a scan of it read on this thread
pub fn hot_index_rows_read() -> usize {
    HOT_INDEX_ROWS_READ.with(std::cell::Cell::get)
}

pub(crate) fn hot_index_rows_add(n: usize) {
    HOT_INDEX_ROWS_READ.with(|c| c.set(c.get() + n));
}

/// Cold rows an UPDATE's filter walk read on this thread
pub fn cold_update_rows_walked() -> usize {
    COLD_UPDATE_ROWS_WALKED.with(std::cell::Cell::get)
}

pub(crate) fn cold_update_row_walked() {
    COLD_UPDATE_ROWS_WALKED.with(|c| c.set(c.get() + 1));
}

/// Cold rows a DELETE's filter walk asked on this thread
pub fn cold_delete_rows_walked() -> usize {
    COLD_DELETE_ROWS_WALKED.with(std::cell::Cell::get)
}

pub(crate) fn cold_delete_row_walked() {
    COLD_DELETE_ROWS_WALKED.with(|c| c.set(c.get() + 1));
}

/// Times an UPDATE's or a DELETE's sealed walk gathered every hot row id
/// on this thread
pub fn write_hot_id_gathers() -> usize {
    WRITE_HOT_ID_GATHERS.with(std::cell::Cell::get)
}

pub(crate) fn hot_ids_gathered_for_write() {
    WRITE_HOT_ID_GATHERS.with(|c| c.set(c.get() + 1));
}

/// Volume columns decoded whole on this thread
pub fn columns_decoded_whole() -> usize {
    COLUMNS_DECODED_WHOLE.with(std::cell::Cell::get)
}

pub(crate) fn column_decoded_whole() {
    COLUMNS_DECODED_WHOLE.with(|c| c.set(c.get() + 1));
}

/// Segment bounds compared on this thread to find a segment's id range
pub fn count_bounds_probes() -> usize {
    COUNT_BOUNDS_PROBES.with(std::cell::Cell::get)
}

pub(crate) fn count_bounds_probe() {
    COUNT_BOUNDS_PROBES.with(|c| c.set(c.get() + 1));
}

/// Cold row ids walked on this thread to recount a table's live rows
pub fn count_ids_walked() -> usize {
    COUNT_IDS_WALKED.with(std::cell::Cell::get)
}

pub(crate) fn count_ids_walk(n: usize) {
    COUNT_IDS_WALKED.with(|c| c.set(c.get() + n));
}

/// Permutations built on this thread for volumes whose ids do not ascend
pub fn row_orders_built() -> usize {
    ROW_ORDERS_BUILT.with(std::cell::Cell::get)
}

pub(crate) fn row_order_built() {
    ROW_ORDERS_BUILT.with(|n| n.set(n.get() + 1));
}

/// Compactions on this thread whose inputs merged in the clustering key's
/// order, without the sort
pub fn key_order_merges() -> usize {
    KEY_ORDER_MERGES.with(std::cell::Cell::get)
}

pub(crate) fn key_order_merged() {
    KEY_ORDER_MERGES.with(|n| n.set(n.get() + 1));
}

thread_local! {
    static MANIFEST_CAPTURED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next manifest persist has captured the
/// manifest and tombstones, before it writes them.
pub fn after_manifest_captured(hook: impl FnOnce() + 'static) {
    MANIFEST_CAPTURED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn manifest_captured() {
    let hook = MANIFEST_CAPTURED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static SIDE_FILES_COMPARED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once after a seal or compaction on this thread compared its side
/// files' identities with the catalog under the DDL guard, before it
/// publishes: DDL run from the hook on another thread waits for the guard.
pub fn after_side_files_compared(hook: impl FnOnce() + 'static) {
    SIDE_FILES_COMPARED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn side_files_compared() {
    let hook = SIDE_FILES_COMPARED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static BACKFILL_VOLUME_LOADED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread after a backfill loaded a volume and before it
/// builds the side file, so a test can take the volume away first.
pub fn after_backfill_volume_loaded(hook: impl FnOnce() + 'static) {
    BACKFILL_VOLUME_LOADED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn backfill_volume_loaded() {
    let hook = BACKFILL_VOLUME_LOADED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static SIDE_BACKFILLED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread after a backfill built a volume's side file and
/// before it is published, so a test can change the index, compact the
/// volume, or abandon the process there.
pub fn after_side_backfilled(hook: impl FnOnce() + 'static) {
    SIDE_BACKFILLED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn side_backfilled() {
    let hook = SIDE_BACKFILLED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static COLD_VOLUMES_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread immediately after its next cold volume list is
/// taken, so a test can compact or retire a segment inside that reader's own
/// window.
pub fn after_cold_volumes_taken(hook: impl FnOnce() + 'static) {
    COLD_VOLUMES_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn cold_volumes_taken() {
    let hook = COLD_VOLUMES_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static HOT_ROWS_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next unordered LIMIT read has taken its
/// hot rows and not yet its cold volume list, so a test can seal inside that
/// window.
pub fn after_hot_rows_taken(hook: impl FnOnce() + 'static) {
    HOT_ROWS_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn hot_rows_taken() {
    let hook = HOT_ROWS_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static MERGED_READ_BEGAN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next read that merges the hot rows of
/// a sealed table with its volumes is about to read the hot rows, so a
/// test can hold a seal inside the window that follows
pub fn after_merged_read_began(hook: impl FnOnce() + 'static) {
    MERGED_READ_BEGAN_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn merged_read_began() {
    let hook = MERGED_READ_BEGAN_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static MERGED_READ_COLLECTED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next merged read has taken its hot rows
/// and its cold view and not yet returned them
pub fn after_merged_read_collected(hook: impl FnOnce() + 'static) {
    MERGED_READ_COLLECTED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn merged_read_collected() {
    let hook = MERGED_READ_COLLECTED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static SEAL_ROWS_REMOVED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next seal, under the table's fence, has
/// removed the hot rows it sealed and not yet tombstoned the ones it skipped
pub fn in_seal_after_rows_removed(hook: impl FnOnce() + 'static) {
    SEAL_ROWS_REMOVED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn seal_rows_removed() {
    let hook = SEAL_ROWS_REMOVED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static SEAL_INDEXES_CLEANED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next seal, under the table's fence, has
/// cleaned the hot indexes and not yet cleared the tombstones of the rows
/// it sealed
pub fn in_seal_after_indexes_cleaned(hook: impl FnOnce() + 'static) {
    SEAL_INDEXES_CLEANED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn seal_indexes_cleaned() {
    let hook = SEAL_INDEXES_CLEANED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static JOIN_PROBE_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next join probe has passed the checks
/// that admit it to the hot index, before the index is read: the window a
/// seal, a commit or a truncate must not slip into unnoticed
pub fn after_join_probe_admitted(hook: impl FnOnce() + 'static) {
    JOIN_PROBE_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn join_probe_admitted() {
    let hook = JOIN_PROBE_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Process-wide: indexes filled from the sealed rows' volumes
static INDEXES_FILLED_FROM_COLD: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Indexes filled from the sealed rows' volumes, so far
pub fn indexes_filled_from_cold() -> usize {
    INDEXES_FILLED_FROM_COLD.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn index_filled_from_cold() {
    INDEXES_FILLED_FROM_COLD.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

thread_local! {
    static IN_SUBQUERY_RUNS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static QUANTIFIED_MEMBER_COMPARISONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static AGGREGATE_PATHS_TAKEN: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    static JOIN_PATHS_TAKEN: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    static ORDER_LIMIT_PATHS_TAKEN: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    static DISTINCT_PATHS_TAKEN: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    static KEY_READ_PATHS_TAKEN: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    static SCAN_PATHS_TAKEN: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    static ONE_SHOT_COMPILES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static ONE_SHOT_LITERAL_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static NEAREST_INDEX_ANSWERS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static PROGRAM_COMPILES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

static RECORDING_PROGRAMS: AtomicBool = AtomicBool::new(false);
static PROGRAMS_RAN: Mutex<Vec<(String, usize)>> = Mutex::new(Vec::new());

/// Every program the expression VM ran while `run` ran, on any thread, as
/// its listing with how many times the VM was entered for it (a boolean
/// entry that falls back counts twice), in the order first run
pub fn programs_ran(run: impl FnOnce()) -> Vec<(String, usize)> {
    PROGRAMS_RAN.lock().clear();
    RECORDING_PROGRAMS.store(true, std::sync::atomic::Ordering::SeqCst);
    run();
    RECORDING_PROGRAMS.store(false, std::sync::atomic::Ordering::SeqCst);
    std::mem::take(&mut *PROGRAMS_RAN.lock())
}

pub(crate) fn program_ran(program: &crate::expr::program::Program) {
    if !RECORDING_PROGRAMS.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let listing = program.disassemble();
    let mut ran = PROGRAMS_RAN.lock();
    match ran.iter_mut().find(|(seen, _)| *seen == listing) {
        Some((_, times)) => *times += 1,
        None => ran.push((listing, 1)),
    }
}

/// Expressions this thread compiled into programs, so far
pub fn program_compiles() -> usize {
    PROGRAM_COMPILES.with(std::cell::Cell::get)
}

pub(crate) fn program_compiled() {
    PROGRAM_COMPILES.with(|n| n.set(n.get() + 1));
}

/// Programs compiled for a one-shot evaluation on this thread, so far
pub fn one_shot_compiles() -> usize {
    ONE_SHOT_COMPILES.with(std::cell::Cell::get)
}

pub(crate) fn one_shot_compiled() {
    ONE_SHOT_COMPILES.with(|n| n.set(n.get() + 1));
}

/// Literals a one-shot evaluation read on this thread, so far
pub fn one_shot_literal_reads() -> usize {
    ONE_SHOT_LITERAL_READS.with(std::cell::Cell::get)
}

pub(crate) fn one_shot_literal_read() {
    ONE_SHOT_LITERAL_READS.with(|n| n.set(n.get() + 1));
}

/// Nearest-vector reads an HNSW index answered on this thread, so far
pub fn nearest_index_answers() -> usize {
    NEAREST_INDEX_ANSWERS.with(std::cell::Cell::get)
}

pub(crate) fn nearest_index_answered() {
    NEAREST_INDEX_ANSWERS.with(|n| n.set(n.get() + 1));
}

/// The name of every path that builds an aggregate result
pub fn aggregate_paths() -> Vec<&'static str> {
    crate::executor::AggregatePath::ALL
        .iter()
        .map(|path| path.name())
        .collect()
}

/// The aggregate paths that answered on this thread since the last reset
pub fn aggregate_paths_taken() -> Vec<&'static str> {
    let taken = AGGREGATE_PATHS_TAKEN.with(std::cell::Cell::get);
    crate::executor::AggregatePath::ALL
        .iter()
        .filter(|path| taken & (1 << **path as u32) != 0)
        .map(|path| path.name())
        .collect()
}

pub fn reset_aggregate_paths() {
    AGGREGATE_PATHS_TAKEN.with(|taken| taken.set(0));
}

/// The name of every operator that produces a join's rows
pub fn join_paths() -> Vec<&'static str> {
    crate::executor::join_executor::JoinPath::ALL
        .iter()
        .map(|path| path.name())
        .collect()
}

/// The join paths that ran on this thread since the last reset
pub fn join_paths_taken() -> Vec<&'static str> {
    let taken = JOIN_PATHS_TAKEN.with(std::cell::Cell::get);
    crate::executor::join_executor::JoinPath::ALL
        .iter()
        .filter(|path| taken & (1 << **path as u32) != 0)
        .map(|path| path.name())
        .collect()
}

pub fn reset_join_paths() {
    JOIN_PATHS_TAKEN.with(|taken| taken.set(0));
}

pub(crate) fn join_path_taken(index: usize) {
    JOIN_PATHS_TAKEN.with(|taken| taken.set(taken.get() | 1 << index));
}

/// The name of every path that chooses the rows an ORDER BY LIMIT keeps
pub fn order_limit_paths() -> Vec<&'static str> {
    crate::executor::result::OrderLimitPath::ALL
        .iter()
        .map(|path| path.name())
        .collect()
}

/// The ORDER BY LIMIT paths that chose rows on this thread since the last reset
pub fn order_limit_paths_taken() -> Vec<&'static str> {
    let taken = ORDER_LIMIT_PATHS_TAKEN.with(std::cell::Cell::get);
    crate::executor::result::OrderLimitPath::ALL
        .iter()
        .filter(|path| taken & (1 << **path as u32) != 0)
        .map(|path| path.name())
        .collect()
}

pub fn reset_order_limit_paths() {
    ORDER_LIMIT_PATHS_TAKEN.with(|taken| taken.set(0));
}

pub(crate) fn order_limit_path_taken(index: usize) {
    ORDER_LIMIT_PATHS_TAKEN.with(|taken| taken.set(taken.get() | 1 << index));
}

/// The name of every path that answers a DISTINCT
pub fn distinct_paths() -> Vec<&'static str> {
    crate::executor::result::DistinctPath::ALL
        .iter()
        .map(|path| path.name())
        .collect()
}

/// The DISTINCT paths that answered on this thread since the last reset
pub fn distinct_paths_taken() -> Vec<&'static str> {
    let taken = DISTINCT_PATHS_TAKEN.with(std::cell::Cell::get);
    crate::executor::result::DistinctPath::ALL
        .iter()
        .filter(|path| taken & (1 << **path as u32) != 0)
        .map(|path| path.name())
        .collect()
}

pub fn reset_distinct_paths() {
    DISTINCT_PATHS_TAKEN.with(|taken| taken.set(0));
}

pub(crate) fn distinct_path_taken(index: usize) {
    DISTINCT_PATHS_TAKEN.with(|taken| taken.set(taken.get() | 1 << index));
}

/// The name of every path that reads rows by the keys or row ids named
pub fn key_read_paths() -> Vec<&'static str> {
    crate::executor::prepared_select::KeyReadPath::ALL
        .iter()
        .map(|path| path.name())
        .collect()
}

/// The key read paths that read rows on this thread since the last reset
pub fn key_read_paths_taken() -> Vec<&'static str> {
    let taken = KEY_READ_PATHS_TAKEN.with(std::cell::Cell::get);
    crate::executor::prepared_select::KeyReadPath::ALL
        .iter()
        .filter(|path| taken & (1 << **path as u32) != 0)
        .map(|path| path.name())
        .collect()
}

pub fn reset_key_read_paths() {
    KEY_READ_PATHS_TAKEN.with(|taken| taken.set(0));
}

pub(crate) fn key_read_path_taken(index: usize) {
    KEY_READ_PATHS_TAKEN.with(|taken| taken.set(taken.get() | 1 << index));
}

/// The name of every read a statement's scan takes of its table
pub fn scan_paths() -> Vec<&'static str> {
    crate::storage::scan_path::ScanPath::ALL
        .iter()
        .map(|path| path.name())
        .collect()
}

/// The scan paths that read rows on this thread since the last reset
pub fn scan_paths_taken() -> Vec<&'static str> {
    let taken = SCAN_PATHS_TAKEN.with(std::cell::Cell::get);
    crate::storage::scan_path::ScanPath::ALL
        .iter()
        .filter(|path| taken & (1 << **path as u32) != 0)
        .map(|path| path.name())
        .collect()
}

pub fn reset_scan_paths() {
    SCAN_PATHS_TAKEN.with(|taken| taken.set(0));
}

pub(crate) fn scan_path_taken(index: usize) {
    SCAN_PATHS_TAKEN.with(|taken| taken.set(taken.get() | 1 << index));
}

pub(crate) fn aggregate_path_taken(index: usize) {
    AGGREGATE_PATHS_TAKEN.with(|taken| taken.set(taken.get() | 1 << index));
}

/// Members an ANY or ALL compared one by one on this thread, so far
pub fn quantified_member_comparisons() -> usize {
    QUANTIFIED_MEMBER_COMPARISONS.with(std::cell::Cell::get)
}

pub(crate) fn quantified_member_compared() {
    QUANTIFIED_MEMBER_COMPARISONS.with(|n| n.set(n.get() + 1));
}

/// IN subqueries this thread ran to take their members, so far
pub fn in_subquery_runs() -> usize {
    IN_SUBQUERY_RUNS.with(std::cell::Cell::get)
}

pub(crate) fn in_subquery_ran() {
    IN_SUBQUERY_RUNS.with(|n| n.set(n.get() + 1));
}

/// Process-wide: IN members read by a table's candidates, and by a scan
static IN_MEMBER_READS: [std::sync::atomic::AtomicUsize; 2] = [
    std::sync::atomic::AtomicUsize::new(0),
    std::sync::atomic::AtomicUsize::new(0),
];

/// IN member reads by candidates and by a scan of the members, so far
pub fn in_member_reads() -> (usize, usize) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        IN_MEMBER_READS[0].load(Relaxed),
        IN_MEMBER_READS[1].load(Relaxed),
    )
}

pub(crate) fn in_members_read(by_scan: bool) {
    IN_MEMBER_READS[by_scan as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

thread_local! {
    /// The joins whose inner rows an index over their key pairs named, and
    /// the ids it named, on this thread
    static TUPLE_MEMBER_READS: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

/// The joins whose inner rows an index over their key pairs named, and the
/// ids it named, on this thread so far
pub fn tuple_member_reads() -> (usize, usize) {
    TUPLE_MEMBER_READS.with(std::cell::Cell::get)
}

pub(crate) fn tuple_members_read(ids: usize) {
    TUPLE_MEMBER_READS.with(|n| n.set((n.get().0 + 1, n.get().1 + ids)));
}

thread_local! {
    /// The batch releases of row claims on this thread, each one a take of
    /// the claim map's write lock
    static CLAIM_BATCH_RELEASES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// The rows those batch releases named
    static CLAIM_BATCH_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The batch releases of row claims on this thread so far
pub fn claim_batch_releases() -> usize {
    CLAIM_BATCH_RELEASES.with(std::cell::Cell::get)
}

/// The rows the batch releases of row claims on this thread named so far
pub fn claim_batch_rows() -> usize {
    CLAIM_BATCH_ROWS.with(std::cell::Cell::get)
}

pub(crate) fn claim_batch_released(rows: usize) {
    CLAIM_BATCH_RELEASES.with(|n| n.set(n.get() + 1));
    CLAIM_BATCH_ROWS.with(|n| n.set(n.get() + rows));
}

/// Process-wide: IN members asked of a table's candidates
static IN_MEMBER_PROBES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// IN members asked of a table's candidates, so far
pub fn in_member_probes() -> usize {
    IN_MEMBER_PROBES.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn in_members_probed() {
    IN_MEMBER_PROBES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

thread_local! {
    static EQUALITY_KEY_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next multi-key equality probe has
/// taken one key's ids and not yet the next key's
pub fn after_equality_key_probed(hook: impl FnOnce() + 'static) {
    EQUALITY_KEY_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn equality_key_probed() {
    let hook = EQUALITY_KEY_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static ROW_IDS_CLASSIFIED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next fetch of rows by id on a table
/// holding volumes has decided which ids are hot and has not yet read them:
/// the window a seal must not slip into unnoticed
pub fn after_row_ids_classified(hook: impl FnOnce() + 'static) {
    ROW_IDS_CLASSIFIED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn row_ids_classified() {
    let hook = ROW_IDS_CLASSIFIED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static SEGMENT_ROW_HOT_CHECKED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next lookup of a sealed row by id has
/// found no hot version deciding the row and has not yet read the volumes
pub fn after_segment_row_hot_checked(hook: impl FnOnce() + 'static) {
    SEGMENT_ROW_HOT_CHECKED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn segment_row_hot_checked() {
    run_hook(&SEGMENT_ROW_HOT_CHECKED_HOOK);
}

thread_local! {
    static COLD_ROW_FETCHED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next fetch of sealed rows by id has
/// looked up one id and has more to look up
pub fn after_cold_row_fetched(hook: impl FnOnce() + 'static) {
    COLD_ROW_FETCHED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn cold_row_fetched() {
    run_hook(&COLD_ROW_FETCHED_HOOK);
}

thread_local! {
    static DELETE_ROWS_SCANNED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next DELETE that scans its rows first
/// has them and has not yet deleted them: the window another transaction's
/// commit slips into
pub fn after_delete_rows_scanned(hook: impl FnOnce() + 'static) {
    DELETE_ROWS_SCANNED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn delete_rows_scanned() {
    let hook = DELETE_ROWS_SCANNED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static RENAME_MOVED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next table rename has moved the
/// directory, before the table takes its new name: the window in which the
/// old name and the new directory disagree. A table with an id moves no
/// directory: it runs once the rename is made, before its record
pub fn in_rename_after_the_move(hook: impl FnOnce() + 'static) {
    RENAME_MOVED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn rename_directory_moved() {
    let hook = RENAME_MOVED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static RENAME_MOVING_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next table rename has renamed the
/// schemas and is about to move the directory, which may fail and undo them
pub fn in_rename_before_the_move(hook: impl FnOnce() + 'static) {
    RENAME_MOVING_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn rename_directory_moving() {
    let hook = RENAME_MOVING_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static VOLUME_PATH_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once after resolving a volume path, before acquiring its file owner.
pub fn after_volume_file_path(hook: impl FnOnce() + 'static) {
    VOLUME_PATH_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn volume_file_path_resolved() {
    let hook = VOLUME_PATH_HOOK.with(|slot| slot.borrow_mut().take());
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

thread_local! {
    static UNIQUE_FOUND_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static COMMIT_CAPTURE_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static VIOLATED_INDEX_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static KEY_HELD_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static STRIPES_LOCKING_HOOK: RefCell<Option<FlagHook>> = RefCell::new(None);
}

/// Run once on this thread when its next unique check has looked a value
/// up in a unique index and has not yet read the transaction's own rows
pub fn after_unique_index_found(hook: impl FnOnce() + 'static) {
    UNIQUE_FOUND_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn unique_index_found() {
    let hook = UNIQUE_FOUND_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next ON CONFLICT has taken the index a
/// violation names and has not yet read the table's index generation
pub fn after_violated_index_taken(hook: impl FnOnce() + 'static) {
    VIOLATED_INDEX_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn violated_index_taken() {
    let hook = VIOLATED_INDEX_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next judgment of a key a unique check
/// met has taken the key's stripe and has not yet read the row or index
pub fn after_key_publication_held(hook: impl FnOnce() + 'static) {
    KEY_HELD_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn key_publication_held() {
    let hook = KEY_HELD_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next commit is about to take its key
/// stripes, told whether another holds one of them
pub fn before_key_stripes_locked(hook: impl FnOnce(bool) + 'static) {
    STRIPES_LOCKING_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn key_stripes_locking(held: bool) {
    let hook = STRIPES_LOCKING_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook(held);
    }
}

/// Run once on this thread when its next table commit holds the
/// transaction's local store and has not yet taken the index set
pub fn before_commit_index_capture(hook: impl FnOnce() + 'static) {
    COMMIT_CAPTURE_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn commit_index_capture_next() {
    let hook = COMMIT_CAPTURE_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static READ_PATHS: RefCell<Vec<&'static str>> = const { RefCell::new(Vec::new()) };
}

/// Notes on this thread that the read entry `path` ran
pub(crate) fn note_read(path: &'static str) {
    READ_PATHS.with(|paths| {
        let mut paths = paths.borrow_mut();
        if !paths.contains(&path) {
            paths.push(path);
        }
    });
}

/// The read entries this thread ran since the last call, in first-run order
pub fn take_read_paths() -> Vec<&'static str> {
    READ_PATHS.with(|paths| std::mem::take(&mut *paths.borrow_mut()))
}

thread_local! {
    static SCAN_ACCESSES: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

/// Notes on this thread the access a statement's scan read by, as EXPLAIN
/// names its index reads, `Seq` for every row
pub(crate) fn scan_access_taken(access: &crate::storage::traits::ScanAccess<'_>) {
    let taken = match access {
        crate::storage::traits::ScanAccess::Seq => "Seq".to_string(),
        crate::storage::traits::ScanAccess::Index(plan) => plan.explain().join("; "),
    };
    SCAN_ACCESSES.with(|accesses| accesses.borrow_mut().push(taken));
}

/// The accesses this thread's scans read by since the last call, in order
pub fn take_scan_accesses() -> Vec<String> {
    SCAN_ACCESSES.with(|accesses| std::mem::take(&mut *accesses.borrow_mut()))
}

thread_local! {
    static FK_CHILD_PROBE_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static FK_PARENT_HOLD_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static INDEX_VISITED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static ADD_COLUMN_PUBLISHED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static SNAPSHOT_SCHEMA_WRITTEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static SNAPSHOT_CUTOFF_TAKEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static SNAPSHOT_COUNTERS_READ_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static JOIN_INDEX_CHOSEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static JOIN_NEXT_CHUNK_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static ALTER_DDL_GUARD_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static INDEX_BOUND_HOT_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static CACHE_STAMP_PUBLISH_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static STATUS_RUN_CHECKED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static COMMIT_SEQ_TAKEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static PROGRAM_STATEMENT_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static SEMANTIC_CACHE_CLEARED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static STATEMENT_GATE_BLOCKED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next semantic cache clear has emptied
/// the cache and released its lock
pub fn after_semantic_cache_cleared(hook: impl FnOnce() + 'static) {
    SEMANTIC_CACHE_CLEARED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn semantic_cache_cleared() {
    run_hook(&SEMANTIC_CACHE_CLEARED_HOOK);
}

/// Run once on this thread when its next statement finds the statement gate
/// held against it and is about to wait for it
pub fn on_statement_gate_blocked(hook: impl FnOnce() + 'static) {
    STATEMENT_GATE_BLOCKED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn statement_gate_blocked() {
    run_hook(&STATEMENT_GATE_BLOCKED_HOOK);
}

/// Run once on this thread when its next swap of an open status slot has
/// checked the segment's run and not yet swapped
pub fn after_status_run_checked(hook: impl FnOnce() + 'static) {
    STATUS_RUN_CHECKED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn status_run_checked() {
    run_hook(&STATUS_RUN_CHECKED_HOOK);
}

/// Run once on this thread when its next two-phase commit has taken its
/// commit sequence and not yet marked the transaction committing
pub fn after_commit_seq_taken(hook: impl FnOnce() + 'static) {
    COMMIT_SEQ_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn commit_seq_taken() {
    run_hook(&COMMIT_SEQ_TAKEN_HOOK);
}

/// Run once on this thread when a statement of its next multi-statement
/// program has finished and the next has not started
pub fn after_program_statement(hook: impl FnOnce() + 'static) {
    PROGRAM_STATEMENT_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn program_statement_done() {
    run_hook(&PROGRAM_STATEMENT_HOOK);
}

/// Process-wide: scalar, IN and semi-join results served from their caches
static SUBQUERY_CACHE_HITS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Subquery results served from the scalar, IN and semi-join caches, so far
pub fn subquery_cache_hits() -> usize {
    SUBQUERY_CACHE_HITS.load(std::sync::atomic::Ordering::Relaxed)
}

thread_local! {
    static SUBQUERY_CACHE_HITS_HERE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The same count for this thread alone, which a test running beside
/// others in one process reads
pub fn subquery_cache_hits_here() -> usize {
    SUBQUERY_CACHE_HITS_HERE.with(std::cell::Cell::get)
}

pub(crate) fn subquery_cache_hit() {
    SUBQUERY_CACHE_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    SUBQUERY_CACHE_HITS_HERE.with(|hits| hits.set(hits.get() + 1));
}

/// Run once on this thread when its next semantic or subquery cache stamp
/// has read the publish epochs and has not yet checked the schema epoch again
pub fn after_cache_stamp_publish_read(hook: impl FnOnce() + 'static) {
    CACHE_STAMP_PUBLISH_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn cache_stamp_publish_read() {
    run_hook(&CACHE_STAMP_PUBLISH_HOOK);
}

/// Run once on this thread when its next index MIN or MAX over hot and
/// sealed rows has read the hot bound and is about to read the volumes
pub fn after_index_bound_hot(hook: impl FnOnce() + 'static) {
    INDEX_BOUND_HOT_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn index_bound_hot_read() {
    run_hook(&INDEX_BOUND_HOT_HOOK);
}

/// Run once on this thread when its next ALTER TABLE is about to take the
/// DDL guard
pub fn before_alter_ddl_guard(hook: impl FnOnce() + 'static) {
    ALTER_DDL_GUARD_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn alter_ddl_guard_next() {
    run_hook(&ALTER_DDL_GUARD_HOOK);
}

thread_local! {
    static INSERTERS_CLOSED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static INSERTER_WAITING_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next lowering of an id counter has
/// closed the table to new inserters, before it reads the rows
pub fn on_inserters_closed(hook: impl FnOnce() + 'static) {
    INSERTERS_CLOSED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn inserters_closed() {
    run_hook(&INSERTERS_CLOSED_HOOK);
}

/// Run once on this thread when its next insert finds the table closed by a
/// lowering of its id counter, before it waits for it
pub fn on_inserter_waiting(hook: impl FnOnce() + 'static) {
    INSERTER_WAITING_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn inserter_waiting() {
    run_hook(&INSERTER_WAITING_HOOK);
}

thread_local! {
    static LIVE_ROWS_READ_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next lowering of an id counter has read
/// the newest hot rows, before it asks whether their deletions ended
pub fn on_live_rows_read(hook: impl FnOnce() + 'static) {
    LIVE_ROWS_READ_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn live_rows_read() {
    run_hook(&LIVE_ROWS_READ_HOOK);
}

thread_local! {
    static AUTO_INCREMENT_LOGGING_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next ALTER TABLE ... AUTO_INCREMENT has
/// chosen the counter and is about to log it
pub fn before_auto_increment_logged(hook: impl FnOnce() + 'static) {
    AUTO_INCREMENT_LOGGING_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn auto_increment_logging() {
    run_hook(&AUTO_INCREMENT_LOGGING_HOOK);
}

thread_local! {
    static PREPARED_SCALAR_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static PREPARED_PLAN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static PREPARED_EXISTS_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next prepared EXISTS block is about to
/// read its table, by its probe or to build its keyed set
pub fn before_prepared_exists(hook: impl FnOnce() + 'static) {
    PREPARED_EXISTS_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

/// Run once on this thread when its next prepared statement has taken its
/// plan and has not yet opened the tables its subqueries read
pub fn after_prepared_plan_taken(hook: impl FnOnce() + 'static) {
    PREPARED_PLAN_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn prepared_plan_taken() {
    run_hook(&PREPARED_PLAN_HOOK);
}

/// Process-wide: statements prepared for the prepared family
static PREPARED_SELECTS_BUILT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Process-wide: scalar subqueries run by a prepared statement
static PREPARED_SCALAR_RUNS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Process-wide: projections run by a prepared statement
static PREPARED_PROJECTION_RUNS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Statements prepared for the prepared family, so far
pub fn prepared_selects_built() -> usize {
    PREPARED_SELECTS_BUILT.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn prepared_select_built() {
    PREPARED_SELECTS_BUILT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

thread_local! {
    static PREPARED_SLOTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The value slots, parameters included, of the blocks this thread
/// prepared last, which every run's buffers hold
pub fn prepared_slot_count() -> usize {
    PREPARED_SLOTS.with(std::cell::Cell::get)
}

pub(crate) fn prepared_slots(count: usize) {
    PREPARED_SLOTS.with(|slots| slots.set(count));
}

thread_local! {
    static PREPARED_BLOCKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The blocks this thread prepared last, which every run opens and sets up
pub fn prepared_block_count() -> usize {
    PREPARED_BLOCKS.with(std::cell::Cell::get)
}

pub(crate) fn prepared_blocks(count: usize) {
    PREPARED_BLOCKS.with(|blocks| blocks.set(count));
}

thread_local! {
    static BLOCKS_BOUND: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The blocks this thread has bound so far, those a look at a bound form
/// prepares and drops again included
pub fn blocks_bound() -> usize {
    BLOCKS_BOUND.with(std::cell::Cell::get)
}

pub(crate) fn block_bound() {
    BLOCKS_BOUND.with(|bound| bound.set(bound.get() + 1));
}

/// Process-wide: prepared statements that read their rows in ORDER BY
/// order through an index or a top-k scan
static PREPARED_ORDERED_READS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Prepared statements that read their rows in order, so far
pub fn prepared_ordered_reads() -> usize {
    PREPARED_ORDERED_READS.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn prepared_ordered_read() {
    PREPARED_ORDERED_READS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Scalar subqueries run by a prepared statement, so far
pub fn prepared_scalar_runs() -> usize {
    PREPARED_SCALAR_RUNS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Run once on this thread when its next prepared scalar subquery is
/// about to read its table
pub fn before_prepared_scalar(hook: impl FnOnce() + 'static) {
    PREPARED_SCALAR_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn prepared_scalar_next() {
    PREPARED_SCALAR_RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    run_hook(&PREPARED_SCALAR_HOOK);
}

/// Process-wide: rows a parallel filter's worker copies evaluated
static WORKER_ROWS_FILTERED: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Rows a parallel filter's worker copies evaluated, so far
pub fn worker_rows_filtered() -> usize {
    WORKER_ROWS_FILTERED.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn worker_row_filtered() {
    WORKER_ROWS_FILTERED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Process-wide: prepared EXISTS blocks probed, keyed sets built, keyed
/// set lookups, and statements whose rows a keyed set's keys named
static PREPARED_EXISTS: [std::sync::atomic::AtomicUsize; 4] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; 4];

/// Prepared EXISTS probes, keyed sets built and keyed set lookups, so far
pub fn prepared_exists_counts() -> (usize, usize, usize) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        PREPARED_EXISTS[0].load(Relaxed),
        PREPARED_EXISTS[1].load(Relaxed),
        PREPARED_EXISTS[2].load(Relaxed),
    )
}

/// Prepared statements whose rows a keyed set's keys named, so far
pub fn prepared_rows_narrowed() -> usize {
    PREPARED_EXISTS[3].load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn prepared_rows_narrowed_by_keys(left_out: bool) {
    prepared_strategy_ran(if left_out {
        PreparedStrategy::NarrowedOut
    } else {
        PreparedStrategy::NarrowedByKeys
    });
    PREPARED_EXISTS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn prepared_exists_probed() {
    prepared_strategy_ran(PreparedStrategy::Probe);
    PREPARED_EXISTS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    run_hook(&PREPARED_EXISTS_HOOK);
}

pub(crate) fn prepared_exists_set_built() {
    PREPARED_EXISTS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    run_hook(&PREPARED_EXISTS_HOOK);
}

static ACTIVE_IDS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Lists of visible row ids in key order, some left out, that gathered
/// and sorted every active row id first, so far
pub fn active_ids_gatherings() -> usize {
    ACTIVE_IDS.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn active_ids_gathered() {
    ACTIVE_IDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

thread_local! {
    static LEFT_OUT_IDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Row id sets a NOT EXISTS or NOT IN read by the primary key collected
/// from its block's answer on this thread
pub fn left_out_ids_collections() -> usize {
    LEFT_OUT_IDS.with(std::cell::Cell::get)
}

pub(crate) fn left_out_ids_collected() {
    LEFT_OUT_IDS.with(|c| c.set(c.get() + 1));
}

pub(crate) fn prepared_exists_looked_up() {
    PREPARED_EXISTS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Every way a prepared EXISTS, IN, ANY or ALL block answers. The
/// equivalence test fails for a variant no case of it reaches
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreparedStrategy {
    /// A scan of the block per call
    Probe,
    /// An uncorrelated EXISTS answered once per run
    Once,
    /// A correlated EXISTS's candidates grouped by key
    KeyedSet,
    /// An uncorrelated value block's members, read once per run
    MemberSet,
    /// A correlated IN block's members grouped by key
    KeyedMembers,
    /// The statement's rows read by an EXISTS or IN block's keys
    NarrowedByKeys,
    /// The statement's rows read by its primary keys a set leaves out
    NarrowedOut,
    /// A block that aggregates, its candidates fed to their groups per call
    Grouped,
    /// A correlated block that aggregates, its groups read by key once
    KeyedGroups,
    /// An uncorrelated block that aggregates, run once as a statement
    Statement,
    /// An uncorrelated block's members the statement's scan tests
    ScanTakesMembers,
    /// An uncorrelated block's members read before the rows of a source
    /// that is no table, its conjunct tested over them
    RowsTakeMembers,
    /// A block whose derived table reads an enclosing scope, run per call
    /// as a statement of its own
    BlockStatement,
}

impl PreparedStrategy {
    pub const ALL: [PreparedStrategy; 13] = [
        PreparedStrategy::Probe,
        PreparedStrategy::Once,
        PreparedStrategy::KeyedSet,
        PreparedStrategy::MemberSet,
        PreparedStrategy::KeyedMembers,
        PreparedStrategy::NarrowedByKeys,
        PreparedStrategy::NarrowedOut,
        PreparedStrategy::Grouped,
        PreparedStrategy::KeyedGroups,
        PreparedStrategy::Statement,
        PreparedStrategy::ScanTakesMembers,
        PreparedStrategy::RowsTakeMembers,
        PreparedStrategy::BlockStatement,
    ];
}

/// Process-wide: how often each prepared strategy answered
static PREPARED_STRATEGY_RUNS: [std::sync::atomic::AtomicUsize; 13] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; 13];

/// How often `strategy` answered, so far
pub fn prepared_strategy_runs(strategy: PreparedStrategy) -> usize {
    PREPARED_STRATEGY_RUNS[strategy as usize].load(std::sync::atomic::Ordering::Relaxed)
}

thread_local! {
    static PREPARED_STRATEGY_RUNS_HERE: [std::cell::Cell<usize>; 13] =
        const { [const { std::cell::Cell::new(0) }; 13] };
}

/// How often `strategy` answered on this thread, so far: a statement's
/// blocks answer on the thread running it, which no other test counts on
pub fn prepared_strategy_runs_here(strategy: PreparedStrategy) -> usize {
    PREPARED_STRATEGY_RUNS_HERE.with(|runs| runs[strategy as usize].get())
}

pub(crate) fn prepared_strategy_ran(strategy: PreparedStrategy) {
    PREPARED_STRATEGY_RUNS[strategy as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    PREPARED_STRATEGY_RUNS_HERE.with(|runs| {
        let run = &runs[strategy as usize];
        run.set(run.get() + 1);
    });
}

/// Every place a literal of a text is read as a hidden parameter of the
/// plan its texts share. The equivalence test fails for a variant no case
/// of it reaches
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SharedLiteral {
    /// A comparison of a column with the literal
    Comparison,
    /// A bound of a BETWEEN on a column
    Range,
    /// A member of an IN list on a column
    List,
}

impl SharedLiteral {
    pub const ALL: [SharedLiteral; 3] = [
        SharedLiteral::Comparison,
        SharedLiteral::Range,
        SharedLiteral::List,
    ];
}

/// Process-wide: how many literals each place shared
static SHARED_LITERALS: [std::sync::atomic::AtomicUsize; 3] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; 3];

pub fn shared_literals(place: SharedLiteral) -> usize {
    SHARED_LITERALS[place as usize].load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn literal_shared(place: SharedLiteral) {
    SHARED_LITERALS[place as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Process-wide: how many texts ran a plan shared by their literals
static SHARED_PLAN_RUNS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub fn shared_plan_runs() -> usize {
    SHARED_PLAN_RUNS.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn shared_plan_ran() {
    SHARED_PLAN_RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Every site of an UPDATE, DELETE or INSERT whose subqueries run prepared.
/// The equivalence test fails for a variant no case of it reaches
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreparedDmlSite {
    /// An UPDATE's WHERE, asked of each row it writes
    UpdateWhere,
    /// An UPDATE's SET values
    UpdateSet,
    /// A DELETE's WHERE
    DeleteWhere,
    /// An INSERT's VALUES
    InsertValues,
    /// An INSERT's ON CONFLICT DO UPDATE, its SET values and its WHERE
    ConflictUpdate,
    /// The RETURNING of an INSERT, UPDATE or DELETE, for each row returned
    Returning,
}

impl PreparedDmlSite {
    pub const ALL: [PreparedDmlSite; 6] = [
        PreparedDmlSite::UpdateWhere,
        PreparedDmlSite::UpdateSet,
        PreparedDmlSite::DeleteWhere,
        PreparedDmlSite::InsertValues,
        PreparedDmlSite::ConflictUpdate,
        PreparedDmlSite::Returning,
    ];
}

/// Process-wide: how often each prepared DML site ran
static PREPARED_DML_SITE_RUNS: [std::sync::atomic::AtomicUsize; 6] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; 6];

static PREPARED_DML_BUILT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// UPDATE, DELETE and INSERT statements prepared, so far
pub fn prepared_dml_built() -> usize {
    PREPARED_DML_BUILT.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn prepared_dml_was_built() {
    PREPARED_DML_BUILT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// How often `site` ran, so far
pub fn prepared_dml_site_runs(site: PreparedDmlSite) -> usize {
    PREPARED_DML_SITE_RUNS[site as usize].load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn prepared_dml_site_ran(site: PreparedDmlSite) {
    PREPARED_DML_SITE_RUNS[site as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// How a prepared EXISTS block that may take a keyed set is made to answer:
/// 0 by the rule, 1 by its probe, 2 by its keyed set
static FORCED_EXISTS_STRATEGY: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Make every prepared EXISTS block that may take a keyed set take it
/// (`Some(true)`) or its probe (`Some(false)`); None restores the rule
pub fn force_exists_strategy(keyed: Option<bool>) {
    let value = match keyed {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    FORCED_EXISTS_STRATEGY.store(value, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn forced_exists_strategy() -> Option<bool> {
    match FORCED_EXISTS_STRATEGY.load(std::sync::atomic::Ordering::Relaxed) {
        1 => Some(false),
        2 => Some(true),
        _ => None,
    }
}

/// Projections run by a prepared statement, so far
pub fn prepared_projection_runs() -> usize {
    PREPARED_PROJECTION_RUNS.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn prepared_projection_ran() {
    PREPARED_PROJECTION_RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Process-wide: values RANDOM() has drawn
static RANDOM_DRAWS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Values RANDOM() has drawn, so far
pub fn random_draws() -> usize {
    RANDOM_DRAWS.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn random_drawn() {
    RANDOM_DRAWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

thread_local! {
    /// Scans zone maps pruned on this thread
    static ZONE_MAP_PRUNES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Scans zone maps pruned on this thread, so far
pub fn zone_map_prunes() -> usize {
    ZONE_MAP_PRUNES.with(|prunes| prunes.get())
}

pub(crate) fn zone_map_pruned() {
    ZONE_MAP_PRUNES.with(|prunes| prunes.set(prunes.get() + 1));
}

thread_local! {
    static ZONE_MAP_ENTRIES_CHECKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Zone map segment entries this thread asked whether a predicate prunes
/// them, so far
pub fn zone_map_entries_checked() -> usize {
    ZONE_MAP_ENTRIES_CHECKED.with(std::cell::Cell::get)
}

pub(crate) fn zone_map_entry_checked() {
    ZONE_MAP_ENTRIES_CHECKED.with(|checked| checked.set(checked.get() + 1));
}

thread_local! {
    /// Rows table-valued functions generated on this thread: a statement
    /// generates on the thread that runs it, so tests in parallel never meet
    static TVF_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Rows table-valued functions have generated on this thread, so far
pub fn tvf_rows() -> usize {
    TVF_ROWS.with(std::cell::Cell::get)
}

pub(crate) fn tvf_rows_generated(rows: usize) {
    TVF_ROWS.with(|count| count.set(count.get() + rows));
}

thread_local! {
    /// The part size a test sets for a join an aggregation reads as it is
    /// made on this thread, 0 for the engine's own, and the most joined rows
    /// it has held at once since the last reset, a row read alone one
    static JOIN_PART_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static JOIN_PART_LARGEST: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Parts of at most `rows` rows for each join an aggregation reads as it is
/// made on this thread; 0 restores the engine's own size
pub fn set_join_part_rows(rows: usize) {
    JOIN_PART_ROWS.with(|n| n.set(rows));
}

pub(crate) fn join_part_rows() -> Option<usize> {
    Some(JOIN_PART_ROWS.with(std::cell::Cell::get)).filter(|&rows| rows > 0)
}

/// The most joined rows an aggregation reading them as they are made has
/// held at once on this thread since the last reset
pub fn join_part_largest() -> usize {
    JOIN_PART_LARGEST.with(std::cell::Cell::get)
}

pub fn reset_join_part_largest() {
    JOIN_PART_LARGEST.with(|n| n.set(0));
}

pub(crate) fn join_part_held(rows: usize) {
    JOIN_PART_LARGEST.with(|n| n.set(n.get().max(rows)));
}

thread_local! {
    /// The part size a test sets for a scan an aggregation splits on this
    /// thread, 0 for the engine's own, and the most rows of such a scan it
    /// has held at once since the last reset
    static SCAN_PART_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static SCAN_PART_LARGEST: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Parts of at most `rows` rows for each scan an aggregation splits on this
/// thread; 0 restores the engine's own size
pub fn set_scan_part_rows(rows: usize) {
    SCAN_PART_ROWS.with(|n| n.set(rows));
}

pub(crate) fn scan_part_rows() -> Option<usize> {
    Some(SCAN_PART_ROWS.with(std::cell::Cell::get)).filter(|&rows| rows > 0)
}

/// The most rows of a scan an aggregation splitting it has held at once on
/// this thread since the last reset
pub fn scan_part_largest() -> usize {
    SCAN_PART_LARGEST.with(std::cell::Cell::get)
}

pub fn reset_scan_part_largest() {
    SCAN_PART_LARGEST.with(|n| n.set(0));
}

pub(crate) fn scan_part_held(rows: usize) {
    SCAN_PART_LARGEST.with(|n| n.set(n.get().max(rows)));
}

thread_local! {
    /// The rows a scan split in parts on this thread last kept room for
    static SCAN_PART_RESERVED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The rows of room the last scan an aggregation split in parts on this
/// thread kept in its buffers when it ended
pub fn scan_part_reserved_rows() -> usize {
    SCAN_PART_RESERVED.with(std::cell::Cell::get)
}

pub(crate) fn scan_part_reserved(rows: usize) {
    SCAN_PART_RESERVED.with(|n| n.set(rows));
}

thread_local! {
    /// The parallel hash join probes made on this thread in fewer chunks
    /// than the threads could take, since the last reset
    static JOIN_PROBES_NARROW: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The parallel hash join probes made on this thread since the last reset
/// whose probe rows were cut into fewer chunks than the threads could take
pub fn join_probes_narrow() -> usize {
    JOIN_PROBES_NARROW.with(std::cell::Cell::get)
}

pub fn reset_join_probes_narrow() {
    JOIN_PROBES_NARROW.with(|n| n.set(0));
}

pub(crate) fn join_probe_chunks(rows: usize, chunk_rows: usize, threads: usize) {
    let even = rows.div_ceil(threads.max(1)).max(1);
    if rows.div_ceil(chunk_rows) < rows.div_ceil(even) {
        JOIN_PROBES_NARROW.with(|n| n.set(n.get() + 1));
    }
}

/// A mechanism of the general SELECT path that the prepared family no
/// longer reaches
#[derive(Clone, Copy, Debug)]
pub enum GeneralPath {
    /// A constant the pushdown evaluates itself
    PushdownConstant,
    /// The projection's programs for computed columns
    ProjectionEvaluator,
    /// The sort's programs for ORDER BY keys no column holds
    OrderByEvaluator,
}

/// Process-wide: how often each general path mechanism ran
static GENERAL_PATH_HITS: [std::sync::atomic::AtomicUsize; 3] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; 3];

/// How often `path` ran, so far
pub fn general_path_hits(path: GeneralPath) -> usize {
    GENERAL_PATH_HITS[path as usize].load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn general_path_reached(path: GeneralPath) {
    GENERAL_PATH_HITS[path as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// How often any general path mechanism ran, so far
pub fn general_path_total() -> usize {
    GENERAL_PATH_HITS
        .iter()
        .map(|hits| hits.load(std::sync::atomic::Ordering::Relaxed))
        .sum()
}

type HookSlot = RefCell<Option<Box<dyn FnOnce()>>>;

fn run_hook(slot: &'static std::thread::LocalKey<HookSlot>) {
    let hook = slot.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next backup snapshot has written a
/// table's schema and has not yet taken its rows
pub fn after_snapshot_schema_written(hook: impl FnOnce() + 'static) {
    SNAPSHOT_SCHEMA_WRITTEN_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn snapshot_schema_written() {
    run_hook(&SNAPSHOT_SCHEMA_WRITTEN_HOOK);
}

/// Run once on this thread when its next backup snapshot has taken its
/// commit cutoff, before it reads the tables' id counters
pub fn after_snapshot_cutoff_taken(hook: impl FnOnce() + 'static) {
    SNAPSHOT_CUTOFF_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn snapshot_cutoff_taken() {
    run_hook(&SNAPSHOT_CUTOFF_TAKEN_HOOK);
}

/// Run once on this thread when its next backup snapshot has read the
/// tables' id counters, before it writes the first table
pub fn after_snapshot_counters_read(hook: impl FnOnce() + 'static) {
    SNAPSHOT_COUNTERS_READ_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn snapshot_counters_read() {
    run_hook(&SNAPSHOT_COUNTERS_READ_HOOK);
}

/// Run once on this thread when its next join plan has taken an inner
/// index from its planning handle, before the join opens a table to run on
pub fn after_join_index_chosen(hook: impl FnOnce() + 'static) {
    JOIN_INDEX_CHOSEN_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn join_index_chosen() {
    run_hook(&JOIN_INDEX_CHOSEN_HOOK);
}

/// Run once on this thread when its next streaming index join has joined
/// one outer chunk and is about to fetch the next one
pub fn before_join_next_chunk(hook: impl FnOnce() + 'static) {
    JOIN_NEXT_CHUNK_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn join_next_chunk() {
    run_hook(&JOIN_NEXT_CHUNK_HOOK);
}

/// Run once on this thread when its next foreign key check is about to
/// open a child table, its key positions already taken
pub fn before_fk_child_probe(hook: impl FnOnce() + 'static) {
    FK_CHILD_PROBE_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn fk_child_probe_next() {
    run_hook(&FK_CHILD_PROBE_HOOK);
}

/// Run once on this thread when its next check of a child row's parent is
/// about to hold the parent key
pub fn before_fk_parent_hold(hook: impl FnOnce() + 'static) {
    FK_PARENT_HOLD_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn fk_parent_hold_next() {
    run_hook(&FK_PARENT_HOLD_HOOK);
}

/// Run once on this thread when its next walk of a store's index map,
/// holding the map's read lock, reaches an index
pub fn on_index_visited(hook: impl FnOnce() + 'static) {
    INDEX_VISITED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn index_visited() {
    run_hook(&INDEX_VISITED_HOOK);
}

/// Run once on this thread when its next ADD COLUMN has published the
/// schema and has not yet recorded the change or laid out the rows
pub fn after_add_column_published(hook: impl FnOnce() + 'static) {
    ADD_COLUMN_PUBLISHED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn add_column_published() {
    run_hook(&ADD_COLUMN_PUBLISHED_HOOK);
}

thread_local! {
    static STATEMENT_VIEW_TAKEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next statement has taken its view and
/// has not yet read through it
pub fn after_statement_view_taken(hook: impl FnOnce() + 'static) {
    STATEMENT_VIEW_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn statement_view_taken() {
    STATEMENT_VIEWS_TAKEN.with(|n| n.set(n.get() + 1));
    run_hook(&STATEMENT_VIEW_TAKEN_HOOK);
}

thread_local! {
    static STATEMENT_VIEWS_TAKEN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static ROW_COUNTS_READ_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next statement is about to read the
/// subqueries of its LIMIT and OFFSET
pub fn before_row_counts_read(hook: impl FnOnce() + 'static) {
    ROW_COUNTS_READ_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn row_counts_read() {
    run_hook(&ROW_COUNTS_READ_HOOK);
}

/// Statement views the executor took on this thread so far
pub fn statement_views_taken() -> usize {
    STATEMENT_VIEWS_TAKEN.with(|n| n.get())
}

thread_local! {
    static REMOVAL_HISTORY_READS: std::cell::Cell<[usize; 4]> = const { std::cell::Cell::new([0; 4]) };
    static REMOVAL_HISTORY_READ_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static COMMIT_INDEX_REMOVED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static COMMIT_INDEX_ADDED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static RESTORE_ADD_REFUSED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next index probe under a view has the
/// index's answer and has not yet read the removal history
pub fn before_removal_history_read(hook: impl FnOnce() + 'static) {
    REMOVAL_HISTORY_READ_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn removal_history_read_next() {
    run_hook(&REMOVAL_HISTORY_READ_HOOK);
}

/// Run once on this thread when its next single-row commit has taken a
/// moved key out of an index and has not yet added the new one
pub fn after_commit_index_removed(hook: impl FnOnce() + 'static) {
    COMMIT_INDEX_REMOVED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn commit_index_removed() {
    run_hook(&COMMIT_INDEX_REMOVED_HOOK);
}

/// Run once on this thread when its next single-row commit has added an
/// inserted row's key to an index other than the primary key and has not
/// yet checked it
pub fn after_commit_index_added(hook: impl FnOnce() + 'static) {
    COMMIT_INDEX_ADDED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn commit_index_added() {
    run_hook(&COMMIT_INDEX_ADDED_HOOK);
}

/// Run once on this thread when a failed commit's next put-back of a key
/// it published as removed is refused by another commit's entry, before it
/// waits for that entry to go
pub fn after_restore_add_refused(hook: impl FnOnce() + 'static) {
    RESTORE_ADD_REFUSED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn restore_add_refused() {
    run_hook(&RESTORE_ADD_REFUSED_HOOK);
}

pub(crate) fn removal_history_read(outcome: usize) {
    REMOVAL_HISTORY_READS.with(|reads| {
        let mut counts = reads.get();
        counts[outcome] += 1;
        reads.set(counts);
    });
}

/// Removal history reads on this thread so far: not needed, answered,
/// declined for an evicted record, declined for the probe budget
pub fn removal_history_reads() -> [usize; 4] {
    REMOVAL_HISTORY_READS.with(|reads| reads.get())
}

thread_local! {
    static VIEW_INDEX_LOOKUPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static JOIN_VIEW_KEY_SCANS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

thread_local! {
    static EQUALITY_CANDIDATE_ANSWERS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(crate) fn equality_candidates_answered() {
    EQUALITY_CANDIDATE_ANSWERS.with(|n| n.set(n.get() + 1));
}

/// A file table's equality candidate probes on this thread that gave the
/// full set of ids
pub fn equality_candidate_answers() -> usize {
    EQUALITY_CANDIDATE_ANSWERS.with(|n| n.get())
}

pub(crate) fn view_index_lookup_answered() {
    VIEW_INDEX_LOOKUPS.with(|n| n.set(n.get() + 1));
}

/// Index lookups a scan answered under a statement view on this thread
pub fn view_index_lookups() -> usize {
    VIEW_INDEX_LOOKUPS.with(|n| n.get())
}

pub(crate) fn join_view_keys_scanned() {
    JOIN_VIEW_KEY_SCANS.with(|n| n.set(n.get() + 1));
}

/// Index joins on this thread that read their inner keys by a scan
pub fn join_view_key_scans() -> usize {
    JOIN_VIEW_KEY_SCANS.with(|n| n.get())
}

thread_local! {
    static LAST_VIEW_LEASE_HOOK: HookSlot = RefCell::new(None);
}

/// Run once on this thread when it drops the last handle of a view, before
/// it unregisters the view
pub fn on_last_view_lease_released(hook: impl FnOnce() + 'static) {
    LAST_VIEW_LEASE_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn last_view_lease_released() {
    run_hook(&LAST_VIEW_LEASE_HOOK);
}

thread_local! {
    static SELECT_TABLE_OPENED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next table scan SELECT has opened its
/// table and has not yet read a row
pub fn after_select_table_opened(hook: impl FnOnce() + 'static) {
    SELECT_TABLE_OPENED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn select_table_opened() {
    let hook = SELECT_TABLE_OPENED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static COMMIT_MARKER_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next commit has published its tables
/// and has not yet written its commit marker
pub fn before_commit_marker(hook: impl FnOnce() + 'static) {
    COMMIT_MARKER_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn commit_marker_next() {
    let hook = COMMIT_MARKER_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static VOLUME_LOAD_BEGINNING_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next COPY, its table opened, asks
/// for a volume load
pub fn before_volume_load_begins(hook: impl FnOnce() + 'static) {
    VOLUME_LOAD_BEGINNING_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn volume_load_beginning() {
    let hook = VOLUME_LOAD_BEGINNING_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static VOLUME_LOAD_PUBLISHING_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next volume load, its files written,
/// begins to publish them
pub fn before_volume_load_publishes(hook: impl FnOnce() + 'static) {
    VOLUME_LOAD_PUBLISHING_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn volume_load_publishing() {
    let hook = VOLUME_LOAD_PUBLISHING_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static VOLUME_LOAD_DDL_HELD_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next volume load holds the DDL guard
/// to publish, before it takes the table's seal fence: DDL run from the
/// hook on another thread waits for the guard
pub fn after_volume_load_holds_ddl(hook: impl FnOnce() + 'static) {
    VOLUME_LOAD_DDL_HELD_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn volume_load_ddl_held() {
    let hook = VOLUME_LOAD_DDL_HELD_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static VOLUMES_LISTED_FOR_DELETE_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next removal of a table's volumes has
/// listed them, before it deletes any
pub fn after_volumes_listed_for_delete(hook: impl FnOnce() + 'static) {
    VOLUMES_LISTED_FOR_DELETE_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn volumes_listed_for_delete() {
    let hook = VOLUMES_LISTED_FOR_DELETE_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static VOLUME_LOAD_ROWS_DRAINED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The rows volume loads on this thread, refused their publication, loaded
/// through the table instead
pub fn volume_load_rows_drained() -> usize {
    VOLUME_LOAD_ROWS_DRAINED.with(std::cell::Cell::get)
}

pub(crate) fn volume_load_row_drained() {
    VOLUME_LOAD_ROWS_DRAINED.with(|c| c.set(c.get() + 1));
}

thread_local! {
    static DDL_GUARD_WAITING_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when it next finds the DDL guard held by another
/// thread, before it waits for it
pub fn on_ddl_guard_waiting(hook: impl FnOnce() + 'static) {
    DDL_GUARD_WAITING_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn ddl_guard_waiting() {
    let hook = DDL_GUARD_WAITING_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static TABLE_UNLISTED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next table drop has taken the table out
/// of the catalog and has not yet removed its store or logged the drop
pub fn after_table_unlisted(hook: impl FnOnce() + 'static) {
    TABLE_UNLISTED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn table_unlisted() {
    let hook = TABLE_UNLISTED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static DROP_HOT_PUBLISHED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next DROP COLUMN has published the hot
/// rows without the column and has not yet moved the cold mappings
pub fn after_drop_hot_published(hook: impl FnOnce() + 'static) {
    DROP_HOT_PUBLISHED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn drop_hot_published() {
    let hook = DROP_HOT_PUBLISHED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static DROP_RECORDED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next DROP COLUMN has recorded the drop
/// in the log and has not yet published the table without the column
pub fn after_drop_column_recorded(hook: impl FnOnce() + 'static) {
    DROP_RECORDED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn drop_column_recorded() {
    let hook = DROP_RECORDED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static INDEXES_PUBLISHED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next commit has updated the shared
/// indexes and has not yet made its versions visible.
pub fn after_indexes_published(hook: impl FnOnce() + 'static) {
    INDEXES_PUBLISHED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn indexes_published() {
    let hook = INDEXES_PUBLISHED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static RAW_PUBLICATION_MADE_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next publication outside a
/// transaction's commit has made its rows visible and has not yet parked
/// its records
pub fn after_raw_publication_made(hook: impl FnOnce() + 'static) {
    RAW_PUBLICATION_MADE_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

thread_local! {
    static FORGOTTEN_TRANSACTIONS_KEPT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static PUBLICATION_PLACES_TAKEN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Transactions this thread ended as writing nothing of their own that
/// were kept as aborted, as they had published, so far
pub fn forgotten_transactions_kept() -> usize {
    FORGOTTEN_TRANSACTIONS_KEPT.with(|n| n.get())
}

pub(crate) fn forgotten_transaction_kept() {
    FORGOTTEN_TRANSACTIONS_KEPT.with(|n| n.set(n.get() + 1));
}

/// Places this thread took for publications outside a commit, so far
pub fn publication_places_taken() -> usize {
    PUBLICATION_PLACES_TAKEN.with(|n| n.get())
}

pub(crate) fn publication_place_taken() {
    PUBLICATION_PLACES_TAKEN.with(|n| n.set(n.get() + 1));
}

pub(crate) fn raw_publication_made() {
    let hook = RAW_PUBLICATION_MADE_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static TXN_STORE_PUBLISHED_HOOK:RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next table open has published a new
/// transaction-local store and has not yet taken its handle's schema
pub fn after_txn_store_published(hook: impl FnOnce() + 'static) {
    TXN_STORE_PUBLISHED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn txn_store_published() {
    let hook = TXN_STORE_PUBLISHED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static COMPILE_SCHEMA_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next PK fast path compile has taken
/// the schema it resolves positions from
pub fn after_compile_schema_read(hook: impl FnOnce() + 'static) {
    COMPILE_SCHEMA_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

thread_local! {
    static PK_LOOKUP_RESOLVED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next planned key read has passed its
/// checks and has not yet read the row
pub fn after_pk_lookup_resolved(hook: impl FnOnce() + 'static) {
    PK_LOOKUP_RESOLVED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn pk_lookup_resolved() {
    run_hook(&PK_LOOKUP_RESOLVED_HOOK);
}

pub(crate) fn compile_schema_read() {
    let hook = COMPILE_SCHEMA_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static JOIN_INNER_OPENED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next index join has opened its inner
/// table and has not yet looked at its compiled residual program
pub fn after_join_inner_opened(hook: impl FnOnce() + 'static) {
    JOIN_INNER_OPENED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn join_inner_opened() {
    let hook = JOIN_INNER_OPENED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static DML_TABLE_OPENED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next INSERT, UPDATE or DELETE has
/// opened its table and has not yet resolved a column position
pub fn after_dml_table_opened(hook: impl FnOnce() + 'static) {
    DML_TABLE_OPENED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn dml_table_opened() {
    let hook = DML_TABLE_OPENED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static UPDATE_BY_ROW_IDS_HOOK: HookSlot = RefCell::new(None);
}

/// Run once on this thread after the executor has chosen the row IDs to update.
pub fn before_update_by_row_ids(hook: impl FnOnce() + 'static) {
    UPDATE_BY_ROW_IDS_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn updating_by_row_ids() {
    run_hook(&UPDATE_BY_ROW_IDS_HOOK);
}

thread_local! {
    static INSERT_AUTOCOMMIT_HOOK: HookSlot = RefCell::new(None);
}

/// Run once on this thread when its next autocommit upsert (ON CONFLICT,
/// ON DUPLICATE KEY UPDATE) has written its rows and is about to commit
/// them
pub fn before_insert_autocommit(hook: impl FnOnce() + 'static) {
    INSERT_AUTOCOMMIT_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn insert_autocommitting() {
    run_hook(&INSERT_AUTOCOMMIT_HOOK);
}

thread_local! {
    static PK_HOT_FETCHED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next engine fetch by row id has read
/// the hot rows and is about to read the rows it missed from cold
pub fn after_pk_hot_rows_fetched(hook: impl FnOnce() + 'static) {
    PK_HOT_FETCHED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn pk_hot_rows_fetched() {
    let hook = PK_HOT_FETCHED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static COMPILED_EPOCH_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next held plan or compiled PK update or
/// delete has passed its validity check and has not yet opened its table
pub fn after_compiled_epoch_checked(hook: impl FnOnce() + 'static) {
    COMPILED_EPOCH_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn compiled_epoch_checked() {
    let hook = COMPILED_EPOCH_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static VOLUME_LOAD_REQUESTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static VOLUME_FILE_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static SEGMENT_MAP_CLONES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static ROW_ID_ORDER_SCANS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static TOP_K_COLD_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static TOP_K_SIDE_ROUNDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static TOP_K_GROUPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static TOP_K_INDEX_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static TOP_K_INDEX_VOLUMES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static TOP_K_WALK_JUDGMENTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static SEAL_RETRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static HOT_TOP_K_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static KEPT_MEMBER_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static INNER_FETCH_FILTERS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static BOUND_SIDE_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static HOT_SCAN_STEP_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static ORDERED_VALUES_SORTED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static INNER_TABLE_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static MIN_MAX_INDEX_ANSWERS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static EQUALITY_CANDIDATE_IDS_COPIED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static ESTIMATE_COLD_VIEWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static ESTIMATE_COLD_VIEW_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static ESTIMATE_IN_KEYS_READ: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static BTREE_WALK_CHUNK: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
    static GROUP_CACHE_LOADS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static GROUP_COLUMN_DECODES: RefCell<Vec<(usize, usize)>> = const { RefCell::new(Vec::new()) };
    static COLD_MAP_CAPTURED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

thread_local! {
    static STATEMENT_CAPTURED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static COLD_ROUND_PREPARED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static IN_MEMBER_PROBED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static HOT_TOP_K_VISIT_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when an index-walking hot top-k scan visits its
/// next row, before it reads the row
pub fn on_hot_top_k_visit(hook: impl FnOnce() + 'static) {
    HOT_TOP_K_VISIT_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

/// Run once on this thread after an index's IN lookup has probed one
/// member and before it probes the next
pub fn after_in_member_probed(hook: impl FnOnce() + 'static) {
    IN_MEMBER_PROBED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn in_member_probed() {
    let hook = IN_MEMBER_PROBED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next statement snapshot is captured
/// and every guard of the capture is released
pub fn after_statement_captured(hook: impl FnOnce() + 'static) {
    STATEMENT_CAPTURED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn statement_captured() {
    let hook = STATEMENT_CAPTURED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when an UPDATE has prepared a round of cold
/// rows and not yet taken the seal fence
pub fn after_cold_round_prepared(hook: impl FnOnce() + 'static) {
    COLD_ROUND_PREPARED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn cold_round_prepared() {
    COLD_ROUNDS.with(|n| n.set(n.get() + 1));
    let hook = COLD_ROUND_PREPARED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static COLD_RECHECK_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its commit's cold recheck has read the
/// schema and the unique indexes, before its first lookup
pub fn on_cold_recheck(hook: impl FnOnce() + 'static) {
    COLD_RECHECK_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn cold_recheck_started() {
    let hook = COLD_RECHECK_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// A hook and the number of batch rows written it runs at
type BatchRowHook = (usize, Box<dyn FnOnce()>);

thread_local! {
    static TABLE_WAL_RECORDED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static STATEMENT_ADMITTED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static BATCH_ROW_HOOK: RefCell<Option<BatchRowHook>> = RefCell::new(None);
    static HOT_PUBLISHED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static TXN_GATE_WAIT_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its commit has recorded a table's versions
/// to the WAL, before the table's cold recheck and publication
pub fn after_table_wal_recorded(hook: impl FnOnce() + 'static) {
    TABLE_WAL_RECORDED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn table_wal_recorded() {
    run_hook(&TABLE_WAL_RECORDED_HOOK);
}

thread_local! {
    static INSERT_COLD_SNAPSHOT_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next INSERT took the cold snapshot it
/// checks its keys against, before the check reads it
pub fn after_insert_cold_snapshot(hook: impl FnOnce() + 'static) {
    INSERT_COLD_SNAPSHOT_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn insert_cold_snapshot_taken() {
    run_hook(&INSERT_COLD_SNAPSHOT_HOOK);
}

thread_local! {
    static INSERT_ROW_CLASSIFIED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next INSERT found its row has nothing
/// to look up in the volumes, before the fence settles that
pub fn after_insert_row_classified(hook: impl FnOnce() + 'static) {
    INSERT_ROW_CLASSIFIED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn insert_row_classified() {
    run_hook(&INSERT_ROW_CLASSIFIED_HOOK);
}

thread_local! {
    static UNIQUE_READ_COLD_SNAPSHOT_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next unique key read took the cold
/// snapshot it looks the value up in, before the lookup reads it
pub fn after_unique_read_cold_snapshot(hook: impl FnOnce() + 'static) {
    UNIQUE_READ_COLD_SNAPSHOT_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn unique_read_cold_snapshot_taken() {
    run_hook(&UNIQUE_READ_COLD_SNAPSHOT_HOOK);
}

pub(crate) fn table_wal_record_written() {
    TABLE_WAL_RECORDS.with(|n| n.set(n.get() + 1));
}

thread_local! {
    static TABLE_WAL_RECORDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static LIVE_VOLUME_LOADS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static BLOCK_STORE_DROPS: std::cell::Cell<(usize, usize)> =
        const { std::cell::Cell::new((0, 0)) };
    static COMMIT_FENCE_HOOK: RefCell<Option<Box<dyn FnMut()>>> = RefCell::new(None);
    static INDEX_SEALED_KEYS_HOOK: HookSlot = RefCell::new(None);
    static PARKED_UNDO_HOOK: HookSlot = RefCell::new(None);
    static INDEX_FILLED_HOOK: HookSlot = RefCell::new(None);
    static INDEX_SEALED_FILL_HOOK: HookSlot = RefCell::new(None);
    static INDEX_BUILD_WAITING_HOOK: HookSlot = RefCell::new(None);
    static COMMIT_WAITING_FOR_INDEX_HOOK: HookSlot = RefCell::new(None);
    static SEAL_GENERATION_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static COMMIT_ROUND_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static RECHECK_STORE_LOCKED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static RECHECK_FENCE_SECTION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static PENDING_SET_LOCKED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static VOLUME_FILE_DROPS: std::cell::Cell<(usize, usize)> =
        const { std::cell::Cell::new((0, 0)) };
}

/// Tables this thread's commits recorded to the WAL
pub fn table_wal_records() -> usize {
    TABLE_WAL_RECORDS.with(std::cell::Cell::get)
}

/// Run on this thread each time its commit is about to take a table's seal
/// fence, until the failpoints are reset
pub fn on_commit_fence(hook: impl FnMut() + 'static) {
    COMMIT_FENCE_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn commit_fence_next() {
    let hook = COMMIT_FENCE_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(mut hook) = hook {
        hook();
        COMMIT_FENCE_HOOK.with(|slot| {
            let mut slot = slot.borrow_mut();
            if slot.is_none() {
                *slot = Some(hook);
            }
        });
    }
}

/// Run once on this thread when a unique index it builds on a table with
/// volumes has read the sealed rows' keys, before commits are held off
pub fn on_index_sealed_keys_read(hook: impl FnOnce() + 'static) {
    INDEX_SEALED_KEYS_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn index_sealed_keys_read() {
    run_hook(&INDEX_SEALED_KEYS_HOOK);
}

/// Run once on this thread when a rollback it makes has taken its
/// publications outside the commit off the registry, before it undoes them
pub fn before_parked_undo(hook: impl FnOnce() + 'static) {
    PARKED_UNDO_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn parked_undo() {
    run_hook(&PARKED_UNDO_HOOK);
}

/// Run once on this thread when an index it builds is filled from the
/// hot rows, commits held off, before it is judged and added
pub fn on_index_filled(hook: impl FnOnce() + 'static) {
    INDEX_FILLED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn index_filled() {
    run_hook(&INDEX_FILLED_HOOK);
}

/// Run once on this thread when an HNSW index it builds is about to take
/// the sealed rows, the hot rows in it and commits held off
pub fn on_index_sealed_fill(hook: impl FnOnce() + 'static) {
    INDEX_SEALED_FILL_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn index_sealed_fill() {
    run_hook(&INDEX_SEALED_FILL_HOOK);
}

/// Run once on this thread when an index it builds finds another build
/// holding the table, before it waits for it
pub fn on_index_build_waiting(hook: impl FnOnce() + 'static) {
    INDEX_BUILD_WAITING_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn index_build_waiting() {
    run_hook(&INDEX_BUILD_WAITING_HOOK);
}

/// Run once on this thread when its commit waits for an index build on a
/// table it writes, out of the table's publishing count
pub fn on_commit_waiting_for_index(hook: impl FnOnce() + 'static) {
    COMMIT_WAITING_FOR_INDEX_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn commit_waiting_for_index() {
    run_hook(&COMMIT_WAITING_FOR_INDEX_HOOK);
}

/// Run once on this thread when its commit dropped a cold recheck round
/// whose seal generation moved, before the next round begins
pub fn after_commit_round_moved(hook: impl FnOnce() + 'static) {
    COMMIT_ROUND_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn commit_round_moved() {
    run_hook(&COMMIT_ROUND_HOOK);
}

/// Run once on this thread when its seal has moved the seal generation and
/// not yet marked the table as having segments
pub fn after_seal_generation_moved(hook: impl FnOnce() + 'static) {
    SEAL_GENERATION_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn seal_generation_moved() {
    run_hook(&SEAL_GENERATION_HOOK);
}

/// Whether this thread's commit holds a transaction store for its cold
/// recheck; read by a test's counting allocator
pub fn in_recheck_store_lock() -> bool {
    RECHECK_STORE_LOCKED
        .try_with(std::cell::Cell::get)
        .unwrap_or(false)
}

/// Marks this thread as holding a transaction store for its cold recheck
pub(crate) struct RecheckStoreLock;

impl RecheckStoreLock {
    pub(crate) fn enter() -> Self {
        RECHECK_STORE_LOCKED.with(|l| l.set(true));
        Self
    }
}

impl Drop for RecheckStoreLock {
    fn drop(&mut self) {
        RECHECK_STORE_LOCKED.with(|l| l.set(false));
    }
}

/// Whether this thread holds the pending tombstone sets to find a
/// statement's rows its transaction changed; read by a test's counting
/// allocator
pub fn in_pending_set_lock() -> bool {
    PENDING_SET_LOCKED
        .try_with(std::cell::Cell::get)
        .unwrap_or(false)
}

/// Marks this thread as holding the pending tombstone sets
pub(crate) struct PendingSetLock;

impl PendingSetLock {
    pub(crate) fn enter() -> Self {
        PENDING_SET_LOCKED.with(|l| l.set(true));
        Self
    }
}

impl Drop for PendingSetLock {
    fn drop(&mut self) {
        PENDING_SET_LOCKED.with(|l| l.set(false));
    }
}

/// Whether this thread is deciding a commit's cold recheck round, an
/// INSERT's cold check or an UPDATE or DELETE round under the seal fence;
/// read by a test's counting allocator
pub fn in_recheck_fence_section() -> bool {
    RECHECK_FENCE_SECTION
        .try_with(std::cell::Cell::get)
        .unwrap_or(false)
}

/// Marks this thread as deciding a cold recheck or check round under the
/// seal fence
pub(crate) struct RecheckFenceSection;

impl RecheckFenceSection {
    pub(crate) fn enter() -> Self {
        RECHECK_FENCE_SECTION.with(|s| s.set(true));
        Self
    }
}

impl Drop for RecheckFenceSection {
    fn drop(&mut self) {
        RECHECK_FENCE_SECTION.with(|s| s.set(false));
    }
}

/// Volume file owners this thread let go last, (outside, under) the seal
/// fence: each takes the file registry lock and may remove a retired file
pub fn volume_file_drops_by_fence() -> (usize, usize) {
    VOLUME_FILE_DROPS.with(std::cell::Cell::get)
}

pub(crate) fn volume_file_dropped() {
    count_by_fence_depth(&VOLUME_FILE_DROPS);
}

/// Ids of the volume files whose drop closed a kept descriptor
static DESCRIPTORS_CLOSED_AT_DROP: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// Whether the drop of volume file `id` has closed its kept descriptor
pub fn descriptor_closed_at_drop(id: u64) -> bool {
    DESCRIPTORS_CLOSED_AT_DROP.lock().contains(&id)
}

pub(crate) fn volume_file_descriptor_closed(id: u64) {
    DESCRIPTORS_CLOSED_AT_DROP.lock().push(id);
}

/// Volumes this thread loaded through the live segment map, not through a
/// statement's captured owners
pub fn live_volume_loads() -> usize {
    LIVE_VOLUME_LOADS.with(std::cell::Cell::get)
}

pub(crate) fn live_volume_load() {
    LIVE_VOLUME_LOADS.with(|n| n.set(n.get() + 1));
}

/// Loaded volumes' block stores this thread let go last, (outside, under)
/// the seal fence: each takes the decoded group cache's lock
pub fn block_store_drops_by_fence() -> (usize, usize) {
    BLOCK_STORE_DROPS.with(std::cell::Cell::get)
}

pub(crate) fn block_store_dropped() {
    count_by_fence_depth(&BLOCK_STORE_DROPS);
}

/// Run once on this thread when its next write statement on a table was
/// admitted for its transaction, before it reads or writes anything
pub fn after_statement_admitted(hook: impl FnOnce() + 'static) {
    STATEMENT_ADMITTED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn statement_admitted() {
    run_hook(&STATEMENT_ADMITTED_HOOK);
}

/// Run once on this thread when a batch insert has written `rows` rows to
/// the hot store
pub fn after_batch_rows(rows: usize, hook: impl FnOnce() + 'static) {
    BATCH_ROW_HOOK.with(|slot| *slot.borrow_mut() = Some((rows, Box::new(hook))));
}

pub(crate) fn batch_rows_written(rows: usize) {
    let hook = BATCH_ROW_HOOK.with(|slot| {
        let mut slot = slot.borrow_mut();
        match slot.as_ref() {
            Some((at, _)) if *at == rows => slot.take().map(|(_, hook)| hook),
            _ => None,
        }
    });
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when an update statement has published its hot
/// versions, before its pending tombstones and its seal stamp
pub fn after_hot_publish(hook: impl FnOnce() + 'static) {
    HOT_PUBLISHED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn hot_published() {
    run_hook(&HOT_PUBLISHED_HOOK);
}

thread_local! {
    static ARENA_WINDOW_HOOK: HookSlot = RefCell::new(None);
    static ARENA_EPOCH_HOOK: HookSlot = RefCell::new(None);
}

/// Run once on this thread when its next read took the epoch an arena
/// window starts from, before it checks the window may open
pub fn after_arena_epoch_read(hook: impl FnOnce() + 'static) {
    ARENA_EPOCH_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn arena_epoch_read() {
    run_hook(&ARENA_EPOCH_HOOK);
}

/// Run once on this thread when its next read opened a window over the
/// arena's heads, before it reads them
pub fn after_arena_window_opened(hook: impl FnOnce() + 'static) {
    ARENA_WINDOW_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn arena_window_opened() {
    run_hook(&ARENA_WINDOW_HOOK);
}

thread_local! {
    static GROUPED_SLOT_HOOK: HookSlot = RefCell::new(None);
    static GROUPED_SLOT_AT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static GROUPED_SLOTS_AFTER: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Run once on this thread when its next grouped pass over the arena
/// reaches slot `at`; the slots it enters from then on are counted
pub fn on_grouped_slot(at: usize, hook: impl FnOnce() + 'static) {
    GROUPED_SLOTS_AFTER.with(|n| n.set(None));
    GROUPED_SLOT_AT.with(|n| n.set(at));
    GROUPED_SLOT_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

/// The slots the grouped pass entered after its hook ran, the hook's own
/// slot included; None when the hook did not run
pub fn grouped_slots_after_hook() -> Option<usize> {
    GROUPED_SLOTS_AFTER.with(|n| n.get())
}

pub(crate) fn grouped_slot_reached(idx: usize) {
    if let Some(n) = GROUPED_SLOTS_AFTER.with(|n| n.get()) {
        GROUPED_SLOTS_AFTER.with(|c| c.set(Some(n + 1)));
        return;
    }
    if GROUPED_SLOT_AT.with(|n| n.get()) != idx {
        return;
    }
    if let Some(hook) = GROUPED_SLOT_HOOK.with(|slot| slot.borrow_mut().take()) {
        hook();
        GROUPED_SLOTS_AFTER.with(|c| c.set(Some(1)));
    }
}

/// Run once on this thread when its commit, rollback, drop or savepoint
/// starts waiting for the transaction's statements in flight
pub fn on_txn_gate_wait(hook: impl FnOnce() + 'static) {
    TXN_GATE_WAIT_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn txn_gate_waiting() {
    run_hook(&TXN_GATE_WAIT_HOOK);
}

thread_local! {
    static TXN_GATE_HELD_OFF_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when a statement it starts finds the
/// transaction's new statements held off by a savepoint
pub fn on_txn_gate_held_off(hook: impl FnOnce() + 'static) {
    TXN_GATE_HELD_OFF_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn txn_gate_held_off() {
    run_hook(&TXN_GATE_HELD_OFF_HOOK);
}

thread_local! {
    static TXN_GATE_LOOKUPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static TXN_GATE_ADMISSIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The times this thread asked a transaction's gate to admit a statement
pub fn txn_gate_lookups() -> usize {
    TXN_GATE_LOOKUPS.with(std::cell::Cell::get)
}

pub(crate) fn txn_gate_looked_up() {
    TXN_GATE_LOOKUPS.with(|n| n.set(n.get() + 1));
}

/// The statements this thread was admitted for by a gate, nested ones not
/// counted
pub fn txn_gate_admissions() -> usize {
    TXN_GATE_ADMISSIONS.with(std::cell::Cell::get)
}

pub(crate) fn txn_gate_admitted() {
    TXN_GATE_ADMISSIONS.with(|n| n.set(n.get() + 1));
}

thread_local! {
    static COLD_ROUND_SETTLED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static COLD_ROUND_SNAPSHOT_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when an UPDATE's cold round has read its
/// settled generation and not yet taken its snapshot
pub fn before_cold_round_snapshot(hook: impl FnOnce() + 'static) {
    COLD_ROUND_SNAPSHOT_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn cold_round_snapshot_starting() {
    let hook = COLD_ROUND_SNAPSHOT_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when an UPDATE's cold round stood its checks
/// under the seal fence, before the rows are claimed
pub fn after_cold_round_settled(hook: impl FnOnce() + 'static) {
    COLD_ROUND_SETTLED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn cold_round_settled() {
    let hook = COLD_ROUND_SETTLED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static COLD_ROUNDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static SEAL_FENCE_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static BLOCK_FILE_READS: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
    static VOLUME_FILE_READS_BY_DEPTH: std::cell::Cell<(usize, usize)> =
        const { std::cell::Cell::new((0, 0)) };
    static SIDE_FILE_READS: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

/// Cold rounds this thread's UPDATEs prepared outside the seal fence
pub fn cold_rounds() -> usize {
    COLD_ROUNDS.with(std::cell::Cell::get)
}

pub(crate) fn seal_fence_entered() {
    SEAL_FENCE_DEPTH.with(|d| d.set(d.get() + 1));
}

/// Whether this thread holds the read side of a table's seal fence now
pub fn under_seal_fence() -> bool {
    SEAL_FENCE_DEPTH.with(|d| d.get() > 0)
}

pub(crate) fn seal_fence_left() {
    SEAL_FENCE_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
}

/// One more read in `counter`, as (outside, under) the seal fence
fn count_by_fence_depth(counter: &'static std::thread::LocalKey<std::cell::Cell<(usize, usize)>>) {
    let under = SEAL_FENCE_DEPTH.with(std::cell::Cell::get) > 0;
    counter.with(|c| {
        let (outside, inside) = c.get();
        c.set(if under {
            (outside, inside + 1)
        } else {
            (outside + 1, inside)
        });
    });
}

/// Row group blocks this thread read from volume files, (outside, under)
/// the seal fence
pub fn block_file_reads() -> (usize, usize) {
    BLOCK_FILE_READS.with(std::cell::Cell::get)
}

pub(crate) fn block_file_read() {
    count_by_fence_depth(&BLOCK_FILE_READS);
}

/// Volume files this thread read whole, (outside, under) the seal fence
pub fn volume_file_reads_by_fence() -> (usize, usize) {
    VOLUME_FILE_READS_BY_DEPTH.with(std::cell::Cell::get)
}

/// Side file reads this thread made, (outside, under) the seal fence
pub fn side_file_reads() -> (usize, usize) {
    SIDE_FILE_READS.with(std::cell::Cell::get)
}

pub(crate) fn side_file_read() {
    count_by_fence_depth(&SIDE_FILE_READS);
}

thread_local! {
    static SIDE_DECISIONS: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

/// The candidate positions this thread's side file walks named, and the
/// volumes its side file decisions left to the scan as too many
pub fn side_decisions() -> (usize, usize) {
    SIDE_DECISIONS.with(std::cell::Cell::get)
}

pub(crate) fn side_walk_decided(candidates: u64) {
    SIDE_DECISIONS.with(|c| {
        let (named, scans) = c.get();
        c.set((named + candidates as usize, scans));
    });
}

thread_local! {
    static EQUALITY_READERS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The side file readers this thread's equality probes took, one a volume
/// whose pages they read
pub fn equality_probe_readers() -> usize {
    EQUALITY_READERS.with(std::cell::Cell::get)
}

/// Run once on this thread when its next equality probe takes a side file
/// reader
pub fn after_equality_probe_reader_taken(hook: impl FnOnce() + 'static) {
    EQUALITY_READER_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn equality_probe_reader_taken() {
    EQUALITY_READERS.with(|n| n.set(n.get() + 1));
    run_hook(&EQUALITY_READER_HOOK);
}

pub(crate) fn set_side_decisions(decisions: (usize, usize)) {
    SIDE_DECISIONS.with(|c| c.set(decisions));
}

pub(crate) fn side_scan_decided() {
    SIDE_DECISIONS.with(|c| {
        let (named, scans) = c.get();
        c.set((named, scans + 1));
    });
}

thread_local! {
    static COLD_CLAIM_TAKEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static COLD_ONLY_CLAIMED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next cold UPDATE has claimed a
/// prepared row and not yet claimed the next one
pub fn after_cold_claim_taken(hook: impl FnOnce() + 'static) {
    COLD_CLAIM_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn cold_claim_taken() {
    let hook = COLD_CLAIM_TAKEN_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next delete by id has claimed the
/// rows only a volume holds and not yet written their delete markers
pub fn after_cold_only_rows_claimed(hook: impl FnOnce() + 'static) {
    COLD_ONLY_CLAIMED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn cold_only_rows_claimed() {
    let hook = COLD_ONLY_CLAIMED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static COLD_RECHECKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Commits on this thread that rechecked a table's keys against its volumes
pub fn cold_rechecks() -> usize {
    COLD_RECHECKS.with(std::cell::Cell::get)
}

pub(crate) fn cold_rechecked() {
    COLD_RECHECKS.with(|n| n.set(n.get() + 1));
}

/// Segment maps this thread copied to publish reloaded volumes
pub fn segment_map_clones() -> usize {
    SEGMENT_MAP_CLONES.with(std::cell::Cell::get)
}

pub(crate) fn segment_map_cloned() {
    SEGMENT_MAP_CLONES.with(|n| n.set(n.get() + 1));
}

/// Process-wide: a cold read may run on another thread. Unique indexes
/// built, candidates a built unique index named for a read, blocks decoded
static UNIQUE_INDEX_BUILDS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static UNIQUE_READ_CANDIDATES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
static BLOCK_DECODES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Unique indexes built, read candidates named, blocks decoded, so far
pub fn unique_read_counts() -> (usize, usize, usize) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        UNIQUE_INDEX_BUILDS.load(Relaxed),
        UNIQUE_READ_CANDIDATES.load(Relaxed),
        BLOCK_DECODES.load(Relaxed),
    )
}

pub(crate) fn unique_index_built() {
    UNIQUE_INDEX_BUILDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Process-wide: TEXT values looked up in a volume's dictionary for a filter
static DICTIONARY_SEARCHES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Dictionary lookups a read's filter made, so far
pub fn dictionary_searches() -> usize {
    DICTIONARY_SEARCHES.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn dictionary_searched() {
    DICTIONARY_SEARCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    DICTIONARY_SEARCHES_HERE.with(|c| c.set(c.get() + 1));
}

/// Process-wide: the most bytes a TEXT probe's key buffer held
static TEXT_PROBE_KEY_BYTES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// The most bytes a TEXT probe's key buffer held since the last reset
pub fn text_probe_key_bytes() -> usize {
    TEXT_PROBE_KEY_BYTES.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn reset_text_probe_key_bytes() {
    TEXT_PROBE_KEY_BYTES.store(0, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn text_probe_key_held(bytes: usize) {
    TEXT_PROBE_KEY_BYTES.fetch_max(bytes, std::sync::atomic::Ordering::Relaxed);
}

/// Process-wide: rows the volumes' pruning left to scan, summed
static VOLUME_ROWS_LEFT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Rows the volumes' pruning left to scan, summed so far
pub fn volume_rows_left() -> usize {
    VOLUME_ROWS_LEFT.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn volume_range_pruned(rows: usize) {
    VOLUME_ROWS_LEFT.fetch_add(rows, std::sync::atomic::Ordering::Relaxed);
}

/// Process-wide: rows a volume scanner built for its filter
static ROWS_MATERIALIZED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Rows a volume scanner built for its filter, so far
pub fn rows_materialized() -> usize {
    ROWS_MATERIALIZED.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn row_materialized() {
    ROWS_MATERIALIZED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

thread_local! {
    /// Side walks this thread still refuses when they take their reader
    static REFUSE_SIDE_WALKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Has this thread's next `count` side walks refused when they take their
/// reader
pub fn refuse_side_walks(count: usize) {
    REFUSE_SIDE_WALKS.with(|n| n.set(count));
}

pub(crate) fn side_walk_refused() -> bool {
    REFUSE_SIDE_WALKS.with(|n| {
        let left = n.get();
        n.set(left.saturating_sub(1));
        left > 0
    })
}

thread_local! {
    /// Shown-key walks this thread still refuses the copies of their key pages
    static REFUSE_KEY_COPIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Has this thread's next `count` shown-key walks refused the copies of
/// their key pages
pub fn refuse_key_copies(count: usize) {
    REFUSE_KEY_COPIES.with(|n| n.set(count));
}

pub(crate) fn key_copies_refused() -> bool {
    REFUSE_KEY_COPIES.with(|n| {
        let left = n.get();
        n.set(left.saturating_sub(1));
        left > 0
    })
}

pub(crate) fn unique_read_candidates(count: usize) {
    UNIQUE_READ_CANDIDATES.fetch_add(count, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn block_decoded() {
    BLOCK_DECODES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

thread_local! {
    static UNIQUE_INDEX_TAKEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next read has taken a built unique
/// index for its candidates and not yet searched it
pub fn on_unique_index_taken(hook: impl FnOnce() + 'static) {
    UNIQUE_INDEX_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn unique_index_taken() {
    let hook = UNIQUE_INDEX_TAKEN_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Volumes whose row ids this thread scanned to learn their order
pub fn row_id_order_scans() -> usize {
    ROW_ID_ORDER_SCANS.with(std::cell::Cell::get)
}

pub(crate) fn row_id_order_scanned() {
    ROW_ID_ORDER_SCANS.with(|n| n.set(n.get() + 1));
}

/// Sealed rows this thread's ordered top-k scans built, so far
pub fn top_k_cold_rows() -> usize {
    TOP_K_COLD_ROWS.with(std::cell::Cell::get)
}

pub(crate) fn top_k_cold_row_built() {
    TOP_K_COLD_ROWS.with(|n| n.set(n.get() + 1));
}

/// Position ranges this thread's top-k reads took from side files, so far
pub fn top_k_side_rounds() -> usize {
    TOP_K_SIDE_ROUNDS.with(std::cell::Cell::get)
}

pub(crate) fn top_k_side_round() {
    TOP_K_SIDE_ROUNDS.with(|n| n.set(n.get() + 1));
}

/// Row groups this thread's top-k reads scanned, so far
pub fn top_k_groups() -> usize {
    TOP_K_GROUPS.with(std::cell::Cell::get)
}

pub(crate) fn top_k_group_scanned() {
    TOP_K_GROUPS.with(|n| n.set(n.get() + 1));
}

/// Sealed top-k reads this thread left for the WHERE's index read, so far
pub fn top_k_index_reads() -> usize {
    TOP_K_INDEX_READS.with(std::cell::Cell::get)
}

pub(crate) fn top_k_index_read() {
    TOP_K_INDEX_READS.with(|n| n.set(n.get() + 1));
}

/// Volumes this thread's sealed top-k index reads opened a scanner on, so far
pub fn top_k_index_volumes() -> usize {
    TOP_K_INDEX_VOLUMES.with(std::cell::Cell::get)
}

pub(crate) fn top_k_index_volume_opened() {
    TOP_K_INDEX_VOLUMES.with(|n| n.set(n.get() + 1));
}

/// Times this thread's sealed top-k walks judged what they had left, so far
pub fn top_k_walk_judgments() -> usize {
    TOP_K_WALK_JUDGMENTS.with(std::cell::Cell::get)
}

pub(crate) fn top_k_walk_judged() {
    TOP_K_WALK_JUDGMENTS.with(|n| n.set(n.get() + 1));
}

thread_local! {
    static TOP_K_VOLUME_PRICED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next sealed top-k walk has priced a
/// volume's read, before it prices the next
pub fn after_top_k_volume_priced(hook: impl FnOnce() + 'static) {
    TOP_K_VOLUME_PRICED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn top_k_volume_priced() {
    let hook = TOP_K_VOLUME_PRICED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static TOP_K_VOLUME_INDEX_READ_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next sealed top-k index read has read
/// a volume's rows, before it reads the next
pub fn after_top_k_volume_index_read(hook: impl FnOnce() + 'static) {
    TOP_K_VOLUME_INDEX_READ_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn top_k_volume_index_read() {
    let hook = TOP_K_VOLUME_INDEX_READ_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static TOP_K_VOLUMES_TAKEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next top-k read has taken its volume
/// list, before it reads the volumes
pub fn after_top_k_volumes_taken(hook: impl FnOnce() + 'static) {
    TOP_K_VOLUMES_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn top_k_volumes_taken() {
    let hook = TOP_K_VOLUMES_TAKEN_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Reads this thread took again because a seal published across them
pub fn seal_retries() -> usize {
    SEAL_RETRIES.with(std::cell::Cell::get)
}

pub(crate) fn seal_retried() {
    SEAL_RETRIES.with(|n| n.set(n.get() + 1));
}

/// The most row ids one chunk of this thread's B-tree walks copied under the
/// index lock, and the largest room it had for them; resets both
pub fn take_btree_walk_chunk_max() -> (usize, usize) {
    BTREE_WALK_CHUNK.with(|c| c.replace((0, 0)))
}

pub(crate) fn btree_walk_chunk(copied: usize, capacity: usize) {
    BTREE_WALK_CHUNK.with(|c| {
        let (most, room) = c.get();
        c.set((most.max(copied), room.max(capacity)));
    });
}

/// Index values this thread's ORDER BY reads copied to sort them, so far
pub fn ordered_values_sorted_count() -> usize {
    ORDERED_VALUES_SORTED.with(std::cell::Cell::get)
}

pub(crate) fn ordered_values_sorted(count: usize) {
    ORDERED_VALUES_SORTED.with(|n| n.set(n.get() + count));
}

/// MIN and MAX aggregates this thread answered from an index's bound, so far
pub fn min_max_index_answers() -> usize {
    MIN_MAX_INDEX_ANSWERS.with(std::cell::Cell::get)
}

pub(crate) fn min_max_index_answered() {
    MIN_MAX_INDEX_ANSWERS.with(|n| n.set(n.get() + 1));
}

/// Semi-join sets and anti-joins this thread built by reading the inner
/// table of an EXISTS whole, so far
pub fn inner_table_reads() -> usize {
    INNER_TABLE_READS.with(std::cell::Cell::get)
}

pub(crate) fn inner_table_read_whole() {
    INNER_TABLE_READS.with(|n| n.set(n.get() + 1));
}

/// Row ids this thread's hot equality candidates copied out of an index,
/// counted before any are dropped for the cap, so far
pub fn equality_candidate_ids_copied_count() -> usize {
    EQUALITY_CANDIDATE_IDS_COPIED.with(std::cell::Cell::get)
}

pub(crate) fn equality_candidate_ids_copied(count: usize) {
    EQUALITY_CANDIDATE_IDS_COPIED.with(|n| n.set(n.get() + count));
}

/// Cold views this thread's row estimates took to count sealed rows, so far
pub fn estimate_cold_views() -> usize {
    ESTIMATE_COLD_VIEWS.with(std::cell::Cell::get)
}

/// Run once on this thread when a row estimate next has captured a table's
/// volumes to count sealed rows, before it counts the hot ones.
pub fn after_estimate_cold_view(hook: impl FnOnce() + 'static) {
    ESTIMATE_COLD_VIEW_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn estimate_cold_view_taken() {
    ESTIMATE_COLD_VIEWS.with(|n| n.set(n.get() + 1));
    let hook = ESTIMATE_COLD_VIEW_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// IN list keys this thread's join side estimates read to count, so far
pub fn estimate_in_keys_read() -> usize {
    ESTIMATE_IN_KEYS_READ.with(std::cell::Cell::get)
}

pub(crate) fn estimate_in_key_read() {
    ESTIMATE_IN_KEYS_READ.with(|n| n.set(n.get() + 1));
}

/// Hot rows this thread's index-walking top-k scans visited, so far
pub fn hot_top_k_visits() -> usize {
    HOT_TOP_K_VISITS.with(std::cell::Cell::get)
}

pub(crate) fn hot_top_k_visited() {
    HOT_TOP_K_VISITS.with(|n| n.set(n.get() + 1));
    let hook = HOT_TOP_K_VISIT_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static HOT_SCAN_CHECKED_HOOK: HookSlot = RefCell::new(None);
}

/// Run once on this thread when its next stepped hot scan has checked the
/// layout of the rows it took and has not yet prepared its filter
pub fn after_hot_scan_checked(hook: impl FnOnce() + 'static) {
    HOT_SCAN_CHECKED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn hot_scan_checked() {
    run_hook(&HOT_SCAN_CHECKED_HOOK);
}

thread_local! {
    static HOT_IDS_STEPPED_HOOK: HookSlot = RefCell::new(None);
}

/// Run once on this thread when a scan reading the rows of an index's ids,
/// or a LIMIT read walking an index's range, has read its first step, with
/// the store's and the index's locks let go
pub fn after_hot_ids_step(hook: impl FnOnce() + 'static) {
    HOT_IDS_STEPPED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn hot_ids_stepped() {
    run_hook(&HOT_IDS_STEPPED_HOOK);
}

thread_local! {
    static JOIN_SIDE_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next join with prepared side
/// conditions is about to open a side's table
pub fn before_join_side_opened(hook: impl FnOnce() + 'static) {
    JOIN_SIDE_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn join_side_opening() {
    run_hook(&JOIN_SIDE_HOOK);
}

thread_local! {
    static GROUPED_TABLE_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next grouped statement with prepared
/// blocks has opened their tables and is about to open its own
pub fn before_grouped_table_opened(hook: impl FnOnce() + 'static) {
    GROUPED_TABLE_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn grouped_table_opening() {
    run_hook(&GROUPED_TABLE_HOOK);
}

/// Join side reads on this thread that streamed their rows through the
/// WHERE bound to the sets the run read, so far
pub fn bound_side_reads() -> usize {
    BOUND_SIDE_READS.with(std::cell::Cell::get)
}

pub(crate) fn bound_side_read() {
    BOUND_SIDE_READS.with(|n| n.set(n.get() + 1));
}

/// Index joins on this thread whose inner fetch took the WHERE's
/// conditions on the inner table, so far
pub fn inner_fetch_filters() -> usize {
    INNER_FETCH_FILTERS.with(std::cell::Cell::get)
}

pub(crate) fn inner_fetch_filtered() {
    INNER_FETCH_FILTERS.with(|n| n.set(n.get() + 1));
}

/// Calls this thread made to an uncorrelated block for a member test, so far
pub fn kept_member_calls() -> usize {
    KEPT_MEMBER_CALLS.with(std::cell::Cell::get)
}

pub(crate) fn kept_member_called() {
    KEPT_MEMBER_CALLS.with(|n| n.set(n.get() + 1));
}

/// Rows this thread's hot scans read in steps, so far
pub fn hot_scan_step_rows() -> usize {
    HOT_SCAN_STEP_ROWS.with(std::cell::Cell::get)
}

pub(crate) fn hot_scan_stepped() {
    HOT_SCAN_STEP_ROWS.with(|n| n.set(n.get() + 1));
}

/// Row groups whose needed columns this thread's volume scanners loaded
pub fn group_cache_loads() -> usize {
    GROUP_CACHE_LOADS.with(std::cell::Cell::get)
}

pub(crate) fn group_cache_loaded() {
    GROUP_CACHE_LOADS.with(|n| n.set(n.get() + 1));
}

/// The (column, row group) blocks this thread decoded since the last call,
/// in order; taking them clears the record
pub fn take_group_column_decodes() -> Vec<(usize, usize)> {
    GROUP_COLUMN_DECODES.with(|d| std::mem::take(&mut *d.borrow_mut()))
}

pub(crate) fn group_column_decoded(col: usize, group: usize) {
    GROUP_COLUMN_DECODES.with(|d| d.borrow_mut().push((col, group)));
}

thread_local! {
    static FAILING_GROUP_DECODE: std::cell::Cell<Option<(usize, usize)>> =
        const { std::cell::Cell::new(None) };
}

/// Makes a read of the (column, row group) block `at` fail on this thread,
/// decoded or cached, as a damaged block does; None ends it
pub fn fail_group_decode(at: Option<(usize, usize)>) {
    FAILING_GROUP_DECODE.with(|f| f.set(at));
}

pub(crate) fn group_decode_fails(col: usize, group: usize) -> bool {
    FAILING_GROUP_DECODE.with(|f| f.get() == Some((col, group)))
}

thread_local! {
    static SMALL_OUTER_JOINS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static JOIN_SIDE_RUNS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static JOIN_ORDERS_DECIDED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static JOIN_ORDER_RUNS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static JOIN_ORDER_KEYS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static STREAMING_JOINS_STREAMED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static INDEX_JOIN_OUTER_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static LIMIT_HASH_LEFT_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static LIMIT_HASH_BUILD_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static LIMIT_HASH_KEYS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Key pairs this thread's streaming LIMIT joins built their hash tables
/// on, so far
pub fn limit_hash_keys() -> usize {
    LIMIT_HASH_KEYS.with(std::cell::Cell::get)
}

pub(crate) fn limit_hash_keyed(keys: usize) {
    LIMIT_HASH_KEYS.with(|n| n.set(n.get() + keys));
}

thread_local! {
    static PARALLEL_JOIN_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static PARALLEL_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Rows the parallel hash joins this thread ran made, so far
pub fn parallel_join_rows() -> usize {
    PARALLEL_JOIN_ROWS.with(std::cell::Cell::get)
}

pub(crate) fn parallel_join_made(rows: usize) {
    PARALLEL_JOIN_ROWS.with(|n| n.set(n.get() + rows));
}

/// Probes this thread's hash joins spread across threads, so far
pub fn parallel_probes() -> usize {
    PARALLEL_PROBES.with(std::cell::Cell::get)
}

#[cfg(feature = "parallel")]
pub(crate) fn parallel_probed() {
    PARALLEL_PROBES.with(|n| n.set(n.get() + 1));
}

/// Rows this thread's streaming LIMIT joins built their hash tables on, so far
pub fn limit_hash_build_rows() -> usize {
    LIMIT_HASH_BUILD_ROWS.with(std::cell::Cell::get)
}

pub(crate) fn limit_hash_build_read(rows: usize) {
    LIMIT_HASH_BUILD_ROWS.with(|n| n.set(n.get() + rows));
}

/// Streaming LIMIT joins this thread ran that built their hash table on
/// the left side, so far
pub fn limit_hash_left_builds() -> usize {
    LIMIT_HASH_LEFT_BUILDS.with(std::cell::Cell::get)
}

pub(crate) fn limit_hash_built(left: bool) {
    if left {
        LIMIT_HASH_LEFT_BUILDS.with(|n| n.set(n.get() + 1));
    }
}

/// Outer rows this thread's streaming index joins read, so far
pub fn index_join_outer_rows() -> usize {
    INDEX_JOIN_OUTER_ROWS.with(std::cell::Cell::get)
}

pub(crate) fn index_join_outer_row() {
    INDEX_JOIN_OUTER_ROWS.with(|n| n.set(n.get() + 1));
}

/// Joins this thread ran by a table's candidates for a small outer side
pub fn small_outer_joins() -> usize {
    SMALL_OUTER_JOINS.with(std::cell::Cell::get)
}

pub(crate) fn small_outer_joined() {
    SMALL_OUTER_JOINS.with(|n| n.set(n.get() + 1));
}

/// Join orders this thread decided, and runs it took in a reordered one, so far
pub fn join_orders() -> (usize, usize) {
    (
        JOIN_ORDERS_DECIDED.with(std::cell::Cell::get),
        JOIN_ORDER_RUNS.with(std::cell::Cell::get),
    )
}

/// Join order keys this thread collected, each for a decision made, so far
pub fn join_order_keys() -> usize {
    JOIN_ORDER_KEYS.with(std::cell::Cell::get)
}

pub(crate) fn join_order_key_collected() {
    JOIN_ORDER_KEYS.with(|n| n.set(n.get() + 1));
}

pub(crate) fn join_order_decided() {
    JOIN_ORDERS_DECIDED.with(|n| n.set(n.get() + 1));
}

pub(crate) fn join_order_ran() {
    JOIN_ORDER_RUNS.with(|n| n.set(n.get() + 1));
}

/// Sides this thread's two-table joins executed, so far
pub fn join_side_runs() -> usize {
    JOIN_SIDE_RUNS.with(std::cell::Cell::get)
}

pub(crate) fn join_side_ran() {
    JOIN_SIDE_RUNS.with(|n| n.set(n.get() + 1));
}

/// Streaming LIMIT joins this thread ran as they stream, without leaving
/// for the standard join, so far
pub fn streaming_joins_streamed() -> usize {
    STREAMING_JOINS_STREAMED.with(std::cell::Cell::get)
}

pub(crate) fn streaming_join_streamed() {
    STREAMING_JOINS_STREAMED.with(|n| n.set(n.get() + 1));
}

/// Run once on this thread when its next statement snapshot has read the
/// segment map and not yet the cold flag
pub fn on_cold_map_captured(hook: impl FnOnce() + 'static) {
    COLD_MAP_CAPTURED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn cold_map_captured() {
    let hook = COLD_MAP_CAPTURED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Volume loads this thread asked for and the volume files it read for
/// them, since the last reset; a load the file owner's cache answers reads none
pub fn volume_loads() -> (usize, usize) {
    (
        VOLUME_LOAD_REQUESTS.with(std::cell::Cell::get),
        VOLUME_FILE_READS.with(std::cell::Cell::get),
    )
}

pub(crate) fn volume_load_requested() {
    VOLUME_LOAD_REQUESTS.with(|n| n.set(n.get() + 1));
}

pub(crate) fn volume_file_read() {
    VOLUME_FILE_READS.with(|n| n.set(n.get() + 1));
    count_by_fence_depth(&VOLUME_FILE_READS_BY_DEPTH);
}

/// Times a volume file was opened, by every thread of the process
static VOLUME_FILE_OPENS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Volume file opens so far, process-wide
pub fn volume_file_opens() -> usize {
    VOLUME_FILE_OPENS.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn volume_file_opened() {
    VOLUME_FILE_OPENS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Reset all failpoints to disabled state
pub fn reset_all() {
    use std::sync::atomic::Ordering::Release;
    keep_deadlines();
    COMMIT_CLOCK_SHIFT.store(0, Release);
    COMMIT_LOG_CAPACITY.store(0, Release);
    WAL_WRITE_FAIL.store(false, Release);
    WAL_WRITE_PARTIAL.store(false, Release);
    WAL_CUT_FAIL.store(false, Release);
    WAL_SYNC_FAIL.store(false, Release);
    fail_wal_syncs_under(None);
    WAL_SCAN_READ_FAIL.store(false, Release);
    SNAPSHOT_WRITE_FAIL.store(false, Release);
    SNAPSHOT_SYNC_FAIL.store(false, Release);
    SNAPSHOT_RENAMES_BEFORE_FAIL.store(0, Release);
    RESTORE_LOADS_BEFORE_FAIL.store(0, Release);
    CHECKPOINT_WRITE_FAIL.store(false, Release);
    RETIRED_WAL_SYNC_FAIL.store(false, Release);
    MANIFEST_WRITE_FAIL.store(false, Release);
    SNAPSHOT_VOLUME_COPY_FAIL.store(false, Release);
    RETYPE_READS_BEFORE_FAIL.store(0, Release);
    PIN_WRITES_BEFORE_FAIL.with(|slot| slot.set(0));
    PIN_MANIFEST_FAILS.with(|slot| slot.set(false));
    SEAL_REGISTRATION_STALE_ROUNDS.store(0, Release);
    VERSION_ROOT_HOOK.with(|slot| *slot.borrow_mut() = None);
    WAL_SYNC_HOOK.with(|slot| *slot.borrow_mut() = None);
    WAL_SWAP_HOOK.with(|slot| *slot.borrow_mut() = None);
    WAL_SWAPPED_HOOK.with(|slot| *slot.borrow_mut() = None);
    RECORD_BUFFERED_HOOK.with(|slot| *slot.borrow_mut() = None);
    FAILURE_CLEANUP_HOOK.with(|slot| *slot.borrow_mut() = None);
    RETIRED_SETTLING_HOOK.with(|slot| *slot.borrow_mut() = None);
    RETIRED_AWAITED_HOOK.with(|slot| *slot.borrow_mut() = None);
    WAL_DIRECTORY_SYNC_HOOK.with(|slot| *slot.borrow_mut() = None);
    INDEXES_PUBLISHED_HOOK.with(|slot| *slot.borrow_mut() = None);
    VOLUME_LOAD_REQUESTS.with(|n| n.set(0));
    KEY_ORDER_MERGES.with(|n| n.set(0));
    ROW_ORDERS_BUILT.with(|n| n.set(0));
    COUNT_IDS_WALKED.with(|n| n.set(0));
    COUNT_BOUNDS_PROBES.with(|n| n.set(0));
    VOLUME_FILE_READS.with(|n| n.set(0));
    SEGMENT_MAP_CLONES.with(|n| n.set(0));
    COLD_MAP_CAPTURED_HOOK.with(|slot| *slot.borrow_mut() = None);
    UNIQUE_INDEX_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    STATEMENT_CAPTURED_HOOK.with(|slot| *slot.borrow_mut() = None);
    STATEMENT_INDEXES_HOOK.with(|slot| *slot.borrow_mut() = None);
    STATEMENT_VOLUMES_HOOK.with(|slot| *slot.borrow_mut() = None);
    ESTIMATE_COLD_VIEW_HOOK.with(|slot| *slot.borrow_mut() = None);
    COLD_ROUND_PREPARED_HOOK.with(|slot| *slot.borrow_mut() = None);
    IN_MEMBER_PROBED_HOOK.with(|slot| *slot.borrow_mut() = None);
    HOT_TOP_K_VISIT_HOOK.with(|slot| *slot.borrow_mut() = None);
    SEAL_VOLUMES_BUILT_HOOK.with(|slot| *slot.borrow_mut() = None);
    COMPACTION_OUTPUTS_BUILT_HOOK.with(|slot| *slot.borrow_mut() = None);
    COMPACTION_PLANNED_HOOK.with(|slot| *slot.borrow_mut() = None);
    COMPACTION_CANDIDATES_HOOK.with(|slot| *slot.borrow_mut() = None);
    SEAL_CANDIDATES_HOOK.with(|slot| *slot.borrow_mut() = None);
    SEAL_MANAGER_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    COMPACTION_PUBLISHED_HOOK.with(|slot| *slot.borrow_mut() = None);
    MANIFESTS_PERSISTED_HOOK.with(|slot| *slot.borrow_mut() = None);
    BETWEEN_COUNT_CAPTURES_HOOK.with(|slot| *slot.borrow_mut() = None);
    SEGMENTS_CLEARING_HOOK.with(|slot| *slot.borrow_mut() = None);
    TRUNCATE_COLD_CLEARED_HOOK.with(|slot| *slot.borrow_mut() = None);
    hold_volume_clock(None);
    DESTRUCTION_WAIT_HOOK.with(|slot| *slot.borrow_mut() = None);
    HOT_COLD_READS_HOOK.with(|slot| *slot.borrow_mut() = None);
    COLD_VIEW_BEGUN_HOOK.with(|slot| *slot.borrow_mut() = None);
    COLD_VIEW_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    UNSEALED_READ_HOOK.with(|slot| *slot.borrow_mut() = None);
    CLEAR_GENERATION_HOOK.with(|slot| *slot.borrow_mut() = None);
    TRUNCATE_MARKED_HOOK.with(|slot| *slot.borrow_mut() = None);
    COUNT_CAPTURED_HOOK.with(|slot| *slot.borrow_mut() = None);
    KEY_DELETE_READ_HOOK.with(|slot| *slot.borrow_mut() = None);
    GC_ROWS_REMOVED_HOOK.with(|slot| *slot.borrow_mut() = None);
    ARENA_META_CLEARED_HOOK.with(|slot| *slot.borrow_mut() = None);
    SAME_ROWS_HOLDING_HOOK.with(|slot| *slot.borrow_mut() = None);
    COLUMN_CHANGE_WAITING_HOOK.with(|slot| *slot.borrow_mut() = None);
    CHECKPOINT_CUT_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    CHECKPOINT_MANAGERS_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    CLOSE_BEGAN_HOOK.with(|slot| *slot.borrow_mut() = None);
    INDEX_GET_IDS_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    INDEX_GET_MANAGER_HOOK.with(|slot| *slot.borrow_mut() = None);
    INDEX_GET_MANAGER_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    INDEX_GET_NAME_CHECKED_HOOK.with(|slot| *slot.borrow_mut() = None);
    BLOOM_READ_HOOK.with(|slot| *slot.borrow_mut() = None);
    EQUALITY_READER_HOOK.with(|slot| *slot.borrow_mut() = None);
    KEY_READS_OFF.with(|off| off.set(false));
    fail_group_decode(None);
    WAL_LISTING_FAILS_FOR.with(|slot| *slot.borrow_mut() = None);
    CATALOG_COPIES_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    CATALOG_COPIES_WRITTEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    ADOPTION_MANIFEST_WRITTEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    ADOPTION_DIRECTORY_MOVED_HOOK.with(|slot| *slot.borrow_mut() = None);
    RETYPE_OUTPUTS_WRITTEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    RETYPE_MANIFEST_WRITTEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    READ_ONLY_AT_OPEN.with(|slot| slot.borrow_mut().clear());
    READ_ONLY_AT_OPEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    PIN_MANIFEST_WRITTEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    PIN_MANIFEST_NEXT_HOOK.with(|slot| *slot.borrow_mut() = None);
    COLUMN_PINS_NEXT_HOOK.with(|slot| *slot.borrow_mut() = None);
    ROLLBACK_LEFT_REGISTRY_HOOK.with(|slot| *slot.borrow_mut() = None);
    PIN_SOURCES_READ_HOOK.with(|slot| *slot.borrow_mut() = None);
    TIMESTAMP_CHECK_READ_FAILS.with(|slot| slot.set(false));
    ANALYZE_ROWS_COLLECTED_HOOK.with(|slot| *slot.borrow_mut() = None);
    COMMIT_COUNTED_HOOK.with(|slot| *slot.borrow_mut() = None);
    AS_OF_HOT_READ_HOOK.with(|slot| *slot.borrow_mut() = None);
    COMMIT_LOG_READ_HOOK.with(|slot| *slot.borrow_mut() = None);
    AS_OF_RESOLVING_HOOK.with(|slot| *slot.borrow_mut() = None);
    GC_ROWS_CHOSEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    SEAL_PASSED_CHANGING_HOOK.with(|slot| *slot.borrow_mut() = None);
    COLD_RECHECK_HOOK.with(|slot| *slot.borrow_mut() = None);
    TABLE_WAL_RECORDED_HOOK.with(|slot| *slot.borrow_mut() = None);
    COMMIT_FENCE_HOOK.with(|slot| *slot.borrow_mut() = None);
    INDEX_SEALED_KEYS_HOOK.with(|slot| *slot.borrow_mut() = None);
    INDEX_FILLED_HOOK.with(|slot| *slot.borrow_mut() = None);
    INDEX_SEALED_FILL_HOOK.with(|slot| *slot.borrow_mut() = None);
    INDEX_BUILD_WAITING_HOOK.with(|slot| *slot.borrow_mut() = None);
    COMMIT_WAITING_FOR_INDEX_HOOK.with(|slot| *slot.borrow_mut() = None);
    SEAL_GENERATION_HOOK.with(|slot| *slot.borrow_mut() = None);
    COMMIT_ROUND_HOOK.with(|slot| *slot.borrow_mut() = None);
    STATEMENT_ADMITTED_HOOK.with(|slot| *slot.borrow_mut() = None);
    BATCH_ROW_HOOK.with(|slot| *slot.borrow_mut() = None);
    HOT_PUBLISHED_HOOK.with(|slot| *slot.borrow_mut() = None);
    TXN_GATE_WAIT_HOOK.with(|slot| *slot.borrow_mut() = None);
    TXN_GATE_HELD_OFF_HOOK.with(|slot| *slot.borrow_mut() = None);
    COLD_ROUND_SETTLED_HOOK.with(|slot| *slot.borrow_mut() = None);
    COLD_ROUND_SNAPSHOT_HOOK.with(|slot| *slot.borrow_mut() = None);
    INSERT_COLD_SNAPSHOT_HOOK.with(|slot| *slot.borrow_mut() = None);
    INSERT_ROW_CLASSIFIED_HOOK.with(|slot| *slot.borrow_mut() = None);
    UNIQUE_READ_COLD_SNAPSHOT_HOOK.with(|slot| *slot.borrow_mut() = None);
    SELECT_TABLE_OPENED_HOOK.with(|slot| *slot.borrow_mut() = None);
    READ_PATHS.with(|paths| paths.borrow_mut().clear());
    FK_CHILD_PROBE_HOOK.with(|slot| *slot.borrow_mut() = None);
    FK_PARENT_HOLD_HOOK.with(|slot| *slot.borrow_mut() = None);
    INDEX_VISITED_HOOK.with(|slot| *slot.borrow_mut() = None);
    ADD_COLUMN_PUBLISHED_HOOK.with(|slot| *slot.borrow_mut() = None);
    SNAPSHOT_SCHEMA_WRITTEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    SNAPSHOT_CUTOFF_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    SNAPSHOT_COUNTERS_READ_HOOK.with(|slot| *slot.borrow_mut() = None);
    JOIN_INDEX_CHOSEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    JOIN_NEXT_CHUNK_HOOK.with(|slot| *slot.borrow_mut() = None);
    ALTER_DDL_GUARD_HOOK.with(|slot| *slot.borrow_mut() = None);
    INDEX_BOUND_HOT_HOOK.with(|slot| *slot.borrow_mut() = None);
    JOIN_INNER_OPENED_HOOK.with(|slot| *slot.borrow_mut() = None);
    UPDATE_BY_ROW_IDS_HOOK.with(|slot| *slot.borrow_mut() = None);
    DROP_RECORDED_HOOK.with(|slot| *slot.borrow_mut() = None);
    DROP_HOT_PUBLISHED_HOOK.with(|slot| *slot.borrow_mut() = None);
    COLD_CLAIM_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    COLD_ONLY_CLAIMED_HOOK.with(|slot| *slot.borrow_mut() = None);
    INSERT_AUTOCOMMIT_HOOK.with(|slot| *slot.borrow_mut() = None);
    COLD_RECHECKS.with(|n| n.set(0));
    TXN_GATE_LOOKUPS.with(|n| n.set(0));
    TXN_GATE_ADMISSIONS.with(|n| n.set(0));
    MISREAD_DELETE_WRITER.with(|slot| slot.set(None));
    DELETE_ROWS_PASSED_HOOK.with(|slot| *slot.borrow_mut() = None);
}

/// Deadlines a test has passed: 0 none, 1 every one, 2 plus a site's
/// number those charged at that site alone
static DEADLINES_PASSED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The charges at a site a test lets pass before its deadline does, or
/// the charges counted there
static DEADLINE_CHARGES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Modes of [`DEADLINES_PASSED`] past 1: a site's number plus one of these
const PASSED_AT: usize = 2;
const PASSED_AFTER: usize = 64;
const COUNTED_AT: usize = 128;

#[derive(Clone, Copy)]
enum DeadlineHere {
    Check,
    At(crate::common::deadline::DeadlineSite),
    After(crate::common::deadline::DeadlineSite, usize),
}

thread_local! {
    static DEADLINE_HERE: std::cell::Cell<Option<DeadlineHere>> = const { std::cell::Cell::new(None) };
}

/// Every statement with a deadline finds it passed at its next check or
/// charge, on any thread, until [`keep_deadlines`]
pub fn pass_deadlines() {
    DEADLINES_PASSED.store(1, std::sync::atomic::Ordering::Release);
}

/// A statement with a deadline on this thread alone finds it passed at a
/// check that reads the clock; charges keep their beat and pass
pub fn pass_deadline_checks_here() {
    DEADLINE_HERE.with(|here| here.set(Some(DeadlineHere::Check)));
}

/// On this thread alone, fail deadline charges at `site` and nowhere else.
pub fn pass_deadline_at_here(site: crate::common::deadline::DeadlineSite) {
    DEADLINE_HERE.with(|here| here.set(Some(DeadlineHere::At(site))));
}

/// On this thread alone, the first `charges` charges at `site` pass; after
/// them the deadline is passed at `site` and at every check
pub fn pass_deadline_after_here(site: crate::common::deadline::DeadlineSite, charges: usize) {
    DEADLINE_HERE.with(|here| here.set(Some(DeadlineHere::After(site, charges))));
}

/// A deadline an hour away, for a storage call a test passes it to
pub fn an_hour_away() -> crate::common::deadline::Deadline {
    crate::common::deadline::Deadline::after_ms(3_600_000)
}

/// Every statement with a deadline finds it passed at its next charge at
/// `site` alone, until [`keep_deadlines`]
pub fn pass_deadline_at(site: crate::common::deadline::DeadlineSite) {
    DEADLINES_PASSED.store(
        PASSED_AT + site as usize,
        std::sync::atomic::Ordering::Release,
    );
}

/// The first `charges` charges at `site` pass; after them the deadline is
/// passed at `site` and at every check, until [`keep_deadlines`]
pub fn pass_deadline_after(site: crate::common::deadline::DeadlineSite, charges: usize) {
    DEADLINE_CHARGES.store(charges, std::sync::atomic::Ordering::Release);
    DEADLINES_PASSED.store(
        PASSED_AFTER + site as usize,
        std::sync::atomic::Ordering::Release,
    );
}

/// Every charge at `site` is counted and passes, until [`keep_deadlines`];
/// [`deadline_charges`] reads the count
pub fn count_deadline_charges(site: crate::common::deadline::DeadlineSite) {
    DEADLINE_CHARGES.store(0, std::sync::atomic::Ordering::Release);
    DEADLINES_PASSED.store(
        COUNTED_AT + site as usize,
        std::sync::atomic::Ordering::Release,
    );
}

/// The charges [`count_deadline_charges`] counted
pub fn deadline_charges() -> usize {
    DEADLINE_CHARGES.load(std::sync::atomic::Ordering::Acquire)
}

/// Deadlines are read from the clock alone again, the calling thread's
/// own mode cleared too
pub fn keep_deadlines() {
    DEADLINES_PASSED.store(0, std::sync::atomic::Ordering::Release);
    DEADLINE_HERE.with(|here| here.set(None));
}

/// Whether a test passes some deadlines, so a charge reads them at once
pub(crate) fn deadline_forced() -> bool {
    match DEADLINE_HERE.with(std::cell::Cell::get) {
        Some(here) => !matches!(here, DeadlineHere::Check),
        None => DEADLINES_PASSED.load(std::sync::atomic::Ordering::Acquire) != 0,
    }
}

/// Whether a test has passed the deadline read at `site`, or at a
/// statement's step for None
pub(crate) fn deadline_passed_at(site: Option<crate::common::deadline::DeadlineSite>) -> bool {
    use std::sync::atomic::Ordering;
    if let Some(here) = DEADLINE_HERE.with(std::cell::Cell::get) {
        return match (here, site) {
            (DeadlineHere::Check, site) => site.is_none(),
            (DeadlineHere::At(at), site) => site == Some(at),
            (DeadlineHere::After(_, left), None) => left == 0,
            (DeadlineHere::After(at, left), Some(site)) if at == site => {
                if left > 0 {
                    DEADLINE_HERE.with(|here| here.set(Some(DeadlineHere::After(at, left - 1))));
                }
                left == 0
            }
            (DeadlineHere::After(..), Some(_)) => false,
        };
    }
    let at = |base: usize| site.map(|site| site as usize + base);
    match DEADLINES_PASSED.load(Ordering::Acquire) {
        0 => false,
        1 => true,
        mode if mode >= COUNTED_AT => {
            if at(COUNTED_AT) == Some(mode) {
                DEADLINE_CHARGES.fetch_add(1, Ordering::AcqRel);
            }
            false
        }
        mode if mode >= PASSED_AFTER => match site {
            None => DEADLINE_CHARGES.load(Ordering::Acquire) == 0,
            Some(_) if at(PASSED_AFTER) != Some(mode) => false,
            Some(_) => {
                let mut left = DEADLINE_CHARGES.load(Ordering::Acquire);
                loop {
                    if left == 0 {
                        return true;
                    }
                    match DEADLINE_CHARGES.compare_exchange_weak(
                        left,
                        left - 1,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => return false,
                        Err(now) => left = now,
                    }
                }
            }
        },
        mode => at(PASSED_AT) == Some(mode),
    }
}

/// RAII guard that serializes failpoint tests and resets all failpoints on drop.
/// Acquires FAILPOINT_LOCK so only one test runs at a time, and ensures
/// cleanup even if a test panics after arming a failpoint.
pub struct FailpointGuard {
    _lock: MutexGuard<'static, ()>,
}

impl FailpointGuard {
    pub fn new() -> Self {
        // If a previous test panicked while holding the lock, the Mutex is
        // poisoned. Recover by accepting the poisoned guard; reset_all()
        // below will clean up the stale flags.
        let lock = FAILPOINT_LOCK.lock();
        reset_all();
        FailpointGuard { _lock: lock }
    }
}

impl Default for FailpointGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for FailpointGuard {
    fn drop(&mut self) {
        reset_all();
    }
}
