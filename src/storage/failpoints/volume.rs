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
use std::sync::atomic::AtomicBool;

use super::mvcc::{run_hook, FlagHook, HookSlot};

thread_local! {
    static AS_OF_HOT_READ_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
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

/// The n-th file a backup snapshot renames into place fails to rename;
/// zero leaves the renames alone
pub static SNAPSHOT_RENAMES_BEFORE_FAIL: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// A table manifest's write fails.
pub static MANIFEST_WRITE_FAIL: AtomicBool = AtomicBool::new(false);

thread_local! {
    static MANIFEST_WRITE_FAIL_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Fail manifest writes on the calling thread alone until cleared.
pub fn fail_manifest_writes_here(fail: bool) {
    MANIFEST_WRITE_FAIL_HERE.set(fail);
}

#[cfg(feature = "test-failpoints")]
pub(crate) fn manifest_write_fails() -> bool {
    MANIFEST_WRITE_FAIL_HERE.get() || MANIFEST_WRITE_FAIL.load(std::sync::atomic::Ordering::Acquire)
}

/// The n-th volume a column type change reads fails to read; zero leaves
/// the reads alone
pub static RETYPE_READS_BEFORE_FAIL: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

pub(crate) fn retype_read_fails() -> bool {
    counted_down(&RETYPE_READS_BEFORE_FAIL)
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
    static BETWEEN_COUNT_CAPTURES_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static SEGMENTS_CLEARING_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static TRUNCATE_COLD_CLEARED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static DESTRUCTION_WAIT_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static HOT_COLD_READS_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static BEFORE_COLD_VIEW_HOOK: HookSlot = RefCell::new(None);
    static COLD_VIEW_BEGUN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static COLD_VIEW_TAKEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static UNSEALED_READ_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static CLEAR_GENERATION_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static TRUNCATE_MARKED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static TRUNCATE_RECORDED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static COUNT_CAPTURED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static BLOOM_READ_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static EQUALITY_READER_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static ADOPTION_MANIFEST_WRITTEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static ADOPTION_DIRECTORY_MOVED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static RETYPE_OUTPUTS_WRITTEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static RETYPE_MANIFEST_WRITTEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static SEAL_PASSED_CHANGING_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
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

/// Run once on this thread when its next TRUNCATE took the rows away and
/// has not logged itself yet
pub fn before_truncate_recorded(hook: impl FnOnce() + 'static) {
    TRUNCATE_RECORDED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn truncate_record_next() {
    let hook = TRUNCATE_RECORDED_HOOK.with(|slot| slot.borrow_mut().take());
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

/// Run once on this thread when its next aggregate over the volumes is about
/// to ask for the lock on their tombstones
pub fn before_cold_view(hook: impl FnOnce() + 'static) {
    BEFORE_COLD_VIEW_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn cold_view_asked() {
    run_hook(&BEFORE_COLD_VIEW_HOOK);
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

/// Tables of tombstones built anew since the process began: as one grew, as
/// entries left one a reader held, as one entry in such a table took a new
/// sequence
pub static TOMBSTONE_REBUILDS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

thread_local! {
    static TOMBSTONES_GROWN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next commit put a larger table of
/// tombstones in place and not yet added its own, the lock on them held
pub fn after_tombstones_grown(hook: impl FnOnce() + 'static) {
    TOMBSTONES_GROWN_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn tombstones_grown() {
    let hook = TOMBSTONES_GROWN_HOOK.with(|slot| slot.borrow_mut().take());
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
    static COLD_UPDATE_ROWS_WALKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static COLD_DELETE_ROWS_WALKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static WRITE_HOT_ID_GATHERS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static COLUMNS_DECODED_WHOLE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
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

/// Run once on this thread when its next unordered LIMIT read, or read of a
/// key's first row past a time, has taken its hot rows and not yet its cold
/// volume list, so a test can seal inside that window.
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
    static SEAL_TOMBSTONES_CLEARED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next seal, under the table's fence, has
/// cleared the tombstones of the rows it sealed
pub fn in_seal_after_tombstones_cleared(hook: impl FnOnce() + 'static) {
    SEAL_TOMBSTONES_CLEARED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn seal_tombstones_cleared() {
    let hook = SEAL_TOMBSTONES_CLEARED_HOOK.with(|slot| slot.borrow_mut().take());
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
    static SCAN_PATHS_TAKEN: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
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

thread_local! {
    static PROOF_PATHS_TAKEN: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// The name of everything a storage aggregate leaves unread by a zone map's proof
pub fn proof_paths() -> Vec<&'static str> {
    crate::storage::scan_path::ProofPath::ALL
        .iter()
        .map(|path| path.name())
        .collect()
}

/// The proof paths this thread's statements took since the last call
pub fn take_proof_paths() -> Vec<&'static str> {
    let taken = PROOF_PATHS_TAKEN.with(|taken| taken.replace(0));
    crate::storage::scan_path::ProofPath::ALL
        .iter()
        .filter(|path| taken & (1 << **path as u32) != 0)
        .map(|path| path.name())
        .collect()
}

pub(crate) fn proof_paths_marked(marked: u32) {
    PROOF_PATHS_TAKEN.with(|taken| taken.set(taken.get() | marked));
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
    static MANY_VOLUMES_ROOM_MADE_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next fetch of sealed rows by id has made
/// room to list many volumes and has not yet taken the manifest lock again
pub fn after_many_volumes_room_made(hook: impl FnOnce() + 'static) {
    MANY_VOLUMES_ROOM_MADE_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn many_volumes_room_made() {
    run_hook(&MANY_VOLUMES_ROOM_MADE_HOOK);
}

thread_local! {
    static ROW_ORDER_ASKED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when a volume next finds out whether its ids
/// ascend, before it reads or sorts anything for it
pub fn when_row_order_is_asked(hook: impl FnOnce() + 'static) {
    ROW_ORDER_ASKED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn row_order_asked() {
    run_hook(&ROW_ORDER_ASKED_HOOK);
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
    static INDEX_BOUND_HOT_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next index MIN or MAX over hot and
/// sealed rows has read the hot bound and is about to read the volumes
pub fn after_index_bound_hot(hook: impl FnOnce() + 'static) {
    INDEX_BOUND_HOT_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn index_bound_hot_read() {
    run_hook(&INDEX_BOUND_HOT_HOOK);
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
    static VOLUME_LOAD_REQUESTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static VOLUME_FILE_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static SEGMENT_MAP_CLONES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static ROW_ID_ORDER_SCANS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static TOP_K_COLD_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static TOP_K_SIDE_ROUNDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static HIDDEN_ROW_MARKINGS:std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static TOP_K_GROUPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static TOP_K_INDEX_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static TOP_K_INDEX_VOLUMES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static TOP_K_WALK_JUDGMENTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static SEAL_RETRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static ESTIMATE_COLD_VIEWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static ESTIMATE_COLD_VIEW_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static GROUP_CACHE_LOADS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static GROUP_CACHE_LOCKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    #[cfg(feature = "test-failpoints")]
    static GROUP_CACHE_READS: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
    static GROUP_COLUMN_DECODES: RefCell<Vec<(usize, usize)>> = const { RefCell::new(Vec::new()) };
    static COLD_MAP_CAPTURED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

thread_local! {
    static STATEMENT_CAPTURED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static COLD_ROUND_PREPARED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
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

/// A hook and the number of batch rows written it runs at
type BatchRowHook = (usize, Box<dyn FnOnce()>);

thread_local! {
    static STATEMENT_ADMITTED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static BATCH_ROW_HOOK: RefCell<Option<BatchRowHook>> = RefCell::new(None);
    static HOT_PUBLISHED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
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
    static LIVE_VOLUME_LOADS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static BLOCK_STORE_DROPS: std::cell::Cell<(usize, usize)> =
        const { std::cell::Cell::new((0, 0)) };
    static INDEX_SEALED_KEYS_HOOK: HookSlot = RefCell::new(None);
    static INDEX_SEALED_FILL_HOOK: HookSlot = RefCell::new(None);
    static SEAL_GENERATION_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static RECHECK_FENCE_SECTION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static PENDING_SET_LOCKED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static VOLUME_FILE_DROPS: std::cell::Cell<(usize, usize)> =
        const { std::cell::Cell::new((0, 0)) };
}

/// Run once on this thread when a unique index it builds on a table with
/// volumes has read the sealed rows' keys, before commits are held off
pub fn on_index_sealed_keys_read(hook: impl FnOnce() + 'static) {
    INDEX_SEALED_KEYS_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn index_sealed_keys_read() {
    run_hook(&INDEX_SEALED_KEYS_HOOK);
}

/// Run once on this thread when an HNSW index it builds is about to take
/// the sealed rows, the hot rows in it and commits held off
pub fn on_index_sealed_fill(hook: impl FnOnce() + 'static) {
    INDEX_SEALED_FILL_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn index_sealed_fill() {
    run_hook(&INDEX_SEALED_FILL_HOOK);
}

/// Run once on this thread when its seal has moved the seal generation and
/// not yet marked the table as having segments
pub fn after_seal_generation_moved(hook: impl FnOnce() + 'static) {
    SEAL_GENERATION_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn seal_generation_moved() {
    run_hook(&SEAL_GENERATION_HOOK);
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
    static COLD_ROUND_SETTLED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static COLD_ROUND_SNAPSHOT_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static SETTLED_VOLUMES_READ_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next cold round has read the volumes of
/// the settled state and still holds the seal fence
pub fn after_settled_volumes_read(hook: impl FnOnce() + 'static) {
    SETTLED_VOLUMES_READ_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn settled_volumes_read() {
    run_hook(&SETTLED_VOLUMES_READ_HOOK);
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
    static KEPT_AT_FENCE_ENDS: std::cell::Cell<(usize, usize)> =
        const { std::cell::Cell::new((0, 0)) };
    static KEPT_MAPS_COMPARED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static KEPT_MAPS_LET_GO_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static BLOCK_FILE_READS: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
    static VOLUME_FILE_READS_BY_DEPTH: std::cell::Cell<(usize, usize)> =
        const { std::cell::Cell::new((0, 0)) };
    static SIDE_FILE_READS: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

/// Cold rounds this thread's UPDATEs prepared outside the seal fence
pub fn cold_rounds() -> usize {
    COLD_ROUNDS.with(std::cell::Cell::get)
}

/// Whether this thread holds the read side of a table's seal fence now
pub fn under_seal_fence() -> bool {
    crate::storage::held::under_fence()
}

/// What this thread kept until its outermost seal fences ended: (segment maps,
/// files and volumes without one kept apart from a map)
pub fn kept_at_fence_ends() -> (usize, usize) {
    KEPT_AT_FENCE_ENDS.with(std::cell::Cell::get)
}

pub(crate) fn kept_until_fence_end(maps: usize, files: usize) {
    KEPT_AT_FENCE_ENDS.with(|n| n.set((n.get().0 + maps, n.get().1 + files)));
}

/// Times this thread walked a segment map for files it does not keep yet
#[cfg(test)]
pub(crate) fn kept_maps_compared() -> usize {
    KEPT_MAPS_COMPARED.with(std::cell::Cell::get)
}

pub(crate) fn kept_map_compared() {
    KEPT_MAPS_COMPARED.with(|n| n.set(n.get() + 1));
}

/// Run once on this thread when it next lets go of the segment maps it kept
/// for the end of its outermost seal fence, before the first of them goes
pub fn before_kept_maps_go(hook: impl FnOnce() + 'static) {
    KEPT_MAPS_LET_GO_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn kept_maps_let_go() {
    run_hook(&KEPT_MAPS_LET_GO_HOOK);
}

/// One more read in `counter`, as (outside, under) the seal fence
fn count_by_fence_depth(counter: &'static std::thread::LocalKey<std::cell::Cell<(usize, usize)>>) {
    let under = under_seal_fence();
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

thread_local! {
    static CLAIM_VOLUMES_TAKEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next claim has taken the volumes it
/// looks for its rows in and not yet looked in one
pub fn after_claim_volumes_taken(hook: impl FnOnce() + 'static) {
    CLAIM_VOLUMES_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn claim_volumes_taken() {
    run_hook(&CLAIM_VOLUMES_TAKEN_HOOK);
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

/// Rows the volumes' pruning left to one thread's reads, also where workers
/// scan them for it
#[derive(Clone, Default)]
pub(crate) struct VolumeRowsLeft(std::sync::Arc<std::sync::atomic::AtomicUsize>);

thread_local! {
    static VOLUME_ROWS_LEFT: VolumeRowsLeft = VolumeRowsLeft::default();
}

impl VolumeRowsLeft {
    /// The count of this thread, taken before a read hands work to others
    pub(crate) fn here() -> Self {
        VOLUME_ROWS_LEFT.with(Clone::clone)
    }

    pub(crate) fn add(&self, rows: usize) {
        self.0.fetch_add(rows, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Rows the volumes' pruning left this thread's reads to scan, summed so far
pub fn volume_rows_left() -> usize {
    let left = VolumeRowsLeft::here();
    left.0.load(std::sync::atomic::Ordering::Relaxed)
}

thread_local! {
    static KEY_VERSIONS_ASKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Versions this thread's reads of a key's first row past a time have asked
/// for their time since the last call
pub fn take_key_versions_asked() -> usize {
    KEY_VERSIONS_ASKED.with(|asked| asked.take())
}

pub(crate) fn key_version_asked() {
    KEY_VERSIONS_ASKED.with(|asked| asked.set(asked.get() + 1));
}

thread_local! {
    static LATER_VOLUMES_ASKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Volumes this thread's reads of a key's first row past a time have asked,
/// from an earlier volume, whether they may hold the key since the last call
pub fn take_later_volumes_asked() -> usize {
    LATER_VOLUMES_ASKED.with(|asked| asked.take())
}

pub(crate) fn later_volume_asked() {
    LATER_VOLUMES_ASKED.with(|asked| asked.set(asked.get() + 1));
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
    static EVICTION_PASS_HOOK: HookSlot = RefCell::new(None);
    static VOLUMES_WARMED_HOOK: HookSlot = RefCell::new(None);
}

/// Run once on this thread when its engine's next eviction pass has taken
/// its number and not yet reached a table
pub fn after_eviction_pass_numbered(hook: impl FnOnce() + 'static) {
    EVICTION_PASS_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn eviction_pass_numbered() {
    run_hook(&EVICTION_PASS_HOOK);
}

/// Run once on this thread when its next eviction pass has built the warm
/// forms of the volumes it picked and not yet published them
pub fn before_warm_publication(hook: impl FnOnce() + 'static) {
    VOLUMES_WARMED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn volumes_warmed() {
    run_hook(&VOLUMES_WARMED_HOOK);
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

/// How many times this thread marked the rows a read passes over in bits, so
/// far
pub fn hidden_row_markings() -> usize {
    HIDDEN_ROW_MARKINGS.with(std::cell::Cell::get)
}

pub(crate) fn hidden_rows_marked() {
    HIDDEN_ROW_MARKINGS.with(|n| n.set(n.get() + 1));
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

/// Row groups whose needed columns this thread's volume scanners loaded
pub fn group_cache_loads() -> usize {
    GROUP_CACHE_LOADS.with(std::cell::Cell::get)
}

pub(crate) fn group_cache_loaded() {
    GROUP_CACHE_LOADS.with(|n| n.set(n.get() + 1));
}

/// Times this thread took the decoded group cache's lock
pub fn group_cache_locks() -> usize {
    GROUP_CACHE_LOCKS.with(std::cell::Cell::get)
}

pub(crate) fn group_cache_locked() {
    // A store dropped with the thread's locals takes the lock too
    let _ = GROUP_CACHE_LOCKS.try_with(|n| n.set(n.get() + 1));
}

/// Hits and misses in the decoded group cache on this thread.
#[cfg(feature = "test-failpoints")]
pub fn group_cache_reads() -> (u64, u64) {
    GROUP_CACHE_READS.with(std::cell::Cell::get)
}

#[cfg(feature = "test-failpoints")]
pub(crate) fn group_cache_read(hits: u64, misses: u64) {
    GROUP_CACHE_READS.with(|n| {
        let (old_hits, old_misses) = n.get();
        n.set((old_hits + hits, old_misses + misses));
    });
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

#[cfg(feature = "test-failpoints")]
thread_local! {
    static THREAD_VOLUME_FILE_OPENS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Volume file opens so far, process-wide
pub fn volume_file_opens() -> usize {
    VOLUME_FILE_OPENS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Volume file opens so far on the calling thread.
#[cfg(feature = "test-failpoints")]
pub fn thread_volume_file_opens() -> usize {
    THREAD_VOLUME_FILE_OPENS.with(std::cell::Cell::get)
}

pub(crate) fn volume_file_opened() {
    VOLUME_FILE_OPENS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    #[cfg(feature = "test-failpoints")]
    let _ = THREAD_VOLUME_FILE_OPENS.try_with(|n| n.set(n.get() + 1));
}

pub(super) fn reset() {
    use std::sync::atomic::Ordering::Release;
    SNAPSHOT_RENAMES_BEFORE_FAIL.store(0, Release);
    RESTORE_LOADS_BEFORE_FAIL.store(0, Release);
    MANIFEST_WRITE_FAIL.store(false, Release);
    fail_manifest_writes_here(false);
    RETYPE_READS_BEFORE_FAIL.store(0, Release);
    SEAL_REGISTRATION_STALE_ROUNDS.store(0, Release);
    VOLUME_LOAD_REQUESTS.with(|n| n.set(0));
    KEY_ORDER_MERGES.with(|n| n.set(0));
    ROW_ORDERS_BUILT.with(|n| n.set(0));
    COUNT_IDS_WALKED.with(|n| n.set(0));
    COUNT_BOUNDS_PROBES.with(|n| n.set(0));
    VOLUME_FILE_READS.with(|n| n.set(0));
    SEGMENT_MAP_CLONES.with(|n| n.set(0));
    COLD_MAP_CAPTURED_HOOK.with(|slot| *slot.borrow_mut() = None);
    EVICTION_PASS_HOOK.with(|slot| *slot.borrow_mut() = None);
    VOLUMES_WARMED_HOOK.with(|slot| *slot.borrow_mut() = None);
    UNIQUE_INDEX_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    STATEMENT_CAPTURED_HOOK.with(|slot| *slot.borrow_mut() = None);
    ESTIMATE_COLD_VIEW_HOOK.with(|slot| *slot.borrow_mut() = None);
    COLD_ROUND_PREPARED_HOOK.with(|slot| *slot.borrow_mut() = None);
    SEAL_VOLUMES_BUILT_HOOK.with(|slot| *slot.borrow_mut() = None);
    COMPACTION_OUTPUTS_BUILT_HOOK.with(|slot| *slot.borrow_mut() = None);
    COMPACTION_PLANNED_HOOK.with(|slot| *slot.borrow_mut() = None);
    COMPACTION_CANDIDATES_HOOK.with(|slot| *slot.borrow_mut() = None);
    SEAL_CANDIDATES_HOOK.with(|slot| *slot.borrow_mut() = None);
    SEAL_MANAGER_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    COMPACTION_PUBLISHED_HOOK.with(|slot| *slot.borrow_mut() = None);
    BETWEEN_COUNT_CAPTURES_HOOK.with(|slot| *slot.borrow_mut() = None);
    SEGMENTS_CLEARING_HOOK.with(|slot| *slot.borrow_mut() = None);
    TRUNCATE_COLD_CLEARED_HOOK.with(|slot| *slot.borrow_mut() = None);
    hold_volume_clock(None);
    DESTRUCTION_WAIT_HOOK.with(|slot| *slot.borrow_mut() = None);
    HOT_COLD_READS_HOOK.with(|slot| *slot.borrow_mut() = None);
    BEFORE_COLD_VIEW_HOOK.with(|slot| *slot.borrow_mut() = None);
    COLD_VIEW_BEGUN_HOOK.with(|slot| *slot.borrow_mut() = None);
    COLD_VIEW_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    UNSEALED_READ_HOOK.with(|slot| *slot.borrow_mut() = None);
    CLEAR_GENERATION_HOOK.with(|slot| *slot.borrow_mut() = None);
    TRUNCATE_MARKED_HOOK.with(|slot| *slot.borrow_mut() = None);
    TRUNCATE_RECORDED_HOOK.with(|slot| *slot.borrow_mut() = None);
    COUNT_CAPTURED_HOOK.with(|slot| *slot.borrow_mut() = None);
    BLOOM_READ_HOOK.with(|slot| *slot.borrow_mut() = None);
    EQUALITY_READER_HOOK.with(|slot| *slot.borrow_mut() = None);
    fail_group_decode(None);
    ADOPTION_MANIFEST_WRITTEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    ADOPTION_DIRECTORY_MOVED_HOOK.with(|slot| *slot.borrow_mut() = None);
    RETYPE_OUTPUTS_WRITTEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    RETYPE_MANIFEST_WRITTEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    TIMESTAMP_CHECK_READ_FAILS.with(|slot| slot.set(false));
    AS_OF_HOT_READ_HOOK.with(|slot| *slot.borrow_mut() = None);
    SEAL_PASSED_CHANGING_HOOK.with(|slot| *slot.borrow_mut() = None);
    INDEX_SEALED_KEYS_HOOK.with(|slot| *slot.borrow_mut() = None);
    INDEX_SEALED_FILL_HOOK.with(|slot| *slot.borrow_mut() = None);
    SEAL_GENERATION_HOOK.with(|slot| *slot.borrow_mut() = None);
    STATEMENT_ADMITTED_HOOK.with(|slot| *slot.borrow_mut() = None);
    BATCH_ROW_HOOK.with(|slot| *slot.borrow_mut() = None);
    HOT_PUBLISHED_HOOK.with(|slot| *slot.borrow_mut() = None);
    COLD_ROUND_SETTLED_HOOK.with(|slot| *slot.borrow_mut() = None);
    COLD_ROUND_SNAPSHOT_HOOK.with(|slot| *slot.borrow_mut() = None);
    SETTLED_VOLUMES_READ_HOOK.with(|slot| *slot.borrow_mut() = None);
    INSERT_COLD_SNAPSHOT_HOOK.with(|slot| *slot.borrow_mut() = None);
    INSERT_ROW_CLASSIFIED_HOOK.with(|slot| *slot.borrow_mut() = None);
    READ_PATHS.with(|paths| paths.borrow_mut().clear());
    INDEX_BOUND_HOT_HOOK.with(|slot| *slot.borrow_mut() = None);
    COLD_CLAIM_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    CLAIM_VOLUMES_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    KEPT_MAPS_LET_GO_HOOK.with(|slot| *slot.borrow_mut() = None);
    ROW_ORDER_ASKED_HOOK.with(|slot| *slot.borrow_mut() = None);
}
