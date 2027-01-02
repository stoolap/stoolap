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

use std::cell::RefCell;
use std::sync::atomic::AtomicBool;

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

/// The copy of a snapshot's volume file into volumes/ fails, after its
/// table directory was made
pub static SNAPSHOT_VOLUME_COPY_FAIL: AtomicBool = AtomicBool::new(false);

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

type CutRootHook = (String, Box<dyn FnOnce()>);

thread_local! {
    static CUT_ROOT_HOOK: RefCell<Option<CutRootHook>> = RefCell::new(None);
}

/// Run once on this thread when a checkpoint that asks whether `table` holds
/// a row its cut must wait for has copied the version root it reads
pub fn after_cut_root(table: &str, hook: impl FnOnce() + 'static) {
    CUT_ROOT_HOOK.with(|slot| *slot.borrow_mut() = Some((table.to_string(), Box::new(hook))));
}

pub(crate) fn cut_root_captured(table: &str) {
    let hook = CUT_ROOT_HOOK.with(|slot| slot.borrow_mut().take_if(|(name, _)| name == table));
    if let Some((_, hook)) = hook {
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

pub(super) type FlagHook = Box<dyn FnOnce(bool)>;

thread_local! {
    static KEY_DELETE_READ_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static MISREAD_DELETE_WRITER: std::cell::Cell<Option<i64>> = const { std::cell::Cell::new(None) };
    static GC_ROWS_REMOVED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static ARENA_META_CLEARED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static SAME_ROWS_HOLDING_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static COLUMN_CHANGE_WAITING_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static ADD_COLUMN_PUBLISHED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static INDEX_GET_IDS_TAKEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static INDEX_GET_MANAGER_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static INDEX_GET_NAME_CHECKED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static INDEX_GET_MANAGER_TAKEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static PIN_MANIFEST_WRITTEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static PIN_MANIFEST_NEXT_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static ROLLBACK_LEFT_REGISTRY_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static PIN_SOURCES_READ_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static COMMIT_COUNTED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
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

/// Run once on this thread when its next ADD COLUMN has published the
/// schema and has not yet recorded the change or laid out the rows
pub fn after_add_column_published(hook: impl FnOnce() + 'static) {
    ADD_COLUMN_PUBLISHED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn add_column_published() {
    run_hook(&ADD_COLUMN_PUBLISHED_HOOK);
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

thread_local! {
    static HOT_INDEX_IDS_READ: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static HOT_INDEX_ROWS_READ: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static LOCAL_ROWS_ADDED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The transaction's own rows indexed reads on this thread added to what
/// the committed indexes gave
pub fn local_rows_added() -> usize {
    LOCAL_ROWS_ADDED.with(std::cell::Cell::get)
}

pub(crate) fn local_rows_add(n: usize) {
    LOCAL_ROWS_ADDED.with(|c| c.set(c.get() + n));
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
    static UNIQUE_FOUND_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static COMMIT_CAPTURE_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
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
    static INDEX_VISITED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static SNAPSHOT_SCHEMA_WRITTEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static SNAPSHOT_CUTOFF_TAKEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static SNAPSHOT_COUNTERS_READ_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static STATUS_RUN_CHECKED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static COMMIT_SEQ_TAKEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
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

pub(crate) type HookSlot = RefCell<Option<Box<dyn FnOnce()>>>;

pub(crate) fn run_hook(slot: &'static std::thread::LocalKey<HookSlot>) {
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

/// Run once on this thread when its next walk of a store's index map,
/// holding the map's read lock, reaches an index
pub fn on_index_visited(hook: impl FnOnce() + 'static) {
    INDEX_VISITED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn index_visited() {
    run_hook(&INDEX_VISITED_HOOK);
}

thread_local! {
    static REMOVAL_HISTORY_READS: std::cell::Cell<[usize; 4]> = const { std::cell::Cell::new([0; 4]) };
    static REMOVAL_HISTORY_READ_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static KEY_PAGE_READ_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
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

/// Run once on this thread when its next read of a key AS OF has searched
/// the bounds of the key's id pages and has not yet read the ids between two
pub fn before_key_page_read(hook: impl FnOnce() + 'static) {
    KEY_PAGE_READ_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn key_page_read_next() {
    run_hook(&KEY_PAGE_READ_HOOK);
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
}

pub(crate) fn view_index_lookup_answered() {
    VIEW_INDEX_LOOKUPS.with(|n| n.set(n.get() + 1));
}

/// Index lookups a scan answered under a statement view on this thread
pub fn view_index_lookups() -> usize {
    VIEW_INDEX_LOOKUPS.with(|n| n.get())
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

type VersionedStageHook = Box<dyn FnOnce() -> crate::core::Result<()>>;

thread_local! {
    static VERSIONING_CUT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static VERSIONING_SETTLED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static VERSIONING_RECORDED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static VERSIONING_PUBLISHED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static VERSIONED_TURN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static VERSIONED_STAMP_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static STAMP_WAIT_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static VERSIONED_STAGED_HOOK: RefCell<Option<VersionedStageHook>> = RefCell::new(None);
}

/// This thread's next statement that begins a table's history or adds a
/// column to it fails with its records in the log and their marker not
pub fn cut_next_versioning_before_marker() {
    VERSIONING_CUT.with(|cut| cut.set(true));
}

pub(crate) fn versioning_cut_before_marker() -> bool {
    VERSIONING_CUT.with(|cut| cut.replace(false))
}

/// Run once on this thread when its next ADD SYSTEM VERSIONING has waited
/// for the commits begun on the table and has not yet taken its stamp
pub fn before_versioning_stamp(hook: impl FnOnce() + 'static) {
    VERSIONING_SETTLED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn versioning_settled() {
    let hook = VERSIONING_SETTLED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next statement that begins a table's
/// history or adds a column to it has logged that and has not yet published
/// the tables
pub fn after_versioning_recorded(hook: impl FnOnce() + 'static) {
    VERSIONING_RECORDED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn versioning_recorded() {
    let hook = VERSIONING_RECORDED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Run once on this thread when its next ADD SYSTEM VERSIONING has
/// published one of the two tables and not yet the other
pub fn between_versioning_publications(hook: impl FnOnce() + 'static) {
    VERSIONING_PUBLISHED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn versioning_published() {
    let hook = VERSIONING_PUBLISHED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// Runs before this thread next waits for the versioned turn, for a commit
/// or for a statement that changes a history.
pub fn before_versioned_turn(hook: impl FnOnce() + 'static) {
    VERSIONED_TURN_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn versioned_turn_next() {
    if let Some(hook) = VERSIONED_TURN_HOOK.with(|slot| slot.borrow_mut().take()) {
        hook();
    }
}

/// Runs after the stamp is taken, outside the registry lock and before staging history.
pub fn after_versioned_stamp(hook: impl FnOnce() + 'static) {
    VERSIONED_STAMP_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn versioned_stamp_taken() {
    if let Some(hook) = VERSIONED_STAMP_HOOK.with(|slot| slot.borrow_mut().take()) {
        hook();
    }
}

/// Run once on this thread when its next AS OF read is about to wait for
/// the versioned commit in flight
pub fn before_stamp_wait(hook: impl FnOnce() + 'static) {
    STAMP_WAIT_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn stamp_waited_for() {
    if let Some(hook) = STAMP_WAIT_HOOK.with(|slot| slot.borrow_mut().take()) {
        hook();
    }
}

/// Runs after the next versioned commit stages its images, before publication.
pub fn after_versioned_stage(hook: impl FnOnce() -> crate::core::Result<()> + 'static) {
    VERSIONED_STAGED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn versioned_staged() -> crate::core::Result<()> {
    VERSIONED_STAGED_HOOK
        .with(|slot| slot.borrow_mut().take())
        .map_or(Ok(()), |hook| hook())
}

thread_local! {
    static INDEXES_PUBLISHED_HOOK:RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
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
    static RAW_PUBLICATION_RESERVED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static RAW_PUBLICATION_MADE_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Runs once the next direct publication has reserved its place and released the registry lock.
pub fn after_raw_publication_reserved(hook: impl FnOnce() + 'static) {
    RAW_PUBLICATION_RESERVED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn raw_publication_reserved() {
    if let Some(hook) = RAW_PUBLICATION_RESERVED_HOOK.with(|slot| slot.borrow_mut().take()) {
        hook();
    }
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
    static TXN_STORE_LISTING_HOOK: HookSlot = RefCell::new(None);
    static TXN_STORE_PUBLISHED_HOOK:RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next table open has found the table by
/// its name and is about to list a new transaction-local store over it
pub fn before_txn_store_listed(hook: impl FnOnce() + 'static) {
    TXN_STORE_LISTING_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn txn_store_listing() {
    run_hook(&TXN_STORE_LISTING_HOOK);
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

#[cfg(feature = "parallel")]
thread_local! {
    static COUNT_SHARED_OUT_HOOK: HookSlot = RefCell::new(None);
}

/// Run once on this thread when its next count of row ids is about to wait
/// for the thread pool
#[cfg(feature = "parallel")]
pub fn before_count_shared_out(hook: impl FnOnce() + 'static) {
    COUNT_SHARED_OUT_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

#[cfg(feature = "parallel")]
pub(crate) fn count_shared_out() {
    run_hook(&COUNT_SHARED_OUT_HOOK);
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
    static HOT_TOP_K_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static HOT_SCAN_STEP_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static ORDERED_VALUES_SORTED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static EQUALITY_CANDIDATE_IDS_COPIED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static BTREE_WALK_CHUNK: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

thread_local! {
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

thread_local! {
    static TABLE_WAL_RECORDED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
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
    static COMMIT_FENCE_HOOK: RefCell<Option<Box<dyn FnMut()>>> = RefCell::new(None);
    static PARKED_UNDO_HOOK: HookSlot = RefCell::new(None);
    static INDEX_FILLED_HOOK: HookSlot = RefCell::new(None);
    static INDEX_BUILD_WAITING_HOOK: HookSlot = RefCell::new(None);
    static COMMIT_WAITING_FOR_INDEX_HOOK: HookSlot = RefCell::new(None);
    static WAITING_FOR_COMMITS_HOOK: HookSlot = RefCell::new(None);
    static COMMIT_ROUND_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static RECHECK_STORE_LOCKED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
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

/// Run once on this thread when a change it makes finds a commit counted
/// on the table, before it waits for the commit
pub fn on_waiting_for_commits(hook: impl FnOnce() + 'static) {
    WAITING_FOR_COMMITS_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn waiting_for_commits() {
    run_hook(&WAITING_FOR_COMMITS_HOOK);
}

/// Run once on this thread when its commit dropped a cold recheck round
/// whose seal generation moved, before the next round begins
pub fn after_commit_round_moved(hook: impl FnOnce() + 'static) {
    COMMIT_ROUND_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn commit_round_moved() {
    run_hook(&COMMIT_ROUND_HOOK);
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
    static COLD_ONLY_CLAIMED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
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

/// Row ids this thread's hot equality candidates copied out of an index,
/// counted before any are dropped for the cap, so far
pub fn equality_candidate_ids_copied_count() -> usize {
    EQUALITY_CANDIDATE_IDS_COPIED.with(std::cell::Cell::get)
}

pub(crate) fn equality_candidate_ids_copied(count: usize) {
    EQUALITY_CANDIDATE_IDS_COPIED.with(|n| n.set(n.get() + count));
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

/// Rows this thread's hot scans read in steps, so far
pub fn hot_scan_step_rows() -> usize {
    HOT_SCAN_STEP_ROWS.with(std::cell::Cell::get)
}

pub(crate) fn hot_scan_stepped() {
    HOT_SCAN_STEP_ROWS.with(|n| n.set(n.get() + 1));
}

pub(super) fn reset() {
    use std::sync::atomic::Ordering::Release;
    SNAPSHOT_VOLUME_COPY_FAIL.store(false, Release);
    PIN_WRITES_BEFORE_FAIL.with(|slot| slot.set(0));
    PIN_MANIFEST_FAILS.with(|slot| slot.set(false));
    VERSION_ROOT_HOOK.with(|slot| *slot.borrow_mut() = None);
    CUT_ROOT_HOOK.with(|slot| *slot.borrow_mut() = None);
    INDEXES_PUBLISHED_HOOK.with(|slot| *slot.borrow_mut() = None);
    RAW_PUBLICATION_RESERVED_HOOK.with(|slot| *slot.borrow_mut() = None);
    VERSIONED_TURN_HOOK.with(|slot| *slot.borrow_mut() = None);
    VERSIONED_STAMP_HOOK.with(|slot| *slot.borrow_mut() = None);
    VERSIONED_STAGED_HOOK.with(|slot| *slot.borrow_mut() = None);
    STATEMENT_INDEXES_HOOK.with(|slot| *slot.borrow_mut() = None);
    STATEMENT_VOLUMES_HOOK.with(|slot| *slot.borrow_mut() = None);
    IN_MEMBER_PROBED_HOOK.with(|slot| *slot.borrow_mut() = None);
    HOT_TOP_K_VISIT_HOOK.with(|slot| *slot.borrow_mut() = None);
    KEY_DELETE_READ_HOOK.with(|slot| *slot.borrow_mut() = None);
    GC_ROWS_REMOVED_HOOK.with(|slot| *slot.borrow_mut() = None);
    ARENA_META_CLEARED_HOOK.with(|slot| *slot.borrow_mut() = None);
    SAME_ROWS_HOLDING_HOOK.with(|slot| *slot.borrow_mut() = None);
    COLUMN_CHANGE_WAITING_HOOK.with(|slot| *slot.borrow_mut() = None);
    ADD_COLUMN_PUBLISHED_HOOK.with(|slot| *slot.borrow_mut() = None);
    CLOSE_BEGAN_HOOK.with(|slot| *slot.borrow_mut() = None);
    INDEX_GET_IDS_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    INDEX_GET_MANAGER_HOOK.with(|slot| *slot.borrow_mut() = None);
    INDEX_GET_MANAGER_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    INDEX_GET_NAME_CHECKED_HOOK.with(|slot| *slot.borrow_mut() = None);
    READ_ONLY_AT_OPEN.with(|slot| slot.borrow_mut().clear());
    READ_ONLY_AT_OPEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    PIN_MANIFEST_WRITTEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    PIN_MANIFEST_NEXT_HOOK.with(|slot| *slot.borrow_mut() = None);
    ROLLBACK_LEFT_REGISTRY_HOOK.with(|slot| *slot.borrow_mut() = None);
    PIN_SOURCES_READ_HOOK.with(|slot| *slot.borrow_mut() = None);
    COMMIT_COUNTED_HOOK.with(|slot| *slot.borrow_mut() = None);
    GC_ROWS_CHOSEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    COLD_RECHECK_HOOK.with(|slot| *slot.borrow_mut() = None);
    TABLE_WAL_RECORDED_HOOK.with(|slot| *slot.borrow_mut() = None);
    COMMIT_FENCE_HOOK.with(|slot| *slot.borrow_mut() = None);
    INDEX_FILLED_HOOK.with(|slot| *slot.borrow_mut() = None);
    INDEX_BUILD_WAITING_HOOK.with(|slot| *slot.borrow_mut() = None);
    COMMIT_WAITING_FOR_INDEX_HOOK.with(|slot| *slot.borrow_mut() = None);
    WAITING_FOR_COMMITS_HOOK.with(|slot| *slot.borrow_mut() = None);
    TXN_STORE_LISTING_HOOK.with(|slot| *slot.borrow_mut() = None);
    COMMIT_ROUND_HOOK.with(|slot| *slot.borrow_mut() = None);
    TXN_GATE_WAIT_HOOK.with(|slot| *slot.borrow_mut() = None);
    TXN_GATE_HELD_OFF_HOOK.with(|slot| *slot.borrow_mut() = None);
    UNIQUE_READ_COLD_SNAPSHOT_HOOK.with(|slot| *slot.borrow_mut() = None);
    INDEX_VISITED_HOOK.with(|slot| *slot.borrow_mut() = None);
    SNAPSHOT_SCHEMA_WRITTEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    SNAPSHOT_CUTOFF_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    SNAPSHOT_COUNTERS_READ_HOOK.with(|slot| *slot.borrow_mut() = None);
    DROP_RECORDED_HOOK.with(|slot| *slot.borrow_mut() = None);
    DROP_HOT_PUBLISHED_HOOK.with(|slot| *slot.borrow_mut() = None);
    COLD_ONLY_CLAIMED_HOOK.with(|slot| *slot.borrow_mut() = None);
    COLD_RECHECKS.with(|n| n.set(0));
    TXN_GATE_LOOKUPS.with(|n| n.set(0));
    TXN_GATE_ADMISSIONS.with(|n| n.set(0));
    MISREAD_DELETE_WRITER.with(|slot| slot.set(None));
    DELETE_ROWS_PASSED_HOOK.with(|slot| *slot.borrow_mut() = None);
}
