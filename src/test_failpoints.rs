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

pub use crate::common::failpoints::*;
pub use crate::executor::failpoints::*;
pub use crate::expr::failpoints::*;
pub use crate::functions::failpoints::*;
pub use crate::planner::failpoints::*;
pub use crate::storage::failpoints::{mvcc::*, persistence::*, volume::*};

/// Serializes failpoint tests so that only one can run at a time.
/// Global AtomicBool flags are process-wide; concurrent tests would
/// interfere with each other without this lock.
static FAILPOINT_LOCK: Mutex<()> = Mutex::new(());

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
