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

use super::*;

impl MVCCEngine {
    /// Starts the background cleanup thread
    ///
    /// This should be called after wrapping the engine in Arc.
    /// The cleanup thread periodically removes:
    /// - Deleted rows older than the retention period
    /// - Old previous versions no longer needed
    /// - Old transaction metadata (in Snapshot Isolation mode only)
    pub fn start_cleanup(self: &Arc<Self>) {
        // A second start would stop the running thread, which clears seal_worker
        let mut cleanup_handle = self.cleanup_handle.lock();
        if cleanup_handle.is_some() {
            return;
        }
        let config = self.config.read();
        if !config.cleanup.enabled {
            return;
        }

        let interval = std::time::Duration::from_secs(config.cleanup.interval_secs);
        let deleted_row_retention =
            std::time::Duration::from_secs(config.cleanup.deleted_row_retention_secs);
        let txn_retention =
            std::time::Duration::from_secs(config.cleanup.transaction_retention_secs);
        drop(config);

        let handle =
            self.start_periodic_cleanup_internal(interval, deleted_row_retention, txn_retention);
        *cleanup_handle = Some(handle);
    }

    /// Internal method to start periodic cleanup with configurable parameters
    #[cfg(not(target_arch = "wasm32"))]
    fn start_periodic_cleanup_internal(
        self: &Arc<Self>,
        interval: std::time::Duration,
        deleted_row_retention: std::time::Duration,
        txn_retention: std::time::Duration,
    ) -> CleanupHandle {
        use std::sync::atomic::AtomicBool;
        use std::thread;

        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_flag_clone = Arc::clone(&stop_flag);
        let engine = Arc::clone(self);
        self.hot_limits.seal_worker.store(true, Ordering::Release);

        let handle = thread::spawn(move || {
            let mut time_since_cleanup = std::time::Duration::ZERO;

            while !stop_flag_clone.load(Ordering::Acquire) {
                // Read config once per outer iteration (not per 100ms tick)
                let current_checkpoint_interval = {
                    let cfg = engine.config.read();
                    if cfg.persistence.checkpoint_interval > 0 {
                        std::time::Duration::from_secs(cfg.persistence.checkpoint_interval as u64)
                    } else {
                        std::time::Duration::ZERO
                    }
                };
                let loop_interval = if !current_checkpoint_interval.is_zero() {
                    interval.min(current_checkpoint_interval)
                } else {
                    interval
                };

                let check_interval = std::time::Duration::from_millis(100);
                let mut elapsed = std::time::Duration::ZERO;
                while elapsed < loop_interval
                    && !stop_flag_clone.load(Ordering::Acquire)
                    && !engine.hot_limits.seal_requested.load(Ordering::Acquire)
                {
                    // `CleanupHandle::stop` unparks the thread, so a close
                    // does not wait out the step
                    let step = std::time::Instant::now();
                    thread::park_timeout(check_interval);
                    elapsed += step.elapsed();
                    // The allocator returns freed memory only as threads
                    // allocate; this keeps it going while the engine waits
                    #[cfg(feature = "jemalloc")]
                    stoolap_jemalloc::decay();
                }

                if stop_flag_clone.load(Ordering::Acquire) {
                    break;
                }
                // No maintenance while the open is still giving the volumes their mappings
                if !engine.opened.load(Ordering::Acquire) {
                    thread::park_timeout(check_interval);
                    continue;
                }

                // Perform cleanup at the original cleanup interval
                time_since_cleanup += elapsed;
                if time_since_cleanup >= interval {
                    time_since_cleanup = std::time::Duration::ZERO;
                    let _txn_count = engine.cleanup_old_transactions(txn_retention);
                    let _row_count = engine.cleanup_deleted_rows(deleted_row_retention);
                    let _prev_version_count = engine.cleanup_old_previous_versions();
                }

                // Auto-checkpoint using the cached interval, or right away
                // when a commit asked for a seal
                let requested = engine
                    .hot_limits
                    .seal_requested
                    .swap(false, Ordering::AcqRel);
                if (requested || !current_checkpoint_interval.is_zero())
                    && let Some(ref pm) = *engine.persistence
                {
                    let last = pm.last_checkpoint_time();
                    let now = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_nanos() as i64)
                        .unwrap_or(0);
                    let elapsed_nanos = now.saturating_sub(last);
                    let interval_nanos = current_checkpoint_interval.as_nanos() as i64;
                    if requested
                        || (!current_checkpoint_interval.is_zero()
                            && elapsed_nanos >= interval_nanos)
                    {
                        // Call checkpoint_cycle_inner directly (not
                        // checkpoint_cycle) so compaction is spawned on
                        // a separate thread instead of running synchronously.
                        match engine.checkpoint_cycle_inner(false) {
                            Ok(()) => {
                                // Eviction runs inside spawn_compaction, AFTER
                                // compaction finishes. Running them in the same
                                // cycle but concurrently causes thrashing:
                                // eviction frees volumes that compaction
                                // immediately reloads via segments_snapshot.
                                engine.spawn_compaction();
                            }
                            Err(e) => {
                                eprintln!("Warning: checkpoint cycle failed: {}", e);
                            }
                        }
                    }
                }
                // One uncovered volume per cycle gets its side file, so an
                // old layout is covered in the background after open
                if engine.persistence.is_some() {
                    engine.spawn_backfill();
                }
            }
            // Commits waiting for a seal stop waiting once no thread will run one
            let limits = &engine.hot_limits;
            limits.seal_worker.store(false, Ordering::Release);
            let _admission = limits.admission.0.lock();
            limits.admission.1.notify_all();
        });

        CleanupHandle {
            stop_flag,
            thread: Some(handle),
        }
    }

    /// No-op cleanup on WASM (no background threads available)
    #[cfg(target_arch = "wasm32")]
    fn start_periodic_cleanup_internal(
        self: &Arc<Self>,
        _interval: std::time::Duration,
        _deleted_row_retention: std::time::Duration,
        _txn_retention: std::time::Duration,
    ) -> CleanupHandle {
        CleanupHandle {
            stop_flag: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Evict idle volume data to save memory. Volumes not accessed since the
    /// last epoch transition: hot → warm (drop decompressed) → cold (drop compressed).
    /// One pass runs at a time, so their numbers reach every table in order;
    /// one asked for while another runs is left out.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn evict_idle_volumes(&self) {
        let Some(mut epoch) = self.eviction_epoch.try_lock() else {
            return;
        };
        *epoch += 1;
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::volume::eviction_pass_numbered();
        let mgrs = self.segment_managers.read();
        for mgr in mgrs.values() {
            mgr.evict_idle_volumes(*epoch, false);
        }
    }
}

// =============================================================================
// Cleanup Functions
// =============================================================================

impl MVCCEngine {
    /// Cleanup old transactions that have been idle for too long
    pub fn cleanup_old_transactions(&self, max_age: std::time::Duration) -> i32 {
        if !self.is_open() {
            return 0;
        }
        self.registry.cleanup_old_transactions(max_age)
    }

    /// Cleanup deleted rows older than retention period from all tables
    pub fn cleanup_deleted_rows(&self, max_age: std::time::Duration) -> i32 {
        if !self.is_open() {
            return 0;
        }

        let stores = self.version_stores.read();
        let mut total_removed = 0;

        for store in stores.values() {
            total_removed += store.cleanup_deleted_rows(max_age);
        }

        total_removed
    }

    /// Cleanup old previous versions that are no longer needed from all tables
    pub fn cleanup_old_previous_versions(&self) -> i32 {
        if !self.is_open() {
            return 0;
        }

        let stores = self.version_stores.read();
        let mut total_cleaned = 0;

        for store in stores.values() {
            total_cleaned += store.cleanup_old_previous_versions();
        }

        total_cleaned
    }

    /// Manual VACUUM: cleanup deleted rows, old versions, and stale transactions.
    ///
    /// Get the oldest snapshot timestamp that was loaded during startup.
    /// Used by CLI restore to pick the correct DDL file after Database::open()
    /// has determined which snapshots were actually loadable.
    pub fn oldest_loaded_snapshot_timestamp(&self) -> Option<String> {
        let ts = self.snapshot_timestamps.read();
        ts.values().min().cloned()
    }

    /// When `table_name` is `Some`, only that table is vacuumed.
    /// Returns `(deleted_rows_cleaned, old_versions_cleaned, transactions_cleaned)`.
    pub fn vacuum(
        &self,
        table_name: Option<&str>,
        retention: std::time::Duration,
    ) -> crate::core::Result<(i32, i32, i32)> {
        if !self.is_open() {
            return Ok((0, 0, 0));
        }

        let txn_cleaned = self.cleanup_old_transactions(retention);

        let stores = self.version_stores.read();

        let mut rows_cleaned = 0;
        let mut versions_cleaned = 0;

        if let Some(name) = table_name {
            if let Some(store) = stores.get(name) {
                rows_cleaned += store.cleanup_deleted_rows(retention);
                versions_cleaned += store.cleanup_old_previous_versions_with_retention(retention);
            } else {
                return Err(crate::core::Error::TableNotFound(name.to_string()));
            }
        } else {
            for store in stores.values() {
                rows_cleaned += store.cleanup_deleted_rows(retention);
                versions_cleaned += store.cleanup_old_previous_versions_with_retention(retention);
            }
        }

        drop(stores);

        Ok((rows_cleaned, versions_cleaned, txn_cleaned))
    }
}

/// Handle for stopping the cleanup thread
pub struct CleanupHandle {
    stop_flag: Arc<AtomicBool>,
    #[cfg(not(target_arch = "wasm32"))]
    thread: Option<std::thread::JoinHandle<()>>,
}

impl CleanupHandle {
    /// Stop the cleanup thread
    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(handle) = self.thread.take() {
            handle.thread().unpark();
            let _ = handle.join();
        }
    }
}

impl Drop for CleanupHandle {
    fn drop(&mut self) {
        self.stop();
    }
}
