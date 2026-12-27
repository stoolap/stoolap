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

/// The number the next engine created in this process takes
static NEXT_ENGINE_INSTANCE: AtomicU64 = AtomicU64::new(0);

impl MVCCEngine {
    /// This engine's number in the process: results cached on a thread that
    /// several databases share are told apart by it
    pub(crate) fn instance(&self) -> u64 {
        self.instance
    }

    /// Creates a new MVCC engine with the given configuration
    pub fn new(config: Config) -> Self {
        let path = config.path.clone().unwrap_or_default();
        let hot_limits = Arc::new(HotLimits::new(&config.persistence));

        // Initialize persistence manager if path is provided and persistence is enabled
        let mut persistence_error = None;
        let persistence = if !path.is_empty() && config.persistence.enabled {
            match PersistenceManager::new_unread(Some(Path::new(&path)), &config.persistence) {
                Ok(pm) => Some(pm),
                Err(e) => {
                    persistence_error = Some(e);
                    None
                }
            }
        } else {
            None
        };

        let registry = Arc::new(TransactionRegistry::new());
        Self {
            path: if path.is_empty() {
                "memory://".to_string()
            } else {
                path
            },
            config: RwLock::new(config),
            schemas: Arc::new(RwLock::new(KeyMap::default())),
            version_stores: Arc::new(RwLock::new(KeyMap::default())),
            open: Arc::new(AtomicBool::new(false)),
            opened: AtomicBool::new(false),
            operations: OnceLock::new(),
            txn_version_stores: Arc::new(RwLock::new(I64Map::new())),
            views: RwLock::new(KeyMap::default()),
            persistence: Arc::new(persistence),
            persistence_error,
            open_error: std::sync::OnceLock::new(),
            loading_from_disk: Arc::new(AtomicBool::new(false)),
            replayed_leap_seconds: AtomicBool::new(false),
            file_lock: Mutex::new(None),
            ddl: Arc::new(DdlShared {
                serial: Arc::clone(registry.ddl_serial()),
                schema_epoch: AtomicU64::new(0),
                name_epochs: parking_lot::RwLock::new(KeyMap::default()),
                name_floor: AtomicU64::new(0),
                reserved_names: AtomicBool::new(false),
                versioned: AtomicBool::new(false),
            }),
            registry,
            instance: NEXT_ENGINE_INSTANCE.fetch_add(1, Ordering::Relaxed),
            stats_epoch: AtomicU64::new(0),
            cleanup_handle: Mutex::new(None),
            fk_reverse_cache: RwLock::new((u64::MAX, StringMap::default())),
            snapshot_timestamps: RwLock::new(KeyMap::default()),
            segment_managers: Arc::new(RwLock::new(KeyMap::default())),
            force_seal_all: AtomicBool::new(false),
            settled: Mutex::new(None),
            hot_limits,
            checkpoint_mutex: Mutex::new(()),
            close_serial: Mutex::new(()),
            seal_fence: Arc::new(parking_lot::RwLock::new(())),
            volume_loads: Arc::new(AtomicUsize::new(0)),
            renamed_since_cut: Arc::new(parking_lot::Mutex::new(KeySet::default())),
            renames: Arc::new(AtomicU64::new(0)),
            creating_txns: Arc::new(parking_lot::Mutex::new(KeySet::default())),
            compaction_running: Arc::new(AtomicBool::new(false)),
            backfill_running: AtomicBool::new(false),
            closing: AtomicBool::new(false),
            backfill_deferred: Mutex::new(Vec::new()),
            #[cfg(not(target_arch = "wasm32"))]
            eviction_epoch: AtomicU64::new(0),
        }
    }

    /// Creates a new in-memory MVCC engine
    pub fn in_memory() -> Self {
        Self::new(Config::default())
    }

    /// Opens the engine (inherent method). An open that fails leaves the
    /// engine closed for good, with its log and its lock let go: no
    /// transaction begins, nothing is written, and another engine may open
    pub fn open_engine(&self) -> Result<()> {
        let _opening = self.close_serial.lock();
        if let Some(error) = self.open_error.get() {
            return Err(error.clone());
        }
        let opened = self.open_engine_once();
        match &opened {
            Ok(()) => self.opened.store(true, Ordering::Release),
            Err(error) => {
                let _ = self.open_error.set(error.clone());
                self.abandon_open();
            }
        }
        opened
    }

    /// Lets go of what a failed open took, with no checkpoint: the cleanup
    /// thread, new transactions, the log and the database's lock
    fn abandon_open(&self) {
        if let Some(mut cleanup) = self.cleanup_handle.lock().take() {
            cleanup.stop();
        }
        self.registry.stop_accepting_transactions();
        self.open.store(false, Ordering::Release);
        // A lock this engine did not get is another's, and so is the log
        let lock = self.file_lock.lock().take();
        if (lock.is_some() || self.path == "memory://")
            && let Some(ref pm) = *self.persistence
            && pm.is_enabled()
        {
            let _ = pm.stop();
        }
    }

    fn open_engine_once(&self) -> Result<()> {
        // A file database whose WAL could not start would lose every write
        if let Some(error) = &self.persistence_error {
            return Err(error.clone());
        }
        // Use atomic swap to check and set open flag atomically
        if self.open.swap(true, Ordering::AcqRel) {
            return Ok(()); // Already open
        }

        // Acquire file lock for disk-based databases to prevent concurrent access
        if self.path != "memory://" {
            let lock = FileLock::acquire(&self.path)?;
            let mut file_lock = self.file_lock.lock();
            *file_lock = Some(lock);
        }

        // Start accepting transactions
        self.registry.start_accepting_transactions();

        // If persistence is enabled, start it and replay WAL for recovery
        if let Some(ref pm) = *self.persistence
            && pm.is_enabled()
        {
            pm.start()?;

            // Mark that we're loading from disk to prevent WAL writes during recovery
            self.loading_from_disk.store(true, Ordering::Release);

            // Determine recovery mode:
            // 1. If snapshots/ exists with snapshot files -> legacy snapshot recovery
            // 2. If volumes/ exists with manifests -> new checkpoint-to-volume recovery
            // 3. Otherwise -> pure WAL replay from beginning
            let snapshot_dir = pm.path().join("snapshots");

            // Volume recovery takes priority over snapshot backup files.
            let mut log = ReplayLog::default();
            let volume_lsn = self.load_manifests_from_volumes(&mut log.unclaimed)?;
            // New volume ids start above every id an earlier run used, in
            // a file's name or a manifest's count, whatever the clock reads
            {
                let mgrs = self.segment_managers.read();
                let listed = (mgrs.values().chain(log.unclaimed.values()))
                    .map(|mgr| mgr.manifest().next_segment_id.saturating_sub(1))
                    .max();
                let named =
                    crate::storage::volume::io::largest_volume_id_named(&pm.path().join("volumes"));
                crate::storage::volume::io::keep_volume_ids_above(named.max(listed.unwrap_or(0)));
            }
            // The schema epoch restarts above every version the
            // manifests carry, before the log is replayed, so a change
            // replayed or made from now on orders after the seals and
            // changes made before the open
            let persisted = {
                let mgrs = self.segment_managers.read();
                (mgrs.values().chain(log.unclaimed.values()))
                    .map(|mgr| mgr.max_schema_version())
                    .max()
            };
            if let Some(persisted) = persisted {
                self.ddl.changed_all(persisted + 1);
            }

            // Legacy snapshots: a database from before volumes, with no
            // manifest yet. Backups PRAGMA SNAPSHOT wrote are not one
            let has_legacy_snapshots = volume_lsn.is_none()
                && snapshot_dir.exists()
                && !super::snapshot::holds_backups(&snapshot_dir)
                && std::fs::read_dir(&snapshot_dir)
                    .ok()
                    .map(|entries| {
                        entries
                            .flatten()
                            .any(|e| e.file_type().map(|ft| ft.is_dir()).unwrap_or(false))
                    })
                    .unwrap_or(false);

            let mut unreadable = Vec::new();
            let replay_from_lsn = if let Some(lsn) = volume_lsn {
                // New path: load manifests + volumes BEFORE WAL replay.
                // Volumes must be loaded so is_row_id_in_volume() can check
                // row_ids for idempotent INSERT during replay.
                unreadable = self.load_standalone_volumes_no_schema_check(&log.unclaimed);
                lsn
            } else if has_legacy_snapshots {
                // Legacy path: load snapshots (creates schemas + version stores)
                let snapshot_lsn = match self.load_snapshots() {
                    Ok(lsn) => lsn,
                    Err(e) => {
                        remove_migration_volumes(&pm.path().join("volumes"));
                        return Err(e);
                    }
                };
                self.load_standalone_volumes();
                // Its build logged a row before it applied it, so the
                // snapshot may lack the record at its own LSN
                log.snapshot_lsn = Some(snapshot_lsn);
                snapshot_lsn.saturating_sub(1)
            } else {
                0
            };

            // Clean up stale .dv files from previous versions
            self.cleanup_stale_dv_files();

            // Replay WAL entries after the checkpoint/snapshot LSN
            // A log of catalog records only adds nothing the files lack
            let (settled, whole) = self.replay_wal(replay_from_lsn, log)?;
            if settled && !has_legacy_snapshots {
                let counters = (self.version_stores.read().values())
                    .map(|store| (Arc::downgrade(store), store.get_auto_increment_counter()))
                    .collect();
                *self.settled.lock() = Some(Settled {
                    lsn: pm.current_lsn(),
                    counters,
                });
            }
            // A TRUNCATE or DROP replayed above may have retired a segment
            // whose file it removed, so the check follows the replay
            self.mark_unloaded_tables(&unreadable);

            // History opens at the recovered state, above every sequence
            // a volume or a tombstone kept from earlier runs
            self.registry
                .open_history_at(self.persisted_sequence_floor());

            // Populate pre-computed default_value from default_expr for schema evolution.
            // Neither snapshots nor WAL persist the cached default_value, so old rows
            // read via normalize_row_to_schema would get NULL instead of the column default.
            self.populate_schema_defaults();

            self.note_reserved_names();

            // An older build's time no table stores refuses the open before anything is written
            self.refuse_unstored_timestamps()?;
            // A volume an older build left holding a column in another
            // type than the schema's is rewritten before any mapping
            self.repair_retyped_volumes()?;
            // A table an older build renamed a column of, leaving no order,
            // is written again under the names it is read by
            self.pin_column_names();
            for (table, reason) in self.read_only_at_open() {
                self.mark_read_only(&table, reason);
            }

            // Recompute cold volume column mappings now that schemas have
            // default_value populated. Volumes loaded from disk had identity
            // mappings; after ALTER TABLE ADD COLUMN, the schema differs.
            {
                let schemas = self.schemas.read();
                let mgrs = self.segment_managers.read();
                for (table_name, schema) in schemas.iter() {
                    // A table no statement reads keeps the mappings it has:
                    // its volumes were not repaired and may not map
                    let mapped = mgrs.get(table_name.as_str());
                    if let Some(mgr) = mapped.filter(|mgr| !mgr.is_unavailable()) {
                        mgr.invalidate_mappings(schema)?;
                    }
                }
            }

            // HNSW indexes hold the sealed rows too, read through the
            // mappings just recomputed, so a column renamed or dropped
            // before the checkpoint resolves to its volume column
            self.populate_hnsw_from_segments()?;

            // Whether a side file still stands for an index is decided
            // through the same mappings, once the catalog is final
            self.discard_uncovered_side_files_everywhere();

            // Sync auto-increment counters from segment data so the next
            // generated row_id doesn't collide with cold rows.
            self.sync_auto_increment_from_segments()?;

            // Before anything takes a time: the seal below completes one
            self.resume_stamps();

            // Migration: if we loaded from legacy snapshots, seal all data
            // into volumes and remove the old snapshots/ directory.
            if has_legacy_snapshots {
                // A read-only table takes no volume, and its rows are in
                // the snapshots alone: nothing is sealed and nothing removed
                let kept = (self.segment_managers.read().iter())
                    .find(|(_, mgr)| mgr.keeps_its_files())
                    .map(|(table, _)| table.clone());
                if let Some(table) = kept {
                    return Err(Error::internal(format!(
                        "table '{table}' takes no change in this open while the database is \
                         still in the snapshots of an older version: its rows cannot be \
                         moved to volumes (nothing was changed)"
                    )));
                }
                // Clear loading flag temporarily so checkpoint can write WAL
                self.loading_from_disk.store(false, Ordering::Release);

                // Force seal ALL hot rows into volumes
                self.checkpoint_cycle_inner(true)?;
                self.compact_after_checkpoint_forced()?;

                // The snapshots were the database, not backups: they go
                let snapshot_dir = pm.path().join("snapshots");
                if let Err(e) = std::fs::remove_dir_all(&snapshot_dir) {
                    eprintln!("Warning: failed to remove snapshots/: {}", e);
                }

                // Set loading flag back so the code below clears it
                self.loading_from_disk.store(true, Ordering::Release);
            }

            // Tables from before ids take ids when the files hold every
            // row; their directories move once the log restates them
            let assigned = settled
                && whole
                && !has_legacy_snapshots
                && self.give_older_tables_ids(pm, replay_from_lsn)?;
            let awaiting = (self.segment_managers.read().values()).any(|mgr| mgr.awaits_move());
            if awaiting && !(settled && whole) {
                return Err(Error::internal(
                    "tables are being moved to id directories and the log no longer reads \
                     as their catalog alone (refusing to cut it)",
                ));
            }
            if assigned || awaiting {
                self.loading_from_disk.store(false, Ordering::Release);
                self.move_tables_to_id_directories(pm, replay_from_lsn)?;
                self.loading_from_disk.store(true, Ordering::Release);
            }

            // After recovery, seal hot rows immediately before accepting
            // queries. Without this, a dirty shutdown that loads 1M+ rows
            // into hot via WAL replay makes ALL queries O(hot_size) until
            // the first background checkpoint fires (up to 60s later).
            // Sealing here drains the hot buffer while no concurrent reads
            // exist, so there's no seal_overlap performance impact.
            {
                self.loading_from_disk.store(false, Ordering::Release);
                let has_hot_rows = {
                    let stores = self.version_stores.read();
                    stores.values().any(|s| s.committed_row_count() > 0)
                };
                if has_hot_rows {
                    // A checkpoint, so the next recovery starts past the log sealed here
                    self.checkpoint_cycle_inner(true)?;
                }
                self.loading_from_disk.store(true, Ordering::Release);
            }

            // Clear the loading flag
            self.loading_from_disk.store(false, Ordering::Release);
        }

        // Note: Cleanup is started separately via start_cleanup() after Arc wrapping
        // because start_periodic_cleanup requires Arc<Self>

        Ok(())
    }

    /// Closes the engine (inherent method)
    pub fn close_engine(&self) -> Result<()> {
        self.close_engine_holding(|| ())
    }

    /// Closes the engine, holding what `hold` returns for the steps after
    /// the engine reads closed. A DDL statement in flight finishes first,
    /// and a close beside this one returns once this one is done; nothing
    /// is held from `hold` during either wait
    pub(crate) fn close_engine_holding<G>(&self, hold: impl FnOnce() -> G) -> Result<()> {
        self.refuse_inside_ddl_statement("a close")?;
        let _closing = self.close_serial.lock();
        let began = {
            let _ddl = self.ddl.guard();
            // Use CAS to atomically check and set closed
            self.opened.store(false, Ordering::Release);
            self.open
                .compare_exchange(true, false, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        };
        #[cfg(feature = "test-failpoints")]
        if began {
            crate::storage::failpoints::mvcc::close_began();
        }
        let _held = hold();
        match began {
            true => self.finish_close(),
            false => Ok(()), // Already closed
        }
    }

    /// The rest of a close, once the engine reads closed
    fn finish_close(&self) -> Result<()> {
        // Stop the cleanup thread first (before stopping transactions)
        {
            let mut cleanup_handle = self.cleanup_handle.lock();
            if let Some(mut handle) = cleanup_handle.take() {
                handle.stop();
            }
        }

        // Stop accepting new transactions
        self.registry.stop_accepting_transactions();
        // The first failure is returned once every step below has run: the
        // engine is closed already, so a second close would not finish them
        let mut first_error: Option<Error> = None;

        // Run a final checkpoint to seal ALL remaining hot rows into volumes.
        // Use force_seal=true to bypass thresholds — on close, we want all data
        // in volumes so startup is fast and doesn't depend on WAL replay.
        // Skipped when checkpoint_on_close is false (crash simulation in tests).
        let checkpoint_on_close = self.config.read().persistence.checkpoint_on_close;
        if checkpoint_on_close
            && let Some(ref pm) = *self.persistence
            && pm.is_enabled()
            && !self.files_settled(pm)
        {
            // Retry checkpoint until all hot buffers are empty.
            // After stop_accepting_transactions(), no new writes can start,
            // but in-flight commits may still add rows between seal passes.
            // Retry ensures WAL truncation happens and startup is fast.
            for attempt in 0..5 {
                if let Err(e) = self.checkpoint_cycle_inner(true) {
                    first_error.get_or_insert(e);
                    break;
                }
                let all_empty = self
                    .version_stores
                    .read()
                    .values()
                    .all(|s| s.committed_row_count() == 0);
                if all_empty {
                    break;
                }
                if attempt < 4 {
                    #[allow(clippy::disallowed_methods)]
                    // persistence only: never in a browser
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
            }
            if let Err(e) = self.compact_after_checkpoint_forced() {
                first_error.get_or_insert(e);
            }
        } // checkpoint_on_close

        // Wait for any background compaction to finish before releasing
        // resources. Without this, a detached compaction thread could still
        // be rewriting manifests and deleting volume files after close returns.
        while self.compaction_running.load(Ordering::Acquire) {
            #[allow(clippy::disallowed_methods)]
            // only a background thread holds it; wasm32 has none
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        // No backfill starts from here, and one running stops at its next
        // volume; its files are this engine's until it has
        self.closing.store(true, Ordering::Release);
        while self.backfill_running.load(Ordering::Acquire) {
            #[allow(clippy::disallowed_methods)]
            // only a background thread holds it; wasm32 has none
            std::thread::sleep(std::time::Duration::from_millis(10));
        }

        // Close all version stores
        let stores = self.version_stores.read();
        for store in stores.values() {
            store.close();
        }
        drop(stores);

        // Stop persistence manager
        if let Some(ref pm) = *self.persistence
            && pm.is_enabled()
            && let Err(e) = pm.stop()
        {
            first_error.get_or_insert(e);
        }

        // Release file lock (drops the lock, allowing other processes to access)
        {
            let mut file_lock = self.file_lock.lock();
            *file_lock = None;
        }

        first_error.map_or(Ok(()), Err)
    }

    /// Returns whether the engine is open
    pub fn is_open(&self) -> bool {
        self.open.load(Ordering::Acquire)
    }

    /// Every listed volume file read and checked for PRAGMA VERIFY, by table
    /// name and segment id; the segment managers' locks are let go before
    /// the first read
    pub fn verify_volumes(&self) -> Vec<(String, u64, crate::storage::volume::io::VolumeCheck)> {
        let targets: Vec<(String, Option<String>, Vec<_>)> = {
            let mgrs = self.segment_managers.read();
            let mut tables: Vec<(String, Option<String>, Vec<_>)> = mgrs
                .iter()
                .map(|(name, mgr)| (name.clone(), mgr.unsettled_reason(), mgr.verify_targets()))
                .collect();
            tables.sort_by(|a, b| a.0.cmp(&b.0));
            tables
        };
        use crate::storage::volume::io::VolumeCheck;
        let mut checks = Vec::new();
        for (table, unsettled, files) in targets {
            for (segment_id, file, recorded) in files {
                let check =
                    crate::storage::volume::io::verify_volume_file(&file, recorded.as_ref());
                // The files checked may not be the ones the manifest on disk lists
                let check = match (check, &unsettled) {
                    (VolumeCheck::Verified { .. }, Some(reason)) => {
                        VolumeCheck::Failed(reason.clone())
                    }
                    (check, _) => check,
                };
                checks.push((table.clone(), segment_id, check));
            }
        }
        checks
    }

    /// Per-table, per-volume statistics for PRAGMA VOLUME_STATS.
    /// Returns (table_name, segment_id, tier, row_count, memory_bytes, idle_cycles, tombstones).
    pub fn volume_stats(&self) -> Vec<(String, u64, &'static str, usize, usize, u64, usize)> {
        let mgrs = self.segment_managers.read();
        let mut result = Vec::new();
        let mut table_names: Vec<&String> = mgrs.keys().collect();
        table_names.sort();
        for table_name in table_names {
            if let Some(mgr) = mgrs.get(table_name) {
                let tombstone_count = mgr.tombstone_count();
                for (seg_id, tier, row_count, mem, idle) in mgr.volume_stats() {
                    result.push((
                        table_name.clone(),
                        seg_id,
                        tier,
                        row_count,
                        mem,
                        idle,
                        tombstone_count,
                    ));
                }
            }
        }
        result
    }

    /// Returns a copy of the configuration
    pub fn config(&self) -> Config {
        self.config.read().clone()
    }

    /// Updates the engine configuration
    pub fn update_engine_config(&self, config: Config) -> Result<()> {
        let current = self.config.read();
        if config.path != current.path {
            return Err(Error::internal("cannot change database path after opening"));
        }
        drop(current);

        self.hot_limits
            .max_rows
            .store(config.persistence.hot_max_rows, Ordering::Relaxed);
        self.hot_limits
            .max_bytes
            .store(config.persistence.hot_max_bytes, Ordering::Relaxed);
        *self.config.write() = config;
        Ok(())
    }

    /// Per-table memory figures for PRAGMA MEMORY_STATS, plus a final `*`
    /// row with the totals and the number of commits that waited for a seal.
    pub fn memory_stats(&self) -> Vec<MemoryStat> {
        let mut volume_bytes: KeyMap<String, usize> = KeyMap::default();
        for (table, _, _, _, mem, _, _) in self.volume_stats() {
            *volume_bytes.entry(table).or_default() += mem;
        }
        let stores: Vec<(String, Arc<VersionStore>)> = {
            let stores = self.version_stores.read();
            let mut names: Vec<&String> = stores.keys().collect();
            names.sort();
            names
                .into_iter()
                .filter_map(|name| stores.get(name).map(|s| (name.clone(), Arc::clone(s))))
                .collect()
        };
        let mut result = Vec::with_capacity(stores.len() + 1);
        let mut total = MemoryStat {
            table_name: "*".to_string(),
            admission_waits: self.hot_limits.admission_waits.load(Ordering::Relaxed),
            ..Default::default()
        };
        for (name, store) in stores {
            let (arena_slots, arena_capacity_bytes) = store.arena_footprint();
            let stat = MemoryStat {
                hot_rows: store.committed_row_count(),
                hot_bytes: store.hot_bytes(),
                arena_slots,
                arena_capacity_bytes,
                chain_entries: store.chain_entries(),
                volume_bytes: volume_bytes.remove(&name).unwrap_or(0),
                table_name: name,
                admission_waits: 0,
            };
            total.hot_rows += stat.hot_rows;
            total.hot_bytes += stat.hot_bytes;
            total.arena_slots += stat.arena_slots;
            total.arena_capacity_bytes += stat.arena_capacity_bytes;
            total.chain_entries += stat.chain_entries;
            total.volume_bytes += stat.volume_bytes;
            result.push(stat);
        }
        total.volume_bytes += volume_bytes.values().sum::<usize>();
        result.push(total);
        result
    }

    /// Returns the transaction registry
    pub fn registry(&self) -> Arc<TransactionRegistry> {
        Arc::clone(&self.registry)
    }

    /// The registry, borrowed: a statement's view is taken through it
    pub(crate) fn registry_ref(&self) -> &Arc<TransactionRegistry> {
        &self.registry
    }

    /// The transactions holding an entry in the store cache
    #[cfg(feature = "test-failpoints")]
    pub fn txn_store_entries(&self) -> usize {
        self.txn_version_stores.read().len()
    }

    /// Whether a table could be created or dropped now: no one holds the
    /// table map
    #[cfg(feature = "test-failpoints")]
    pub fn table_map_free_for_test(&self) -> bool {
        self.version_stores.try_write().is_some()
    }
}
