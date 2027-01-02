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
    /// Checkpoint-to-volume cycle: seals committed hot rows into frozen
    /// volumes, re-records all DDL to WAL, persists manifests, and optionally
    /// truncates the WAL. When `force` is true, seals ALL hot rows
    /// regardless of threshold (used by PRAGMA CHECKPOINT and close_engine).
    /// When false, respects the normal seal thresholds (used by background thread).
    /// Lets the volumes whose publishing commit every reader sees be read as
    /// a seal's are: at or below the commits all complete and every live
    /// snapshot and view counts
    pub(super) fn retire_volume_births(&self) {
        let mgrs: Vec<Arc<crate::storage::volume::manifest::SegmentManager>> = self
            .segment_managers
            .read()
            .values()
            .filter(|mgr| mgr.has_unborn())
            .cloned()
            .collect();
        if mgrs.is_empty() {
            return;
        }
        let complete = self.registry.safe_snapshot_cutoff();
        let floor = self
            .registry
            .min_reader_seq()
            .map_or(complete, |reader| reader.min(complete));
        for mgr in mgrs {
            mgr.retire_births(floor);
        }
    }

    pub(super) fn checkpoint_cycle_inner(&self, force: bool) -> Result<()> {
        self.run_checkpoint_cycle(force, true)
    }

    /// [`Self::checkpoint_cycle_inner`], `due` when the interval since the
    /// last cut is over. A cycle only asked to seal is not: it takes no new
    /// boundary while rows stay hot, but tries one kept from before
    pub(super) fn run_checkpoint_cycle(&self, force: bool, due: bool) -> Result<()> {
        let Some(pm) = self
            .persistence
            .as_ref()
            .as_ref()
            .filter(|pm| pm.is_enabled())
        else {
            return Ok(());
        };

        // Serialize the entire cycle: prevent concurrent seal+compact from
        // the background thread and explicit PRAGMA CHECKPOINT.
        let _checkpoint_guard = self.checkpoint_mutex.lock();
        self.retire_volume_births();

        // Taken before the seal, which then moves every row committed by it
        // while the rows of later commits stay in the log behind it. It is
        // left in place until a cut, so a cycle refused over and over does
        // not start a log file each time
        let mut boundary = self.kept_boundary.lock();
        let mut copied = Ok(());
        if force || (due && boundary.is_none()) {
            copied = self.take_boundary(&mut boundary);
            // The commits in flight end before the seal looks for their rows
            if let (true, Some(taken)) = (force, boundary.as_ref()) {
                (self.registry).wait_complete_through(taken.committed, SEAL_FENCE_WAIT);
            }
        }

        // Step 1: Seal hot rows into frozen volumes (the actual checkpoint).
        // Sealed rows are written to .vol files and removed from the hot buffer.
        // When force=true, bypass thresholds so ALL hot rows are sealed.
        if force {
            self.force_seal_all.store(true, Ordering::Release);
        }
        // Tables whose seal gave up waiting for the fence wait for the next
        // cycle, not for the second pass below
        let mut given_up = Vec::new();
        let mut seal_result = self.seal_hot_buffers(&mut given_up);
        if force {
            self.force_seal_all.store(false, Ordering::Release);
        }
        // Step 2: Force-seal any remaining small tables. The first seal pass
        // (Step 1) uses incremental thresholds and may leave small tables
        // (metrics, logs, etc.) unsealed, whose rows would hold the cut back.
        let all_hot_empty = {
            let stores = self.version_stores.read();
            stores
                .values()
                .all(|store| store.committed_row_count() == 0)
        };

        if seal_result.is_ok() && !all_hot_empty && !force {
            // Force-seal the stragglers (small tables below threshold)
            self.force_seal_all.store(true, Ordering::Release);
            seal_result = self.seal_hot_buffers(&mut given_up);
            self.force_seal_all.store(false, Ordering::Release);
        }

        {
            // Under the mutex, so a writer between its check and its wait
            // cannot miss this wakeup
            let _admission = self.hot_limits.admission.0.lock();
            self.hot_limits.admission.1.notify_all();
        }
        seal_result?;

        copied?;

        // Step 3: the log may go up to the boundary once no row committed by
        // it is only hot. No commit waits for the question. A seal nobody
        // waited for an interval over, with nothing left hot, cuts too
        if boundary.is_none() && self.may_cut() {
            self.take_boundary(&mut boundary)?;
        }
        let checkpoint_lsn = match boundary.as_ref() {
            Some(taken) if self.covered(taken) => {
                self.record_raised_counters(pm, taken)?;
                // What covers an older row may be a commit not yet synced
                pm.sync_seen_commits()?;
                taken.lsn
            }
            _ => {
                // A table left hot, by a seal given up or rows committed since,
                // is durable by the log alone, which no sync mode has synced yet
                pm.sync_wal()?;
                0
            }
        };

        #[cfg(feature = "test-failpoints")]
        if checkpoint_lsn > 0 {
            crate::storage::failpoints::persistence::checkpoint_cut_taken();
        }

        // Step 4: Persist manifests (includes tombstones + checkpoint_lsn).
        // checkpoint_lsn is > 0 only when this cycle cuts.
        // Track success: WAL truncation is only safe if ALL manifests are durable.
        let mut manifest_error = None;
        {
            // Collect Arc clones under the read lock, then drop the lock
            // before doing file I/O to avoid blocking writers.
            let mgr_arcs: Vec<_> = {
                let mgrs = self.segment_managers.read();
                mgrs.values().cloned().collect()
            };
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::persistence::checkpoint_managers_taken();
            for mgr in mgr_arcs.iter() {
                // Written out under the DDL guard, so the manifest never shows a
                // statement halfway: its schema change, its log record and its
                // manifest record go out together or not at all
                let _ddl = self.ddl_guard();
                // A read-only or unsettled table's manifest stays the file it
                // is; asked under the guard the open leaves a table so under
                if mgr.keeps_its_files() {
                    continue;
                }
                if checkpoint_lsn > 0 {
                    mgr.manifest_mut().checkpoint_lsn = checkpoint_lsn;
                }
                if let Err(e) = mgr.persist_manifest_only(Some(pm)) {
                    eprintln!(
                        "Warning: Failed to persist manifest for {}: {}",
                        mgr.table_name(),
                        e
                    );
                    manifest_error.get_or_insert(e);
                }
            }
        }
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::persistence::checkpoint_manifests_persisted();

        // The boundary is published once every manifest holds it: an open
        // that finds a manifest at 0 replays from the published boundary, so
        // one published before the manifests skipped rows only they listed
        if checkpoint_lsn > 0
            && manifest_error.is_none()
            && let Some(ref pm) = *self.persistence
        {
            pm.publish_checkpoint(checkpoint_lsn)?;
        }

        // Step 5: Truncate WAL BEFORE compaction.
        // WAL truncation only depends on seal + manifest persist, not compaction.
        // Running compaction first (30+ seconds) delays truncation and extends
        // the checkpoint window unnecessarily.
        if checkpoint_lsn > 0
            && manifest_error.is_none()
            && let Some(taken) = boundary.take()
        {
            match pm.truncate_wal(checkpoint_lsn) {
                // The log holds no rename counted before the boundary now; the
                // count is compared under the lock a rename counts under
                Ok(()) => {
                    *self.settled.lock() = Some(taken.copied);
                    let mut renamed = self.renamed_since_cut.lock();
                    if self.renames.load(Ordering::Acquire) == taken.renames {
                        renamed.clear();
                    }
                }
                Err(e) => eprintln!("Warning: Failed to truncate WAL: {}", e),
            }
        }

        // A WAL any step above poisoned, its error swallowed or not, refuses every write
        if let Some(ref pm) = *self.persistence {
            pm.check_wal_writable()?;
        }
        // A manifest left behind keeps the boundary, and the caller learns why
        manifest_error.map_or(Ok(()), Err)
    }

    /// Refuses the open when a table holds a TIMESTAMP an older build stored
    /// that this build does not (`retype::refuse_unstored_timestamps`);
    /// called once the log is replayed, before anything is written
    pub(super) fn refuse_unstored_timestamps(&self) -> Result<()> {
        // A table missing a listed volume is read at the open that has it
        let tables: Vec<String> = {
            let mgrs = self.segment_managers.read();
            let unavailable = |table: &String| mgrs.get(table).is_some_and(|m| m.is_unavailable());
            let stores = self.version_stores.read();
            stores.keys().filter(|t| !unavailable(t)).cloned().collect()
        };
        let shared = retype::Shared {
            version_stores: &self.version_stores,
            segment_managers: &self.segment_managers,
            persistence: &self.persistence,
            registry: &self.registry,
            schemas: &self.schemas,
            ddl: &self.ddl,
            replaying: false,
            leap_seconds: false,
        };
        for table in &tables {
            if let Some(unread) = retype::refuse_unstored_timestamps(&shared, table)? {
                self.mark_unread(table, format!("a volume does not read: {unread}"));
            }
        }
        Ok(())
    }

    /// Rewrites every table's volumes that hold a column in another type
    /// than its schema's, the table validated first; called at open once the
    /// log is replayed
    pub(super) fn repair_retyped_volumes(&self) -> Result<()> {
        // A table missing a listed volume is repaired at the open that has it
        let tables: Vec<String> = self
            .segment_managers
            .read()
            .iter()
            .filter(|(_, mgr)| !mgr.is_unavailable())
            .map(|(table, _)| table.clone())
            .collect();
        let _ddl = self.ddl_guard();
        let shared = retype::Shared {
            version_stores: &self.version_stores,
            segment_managers: &self.segment_managers,
            persistence: &self.persistence,
            registry: &self.registry,
            schemas: &self.schemas,
            ddl: &self.ddl,
            replaying: false,
            leap_seconds: false,
        };
        for table in tables {
            retype::repair_retyped_volumes(&shared, &table)?;
        }
        Ok(())
    }

    /// Pins the column names of every table whose manifest holds a rename
    /// with no version (`column_pin`); called at open once the volumes are
    /// repaired. A table whose outputs could not be written is left
    /// read-only, one that cannot be settled unavailable
    pub(super) fn pin_column_names(&self) {
        let tables: Vec<String> = (self.segment_managers.read().iter())
            .filter(|(_, mgr)| !mgr.is_restricted())
            .map(|(table, _)| table.clone())
            .collect();
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::persistence::column_pins_next();
        let _ddl = self.ddl_guard();
        let shared = retype::Shared {
            version_stores: &self.version_stores,
            segment_managers: &self.segment_managers,
            persistence: &self.persistence,
            registry: &self.registry,
            schemas: &self.schemas,
            ddl: &self.ddl,
            replaying: false,
            leap_seconds: false,
        };
        for table in tables {
            match column_pin::pin_column_names(&shared, &table) {
                Ok(_) => {}
                Err(failure @ column_pin::PinFailure::OutputNotWritten(_)) => {
                    self.mark_read_only(&table, failure.reason());
                }
                Err(failure @ column_pin::PinFailure::Unsettled(_)) => {
                    self.mark_unsettled(&table, failure.reason());
                }
            }
        }
    }

    /// Whether the files hold every change: no commit in flight, and the
    /// log, every table's id counter and nothing to seal as last settled
    pub(super) fn files_settled(&self, pm: &PersistenceManager) -> bool {
        let Some(_fence) = (self.seal_fence).try_write_for(std::time::Duration::from_secs(15))
        else {
            return false;
        };
        let settled = self.settled.lock();
        let Some(settled) = settled.as_ref() else {
            return false;
        };
        if pm.current_lsn() != settled.lsn || !self.may_cut() {
            return false;
        }
        let stores = self.version_stores.read().len();
        stores == settled.counters.len()
            && (settled.counters.iter()).all(|(store, counter)| {
                store
                    .upgrade()
                    .is_some_and(|store| store.get_auto_increment_counter() == *counter)
            })
    }

    /// Whether the log up to now may go once the manifests are written:
    /// every committed row is in a volume, and nothing else holds a cut back
    fn may_cut(&self) -> bool {
        let sealed = {
            let stores = self.version_stores.read();
            stores
                .values()
                .all(|store| store.committed_row_count() == 0)
        };
        sealed && self.cut_allowed()
    }

    /// Whether nothing but hot rows can hold a cut back: no table misses a
    /// listed volume (a DELETE of a row only it holds is recorded nowhere
    /// else), no column type change is left without its manifest, and no
    /// volume load has rows in the log ahead of its commit marker
    fn cut_allowed(&self) -> bool {
        let whole = {
            let stores = self.version_stores.read();
            stores.values().all(|store| !store.is_cold_restricted())
        };
        whole && !self.has_incomplete_change() && self.volume_loads.load(Ordering::Acquire) == 0
    }

    /// Puts a new boundary in `kept`, which keeps its own when none can be
    /// taken now, or when the log is empty: one at 0 would never be cut to
    fn take_boundary(&self, kept: &mut Option<Boundary>) -> Result<()> {
        if self.cut_allowed()
            && let Some(taken) = self.rerecord_ddl_to_wal()?
            && taken.lsn > 0
        {
            *kept = Some(taken);
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::persistence::catalog_copies_written();
        }
        Ok(())
    }

    /// Whether every row committed by `boundary` is in a volume, or was
    /// replaced or deleted by a later commit that finished. Asked with no
    /// lock held: a commit later than the boundary has its records behind it
    fn covered(&self, boundary: &Boundary) -> bool {
        let complete = self.registry.safe_snapshot_cutoff();
        if complete < boundary.committed || !self.cut_allowed() {
            return false;
        }
        // A table created since holds no row from before the boundary
        !(boundary.copied.counters.iter().zip(&boundary.names)).any(|((store, _), name)| {
            store.upgrade().is_some_and(|store| {
                store.holds_row_from(boundary.committed, complete)
                    && self.listed_schema(&store, name).is_some()
            })
        })
    }

    /// The schema of `store`, with its table's name now; None once the table
    /// was dropped. `listed` is the name the boundary found it under
    fn listed_schema(&self, store: &Arc<VersionStore>, listed: &str) -> Option<CompactArc<Schema>> {
        // A rename gives the list and the schema one name under this lock
        let stores = self.version_stores.read();
        let schema = store.schema();
        let lists = |name: &str| stores.get(name).is_some_and(|s| Arc::ptr_eq(s, store));
        (lists(&schema.table_name_lower) || lists(listed)).then_some(schema)
    }

    /// Records, in one synced unit, the id counter of each table that passed
    /// the one its copy carries: the row that raised it may be deleted, and
    /// its record before the boundary goes. Replay only raises a counter by it
    fn record_raised_counters(&self, pm: &PersistenceManager, taken: &Boundary) -> Result<()> {
        // A statement that lowers a counter does so under the guard too
        let _ddl = self.ddl_guard();
        let records: Vec<_> = (taken.copied.counters.iter().zip(&taken.names))
            .filter_map(|((store, copy), listed)| {
                let store = store.upgrade()?;
                let counter = store.get_auto_increment_counter();
                if counter <= *copy {
                    return None;
                }
                let schema = self.listed_schema(&store, listed)?;
                let name = &schema.table_name_lower;
                let data = match counter.checked_add(1) {
                    Some(next) => id_counter_record(ALTER_AUTO_INCREMENT, name, next),
                    // No next id: the counter itself
                    None => id_counter_record(ALTER_AUTO_INCREMENT_SET, name, counter),
                };
                Some((name.clone(), WALOperationType::AlterTable, data))
            })
            .collect();
        if !records.is_empty() {
            pm.record_catalog_copies(records)?;
        }
        Ok(())
    }

    /// Whether a table holds a column type change durable in the log whose
    /// manifest is not written
    fn has_incomplete_change(&self) -> bool {
        self.segment_managers
            .read()
            .values()
            .any(|mgr| mgr.has_incomplete_change())
    }

    /// Removes each directory from before ids that no table names and that
    /// holds no volume file: a build that kept a dropped table's manifest
    /// left it. The caller has read the whole log, so the catalog is whole
    pub(super) fn remove_directories_no_table_names(&self) {
        let left: Vec<_> = {
            let stores = self.version_stores.read();
            let mgrs = self.segment_managers.read();
            let named = |mgr: &Arc<crate::storage::volume::manifest::SegmentManager>| {
                (mgrs.iter()).any(|(name, live)| {
                    Arc::ptr_eq(live, mgr) && stores.contains_key(name.as_str())
                })
            };
            (mgrs.iter())
                .filter(|(_, mgr)| {
                    mgr.table_id().is_none() && !named(mgr) && !holds_volume_file(mgr)
                })
                .map(|(name, mgr)| (name.to_string(), Arc::clone(mgr)))
                .collect()
        };
        for (name, mgr) in left {
            self.segment_managers.write().remove(name.as_str());
            if let Err(e) = remove_dropped_table_files(&self.persistence, &name, Some(&mgr)) {
                eprintln!(
                    "Warning: Failed to remove the directory of '{}': {}",
                    name, e
                );
            }
        }
    }

    /// Gives every table created before ids an id, written into its manifest
    /// where it lies, when the log may be cut and each one's manifest holds
    /// the boundary `from_lsn` the open replayed from; whether any took one.
    /// A directory that holds a volume file and has no table, or has a table,
    /// no manifest and any file but an unfinished manifest, leaves all as it is
    pub(super) fn give_older_tables_ids(
        &self,
        pm: &PersistenceManager,
        from_lsn: u64,
    ) -> Result<bool> {
        if !self.may_cut() {
            return Ok(false);
        }
        let _ddl = self.ddl_guard();
        let mut older: Vec<String> = Vec::new();
        {
            let stores = self.version_stores.read();
            let mgrs = self.segment_managers.read();
            for (name, mgr) in mgrs.iter().filter(|(_, mgr)| mgr.table_id().is_none()) {
                if !stores.contains_key(name.as_str()) {
                    if holds_volume_file(mgr) {
                        return Ok(false);
                    }
                    continue;
                }
                if from_lsn == 0
                    || mgr.table_name().as_str() != name
                    || mgr.manifest().checkpoint_lsn != from_lsn
                {
                    return Ok(false);
                }
                older.push(name.clone());
            }
            let volumes = pm.path().join("volumes");
            for name in stores
                .keys()
                .filter(|name| !mgrs.contains_key(name.as_str()))
            {
                // A stopped write of the first manifest left its directory, at most with this
                let unfinished = std::fs::read_dir(volumes.join(name)).map(|mut entries| {
                    entries.all(|e| e.is_ok_and(|e| e.file_name() == "manifest.manifest.tmp"))
                });
                match unfinished {
                    Ok(true) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    _ => return Ok(false),
                }
                older.push(name.clone());
            }
        }
        older.sort();
        for name in &older {
            self.get_or_create_segment_manager(name)
                .take_id(crate::storage::volume::manifest::TableId::generate(), pm)?;
        }
        Ok(!older.is_empty())
    }

    /// Makes durable the manifests of the tables that took ids and their
    /// directories, checkpoints so that the log restates every table with its
    /// id, fails unless the boundary passed `from_lsn`, the records up to which
    /// may name a table without its id, then moves each directory that awaits it
    pub(super) fn move_tables_to_id_directories(
        &self,
        pm: &PersistenceManager,
        from_lsn: u64,
    ) -> Result<()> {
        let mut awaiting: Vec<_> = (self.segment_managers.read().values())
            .filter(|mgr| mgr.awaits_move())
            .cloned()
            .collect();
        // A read-only table's manifest takes no boundary, so the log is not cut
        let kept = (self.segment_managers.read().values())
            .find(|mgr| mgr.keeps_its_files())
            .cloned();
        if let Some(kept) = kept {
            return Err(Error::internal(format!(
                "cannot record the ids of the tables that took one: table '{}' takes no \
                 change in this open (the next open tries again)",
                kept.table_name()
            )));
        }
        let dirs: Vec<_> = awaiting.iter().filter_map(|mgr| mgr.table_dir()).collect();
        crate::storage::volume::manifest::sync_table_directories(
            &pm.path().join("volumes"),
            &dirs,
        )?;
        self.checkpoint_cycle_inner(true)?;
        let cut = (self.segment_managers.read().values())
            .map(|mgr| mgr.manifest().checkpoint_lsn)
            .min();
        if !cut.is_some_and(|cut| cut > from_lsn) {
            return Err(Error::internal(
                "cannot record the ids of the tables that took one: the checkpoint did \
                 not cut the log (the next open tries again)",
            ));
        }
        awaiting.sort_by_key(|mgr| mgr.table_name());
        let _ddl = self.ddl_guard();
        for mgr in &awaiting {
            mgr.move_to_id_directory()?;
        }
        Ok(())
    }

    /// Re-record all DDL entries to WAL after checkpoint.
    ///
    /// After WAL truncation, any CreateTable/CreateIndex/CreateView entries before
    /// the checkpoint LSN are lost. Re-recording them places fresh entries at
    /// the WAL head so they survive truncation and are replayed on recovery.
    /// Recovery also skips records below the boundary it starts from, so the
    /// copies are durable, with one sync for the batch, when this returns.
    ///
    /// Order matters: CreateTable must come before CreateIndex for the same table,
    /// because index replay needs the version store to exist.
    ///
    /// Returns the boundary before the copies. None, with nothing written,
    /// while an open transaction has created a table: a copy of it would
    /// commit it.
    pub(super) fn rerecord_ddl_to_wal(&self) -> Result<Option<Boundary>> {
        // One DDL statement at a time between the read of the catalog and
        // the records written from it: a statement landing in between
        // would replay before the records that carry the state it changed
        let _ddl = self.ddl_guard();
        // A rename holds the guard through its record
        let renames = self.renames.load(Ordering::Acquire);
        let mut counters = Vec::new();
        // Collect CreateTable entries and table names in a single schemas lock
        let (table_entries, table_names_for_indexes): (Vec<(String, Vec<u8>)>, Vec<String>) = {
            let schemas = self.schemas.read();
            if !self.creating_txns.lock().is_empty() {
                return Ok(None);
            }
            // Each copy ends with the table's id and its id counter: the
            // rows that raised it may be deleted, and the log before the
            // cut goes
            let stores = self.version_stores.read();
            let mgrs = self.segment_managers.read();
            let entries = schemas
                .iter()
                .map(|(name, schema)| {
                    let mut data = Self::serialize_schema(schema);
                    let table_id = mgrs.get(name).and_then(|mgr| mgr.table_id());
                    let store = stores.get(name);
                    let counter = store.map(|store| store.get_auto_increment_counter());
                    counters.push(store.map(Arc::downgrade).zip(counter));
                    write_catalog_trailer(&mut data, table_id, counter);
                    (schema.table_name.clone(), data)
                })
                .collect();
            let names = schemas.keys().cloned().collect();
            (entries, names)
        };

        // Collect CreateIndex entries under version_stores lock, then drop
        let index_entries: Vec<(String, String, Vec<u8>)> = {
            let stores = self.version_stores.read();
            let mut entries = Vec::new();
            for table_name in &table_names_for_indexes {
                if let Some(store) = stores.get(table_name) {
                    let _ = store.for_each_index(|index, identity| {
                        // Skip PK indexes, they are auto-created from schema
                        if index.index_type() == crate::core::IndexType::PrimaryKey {
                            return Ok(());
                        }
                        let index_meta =
                            super::indexes::index_metadata(&**index, table_name, identity);
                        entries.push((
                            table_name.clone(),
                            index.name().to_string(),
                            index_meta.serialize(),
                        ));
                        Ok(())
                    });
                }
            }
            entries
        };

        // Collect CreateView entries under views lock, then drop
        let view_entries: Vec<(String, Vec<u8>)> = {
            let views = self.views.read();
            views
                .iter()
                .map(|(name, view_def)| (name.clone(), view_def.serialize()))
                .collect()
        };
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::persistence::catalog_copies_taken();

        if self.should_skip_wal() {
            return Ok(None);
        }
        let Some(pm) = self
            .persistence
            .as_ref()
            .as_ref()
            .filter(|pm| pm.is_enabled())
        else {
            return Ok(None);
        };

        // Tables first (schemas must exist before indexes), then indexes,
        // then views: one unit, one sync
        let tables = table_entries.len();
        let mut copies: Vec<(String, WALOperationType, Vec<u8>)> =
            Vec::with_capacity(tables + index_entries.len() + view_entries.len());
        copies.extend(
            table_entries
                .into_iter()
                .map(|(name, data)| (name, WALOperationType::CreateTable, data)),
        );
        let mut indexes = Vec::with_capacity(index_entries.len());
        for (table, index, data) in index_entries {
            copies.push((table.clone(), WALOperationType::CreateIndex, data));
            indexes.push((table, index));
        }
        copies.extend(
            view_entries
                .into_iter()
                .map(|(name, data)| (name, WALOperationType::CreateView, data)),
        );
        // The copies open a file of their own: the one before them holds
        // only records this checkpoint covers, and its truncation removes it
        pm.start_file_for_checkpoint()?;
        let before = pm.checkpoint_cut()?;
        let lsns = pm.record_catalog_copies(copies)?;
        // The names were read in the order of the counters
        let (counters, names) = (counters.into_iter().zip(table_names_for_indexes))
            .filter_map(|(counter, name)| Some((counter?, name)))
            .unzip();
        let boundary = Boundary {
            lsn: lsns.first().map_or(before, |&lsn| lsn.saturating_sub(1)),
            copied: Settled {
                lsn: pm.current_lsn(),
                counters,
            },
            names,
            renames,
            // Read after the copies are written: a commit takes its sequence
            // before its first record
            committed: self.registry.current_commit_sequence(),
        };

        // An index that reached here without an identity (a record or a
        // restore from before identities) takes its copy's LSN, the copy
        // being the first record that stands for it
        for ((table_name, index_name), &lsn) in indexes.iter().zip(lsns.iter().skip(tables)) {
            if let Ok(store) = self.get_version_store(table_name)
                && store.index_identity(index_name).is_none()
            {
                store.set_index_identity(index_name, lsn);
            }
        }
        Ok(Some(boundary))
    }
}
