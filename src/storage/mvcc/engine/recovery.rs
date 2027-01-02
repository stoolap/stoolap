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

/// The operation byte of an ALTER TABLE ... MODIFY COLUMN record
pub(super) const ALTER_MODIFY_COLUMN: u8 = 4;

/// The operation byte of an ALTER TABLE ... RENAME TO record
pub(super) const ALTER_RENAME_TABLE: u8 = 5;

/// The operation byte of an ALTER TABLE ... AUTO_INCREMENT record that
/// raises the counter, holding the next id
pub(super) const ALTER_AUTO_INCREMENT: u8 = 7;

/// The operation byte of an ALTER TABLE ... AUTO_INCREMENT record that
/// lowers the counter, holding the counter it set
pub(super) const ALTER_AUTO_INCREMENT_SET: u8 = 8;

/// An ALTER TABLE ... AUTO_INCREMENT record: the operation byte, the table's
/// name after its length, and the next id or the counter `operation` holds
pub(super) fn id_counter_record(operation: u8, table_name: &str, value: i64) -> Vec<u8> {
    let mut data = Vec::with_capacity(11 + table_name.len());
    data.push(operation);
    data.extend_from_slice(&(table_name.len() as u16).to_le_bytes());
    data.extend_from_slice(table_name.as_bytes());
    data.extend_from_slice(&value.to_le_bytes());
    data
}

/// The new name a RENAME TO record gives its table: the record holds the
/// operation byte, then the old name and the new one, each after its length
fn renamed_to(data: &[u8]) -> Option<String> {
    let old_len = u16::from_le_bytes(data.get(1..3)?.try_into().ok()?) as usize;
    let at = 3 + old_len;
    let new_len = u16::from_le_bytes(data.get(at..at + 2)?.try_into().ok()?) as usize;
    let new = data.get(at + 2..at + 2 + new_len)?;
    String::from_utf8(new.to_vec()).ok()
}

/// The tag of the section a CreateTable record carries its table's id in,
/// after the schema: the id, then 1 and the id counter or 0 without one.
/// A record without it ends at the schema or after an 8-byte counter
const TABLE_ID_SECTION: u8 = 0xA1;

/// Appends the table id and the id counter a CreateTable record carries
pub(super) fn write_catalog_trailer(
    buf: &mut Vec<u8>,
    table_id: Option<crate::storage::volume::manifest::TableId>,
    counter: Option<i64>,
) {
    let Some(table_id) = table_id else {
        if let Some(counter) = counter {
            buf.extend_from_slice(&counter.to_le_bytes());
        }
        return;
    };
    buf.push(TABLE_ID_SECTION);
    buf.extend_from_slice(&table_id.to_bits().to_le_bytes());
    match counter {
        Some(counter) => {
            buf.push(1);
            buf.extend_from_slice(&counter.to_le_bytes());
        }
        None => buf.push(0),
    }
}

/// The table id and the id counter after a CreateTable record's schema
pub(super) fn read_catalog_trailer(
    rest: &[u8],
) -> Result<(
    Option<crate::storage::volume::manifest::TableId>,
    Option<i64>,
)> {
    let malformed = || Error::internal("corrupted schema: unknown data after the table checks");
    let counter = |bytes: &[u8]| {
        let bytes: [u8; 8] = bytes.try_into().map_err(|_| malformed())?;
        Ok::<_, Error>(i64::from_le_bytes(bytes))
    };
    if rest.is_empty() {
        return Ok((None, None));
    }
    if rest.len() == 8 {
        return Ok((None, Some(counter(rest)?)));
    }
    let [TABLE_ID_SECTION, section @ ..] = rest else {
        return Err(malformed());
    };
    let (Some(id), Some(tail)) = (section.get(..16), section.get(16..)) else {
        return Err(malformed());
    };
    let id: [u8; 16] = id.try_into().map_err(|_| malformed())?;
    let table_id = crate::storage::volume::manifest::TableId::from_bits(u128::from_le_bytes(id))
        .ok_or_else(malformed)?;
    let counter = match tail {
        [0] => None,
        [1, bytes @ ..] => Some(counter(bytes)?),
        _ => return Err(malformed()),
    };
    Ok((Some(table_id), counter))
}

/// The error that stops a recovery at a committed record it cannot apply
fn unreplayable(entry: &crate::storage::mvcc::wal_manager::WALEntry, e: Error) -> Error {
    Error::internal(format!(
        "cannot replay the {:?} record of table '{}' at LSN {}: {}",
        entry.operation, entry.table_name, entry.lsn, e
    ))
}

/// What a replay settles once the whole log is read
#[derive(Default)]
pub(super) struct ReplayLog {
    /// Each table the log dropped, with the manager the open had loaded
    dropped: Vec<(
        String,
        Arc<crate::storage::volume::manifest::SegmentManager>,
    )>,
    /// Each rename that did not apply, by LSN, old name and new name, until
    /// a later catalog record of the new name restates the table
    failed_renames: Vec<(u64, String, String, Error)>,
    /// Whether a record other than a catalog record was applied
    changed: bool,
    /// The table the last data record named, as the record spells it, with
    /// its store and segment manager; let go at any catalog record
    table: Option<ReplayTable>,
    /// The managers the open loaded from directories named by table ids,
    /// until a CreateTable record of the id takes one for its table
    pub(super) unclaimed: KeyMap<
        crate::storage::volume::manifest::TableId,
        Arc<crate::storage::volume::manifest::SegmentManager>,
    >,
    /// The ids CreateTable records carried whose manifest the open did not
    /// find, though the table's files are made with it before its record
    lost: KeySet<crate::storage::volume::manifest::TableId>,
    /// The LSN of the snapshot of a database from before volumes: its build
    /// replays that record too, and passes by a record of a table it lacks
    pub(super) snapshot_lsn: Option<u64>,
    /// The tables such a log names that nothing made, each warned of once
    passed_by: KeySet<String>,
}

/// A table's name as a log record spells it, its store and its segment manager
type ReplayTable = (
    String,
    Arc<VersionStore>,
    Arc<crate::storage::volume::manifest::SegmentManager>,
);

/// The WAL LSN and the id counters the files last held in full
pub(super) struct Settled {
    pub(super) lsn: u64,
    pub(super) counters: Vec<(std::sync::Weak<VersionStore>, i64)>,
}

/// A place in the log a checkpoint may cut it at, behind catalog copies.
/// Taken before the seal, and kept over the cycles until one cuts to it
pub(super) struct Boundary {
    /// The LSN just before the copies, from which a recovery replays them
    /// ahead of every later record
    pub(super) lsn: u64,
    /// The LSN and the id counters the copies hold, once written
    pub(super) copied: Settled,
    /// The name each table of `copied.counters` was listed under, in its
    /// order: its schema may have another
    pub(super) names: Vec<String>,
    /// The renames whose records lie before the copies
    pub(super) renames: u64,
    /// The last commit sequence given once the copies were written: a commit
    /// with a later one has every record after them
    pub(super) committed: i64,
}

impl ReplayLog {
    /// A catalog record or a drop of `table_name` settles every rename that
    /// led to it and failed only because the log had not yet named its table
    fn settle_renames_to(&mut self, table_name: &str) {
        let mut renamed = table_name.to_string();
        while let Some(at) = self
            .failed_renames
            .iter()
            .rposition(|(_, _, new, e)| *new == renamed && matches!(e, Error::TableNotFound(_)))
        {
            renamed = self.failed_renames.remove(at).1;
        }
    }
}

/// Parse a volume ID from a `.vol` filename (e.g., `vol_00065f1a2b3c4d5e.vol` -> `0x00065f1a2b3c4d5e`).
fn parse_volume_id(path: &std::path::Path) -> Option<u64> {
    path.file_name()
        .and_then(|name| name.to_str())
        .and_then(|name| name.strip_prefix("vol_"))
        .and_then(|name| name.strip_suffix(".vol"))
        .and_then(|hex| u64::from_str_radix(hex, 16).ok())
}

impl MVCCEngine {
    /// Replay WAL entries to recover database state starting from a specific LSN
    ///
    /// Uses two-phase recovery to ensure crash consistency:
    /// - Phase 1: Scan WAL to identify committed/aborted transactions
    /// - Phase 2: Apply only entries from committed transactions
    ///
    /// This guarantees that after a crash, only committed transactions are visible.
    /// Returns whether the log held catalog records only, none left unapplied,
    /// and whether it read whole: no record damaged or out of order, no file
    /// left unread or ending in bytes no record holds.
    /// `log` holds the managers the open loaded from directories of table ids
    pub(super) fn replay_wal(&self, from_lsn: u64, mut log: ReplayLog) -> Result<(bool, bool)> {
        let pm = match self.persistence.as_ref() {
            Some(pm) if pm.is_enabled() => pm,
            _ => return Ok((false, false)),
        };

        // Use two-phase recovery for crash consistency
        // This ensures uncommitted transactions are NOT applied after a crash
        let result = pm.replay_two_phase(from_lsn, |entry| {
            // The snapshot may hold the record at its LSN already
            let in_snapshot = log.snapshot_lsn == Some(entry.lsn);
            match self.apply_wal_entry(entry, &mut log) {
                Err(e) if in_snapshot => {
                    eprintln!("Warning: the record at the snapshot's LSN was passed by: {e}");
                    Ok(())
                }
                applied => applied,
            }
        });

        match result {
            Ok(info) => {
                if let Some((lsn, old, new, e)) = log.failed_renames.into_iter().next() {
                    return Err(Error::internal(format!(
                        "cannot replay the rename of table '{}' to '{}' at LSN {}: {} \
                         (the files are kept as they are)",
                        old, new, lsn, e
                    )));
                }
                let lost = {
                    let schemas = self.schemas.read();
                    let mgrs = self.segment_managers.read();
                    (mgrs.iter())
                        .find(|(name, mgr)| {
                            mgr.table_id().is_some_and(|id| log.lost.contains(&id))
                                && schemas.contains_key(name.as_str())
                        })
                        .map(|(name, mgr)| (name.clone(), mgr.table_dir()))
                };
                if let Some((name, dir)) = lost {
                    let path = dir.map(|dir| dir.join("manifest.bin"));
                    return Err(Error::internal(format!(
                        "table '{}' has no manifest at {}: the rows it sealed are not there \
                         (refusing to open; recover with 'stoolap --reset-volumes --restore' \
                         from a snapshot)",
                        name,
                        path.unwrap_or_default().display()
                    )));
                }
                // A table the log dropped and nothing named again leaves no
                // files; a table of the name keeps the name's directory only
                // when neither has an id, and a live table keeps its manager's
                for (name, mgr) in &log.dropped {
                    let named = self.schemas.read().contains_key(name);
                    let mgrs = self.segment_managers.read();
                    let shared = (mgr.table_id().is_none()
                        && named
                        && mgrs.get(name).is_none_or(|live| live.table_id().is_none()))
                        || mgrs.values().any(|live| Arc::ptr_eq(live, mgr));
                    drop(mgrs);
                    if !shared
                        && let Err(e) =
                            remove_dropped_table_files(&self.persistence, name, Some(mgr))
                    {
                        eprintln!("Warning: Failed to remove dropped table '{}': {}", name, e);
                    }
                }

                if info.skipped_entries > 0 {
                    eprintln!(
                        "Recovery: {} entries skipped (from aborted/uncommitted transactions)",
                        info.skipped_entries
                    );
                }
                // No new transaction takes an id a retained record carries,
                // or its commit would commit that record's writes too
                self.registry.reserve_txn_ids_through(info.max_txn_id);

                // After WAL replay completes, populate all indexes in a single pass
                // This is O(N + M) instead of O(N * M) when populating each index separately
                self.populate_all_indexes();

                let whole = info.damaged_records == 0
                    && info.unread_files == 0
                    && info.inconsistencies == 0;
                if whole {
                    self.remove_directories_no_table_names();
                }
                Ok((!log.changed && info.skipped_entries == 0, whole))
            }
            Err(e) => Err(e),
        }
    }

    /// Populate pre-computed `default_value` from `default_expr` on all schema columns.
    ///
    /// Neither snapshot nor WAL serialization persists `default_value` (only the expression
    /// string `default_expr` is stored). After recovery, `normalize_row_to_schema` uses
    /// `default_value` for schema-evolved rows (ALTER TABLE ADD COLUMN). Without this,
    /// old rows would get NULL instead of the configured DEFAULT.
    pub(super) fn populate_schema_defaults(&self) {
        let stores = self.version_stores.read();
        for store in stores.values() {
            let mut schema_guard = store.schema_mut();
            let needs_update = schema_guard
                .columns
                .iter()
                .any(|col| col.default_value.is_none() && col.default_expr.is_some());
            if !needs_update {
                continue;
            }
            fill_schema_defaults(CompactArc::make_mut(&mut *schema_guard));
        }
        drop(stores);

        // Sync engine schema cache from version stores
        let stores = self.version_stores.read();
        let mut schemas = self.schemas.write();
        for (name, store) in stores.iter() {
            schemas.insert(name.clone(), store.schema().clone());
        }
    }

    /// Apply a single WAL entry during recovery
    fn apply_wal_entry(
        &self,
        entry: crate::storage::mvcc::wal_manager::WALEntry,
        log: &mut ReplayLog,
    ) -> Result<()> {
        use crate::storage::mvcc::persistence::{deserialize_row_version, IndexMetadata};
        use crate::storage::mvcc::wal_manager::WALOperationType;

        let fail = |e| unreplayable(&entry, e);
        log.changed |= entry.txn_id != crate::storage::mvcc::persistence::DDL_TXN_ID
            || !matches!(
                entry.operation,
                WALOperationType::CreateTable
                    | WALOperationType::CreateIndex
                    | WALOperationType::CreateView
                    | WALOperationType::Commit
            );
        if !matches!(
            entry.operation,
            WALOperationType::Insert
                | WALOperationType::Update
                | WALOperationType::Delete
                | WALOperationType::Commit
                | WALOperationType::Rollback
        ) {
            log.table = None;
        }
        if self.names_no_table(&entry, log) {
            return Ok(());
        }
        match entry.operation {
            WALOperationType::CreateTable => {
                let (schema, table_id, auto_increment, before_volumes) =
                    self.deserialize_schema(&entry.data).map_err(fail)?;
                let table_name = schema.table_name_lower.clone();
                log.settle_renames_to(&table_name);
                // A table that has a store is a checkpoint's catalog copy: its rows stay
                if let Ok(store) = self.get_version_store(&table_name) {
                    // A build from before volumes logs no drop made inside a
                    // transaction; a copy of the next two releases reads the same
                    if log.snapshot_lsn.is_some()
                        && before_volumes
                        && store.committed_row_count() > 0
                    {
                        eprintln!(
                            "Warning: table '{}' holds rows and the log creates it again: \
                             if it was dropped inside a transaction before, the rows it \
                             held then are still in it",
                            table_name
                        );
                    }
                    let mgr = self.segment_managers.read().get(&table_name).cloned();
                    let held = mgr.as_ref().and_then(|mgr| mgr.table_id());
                    // A record from before the table took its id, its files not yet moved
                    let older = table_id.is_none() && mgr.is_some_and(|mgr| mgr.awaits_move());
                    if held != table_id && !older {
                        let id = |id: Option<crate::storage::volume::manifest::TableId>| {
                            id.map_or("none".to_string(), |id| id.to_string())
                        };
                        return Err(fail(Error::internal(format!(
                            "the catalog copy of table '{}' carries id {}, the table has id {}",
                            table_name,
                            id(table_id),
                            id(held)
                        ))));
                    }
                    if let Some(counter) = auto_increment {
                        store.set_auto_increment_counter(counter);
                    }
                    if schema.is_versioned() {
                        return self.replay_versioning(schema, entry.lsn).map_err(fail);
                    }
                    return Ok(());
                }

                // Create the table (version store)
                let version_store = Arc::new(VersionStore::with_visibility_checker(
                    schema.table_name.clone(),
                    schema.clone(),
                    registry_as_visibility_checker(&self.registry),
                ));

                // Register virtual PkIndex for INTEGER PRIMARY KEY
                register_pk_index(&schema, &version_store);
                if let Some(counter) = auto_increment {
                    version_store.set_auto_increment_counter(counter);
                }
                if let Some(table_id) = table_id {
                    self.claim_table_files(log, &table_name, table_id);
                }

                {
                    let mut schemas = self.schemas.write();
                    schemas.insert(table_name.clone(), CompactArc::new(schema));
                }
                {
                    let mut stores = self.version_stores.write();
                    stores.insert(table_name, version_store);
                }
            }
            WALOperationType::DropTable => {
                let table_name = entry.table_name.to_lowercase();
                log.settle_renames_to(&table_name);

                // Remove schema, strip FK references from child tables, and remove version store.
                // Must strip FK references before removing schema, same as drop_table_internal.
                {
                    let mut schemas = self.schemas.write();
                    schemas.remove(&table_name);
                    let stores = self.version_stores.read();
                    strip_fk_references(&mut schemas, &stores, &table_name);
                }
                {
                    let mut stores = self.version_stores.write();
                    if let Some(store) = stores.remove(&table_name) {
                        store.close();
                    }
                }
                // The segments are set aside: a later rename to this name
                // takes them back, else they go once the log is read
                if let Some(mgr) = self.segment_managers.write().remove(&table_name) {
                    // A name the open gave moved files leaves them to their own
                    if mgr.table_id().is_some() || mgr.table_name().as_str() == table_name {
                        log.dropped.push((table_name, mgr));
                    }
                }
            }
            WALOperationType::CreateIndex => {
                // Deserialize index metadata
                // Use skip_population=true for deferred single-pass population
                let index_meta = IndexMetadata::deserialize(&entry.data).map_err(fail)?;
                let table_name = entry.table_name.to_lowercase();
                // A table created in a transaction that never committed leaves these
                let Ok(store) = self.get_version_store(&table_name) else {
                    return Ok(());
                };
                // For HNSW indexes, try loading saved graph from snapshot dir.
                // Use the timestamped graph file matching the loaded data snapshot
                // to avoid row_id mismatches on fallback recovery.
                let hnsw_graph_path = if index_meta.index_type == crate::core::IndexType::Hnsw {
                    if let Some(ref pm) = *self.persistence {
                        let dir = pm.path().join("snapshots").join(&table_name);
                        if dir.exists() {
                            // Look up the timestamp of the loaded snapshot
                            let ts = self.snapshot_timestamps.read().get(&table_name).cloned();
                            if let Some(ts) = ts {
                                // Try timestamped file first (new format)
                                let timestamped =
                                    dir.join(format!("hnsw_{}-{}.bin", index_meta.name, ts));
                                if timestamped.exists() {
                                    Some(timestamped)
                                } else {
                                    // Backwards compat: try old non-timestamped format
                                    let old = dir.join(format!("hnsw_{}.bin", index_meta.name));
                                    if old.exists() {
                                        Some(old)
                                    } else {
                                        None
                                    }
                                }
                            } else {
                                // No snapshot loaded (pure WAL replay), try old format
                                let old = dir.join(format!("hnsw_{}.bin", index_meta.name));
                                if old.exists() {
                                    Some(old)
                                } else {
                                    None
                                }
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
                store
                    .create_index_from_metadata_with_graph(
                        &index_meta,
                        true,
                        hnsw_graph_path.as_deref(),
                    )
                    .map_err(fail)?;
                // An explicit identity is kept; a record without one
                // means its own LSN
                store
                    .set_index_identity(&index_meta.name, index_meta.identity.unwrap_or(entry.lsn));
            }
            WALOperationType::DropIndex => {
                // Index name is stored in entry.data as simple string
                let index_name = String::from_utf8(entry.data.clone())
                    .map_err(|e| fail(Error::internal(e.to_string())))?;
                let table_name = entry.table_name.to_lowercase();
                // The index or its table may be gone already
                if let Ok(store) = self.get_version_store(&table_name) {
                    let _ = store.drop_index(&index_name);
                }
            }
            WALOperationType::Insert | WALOperationType::Update => {
                // Deserialize row version and apply to version store.
                let row_version = deserialize_row_version(&entry.data).map_err(fail)?;
                let (_, store, mgr) = self.replay_table(log, &entry.table_name).map_err(fail)?;
                let in_volume = mgr.is_row_id_in_volume(entry.row_id)?;

                if in_volume {
                    // Row exists in a cold volume. Two cases:
                    // 1. Sealed INSERT: original data, already in volume → skip
                    // 2. Post-seal UPDATE: new data supersedes cold → apply + tombstone
                    //
                    // Distinguish by checking if the row_id is already tombstoned.
                    // If tombstoned, a previous WAL entry already marked it as
                    // superseded (UPDATE or DELETE), so this entry is a later
                    // version that should be applied. If not tombstoned, this is
                    // the first (original sealed) INSERT → skip.
                    //
                    // ORDERING INVARIANT: commit_all_tables writes tombstone
                    // DELETE entries BEFORE the corresponding INSERT entries.
                    // This guarantees `already_tombstoned` is true for post-seal
                    // UPDATEs (which are recorded as Insert in the WAL).
                    // The `WALOperationType::Update` arm is a safety net for
                    // any future code path that records with the Update op type.
                    let already_tombstoned = mgr.is_tombstoned(entry.row_id);

                    if already_tombstoned || entry.operation == WALOperationType::Update {
                        // Post-seal change: apply to hot. The hot version
                        // shadows the cold version via skip set (hot_row_ids
                        // in the cumulative skip set at scan time). No tombstone
                        // needed here — the hot version IS the dedup mechanism.
                        store.apply_recovered_version(entry.row_id, row_version);
                    }
                    // else: sealed INSERT, volume has authoritative data → skip
                } else {
                    // Row not in any volume: standard hot insert
                    store.apply_recovered_version(entry.row_id, row_version);
                }
            }
            WALOperationType::Delete => {
                // For deletes, mark the row as deleted in the hot store.
                let (_, store, mgr) = self.replay_table(log, &entry.table_name).map_err(fail)?;
                let in_volume = mgr.is_row_id_in_volume(entry.row_id)?;
                store.mark_deleted(entry.row_id, entry.txn_id);
                // If the deleted row_id lives in a cold segment, add a tombstone
                // so it is excluded from scans and point lookups.
                if in_volume {
                    // Recovery tombstones get commit_seq=0, which is always visible
                    // to all new snapshots (any begin_seq > 0). This is correct:
                    // these tombstones were committed before the restart.
                    mgr.add_tombstones(&[entry.row_id], 0);
                }
            }
            WALOperationType::Commit => {
                // Mark transaction as committed in registry for visibility
                // Use the LSN as the commit sequence number
                self.registry
                    .recover_committed_transaction(entry.txn_id, entry.lsn as i64);
            }
            WALOperationType::Rollback => {
                // Rolled back transactions don't need to be marked as committed
                // Their changes should not be visible
            }
            WALOperationType::AlterTable => {
                // A rename to a name the log dropped before it found the
                // directory free: the files under that name are its own. A
                // table with an id takes the name alone
                if entry.data.first() == Some(&ALTER_RENAME_TABLE) {
                    let new = renamed_to(&entry.data).unwrap_or_default().to_lowercase();
                    let old = entry.table_name.to_lowercase();
                    let by_id = (self.segment_managers.read().get(&old))
                        .is_some_and(|mgr| mgr.table_id().is_some());
                    let named = self.schemas.read().contains_key(&new);
                    if by_id && !named {
                        self.set_aside_older_manager(log, &new);
                    } else if !by_id
                        && let Some(at) = (log.dropped.iter())
                            .position(|(name, mgr)| *name == new && mgr.table_id().is_none())
                    {
                        let (_, mgr) = log.dropped.swap_remove(at);
                        let mut mgrs = self.segment_managers.write();
                        mgrs.entry(new).or_insert(mgr);
                    }
                }
                // Schema modification - replay the ALTER TABLE operation, a
                // text read as the build that logged it read one
                let leap_seconds = !entry
                    .flags
                    .contains(crate::storage::mvcc::wal_manager::WalFlags::NO_LEAP_SECOND);
                self.replayed_leap_seconds
                    .store(leap_seconds, Ordering::Release);
                let replayed = self.replay_alter_table(&entry.data, entry.lsn);
                self.replayed_leap_seconds.store(false, Ordering::Release);
                if let Err(e) = replayed {
                    // A type change left half applied holds rows of two types
                    if entry.data.first() == Some(&ALTER_MODIFY_COLUMN) {
                        return Err(Error::internal(format!(
                            "cannot replay a column type change at LSN {}: {}",
                            entry.lsn, e
                        )));
                    }
                    if entry.data.first() == Some(&ALTER_RENAME_TABLE) {
                        let new = renamed_to(&entry.data).unwrap_or_default().to_lowercase();
                        let old = entry.table_name.to_lowercase();
                        // At the snapshot's LSN the snapshot may hold the table renamed
                        if log.snapshot_lsn != Some(entry.lsn) {
                            log.failed_renames.push((entry.lsn, old, new, e));
                        }
                        return Ok(());
                    }
                    eprintln!("Warning: Failed to replay ALTER TABLE: {}", e);
                }
            }
            WALOperationType::CreateView => {
                // Deserialize view definition and recreate the view
                let view_def = ViewDefinition::deserialize(&entry.data).map_err(fail)?;
                let name_lower = view_def.name.clone();
                let mut views = self.views.write();
                views.insert(name_lower, Arc::new(view_def));
            }
            WALOperationType::DropView => {
                // Remove the view
                let view_name = String::from_utf8(entry.data.clone())
                    .map_err(|e| fail(Error::internal(e.to_string())))?;
                let name_lower = view_name.to_lowercase();
                let mut views = self.views.write();
                views.remove(&name_lower);
            }
            WALOperationType::TruncateTable => {
                // Clear all data from the table
                let table_name = entry.table_name.to_lowercase();
                if let Ok(store) = self.get_version_store(&table_name) {
                    store.truncate_all().map_err(fail)?;
                }
                // Clear segments (truncate removes everything)
                let mgr = self.segment_managers.read().get(&table_name).cloned();
                if let Some(mgr) = &mgr {
                    mgr.clear();
                }
                // Delete standalone volume files from disk: a table with an id
                // from its own directory, another from the directory of the
                // record's name, as the manager under that name may be one the
                // open gave to another table's moved files. A table whose
                // manifest the open did not find keeps them: the open refuses it
                let lost = (mgr.as_ref().and_then(|mgr| mgr.table_id()))
                    .is_some_and(|id| log.lost.contains(&id));
                if let Some(ref pm) = *self.persistence
                    && pm.is_enabled()
                    && !lost
                {
                    let table_dir = (mgr.filter(|mgr| mgr.table_id().is_some()))
                        .and_then(|mgr| mgr.table_dir())
                        .unwrap_or_else(|| pm.path().join("volumes").join(&table_name));
                    let _ = crate::storage::volume::io::delete_all_volumes(&table_dir);
                }
            }
        }

        Ok(())
    }

    /// Whether `entry`, in the log of a database from before volumes, is a
    /// row or a column change of a table the catalog lacks: that build wrote
    /// no record for a table a transaction created, and passed these by
    fn names_no_table(
        &self,
        entry: &crate::storage::mvcc::wal_manager::WALEntry,
        log: &mut ReplayLog,
    ) -> bool {
        use crate::storage::mvcc::wal_manager::WALOperationType::{
            AlterTable, Delete, Insert, Update,
        };
        let renames = entry.data.first() == Some(&ALTER_RENAME_TABLE);
        if log.snapshot_lsn.is_none()
            || !matches!(entry.operation, Insert | Update | Delete | AlterTable)
            || (entry.operation == AlterTable && renames)
            || (log.table.as_ref()).is_some_and(|table| table.0 == entry.table_name)
        {
            return false;
        }
        let table = entry.table_name.to_lowercase();
        if self.schemas.read().contains_key(&table) {
            return false;
        }
        if !log.passed_by.contains(&table) {
            eprintln!(
                "Warning: the log names table '{}' from LSN {} and neither the snapshot nor \
                 the log made it: its records are passed by",
                table, entry.lsn
            );
            log.passed_by.insert(table);
        }
        true
    }

    /// The store and segment manager of the table a data record names, kept
    /// in `log` across the records that name the same table
    fn replay_table<'a>(
        &self,
        log: &'a mut ReplayLog,
        table_name: &str,
    ) -> Result<&'a ReplayTable> {
        let table = match log.table.take() {
            Some(table) if table.0 == table_name => table,
            _ => {
                let lower = table_name.to_lowercase();
                let store = self.get_version_store(&lower)?;
                let mgr = self.get_or_create_segment_manager(&lower);
                (table_name.to_string(), store, mgr)
            }
        };
        Ok(log.table.insert(table))
    }

    /// Gives table `table_name`, created with id `table_id` by the record
    /// replayed, the manager the open loaded from the id's directory; one
    /// the open did not find is noted lost, and the table gets an empty one
    fn claim_table_files(
        &self,
        log: &mut ReplayLog,
        table_name: &str,
        table_id: crate::storage::volume::manifest::TableId,
    ) {
        // A table that took this id and awaits its move has its files under its name
        if (self.segment_managers.read().get(table_name))
            .is_some_and(|mgr| mgr.table_id() == Some(table_id))
        {
            return;
        }
        let mgr = log.unclaimed.remove(&table_id).unwrap_or_else(|| {
            log.lost.insert(table_id);
            let vol_dir = (self.persistence.as_ref().as_ref()).map(|pm| pm.path().join("volumes"));
            Arc::new(crate::storage::volume::manifest::SegmentManager::with_id(
                table_name, table_id, vol_dir,
            ))
        });
        if mgr.table_name().as_str() != table_name {
            mgr.rename(table_name);
        }
        self.set_aside_older_manager(log, table_name);
        self.segment_managers
            .write()
            .insert(table_name.to_string(), mgr);
    }

    /// Sets aside the manager of a table from before ids that `name` holds,
    /// as a table with an id takes the name: a later rename to the name
    /// takes it back, else it goes with the dropped tables once the log is
    /// read. One another name still holds stays with it
    fn set_aside_older_manager(&self, log: &mut ReplayLog, name: &str) {
        let mut mgrs = self.segment_managers.write();
        let Some(older) = (mgrs.get(name))
            .filter(|mgr| mgr.table_id().is_none())
            .cloned()
        else {
            return;
        };
        mgrs.remove(name);
        if !mgrs.values().any(|mgr| Arc::ptr_eq(mgr, &older)) {
            log.dropped.push((name.to_string(), older));
        }
    }

    /// Replay an ALTER TABLE operation from WAL
    pub(super) fn replay_alter_table(&self, data: &[u8], lsn: u64) -> Result<()> {
        if data.is_empty() {
            return Err(Error::internal("empty ALTER TABLE data"));
        }

        let op_type = data[0];
        let mut pos = 1;

        // Read table name
        if pos + 2 > data.len() {
            return Err(Error::internal(
                "invalid ALTER TABLE data: missing table name length",
            ));
        }
        let table_name_len = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
        pos += 2;

        if pos + table_name_len > data.len() {
            return Err(Error::internal(
                "invalid ALTER TABLE data: missing table name",
            ));
        }
        let table_name = String::from_utf8(data[pos..pos + table_name_len].to_vec())
            .map_err(|e| Error::internal(format!("invalid table name: {}", e)))?;
        pos += table_name_len;

        match op_type {
            1 => {
                // AddColumn
                // Read column name
                if pos + 2 > data.len() {
                    return Err(Error::internal(
                        "invalid AddColumn data: missing column name length",
                    ));
                }
                let col_name_len =
                    u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
                pos += 2;

                if pos + col_name_len > data.len() {
                    return Err(Error::internal(
                        "invalid AddColumn data: missing column name",
                    ));
                }
                let column_name = String::from_utf8(data[pos..pos + col_name_len].to_vec())
                    .map_err(|e| Error::internal(format!("invalid column name: {}", e)))?;
                pos += col_name_len;

                // Read data type (1 byte, + 2 bytes dimension for Vector)
                if pos >= data.len() {
                    return Err(Error::internal("invalid AddColumn data: missing data type"));
                }
                let dt_tag = data[pos];
                let data_type = DataType::from_u8(dt_tag)
                    .ok_or_else(|| Error::internal("invalid data type byte"))?;
                pos += 1;
                let mut vector_dimensions: u16 = 0;
                if data_type == DataType::Vector && pos + 2 <= data.len() {
                    vector_dimensions = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap());
                    pos += 2;
                }

                // Read nullable
                if pos >= data.len() {
                    return Err(Error::internal("invalid AddColumn data: missing nullable"));
                }
                // The second bit: its build keeps where the column began
                let (nullable, born) = (data[pos] & 1 != 0, data[pos] & 2 != 0);
                pos += 1;

                // Read default expression
                let default_expr = if pos + 2 <= data.len() {
                    let expr_len =
                        u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
                    pos += 2;
                    if expr_len > 0 && pos + expr_len <= data.len() {
                        let expr = String::from_utf8(data[pos..pos + expr_len].to_vec())
                            .map_err(|e| Error::internal(format!("invalid default expr: {}", e)))?;
                        pos += expr_len;
                        Some(expr)
                    } else {
                        None
                    }
                } else {
                    None
                };

                // The default the existing rows took, in a record that carries it
                let default_bytes = data
                    .get(pos..pos + 2)
                    .map(|len| u16::from_le_bytes([len[0], len[1]]) as usize)
                    .and_then(|len| data.get(pos + 2..pos + 2 + len));
                let default_value = default_bytes
                    .filter(|bytes| !bytes.is_empty())
                    .and_then(|bytes| super::persistence::deserialize_value(bytes).ok());
                pos += default_bytes.map_or(0, |bytes| 2 + bytes.len());

                // The column's CHECK, in a record that carries one
                let check_expr = data
                    .get(pos..pos + 4)
                    .map(|len| u32::from_le_bytes([len[0], len[1], len[2], len[3]]) as usize)
                    .and_then(|len| data.get(pos + 4..pos + 4 + len))
                    .map(|bytes| {
                        String::from_utf8(bytes.to_vec())
                            .map_err(|e| Error::internal(format!("invalid check expr: {e}")))
                    })
                    .transpose()?;

                // Apply the ADD COLUMN using engine method
                self.create_column_with_default(
                    &table_name,
                    &column_name,
                    data_type,
                    nullable,
                    (default_expr, default_value, check_expr),
                    vector_dimensions,
                )?;
                let mgr = (self.segment_managers.read())
                    .get(table_name.to_lowercase().as_str())
                    .cloned();
                if let Some(mgr) = mgr.filter(|mgr| born && lsn > mgr.ddl_recorded_lsn()) {
                    let version = self.ddl.schema_epoch.load(Ordering::Acquire);
                    mgr.record_column_add(&column_name, version, Some(lsn));
                }
            }
            2 => {
                // DropColumn
                // Read column name
                if pos + 2 > data.len() {
                    return Err(Error::internal(
                        "invalid DropColumn data: missing column name length",
                    ));
                }
                let col_name_len =
                    u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
                pos += 2;

                if pos + col_name_len > data.len() {
                    return Err(Error::internal(
                        "invalid DropColumn data: missing column name",
                    ));
                }
                let column_name = String::from_utf8(data[pos..pos + col_name_len].to_vec())
                    .map_err(|e| Error::internal(format!("invalid column name: {}", e)))?;

                // Apply the DROP COLUMN using engine method
                self.drop_column_from_log(&table_name, &column_name, lsn)?;
            }
            3 => {
                // RenameColumn
                // Read old column name
                if pos + 2 > data.len() {
                    return Err(Error::internal(
                        "invalid RenameColumn data: missing old name length",
                    ));
                }
                let old_name_len =
                    u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
                pos += 2;

                if pos + old_name_len > data.len() {
                    return Err(Error::internal(
                        "invalid RenameColumn data: missing old name",
                    ));
                }
                let old_name = String::from_utf8(data[pos..pos + old_name_len].to_vec())
                    .map_err(|e| Error::internal(format!("invalid old column name: {}", e)))?;
                pos += old_name_len;

                // Read new column name
                if pos + 2 > data.len() {
                    return Err(Error::internal(
                        "invalid RenameColumn data: missing new name length",
                    ));
                }
                let new_name_len =
                    u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
                pos += 2;

                if pos + new_name_len > data.len() {
                    return Err(Error::internal(
                        "invalid RenameColumn data: missing new name",
                    ));
                }
                let new_name = String::from_utf8(data[pos..pos + new_name_len].to_vec())
                    .map_err(|e| Error::internal(format!("invalid new column name: {}", e)))?;

                // Apply the RENAME COLUMN using engine method
                self.rename_column_from_log(&table_name, &old_name, &new_name, lsn)?;
            }
            ALTER_MODIFY_COLUMN => {
                // Read column name
                if pos + 2 > data.len() {
                    return Err(Error::internal(
                        "invalid ModifyColumn data: missing column name length",
                    ));
                }
                let col_name_len =
                    u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
                pos += 2;

                if pos + col_name_len > data.len() {
                    return Err(Error::internal(
                        "invalid ModifyColumn data: missing column name",
                    ));
                }
                let column_name = String::from_utf8(data[pos..pos + col_name_len].to_vec())
                    .map_err(|e| Error::internal(format!("invalid column name: {}", e)))?;
                pos += col_name_len;

                // Read data type (1 byte, + 2 bytes dimension for Vector)
                if pos >= data.len() {
                    return Err(Error::internal(
                        "invalid ModifyColumn data: missing data type",
                    ));
                }
                let data_type = DataType::from_u8(data[pos])
                    .ok_or_else(|| Error::internal("invalid data type byte"))?;
                pos += 1;
                let mut vector_dimensions: u16 = 0;
                if data_type == DataType::Vector && pos + 2 <= data.len() {
                    vector_dimensions = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap());
                    pos += 2;
                }

                // Read nullable
                if pos >= data.len() {
                    return Err(Error::internal(
                        "invalid ModifyColumn data: missing nullable",
                    ));
                }
                let nullable = data[pos] != 0;
                pos += 1;
                // A record of a change that took a DEFAULT or a CHECK ends
                // with which it took, then each one's length and text
                let taken = data.get(pos).copied().unwrap_or(0);
                pos += 1;
                let mut text = |is_taken: bool| -> Result<Option<String>> {
                    if !is_taken {
                        return Ok(None);
                    }
                    let truncated = || Error::internal("invalid ModifyColumn data: truncated");
                    let length = data.get(pos..pos + 4).ok_or_else(truncated)?;
                    let length = u32::from_le_bytes(length.try_into().unwrap()) as usize;
                    let bytes = data.get(pos + 4..pos + 4 + length).ok_or_else(truncated)?;
                    pos += 4 + length;
                    String::from_utf8(bytes.to_vec())
                        .map(Some)
                        .map_err(|e| Error::internal(format!("invalid ModifyColumn text: {e}")))
                };
                let default = text(taken & 1 != 0)?;
                let check = text(taken & 2 != 0)?;

                self.apply_column_change(&ColumnTypeChange {
                    table: &table_name,
                    column: &column_name,
                    data_type,
                    nullable,
                    vector_dimensions,
                    default: default.as_deref(),
                    check: check.as_deref(),
                    judge: None,
                })?;
            }
            ALTER_RENAME_TABLE => {
                // The table_name read above is the old name
                let new_table_name = renamed_to(data)
                    .ok_or_else(|| Error::internal("invalid RenameTable data: missing new name"))?;

                // Apply the RENAME TABLE using engine method
                self.rename_table(&table_name, &new_table_name)?;
            }
            6 => {
                // ClusterBy: count (u16) then column indices (u16 each)
                if pos + 2 > data.len() {
                    return Err(Error::internal(
                        "invalid ALTER TABLE data: missing CLUSTER BY column count",
                    ));
                }
                let count = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
                pos += 2;
                let mut key = Vec::with_capacity(count);
                for _ in 0..count {
                    if pos + 2 > data.len() {
                        return Err(Error::internal(
                            "invalid ALTER TABLE data: truncated CLUSTER BY columns",
                        ));
                    }
                    key.push(u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize);
                    pos += 2;
                }
                self.set_cluster_key(&table_name, key)?;
            }
            ALTER_AUTO_INCREMENT | ALTER_AUTO_INCREMENT_SET => {
                let value = data
                    .get(pos..pos + 8)
                    .and_then(|bytes| bytes.try_into().ok())
                    .map(i64::from_le_bytes)
                    .ok_or_else(|| {
                        Error::internal("invalid ALTER TABLE data: missing AUTO_INCREMENT value")
                    })?;
                let store = self.get_version_store(&table_name)?;
                if op_type == ALTER_AUTO_INCREMENT {
                    store.set_auto_increment_counter(value.saturating_sub(1));
                } else {
                    // No transaction is open in replay to hold a row back
                    let largest = self.largest_row_id(&table_name, &store)?;
                    store.store_auto_increment_counter(value.max(largest));
                }
            }
            _ => {
                return Err(Error::internal(format!(
                    "unknown ALTER TABLE operation type: {}",
                    op_type
                )));
            }
        }

        Ok(())
    }

    /// Check if we should skip WAL writes (during recovery replay)
    pub(super) fn should_skip_wal(&self) -> bool {
        self.loading_from_disk.load(Ordering::Acquire)
    }

    /// Record a DDL operation to WAL
    pub(super) fn record_ddl(
        &self,
        table_name: &str,
        op: WALOperationType,
        schema_data: &[u8],
    ) -> Result<()> {
        self.record_ddl_lsn(table_name, op, schema_data).map(|_| ())
    }

    /// Record a DDL operation to WAL and say where: the record's LSN, or
    /// None when nothing was written (loading from disk, no persistence)
    pub(super) fn record_ddl_lsn(
        &self,
        table_name: &str,
        op: WALOperationType,
        schema_data: &[u8],
    ) -> Result<Option<u64>> {
        if self.should_skip_wal() {
            return Ok(None);
        }
        if let Some(ref pm) = *self.persistence
            && pm.is_enabled()
        {
            return pm.record_ddl_operation(table_name, op, schema_data);
        }
        Ok(None)
    }

    /// Get or create a segment manager for a table.
    pub(super) fn get_or_create_segment_manager(
        &self,
        table_name: &str,
    ) -> Arc<crate::storage::volume::manifest::SegmentManager> {
        get_or_create_segment_manager(&self.segment_managers, &self.persistence, table_name)
    }

    /// The directory of `table_name`'s files: its manager's, or the one
    /// named after the table when it has none
    pub(super) fn table_dir(
        &self,
        pm: &PersistenceManager,
        table_name: &str,
    ) -> std::path::PathBuf {
        let mgr = self.segment_managers.read().get(table_name).cloned();
        mgr.and_then(|mgr| mgr.table_dir())
            .unwrap_or_else(|| pm.path().join("volumes").join(table_name))
    }

    /// Clean up stale .dv files from disk left over by previous versions.
    /// In the new design, delete vectors are no longer used. Hot versions
    /// shadow cold versions via skip sets at scan time.
    pub(super) fn cleanup_stale_dv_files(&self) {
        if !self
            .persistence
            .as_ref()
            .as_ref()
            .is_some_and(|pm| pm.is_enabled())
        {
            return;
        }

        // Collect table directories under read lock, then process without holding it
        let table_dirs: Vec<std::path::PathBuf> = {
            let mgrs = self.segment_managers.read();
            mgrs.values().filter_map(|mgr| mgr.table_dir()).collect()
        };

        for table_dir in &table_dirs {
            if let Ok(entries) = std::fs::read_dir(table_dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.extension().and_then(|e| e.to_str()) == Some("dv") {
                        let _ = std::fs::remove_file(&path);
                    }
                }
            }
        }
    }

    /// Register a frozen volume into a table's segment manager.
    /// Uses a fresh auto-assigned segment ID.
    #[cfg(test)]
    pub(super) fn register_volume(
        &self,
        table_name: &str,
        volume: Arc<crate::storage::volume::writer::FrozenVolume>,
    ) -> Result<()> {
        let mgr = self.get_or_create_segment_manager(table_name);
        let seg_id = mgr.manifest_mut().allocate_segment_id();
        self.register_volume_with_id(table_name, volume, seg_id)
    }

    /// Register a frozen volume with a specific segment ID.
    /// Used during startup to restore stable IDs from volume filenames,
    /// ensuring .dv files match their segments across restarts.
    pub(super) fn register_volume_with_id(
        &self,
        table_name: &str,
        volume: Arc<crate::storage::volume::writer::FrozenVolume>,
        seg_id: u64,
    ) -> Result<()> {
        // A file-backed volume carries the handle it was opened with; only
        // a memory-backed one has to resolve a path here
        let file = volume.file_owner().or_else(|| {
            self.get_or_create_segment_manager(table_name)
                .file_of(seg_id)
        });
        if let Some(file) = &file {
            file.remember(&volume);
        }
        self.register_volume_with_id_and_seal_seq(
            table_name,
            volume,
            seg_id,
            0,
            self.ddl.schema_epoch.load(Ordering::Acquire),
            file,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn register_volume_with_id_and_seal_seq(
        &self,
        table_name: &str,
        volume: Arc<crate::storage::volume::writer::FrozenVolume>,
        seg_id: u64,
        seal_seq: u64,
        schema_version: u64,
        file: Option<Arc<crate::storage::volume::writer::VolumeFile>>,
        side: Option<Arc<crate::storage::volume::secondary::IndexFile>>,
    ) -> Result<()> {
        use crate::storage::volume::manifest::SegmentMeta;
        let mgr = self.get_or_create_segment_manager(table_name);
        let (min_id, max_id) = volume.id_bounds().unwrap_or((0, 0));
        let row_count = volume.meta.row_count;
        // The mapping is computed against the schema current now, under
        // the schema cache's read lock held until the segment is visible:
        // a change replaces the schema under that lock's write side and
        // propagates its history after, so this publication is wholly
        // before the change, whose propagation then covers it, or wholly
        // after it
        let schemas = self.schemas.read();
        let schema = schemas.get(&table_name.to_lowercase()).map(|s| &**s);
        mgr.register_segment_with_owner(
            seg_id,
            volume,
            SegmentMeta {
                segment_id: seg_id,
                file_path: std::path::PathBuf::new(),
                row_count,
                min_row_id: min_id,
                max_row_id: max_id,
                creation_lsn: 0,
                seal_seq,
                schema_version,
            },
            schema,
            file,
            side,
        )
    }

    /// Discover volume table directories and load their manifests before WAL replay.
    /// None selects legacy recovery when there are no volume table directories.
    /// Some selects volume recovery with its manifest-derived replay LSN.
    /// A directory named by a table id gives its manager to `unclaimed`
    pub(super) fn load_manifests_from_volumes(
        &self,
        unclaimed: &mut KeyMap<
            crate::storage::volume::manifest::TableId,
            Arc<crate::storage::volume::manifest::SegmentManager>,
        >,
    ) -> Result<Option<u64>> {
        let pm = match self.persistence.as_ref() {
            Some(pm) if pm.is_enabled() => pm,
            _ => return Ok(None),
        };

        let vol_dir = pm.path().join("volumes");
        let entries = match std::fs::read_dir(&vol_dir) {
            Ok(e) => e,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => {
                return Err(Error::internal(format!(
                    "failed to read volume directory '{}': {}",
                    vol_dir.display(),
                    e
                )));
            }
        };

        let mut min_checkpoint_lsn: u64 = u64::MAX;
        let mut has_table_dirs = false;
        let mut any_loaded = false;
        // A table directory whose manifest holds no boundary, or has none
        let mut unbounded = false;

        for entry in entries {
            let entry = entry?;
            if !entry.file_type()?.is_dir() {
                continue;
            }
            has_table_dirs = true;

            let table_name = entry.file_name().to_string_lossy().to_lowercase();

            // Try to load manifest from this table directory
            match crate::storage::volume::manifest::SegmentManager::load_from_disk(
                &table_name,
                &vol_dir,
            ) {
                Ok(Some(mgr)) => {
                    let lsn = mgr.manifest().checkpoint_lsn;
                    if lsn > 0 && lsn < min_checkpoint_lsn {
                        min_checkpoint_lsn = lsn;
                    }
                    unbounded |= lsn == 0;
                    any_loaded = true;
                    // The replay of the record that created it names its table
                    if let Some(table_id) = mgr.table_id() {
                        if *entry.file_name() == *table_id.to_string() {
                            unclaimed.insert(table_id, Arc::new(mgr));
                            continue;
                        }
                        if mgr.table_name().as_str() != table_name {
                            return Err(Error::internal(format!(
                                "the manifest in volume directory '{}' is of table id {} \
                                 (refusing to open with a misplaced table)",
                                entry.path().display(),
                                table_id
                            )));
                        }
                        // The table took the id and its directory has not moved yet
                        mgr.loaded_under_name();
                    }
                    // A rename moves the directory before its manifest is
                    // written again: the directory holds the table's name,
                    // and the log's records before the rename the written one
                    let written = mgr.table_name();
                    if written.as_str() != table_name {
                        mgr.rename(&table_name);
                    }

                    // Store the segment manager so WAL replay can use
                    // is_row_id_in_volume_range() for tombstone creation.
                    let mgr = Arc::new(mgr);
                    let mut mgrs = self.segment_managers.write();
                    if written.as_str() != table_name {
                        // A directory of that name keeps its own manager
                        mgrs.entry(written.to_string())
                            .or_insert_with(|| Arc::clone(&mgr));
                    }
                    mgrs.insert(table_name, mgr);
                }
                Ok(None) => {
                    // No manifest.bin in this directory, skip
                    unbounded = true;
                }
                Err(e) => {
                    return Err(Error::Internal {
                        message: format!(
                            "failed to load manifest {}: {} (refusing to open \
                             with a partially visible catalog; if the manifest is damaged, \
                             recover with 'stoolap --reset-volumes --restore' from a snapshot)",
                            entry.path().join("manifest.bin").display(),
                            e
                        ),
                    });
                }
            }
        }

        if !has_table_dirs {
            return Ok(None);
        }
        if !any_loaded {
            // No manifests found, remove checkpoint.meta if present
            // to ensure full WAL replay
            let checkpoint_path = pm.path().join("wal").join("checkpoint.meta");
            let _ = std::fs::remove_file(checkpoint_path);
            return Ok(Some(0));
        }

        if !unbounded {
            return Ok(Some(min_checkpoint_lsn));
        }
        // A table without a boundary has its rows past the published one: a
        // checkpoint publishes it once every manifest is written, so a crash
        // between two manifests leaves a new boundary beside one at 0. With
        // none to read, the whole log if it is all there, else as before
        let wal_dir = pm.path().join("wal");
        use crate::storage::mvcc::wal_manager::{CheckpointMetadata, WALManager};
        let published = match CheckpointMetadata::read_from_file(&wal_dir.join("checkpoint.meta")) {
            Ok(checkpoint) => checkpoint.lsn,
            Err(_) if WALManager::holds_log_from_start(&wal_dir) => 0,
            Err(_) => u64::MAX,
        };
        Ok(Some(match min_checkpoint_lsn.min(published) {
            u64::MAX => 0,
            lsn => lsn,
        }))
    }

    /// Load standalone volumes from the volumes/ directory.
    ///
    /// These are created by seal_hot_buffers and compact_volumes during runtime.
    /// They supplement the snapshot-adjacent .vol files loaded during load_snapshots.
    pub(super) fn load_standalone_volumes(&self) {
        let pm = match self.persistence.as_ref() {
            Some(pm) if pm.is_enabled() => pm,
            _ => return,
        };

        let vol_dir = pm.path().join("volumes");
        if !vol_dir.exists() {
            return;
        }

        let entries = match std::fs::read_dir(&vol_dir) {
            Ok(e) => e,
            Err(_) => return,
        };

        for entry in entries.flatten() {
            if !entry.file_type().map(|ft| ft.is_dir()).unwrap_or(false) {
                continue;
            }

            let table_name = entry.file_name().to_string_lossy().to_lowercase();

            {
                let schemas = self.schemas.read();
                if !schemas.contains_key(&table_name) {
                    continue;
                }
            }

            let table_dir = vol_dir.join(&table_name);
            let paths = crate::storage::volume::io::list_volumes(&table_dir);
            if paths.is_empty() {
                continue;
            }

            // Each volume with its side file, opened with it
            #[allow(clippy::type_complexity)]
            let mut standalone: Vec<(
                u64,
                Arc<crate::storage::volume::writer::FrozenVolume>,
                Option<Arc<crate::storage::volume::secondary::IndexFile>>,
            )> = Vec::new();

            // The table's side files, read once for every volume
            let sides = crate::storage::volume::secondary::SideFiles::in_dir(&table_dir);
            for path in paths {
                let volume_id = parse_volume_id(&path);
                let volume = match crate::storage::volume::io::read_volume_from_disk(&path) {
                    Ok(volume) => Arc::new(volume),
                    Err(e) => {
                        eprintln!(
                            "Warning: Failed to read volume {:?}: {}. Skipping file.",
                            path, e
                        );
                        continue;
                    }
                };

                let stable_id = volume_id.unwrap_or(0);
                let side = sides.open_for(&path, stable_id);
                standalone.push((stable_id, volume, side));
            }

            if standalone.is_empty() {
                continue;
            }

            // Load volumes that are listed in the manifest. Orphan files
            // (not in manifest) are cleaned up.
            let mgr = self.get_or_create_segment_manager(&table_name);
            for (stable_id, vol, side) in standalone {
                if stable_id > 0 {
                    if mgr.has_segment(stable_id) {
                        continue;
                    }
                    if !mgr.is_recorded_file(stable_id, &vol) {
                        eprintln!(
                            "Warning: volume segment {} is not the file the manifest recorded. Skipping file.",
                            stable_id
                        );
                        continue;
                    }
                    // Only load if manifest lists this segment_id.
                    if !mgr.load_volume_for_existing_segment(stable_id, Arc::clone(&vol), side) {
                        // Orphan — not in manifest. Skip (file cleanup handled elsewhere).
                    }
                }
                // Volumes without parseable IDs are orphans — skip.
            }
            // Recompute visibility bitmaps after all volumes for this table are loaded.
            mgr.recompute_visibility();
        }
    }

    /// Load standalone volumes without requiring schemas to exist.
    ///
    /// Used during the new volume-only recovery path where volumes are loaded
    /// BEFORE WAL replay (which creates schemas). Volumes carry their own schema
    /// in the file format, so no external schema lookup is needed.
    /// Returns each listed volume file that did not read, with its table's
    /// directory. A directory of a table id loads into its manager in
    /// `unclaimed`
    pub(super) fn load_standalone_volumes_no_schema_check(
        &self,
        unclaimed: &KeyMap<
            crate::storage::volume::manifest::TableId,
            Arc<crate::storage::volume::manifest::SegmentManager>,
        >,
    ) -> Vec<(std::path::PathBuf, String)> {
        let mut unreadable = Vec::new();
        let pm = match self.persistence.as_ref() {
            Some(pm) if pm.is_enabled() => pm,
            _ => return unreadable,
        };

        let vol_dir = pm.path().join("volumes");
        if !vol_dir.exists() {
            return unreadable;
        }

        let entries = match std::fs::read_dir(&vol_dir) {
            Ok(e) => e,
            Err(_) => return unreadable,
        };

        for entry in entries.flatten() {
            if !entry.file_type().map(|ft| ft.is_dir()).unwrap_or(false) {
                continue;
            }

            let table_name = entry.file_name().to_string_lossy().to_lowercase();

            // .vol files with no manifest.bin: either a crash before the
            // first manifest write (WAL replay covers the data) or a lost
            // manifest (these files may be the only copy). An empty manager
            // would treat every segment as an orphan and delete it, so leave
            // the files untouched instead.
            let table_dir = vol_dir.join(&table_name);
            if !table_dir.join("manifest.bin").exists() {
                continue;
            }

            // A manifest whose every file is gone still lists their segments
            let paths = crate::storage::volume::io::list_volumes(&table_dir);

            let by_id = crate::storage::volume::manifest::TableId::parse(&table_name)
                .and_then(|table_id| unclaimed.get(&table_id))
                .filter(|mgr| mgr.table_dir().as_ref() == Some(&table_dir));
            let mgr = match by_id {
                Some(mgr) => Arc::clone(mgr),
                None => self.get_or_create_segment_manager(&table_name),
            };
            let sides = crate::storage::volume::secondary::SideFiles::in_dir(&table_dir);
            for path in paths {
                let volume_id = parse_volume_id(&path);
                let stable_id = volume_id.unwrap_or(0);

                // Check manifest membership BEFORE expensive disk I/O.
                // Orphan .vol files (from compaction or crash) are cleaned up
                // without being deserialized.
                if stable_id == 0 {
                    let _ = std::fs::remove_file(&path);
                    sides.retire_for(&path);
                    continue;
                }
                if mgr.has_segment(stable_id) {
                    continue;
                }
                if !mgr.manifest_has_segment(stable_id) {
                    let _ = std::fs::remove_file(&path);
                    sides.retire_for(&path);
                    continue;
                }

                // Segment is in manifest but not yet loaded: read from disk.
                let volume = match crate::storage::volume::io::read_volume_from_disk(&path) {
                    Ok(volume) => Arc::new(volume),
                    Err(e) => {
                        let detail = format!("volume {:?} does not read: {}", path, e);
                        unreadable.push((table_dir.clone(), detail));
                        continue;
                    }
                };
                if !mgr.is_recorded_file(stable_id, &volume) {
                    let detail = format!("volume {:?} is not the file the manifest recorded", path);
                    unreadable.push((table_dir.clone(), detail));
                    continue;
                }
                let side = sides.open_for(&path, stable_id);
                mgr.load_volume_for_existing_segment(stable_id, volume, side);
            }
            // Recompute visibility bitmaps after all volumes for this table are loaded.
            mgr.recompute_visibility();
        }
        unreadable
    }

    /// Once the log is replayed, a segment a manifest still lists without a
    /// loaded volume has its rows nowhere else, so its table refuses every
    /// statement; `unreadable` names the files that did not read
    pub(super) fn mark_unloaded_tables(&self, unreadable: &[(std::path::PathBuf, String)]) {
        let mgrs: Vec<_> = (self.segment_managers.read().iter())
            .map(|(table, mgr)| (table.clone(), Arc::clone(mgr)))
            .collect();
        for (table, mgr) in mgrs {
            let listed: Vec<u64> = (mgr.manifest().segments.iter())
                .map(|segment| segment.segment_id)
                .collect();
            let missing: Vec<u64> = listed
                .into_iter()
                .filter(|&id| !mgr.has_segment(id))
                .collect();
            if missing.is_empty() {
                continue;
            }
            let mut reason = format!("listed volume segments {:?} did not load", missing);
            let dir = mgr.table_dir();
            for (_, detail) in unreadable.iter().filter(|(of, _)| dir.as_ref() == Some(of)) {
                reason.push_str("; ");
                reason.push_str(detail);
            }
            self.mark_unread(&table, reason);
        }
    }

    /// Sync auto-increment counters from segment data.
    ///
    /// After WAL replay, ensure auto-increment counters account for
    /// the max row_id in segments (which may be higher than hot buffer).
    /// Normal secondary indexes are NOT populated from cold data.
    /// HNSW is the one cold index that needs explicit graph rebuild.
    /// The largest sequence the volumes and tombstones loaded from disk carry
    pub(super) fn persisted_sequence_floor(&self) -> i64 {
        let mgrs = self.segment_managers.read();
        let mut floor = 0u64;
        for mgr in mgrs.values() {
            for seg in &mgr.manifest().segments {
                floor = floor.max(seg.seal_seq);
            }
            for (_, seq) in mgr.tombstone_set().iter() {
                floor = floor.max(seq);
            }
        }
        floor as i64
    }

    pub(super) fn sync_auto_increment_from_segments(&self) -> Result<()> {
        let mut segment_data: Vec<_> = {
            let mgrs = self.segment_managers.read();
            if mgrs.is_empty() {
                return Ok(());
            }
            mgrs.iter()
                .map(|(table_name, mgr)| (table_name.clone(), Arc::clone(mgr), 0i64))
                .collect()
        };

        for (_, mgr, max_vol_row_id) in &mut segment_data {
            *max_vol_row_id = max_volume_row_id(mgr)?;
        }

        let stores = self.version_stores.read();
        for (table_name, _, max_vol_row_id) in &segment_data {
            if *max_vol_row_id > 0
                && let Some(store) = stores.get(table_name)
            {
                store.set_auto_increment_counter(*max_vol_row_id);
            }
        }
        Ok(())
    }
}
