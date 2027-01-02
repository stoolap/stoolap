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
use crate::core::{history_base_name, history_table_name};

// ============================================================================
// Binary Snapshot Metadata Functions
// ============================================================================
// Format: MAGIC(4) | VERSION(4) | LSN(8) | TIMESTAMP(8) | CRC32(4) = 28 bytes
// Magic bytes: 0x534E4150 ("SNAP" in ASCII)

/// Magic bytes for snapshot metadata ("SNAP" in ASCII)
const SNAPSHOT_META_MAGIC: u32 = 0x50414E53; // "SNAP" in little-endian

/// Current version of the snapshot metadata format
const SNAPSHOT_META_VERSION: u32 = 1;

/// Read binary snapshot metadata, returns the LSN or 0 if invalid/not found
fn read_snapshot_metadata(path: &std::path::Path) -> u64 {
    let data = match std::fs::read(path) {
        Ok(d) => d,
        Err(_) => return 0,
    };

    // Minimum size: 28 bytes
    if data.len() < 28 {
        return 0;
    }

    // Verify magic
    let magic = u32::from_le_bytes(data[0..4].try_into().unwrap());
    if magic != SNAPSHOT_META_MAGIC {
        return 0;
    }

    // Verify version (must be compatible)
    let version = u32::from_le_bytes(data[4..8].try_into().unwrap());
    if version > SNAPSHOT_META_VERSION {
        eprintln!(
            "Warning: Snapshot metadata version {} is newer than supported {}",
            version, SNAPSHOT_META_VERSION
        );
        return 0;
    }

    // Verify CRC32
    let stored_crc = u32::from_le_bytes(data[24..28].try_into().unwrap());
    let computed_crc = crc32fast::hash(&data[0..24]);
    if stored_crc != computed_crc {
        eprintln!("Warning: Snapshot metadata checksum mismatch");
        return 0;
    }

    // Extract LSN
    u64::from_le_bytes(data[8..16].try_into().unwrap())
}

/// Rename a backup snapshot's written temp file into place
fn rename_snapshot(
    temp_path: &std::path::Path,
    final_path: &std::path::Path,
) -> std::io::Result<()> {
    #[cfg(any(test, feature = "test-failpoints"))]
    if crate::storage::failpoints::volume::snapshot_rename_fails() {
        return Err(std::io::Error::other("failpoint: snapshot rename"));
    }
    std::fs::rename(temp_path, final_path)
}

/// Write binary snapshot metadata (atomic via temp file + rename)
fn write_snapshot_metadata(path: &std::path::Path, lsn: u64) -> Result<()> {
    use std::io::Write;

    let mut buf = Vec::with_capacity(28);

    // Magic (4 bytes)
    buf.extend_from_slice(&SNAPSHOT_META_MAGIC.to_le_bytes());

    // Version (4 bytes)
    buf.extend_from_slice(&SNAPSHOT_META_VERSION.to_le_bytes());

    // LSN (8 bytes)
    buf.extend_from_slice(&lsn.to_le_bytes());

    // Timestamp in milliseconds since epoch (8 bytes)
    let timestamp = crate::common::time_compat::SystemTime::now()
        .duration_since(crate::common::time_compat::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    buf.extend_from_slice(&timestamp.to_le_bytes());

    // CRC32 of the data portion (magic + version + lsn + timestamp)
    let crc = crc32fast::hash(&buf);
    buf.extend_from_slice(&crc.to_le_bytes());

    // Write atomically using temp file and rename
    let temp_path = path.with_extension("bin.tmp");

    let mut file = std::fs::File::create(&temp_path).map_err(|e| {
        Error::internal(format!(
            "failed to create snapshot metadata temp file: {}",
            e
        ))
    })?;

    file.write_all(&buf)
        .map_err(|e| Error::internal(format!("failed to write snapshot metadata: {}", e)))?;

    file.sync_all()
        .map_err(|e| Error::internal(format!("failed to sync snapshot metadata: {}", e)))?;

    // Atomic rename
    std::fs::rename(&temp_path, path)
        .map_err(|e| Error::internal(format!("failed to rename snapshot metadata: {}", e)))?;

    // Sync directory to ensure rename is durable.
    // Windows does not support opening directories for fsync.
    #[cfg(not(windows))]
    if let Some(parent) = path.parent()
        && let Ok(dir_file) = std::fs::File::open(parent)
    {
        let _ = dir_file.sync_all();
    }

    Ok(())
}

/// Removes the table directories a failed snapshot migration made under
/// `vol_dir`: the migration starts only when it holds none, and one left
/// without a manifest would make the next open skip the snapshots
pub(super) fn remove_migration_volumes(vol_dir: &std::path::Path) {
    for entry in std::fs::read_dir(vol_dir).into_iter().flatten().flatten() {
        if entry.file_type().is_ok_and(|ft| ft.is_dir()) {
            let _ = std::fs::remove_dir_all(entry.path());
        }
    }
}

/// A table a restore has read from a backup before the live data goes
struct BackupTable {
    schema: Schema,
    store: Arc<VersionStore>,
    /// The volume file beside the snapshot that holds its rows, if any
    volume: Option<std::path::PathBuf>,
    scratch: Option<RestoreScratch>,
    /// The auto-increment counter the snapshot carries, if any
    auto_increment: Option<i64>,
}

/// An error unless each system-versioned table of a restore comes with its
/// history table and each history table with the table it is of, both from
/// one backup: alone, a history table would open as an ordinary one. `files`
/// names the snapshot each of `tables` was read from
fn check_history_pairs(
    files: &[(String, std::path::PathBuf)],
    tables: &[BackupTable],
) -> Result<()> {
    let snapshots: Vec<_> = files.iter().map(|(_, path)| path).zip(tables).collect();
    for (path, table) in &snapshots {
        let name = table.schema.table_name_lower.as_str();
        let versioned = table.schema.is_versioned();
        if !versioned && !super::snapshot::is_of_versioned(path)? {
            continue;
        }
        let other = match versioned {
            true => history_table_name(name),
            false => history_base_name(name).unwrap_or_default().to_string(),
        };
        let paired = snapshots.iter().any(|(beside, table)| {
            table.schema.table_name_lower == other
                && (versioned || table.schema.is_versioned())
                && beside.file_name() == path.file_name()
        });
        if !paired {
            return Err(Error::internal(format!(
                "Cannot restore: the backup of table '{name}' needs the one of '{other}' taken \
                 with it, the two being a system-versioned table and its history"
            )));
        }
    }
    Ok(())
}

/// A volume a restore converted beside a backup, removed with the mark its
/// promotion leaves once the restore is done with it, whatever the outcome
struct RestoreScratch(std::path::PathBuf);

impl Drop for RestoreScratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
        let _ = std::fs::remove_file(self.0.with_extension("vol.promoted"));
    }
}

/// Writes the live rows of the backup snapshot `reader` reads to the volume
/// file `vol_path`, each as a seal writes it, and gives the volume; a row
/// that gives a TIMESTAMP column a time no table stores refuses it
pub(super) fn convert_backup_snapshot(
    mut reader: super::snapshot::SnapshotReader,
    schema: &Schema,
    vol_path: &Path,
) -> Result<crate::storage::volume::writer::FrozenVolume> {
    // The volume id is assigned when the file is promoted, so the root records none
    let mut writer = crate::storage::volume::output::VolumeFileWriter::at(
        vol_path.to_path_buf(),
        0,
        schema,
        reader.row_count() as usize,
        true,
    )?;
    let mut fed = Ok(());
    reader.for_each(|row_id, version| {
        if !version.is_deleted() {
            let own = version.data.len();
            let row = super::table::normalize_row_to_schema(version.data, schema);
            let mut cells = schema.columns.iter().zip(row.iter()).enumerate();
            let unstored = cells.find_map(|(at, (column, held))| {
                let stamp = column.data_type == DataType::Timestamp;
                let t = stamp.then(|| crate::core::value::unstored_timestamp(held))??;
                // A cell past the row's own reads the column's DEFAULT
                let held = if at < own {
                    held.data_type()
                } else {
                    DataType::Null
                };
                Some((&column.name, held, t))
            });
            fed = match unstored {
                Some((column, held, t)) => {
                    Err(unstored_in_backup(schema, row_id, column, held, &t))
                }
                None => writer.add_row(row_id, &row),
            };
        }
        fed.is_ok()
    })?;
    fed?;
    if writer.rows() == 0 {
        writer.abort();
        return crate::storage::volume::writer::VolumeBuilder::new(schema).finish();
    }
    writer.finish().map(|(volume, _)| volume)
}

/// The error of a backup whose row `row_id` gives TIMESTAMP column `column`
/// of table `schema` the time `t`, held as `held`, which no table stores
fn unstored_in_backup(
    schema: &Schema,
    row_id: i64,
    column: &str,
    held: DataType,
    t: &chrono::DateTime<chrono::Utc>,
) -> Error {
    Error::internal(format!(
        "row {row_id} {}: TIMESTAMP {t}. Open the database the backup was taken from with the \
         version that wrote it, {}, and take a new backup",
        retype::unstored_source(column, held),
        retype::mend_unstored(&schema.table_name, column, held)
    ))
}

/// Gives each column of `schema` with a DEFAULT expression and no value
/// the value of its expression, which `normalize_row_to_schema` reads
pub(super) fn fill_schema_defaults(schema: &mut Schema) {
    for col in &mut schema.columns {
        if col.default_value.is_none()
            && let Some(ref expr) = col.default_expr
        {
            // A record from before the value was kept, or one whose build
            // could not compute it
            col.default_value = default_of_text(expr, &col.name, col.data_type, false);
        }
    }
}

/// Read snapshot LSN from either binary or JSON format (backward compatibility)
fn read_snapshot_lsn(snapshot_dir: &std::path::Path) -> u64 {
    // First try new binary format
    let bin_path = snapshot_dir.join("snapshot_meta.bin");
    if bin_path.exists() {
        let lsn = read_snapshot_metadata(&bin_path);
        if lsn > 0 {
            return lsn;
        }
    }

    // Fall back to old JSON format for backward compatibility
    let json_path = snapshot_dir.join("snapshot_meta.json");
    if json_path.exists()
        && let Ok(content) = std::fs::read_to_string(&json_path)
    {
        return content
            .trim()
            .strip_prefix("{\"lsn\":")
            .and_then(|s| s.strip_suffix("}"))
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0);
    }

    0
}

impl MVCCEngine {
    /// Load table snapshots from disk for faster recovery
    ///
    /// Returns the LSN of the snapshot (or 0 if no snapshots found)
    pub(super) fn load_snapshots(&self) -> Result<u64> {
        let pm = match self.persistence.as_ref() {
            Some(pm) if pm.is_enabled() => pm,
            _ => return Ok(0),
        };

        let snapshot_dir = pm.path().join("snapshots");
        if !snapshot_dir.exists() {
            return Ok(0); // No snapshots directory
        }

        // Read the snapshot LSN from metadata (supports both binary and JSON formats)
        let metadata_lsn = read_snapshot_lsn(&snapshot_dir);

        // Track min source_lsn from snapshot headers for crash-safe replay.
        // We use MIN (not max) because after a crash during snapshot rename,
        // some tables may have new snapshots (high LSN) while others still have
        // old snapshots (low LSN). Using max would skip WAL entries needed by
        // tables with old snapshots.
        let mut min_header_lsn: u64 = u64::MAX;
        let mut any_snapshot_loaded = false;

        // Find and load table snapshots
        let table_dirs = match std::fs::read_dir(&snapshot_dir) {
            Ok(entries) => entries,
            Err(_) => return Ok(0),
        };

        for entry in table_dirs.flatten() {
            if !entry.file_type().map(|ft| ft.is_dir()).unwrap_or(false) {
                continue;
            }

            let table_name = entry.file_name().to_string_lossy().to_string();

            // Find snapshot files newest-first and try each until one loads.
            // This provides fallback: if the latest snapshot is corrupted,
            // we can load the previous one and replay WAL from its LSN.
            let snapshot_paths = Self::find_snapshots_newest_first(&entry.path());
            for snapshot_path in &snapshot_paths {
                // Into the hot buffer whatever its size: the log is replayed
                // over it, and the open seals it
                let load_result = self.load_table_snapshot(&table_name, snapshot_path);
                match load_result {
                    Ok(source_lsn) => {
                        any_snapshot_loaded = true;
                        if source_lsn < min_header_lsn {
                            min_header_lsn = source_lsn;
                        }
                        // Extract timestamp from snapshot filename for HNSW graph pairing.
                        // Format: "snapshot-{timestamp}.bin" → extract "{timestamp}"
                        if let Some(fname) = snapshot_path.file_name().and_then(|n| n.to_str())
                            && let Some(ts) = fname
                                .strip_prefix("snapshot-")
                                .and_then(|s| s.strip_suffix(".bin"))
                        {
                            self.snapshot_timestamps
                                .write()
                                .insert(table_name.clone(), ts.to_string());
                        }
                        break; // Successfully loaded, stop trying older snapshots
                    }
                    Err(e) => {
                        eprintln!("Warning: Failed to load snapshot for {}: {}", table_name, e);
                        // Try the next (older) snapshot
                    }
                }
            }
        }

        // If no snapshot loaded successfully, replay WAL from the beginning.
        // This handles the case where snapshot files are corrupted — we must NOT trust
        // metadata_lsn because those entries are not in any loaded snapshot.
        // Also remove checkpoint.meta, which was created alongside the snapshot —
        // if the snapshot is gone, the checkpoint is invalid and would cause
        // replay_two_phase to skip entries that need to be replayed.
        if !any_snapshot_loaded {
            let checkpoint_path = pm.path().join("wal").join("checkpoint.meta");
            let _ = std::fs::remove_file(checkpoint_path);
            return Ok(0);
        }

        // Use the SMALLER of metadata LSN and min header LSN for safety.
        // - Normal case: metadata_lsn == header_lsn (consistent)
        // - Crash during snapshot rename: metadata_lsn may be old (or 0),
        //   header_lsn reflects the oldest snapshot — use the smaller to ensure
        //   WAL replay covers all tables
        // - If metadata is missing (0), header_lsn provides fallback
        let snapshot_lsn = if metadata_lsn == 0 {
            min_header_lsn
        } else if min_header_lsn == u64::MAX {
            metadata_lsn
        } else {
            std::cmp::min(metadata_lsn, min_header_lsn)
        };

        Ok(snapshot_lsn)
    }

    /// Find snapshot files in a directory, sorted newest-first.
    /// Returns all snapshot-*.bin files so the caller can try fallbacks if the latest is corrupt.
    fn find_snapshots_newest_first(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
        let mut snapshots: Vec<std::path::PathBuf> = match std::fs::read_dir(dir) {
            Ok(entries) => entries
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .map(|n| n.starts_with("snapshot-") && n.ends_with(".bin"))
                        .unwrap_or(false)
                })
                .collect(),
            Err(_) => return Vec::new(),
        };

        // Sort by name (timestamp in filename) then reverse for newest-first
        snapshots.sort();
        snapshots.reverse();

        snapshots
    }

    /// Load a single table's snapshot from disk into the hot buffer.
    /// Returns the source_lsn from the snapshot header (0 if v2 format or not available)
    fn load_table_snapshot(&self, _table_name: &str, snapshot_path: &Path) -> Result<u64> {
        let (schema, version_store, source_lsn, _) =
            self.read_table_snapshot(snapshot_path, false)?;
        self.install_table(schema, version_store, false)?;
        Ok(source_lsn)
    }

    /// Reads a table's snapshot into a version store no map holds: its
    /// schema, with the values of its defaults when `defaults`, the store
    /// with the snapshot's rows, the snapshot's source LSN and the
    /// auto-increment counter it carries
    fn read_table_snapshot(
        &self,
        snapshot_path: &Path,
        defaults: bool,
    ) -> Result<(Schema, Arc<VersionStore>, u64, Option<i64>)> {
        let mut reader = super::snapshot::SnapshotReader::open(snapshot_path)?;

        // Get the source LSN from the snapshot header (v3+ format)
        let source_lsn = reader.source_lsn();
        let auto_increment = reader.auto_increment();

        // Get the schema from the snapshot
        let mut schema = reader.schema().clone();
        if defaults {
            fill_schema_defaults(&mut schema);
        }
        let version_store = self.empty_version_store(&schema);

        // Load all rows from the snapshot
        reader.for_each(|row_id, mut version| {
            // Snapshot versions have txn_id = -1, we need to use the recovery txn_id
            version.txn_id = super::RECOVERY_TRANSACTION_ID;

            // Apply to version store
            version_store.apply_recovered_version(row_id, version);
            true
        })?;
        Ok((schema, version_store, source_lsn, auto_increment))
    }

    /// An empty version store of table `schema`, with its primary key index
    fn empty_version_store(&self, schema: &Schema) -> Arc<VersionStore> {
        let version_store = Arc::new(VersionStore::with_visibility_checker(
            schema.table_name.clone(),
            schema.clone(),
            registry_as_visibility_checker(&self.registry),
        ));
        register_pk_index(schema, &version_store);
        version_store
    }

    /// Puts table `schema` with `version_store` in the engine's maps; with
    /// `new_id`, as a table a restore creates, with a new id and its files
    fn install_table(
        &self,
        schema: Schema,
        version_store: Arc<VersionStore>,
        new_id: bool,
    ) -> Result<()> {
        let table_name_lower = schema.table_name_lower.clone();
        if new_id {
            self.create_restored_table_files(&table_name_lower)?;
        }
        (self.schemas.write()).insert(table_name_lower.clone(), CompactArc::new(schema));
        (self.version_stores.write()).insert(table_name_lower, version_store);
        Ok(())
    }

    /// Reads the table a restore takes from the backup snapshot at
    /// `snapshot_path`, changing nothing of the live database: the volume
    /// file beside the snapshot, one converted from a snapshot above 16 MiB
    /// and kept until the restore is done, or else the snapshot's rows. A
    /// row that gives a TIMESTAMP column a time no table stores refuses it
    fn read_backup_table(&self, snapshot_path: &Path) -> Result<BackupTable> {
        let vol_path = snapshot_path.with_extension("vol");
        let file_size = std::fs::metadata(snapshot_path).map_or(0, |m| m.len());
        if !vol_path.exists() && file_size <= 16 * 1024 * 1024 {
            // The rows are judged by the defaults the restore ends with, which a short row reads
            let (schema, store, _, auto_increment) =
                self.read_table_snapshot(snapshot_path, true)?;
            if let Some((row_id, at, held, t)) = store.unstored_timestamp() {
                let column = &schema.columns[at].name;
                return Err(unstored_in_backup(&schema, row_id, column, held, &t));
            }
            return Ok(BackupTable {
                schema,
                store,
                volume: None,
                scratch: None,
                auto_increment,
            });
        }
        let reader = super::snapshot::SnapshotReader::open(snapshot_path)?;
        let auto_increment = reader.auto_increment();
        let mut schema = reader.schema().clone();
        let (volume, vol_path, scratch) = match vol_path.exists() {
            true => {
                // A cell the volume lacks reads the default the restore ends with
                fill_schema_defaults(&mut schema);
                let volume = crate::storage::volume::io::read_volume_from_disk(&vol_path)?;
                (volume, vol_path, None)
            }
            false => {
                let scratch = RestoreScratch(snapshot_path.with_extension("restore.vol"));
                let volume = convert_backup_snapshot(reader, &schema, &scratch.0)?;
                (volume, scratch.0.clone(), Some(scratch))
            }
        };
        if let Some((row_id, column, held, t)) =
            retype::unstored_volume_timestamp(&schema, &volume)?
        {
            return Err(unstored_in_backup(&schema, row_id, &column, held, &t));
        }
        let rows = volume.meta.row_count;
        Ok(BackupTable {
            store: self.empty_version_store(&schema),
            schema,
            volume: (rows > 0).then_some(vol_path),
            scratch,
            auto_increment,
        })
    }

    /// Gives table `table_name`, which a restore loads, a new id, with its
    /// directory and empty manifest
    fn create_restored_table_files(&self, table_name: &str) -> Result<()> {
        if let Some(mgr) = create_table_files(&self.persistence, table_name)? {
            self.segment_managers
                .write()
                .insert(table_name.to_string(), mgr);
        }
        Ok(())
    }

    /// Promotes the volume file beside a snapshot to `volumes/` and
    /// registers the volume read from that copy, under its stable id so
    /// `load_standalone_volumes` skips it: the migration removes the
    /// snapshot's directory, and with it the file beside the snapshot
    fn register_snapshot_volume(&self, table_name: &str, vol_path: &std::path::Path) -> Result<()> {
        let promoted = self
            .persistence
            .as_ref()
            .as_ref()
            .zip(self.promote_snapshot_vol_to_standalone(table_name, vol_path));
        let Some((pm, volume_id)) = promoted else {
            return Err(Error::internal(format!(
                "the snapshot volume of table {table_name} could not be promoted to volumes/"
            )));
        };
        let path = self
            .table_dir(pm, table_name)
            .join(format!("vol_{:016x}.vol", volume_id));
        let volume = crate::storage::volume::io::read_volume_from_disk(&path)?;
        self.register_volume_with_id(table_name, Arc::new(volume), volume_id)
    }

    /// Copy a snapshot-adjacent .vol file into the standalone volumes directory.
    ///
    /// This makes the cold data durable across snapshot rotations: once a newer
    /// snapshot is created and old snapshots are cleaned up, the .vol that was
    /// written next to the old snapshot would be orphaned. By copying it into
    /// `volumes/<table>/`, `load_standalone_volumes` can find it on every future
    /// restart regardless of which snapshot is current.
    ///
    /// The copy is skipped if the standalone directory already contains any .vol
    /// files for this table, to avoid duplicating data on every restart.
    /// Promotes a snapshot .vol to standalone volumes/. Returns the volume_id
    /// used for the standalone file so the caller can register the segment with
    /// the same ID (preventing double-load by load_standalone_volumes).
    fn promote_snapshot_vol_to_standalone(
        &self,
        table_name: &str,
        vol_path: &std::path::Path,
    ) -> Option<u64> {
        let pm = match self.persistence.as_ref() {
            Some(pm) if pm.is_enabled() => pm,
            _ => return None,
        };

        if !vol_path.exists() {
            return None;
        }

        // Marker file stores the volume_id from the previous promotion.
        // On subsequent opens, return that ID so the caller registers with
        // the same segment_id as the standalone copy — preventing double-load.
        // A copy a RESTORE removed since is made again under the same id
        let marker_path = vol_path.with_extension("vol.promoted");
        let marked = std::fs::read_to_string(&marker_path)
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok());

        let table_vol_dir = self.table_dir(pm, table_name);
        if let Some(volume_id) = marked
            && table_vol_dir
                .join(format!("vol_{:016x}.vol", volume_id))
                .exists()
        {
            return Some(volume_id);
        }

        if let Err(e) = std::fs::create_dir_all(&table_vol_dir) {
            eprintln!(
                "Warning: Failed to create standalone volume dir for {}: {}",
                table_name, e
            );
            return None;
        }

        // The id a marker keeps is used again here: no new volume takes it
        if let Some(volume_id) = marked {
            crate::storage::volume::io::keep_volume_ids_above(volume_id);
        }
        let volume_id = marked.unwrap_or_else(crate::storage::volume::io::next_volume_id);
        let dest_name = format!("vol_{:016x}.vol", volume_id);
        let dest_path = table_vol_dir.join(&dest_name);
        let tmp_path = table_vol_dir.join(format!("{}.tmp", dest_name));

        // Use fs::copy for streaming kernel-level copy (no userspace memory spike)
        let copied = std::fs::copy(vol_path, &tmp_path);
        #[cfg(feature = "test-failpoints")]
        let copied = match crate::storage::failpoints::mvcc::SNAPSHOT_VOLUME_COPY_FAIL
            .load(Ordering::Acquire)
        {
            true => Err(std::io::Error::other("injected copy failure")),
            false => copied,
        };
        if let Err(e) = copied {
            eprintln!(
                "Warning: Failed to copy snapshot vol for {}: {}",
                table_name, e
            );
            return None;
        }
        // Ensure data is durable before rename, preventing zero-length files after crash.
        // Open with write access — Windows requires it for sync_all().
        if let Err(e) = std::fs::OpenOptions::new()
            .write(true)
            .open(&tmp_path)
            .and_then(|f| f.sync_all())
        {
            eprintln!(
                "Warning: Failed to sync standalone volume for {}: {}",
                table_name, e
            );
            let _ = std::fs::remove_file(&tmp_path);
            return None;
        }
        if let Err(e) = std::fs::rename(&tmp_path, &dest_path) {
            eprintln!(
                "Warning: Failed to rename standalone volume for {}: {}",
                table_name, e
            );
            let _ = std::fs::remove_file(&tmp_path);
            return None;
        }

        // Write marker with the volume_id so subsequent opens register
        // with the same segment_id as the standalone copy.
        // Fsync the marker to prevent re-promotion (and duplicate volumes) after crash.
        if std::fs::write(&marker_path, volume_id.to_string()).is_ok() {
            let _ = std::fs::OpenOptions::new()
                .write(true)
                .open(&marker_path)
                .and_then(|f| f.sync_all());
        }
        Some(volume_id)
    }

    /// Creates a full backup snapshot of all tables to .bin files.
    ///
    /// Writes all committed data (hot buffer + cold volumes) to snapshot .bin files
    /// in the snapshots/ directory. Each table gets its own subdirectory with
    /// timestamped snapshot files. The keep_snapshots config limits how many backup
    /// files are retained per table.
    pub(super) fn create_backup_snapshot(&self) -> Result<()> {
        if !self.is_open() || !self.opened.load(Ordering::Acquire) {
            return Err(Error::EngineNotOpen);
        }

        let pm = match self.persistence.as_ref() {
            Some(pm) if pm.is_enabled() => pm,
            _ => return Ok(()),
        };

        // A table missing a listed volume has no whole copy to back up, and a
        // published partial one would retire the last good backup
        for mgr in self.segment_managers.read().values() {
            mgr.check_available()?;
        }

        let snapshot_dir = pm.path().join("snapshots");
        if let Err(e) = std::fs::create_dir_all(&snapshot_dir) {
            return Err(Error::internal(format!(
                "failed to create snapshot directory: {}",
                e
            )));
        }

        // Block background compaction for the duration of the snapshot.
        // Compaction can swap segments and clear tombstones concurrently,
        // yielding a backup that mixes old tombstones with new volumes.
        while self
            .compaction_running
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            #[allow(clippy::disallowed_methods)]
            // only a background thread holds it; wasm32 has none
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let _compaction_guard = AtomicBoolGuard(&self.compaction_running);

        // Hold checkpoint_mutex for the entire snapshot operation.
        // This prevents concurrent seal from mutating cold state
        // (volumes, tombstones) while we read it, ensuring the backup is
        // a true point-in-time snapshot consistent with snapshot_commit_seq.
        let _checkpoint_guard = self.checkpoint_mutex.lock();
        // No column, index or view change starts until ddl.bin is written
        let _ddl = self.ddl_guard();
        pm.check_wal_writable()?;

        // Wait for all in-flight commits to complete before capturing state.
        // The commit path is: start_commit (alloc seq) → commit_all_tables
        // (apply versions + tombstones) → complete_commit (make visible).
        // Between start_commit and complete_commit, tombstones can be in the
        // shared set while hot versions are invisible. If we capture state in
        // that window, a cold row can be hidden by a tombstone whose txn is
        // excluded from the hot export. By waiting, we guarantee the tombstone
        // set and registry are fully consistent: every tombstone corresponds
        // to a visible commit, and the cutoff includes all of them.
        {
            let deadline = Instant::now() + std::time::Duration::from_secs(5);
            loop {
                if self.registry.safe_snapshot_cutoff() == self.registry.current_commit_sequence() {
                    break;
                }
                if Instant::now() >= deadline {
                    return Err(crate::core::Error::internal(
                        "PRAGMA SNAPSHOT timed out waiting for in-flight commits to complete",
                    ));
                }
                #[allow(clippy::disallowed_methods)] // persistence only: never in a browser
                std::thread::sleep(std::time::Duration::from_micros(100));
            }
        }

        // No in-flight commits at this point. Capture tombstones FIRST, then
        // cutoff. The commit path ordering is: start_commit (alloc seq) →
        // commit_all_tables (apply tombstones). So any tombstone in the shared
        // set was placed by a txn whose seq was already incremented. Our
        // subsequent current_commit_sequence() read will be ≥ that seq,
        // guaranteeing every frozen tombstone is within the cutoff.
        //
        // A new commit starting after our tombstone read but before our cutoff
        // read can only ADD to the cutoff (making it higher), never subtract.
        // Its tombstones won't be in our frozen set (captured before it started).
        let frozen_tombstones: ahash::AHashMap<
            String,
            crate::storage::volume::manifest::TombstoneSet,
        > = {
            let mgrs = self.segment_managers.read();
            mgrs.iter()
                .map(|(name, mgr)| (name.clone(), mgr.tombstone_set()))
                .collect()
        };

        let snapshot_commit_seq = self.registry.current_commit_sequence();
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::snapshot_cutoff_taken();

        let schemas = self.schemas.read();
        let stores = self.version_stores.read();

        // Read after the cutoff: an id any commit it takes in gave out, kept or deleted, is below.
        // Read from the stores the rows come from, so a counter goes with its own table's rows
        let counters: ahash::AHashMap<String, i64> = stores
            .iter()
            .map(|(name, store)| (name.clone(), store.get_auto_increment_counter()))
            .collect();
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::snapshot_counters_read();

        // Generate consistent timestamp for all snapshots in this batch
        let timestamp = chrono::Utc::now().format("%Y%m%d-%H%M%S%.3f").to_string();

        // Phase 1: Write all snapshots to temp files
        let mut pending_snapshots: Vec<(std::path::PathBuf, std::path::PathBuf, String)> =
            Vec::new();
        let mut all_succeeded = true;

        for (table_name, schema) in schemas.iter() {
            let table_snapshot_dir = snapshot_dir.join(table_name);
            if let Err(e) = std::fs::create_dir_all(&table_snapshot_dir) {
                eprintln!(
                    "Warning: Failed to create snapshot directory for {}: {}",
                    table_name, e
                );
                all_succeeded = false;
                break;
            }

            let final_path = table_snapshot_dir.join(format!("snapshot-{}.bin", timestamp));
            let temp_path = table_snapshot_dir.join(format!("snapshot-{}.bin.tmp", timestamp));

            // A build that knows no history refuses the pair: it would take
            // either for an ordinary table
            let versioned =
                schema.is_versioned() || history_base(&schemas, table_name.as_str()).is_some();
            let writer = match versioned {
                true => super::snapshot::SnapshotWriter::versioned(&temp_path),
                false => super::snapshot::SnapshotWriter::new(&temp_path),
            };
            let mut writer = match writer {
                Ok(w) => w,
                Err(e) => {
                    eprintln!(
                        "Warning: Failed to create snapshot writer for {}: {}",
                        table_name, e
                    );
                    all_succeeded = false;
                    break;
                }
            };

            // The rows written below must be in the layout of this schema
            let token = stores
                .get(table_name)
                .map(|store| store.token_for(store.layout()));
            let generation = self
                .segment_managers
                .read()
                .get(table_name)
                .map(|mgr| mgr.schema_generation());
            if let Err(e) = writer.write_schema(schema) {
                eprintln!("Warning: Failed to write schema for {}: {}", table_name, e);
                writer.fail();
                all_succeeded = false;
                break;
            }
            if let Some(&counter) = counters.get(table_name) {
                writer.set_auto_increment(counter);
            }
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::mvcc::snapshot_schema_written();

            let mut write_error = false;

            // Snapshot-consistent skip set: hot row_ids committed at or before
            // snapshot_commit_seq. Built during the hot-row write pass below to
            // avoid a redundant second B-tree traversal.
            let mut seen = KeySet::default();

            // Write hot committed rows (single pass: write + collect row_ids)
            if let Some(store) = stores.get(table_name) {
                seen.reserve(store.committed_row_count());
                store.for_each_committed_version_with_cutoff(
                    |row_id, version| {
                        seen.insert(row_id);
                        let mut snapshot_version = version.clone();
                        snapshot_version.txn_id = -1;
                        if let Err(e) = writer.append_row(row_id, &snapshot_version) {
                            eprintln!(
                                "Warning: Failed to write hot row {} to snapshot: {}",
                                row_id, e
                            );
                            write_error = true;
                            return false;
                        }
                        true
                    },
                    snapshot_commit_seq,
                );
            }

            if write_error {
                writer.fail();
                all_succeeded = false;
                break;
            }

            // Write cold volume rows (skip rows already written from hot buffer)
            let mgr = {
                let mgrs = self.segment_managers.read();
                mgrs.get(table_name).cloned()
            };

            if let Some(mgr) = mgr {
                let volumes = match mgr.get_volumes_newest_first() {
                    Ok(v) => v,
                    Err(_) => {
                        // Same protocol as any other snapshot failure:
                        // mark the writer failed so Phase 3 removes every
                        // pending temp file instead of leaking them.
                        writer.fail();
                        all_succeeded = false;
                        break;
                    }
                };

                // Use the frozen tombstone snapshot captured immediately after
                // commit_seq. The commit path increments seq BEFORE applying
                // tombstones, so every tombstone in this set was committed at
                // seq ≤ snapshot_commit_seq. No post-cutoff tombstones can leak.
                let tombstones = frozen_tombstones
                    .get(table_name)
                    .cloned()
                    .unwrap_or_default();

                let schema_cols = schema.columns.len();

                for (_, cs) in volumes.iter() {
                    let vol = &cs.volume;
                    let mapping = &cs.mapping;

                    let row_ids = match vol.row_ids() {
                        Ok(ids) => ids,
                        Err(_) => {
                            write_error = true;
                            break;
                        }
                    };
                    for (i, row_id) in row_ids.iter().enumerate() {
                        // A copy that never got authority is not backed up
                        if cs.is_dead(i) {
                            continue;
                        }
                        // Skip tombstoned rows not already in hot snapshot.
                        // For int-PK tables, pre-cutoff deletes are in `seen`.
                        // For non-int-PK tables, tombstones are the only signal.
                        if tombstones.contains_key(&row_id) && !seen.contains(&row_id) {
                            continue;
                        }
                        // Skip rows already written from hot (cutoff-consistent)
                        // or already seen from a newer volume (dedup).
                        if !seen.insert(row_id) {
                            continue;
                        }

                        let row = if mapping.is_identity {
                            vol.get_row(i)
                        } else {
                            vol.get_row_mapped(i, mapping)
                        };
                        let mut row = match row {
                            Ok(row) => row,
                            Err(e) => {
                                eprintln!(
                                    "Warning: Failed to read cold row {} for snapshot: {}",
                                    row_id, e
                                );
                                write_error = true;
                                break;
                            }
                        };

                        if row.len() < schema_cols {
                            for col in &schema.columns[row.len()..schema_cols] {
                                if let Some(ref default_val) = col.default_value {
                                    row.push(default_val.clone());
                                } else {
                                    row.push(crate::core::Value::null(col.data_type));
                                }
                            }
                        }

                        let snapshot_version = super::version_store::RowVersion {
                            txn_id: -1,
                            deleted_at_txn_id: 0,
                            data: row,
                            create_time: 0,
                        };

                        if let Err(e) = writer.append_row(row_id, &snapshot_version) {
                            eprintln!(
                                "Warning: Failed to write cold row {} to snapshot: {}",
                                row_id, e
                            );
                            write_error = true;
                            break;
                        }
                    }

                    if write_error {
                        break;
                    }
                }
            }

            let moved = token.is_some_and(|token| {
                stores
                    .get(table_name)
                    .is_some_and(|store| store.check_token(token).is_err())
            }) || generation.is_some_and(|generation| {
                self.segment_managers
                    .read()
                    .get(table_name)
                    .is_some_and(|mgr| mgr.check_schema_generation(generation).is_err())
            });
            if moved {
                eprintln!(
                    "Warning: table {} changed its columns during the snapshot",
                    table_name
                );
                write_error = true;
            }

            if write_error {
                writer.fail();
                all_succeeded = false;
                break;
            }

            if let Err(e) = writer.finalize() {
                eprintln!(
                    "Warning: Failed to finalize snapshot for {}: {}",
                    table_name, e
                );
                writer.fail();
                all_succeeded = false;
                break;
            }

            pending_snapshots.push((temp_path, final_path, table_name.clone()));
        }

        // Phase 2: Atomic rename of all temp files
        let mut renamed_successfully: Vec<(std::path::PathBuf, std::path::PathBuf)> = Vec::new();

        if all_succeeded {
            let mut dirs_to_sync: KeySet<std::path::PathBuf> = KeySet::default();

            for (temp_path, final_path, table_name) in &pending_snapshots {
                if let Err(e) = rename_snapshot(temp_path, final_path) {
                    eprintln!(
                        "Warning: Failed to rename snapshot for {}: {}",
                        table_name, e
                    );
                    for (orig_temp, renamed_final) in renamed_successfully.iter().rev() {
                        if let Err(rollback_err) = std::fs::rename(renamed_final, orig_temp) {
                            eprintln!(
                                "Critical: Failed to rollback snapshot rename {:?} -> {:?}: {}",
                                renamed_final, orig_temp, rollback_err
                            );
                        }
                    }
                    all_succeeded = false;
                    break;
                }
                renamed_successfully.push((temp_path.clone(), final_path.clone()));
                if let Some(parent) = final_path.parent() {
                    dirs_to_sync.insert(parent.to_path_buf());
                }
            }

            #[cfg(not(windows))]
            if all_succeeded {
                for dir in &dirs_to_sync {
                    if let Ok(dir_file) = std::fs::File::open(dir) {
                        let _ = dir_file.sync_all();
                    }
                }
            }
        }

        // Phase 3: Cleanup on failure
        if !all_succeeded {
            for (temp_path, _, _) in &pending_snapshots {
                let _ = std::fs::remove_file(temp_path);
            }
            return Err(Error::internal(
                "snapshot creation failed, all temp files cleaned up",
            ));
        }

        // Phase 4: Write snapshot metadata
        let meta_path = snapshot_dir.join("snapshot_meta.bin");
        if let Err(e) = write_snapshot_metadata(&meta_path, 0) {
            eprintln!("Warning: Failed to write snapshot metadata: {}", e);
        }

        // Phase 4b: Save index and view definitions so --restore can recreate them.
        // Snapshot .bin files only contain row data + schema, not DDL objects.
        {
            let mut ddl_buf: Vec<u8> = Vec::new();
            // Magic + version
            ddl_buf.extend_from_slice(b"SDDL");
            ddl_buf.push(1); // version

            // Collect indexes
            let mut index_entries: Vec<Vec<u8>> = Vec::new();
            for (table_name, store) in stores.iter() {
                let _ = store.for_each_index(|index, identity| {
                    if index.index_type() == crate::core::IndexType::PrimaryKey {
                        return Ok(());
                    }
                    let meta = super::indexes::index_metadata(&**index, table_name, identity);
                    index_entries.push(meta.serialize());
                    Ok(())
                });
            }
            ddl_buf.extend_from_slice(&(index_entries.len() as u32).to_le_bytes());
            for entry in &index_entries {
                ddl_buf.extend_from_slice(&(entry.len() as u32).to_le_bytes());
                ddl_buf.extend_from_slice(entry);
            }

            // Collect views
            let view_entries: Vec<Vec<u8>> = {
                let views = self.views.read();
                views.values().map(|v| v.serialize()).collect()
            };
            ddl_buf.extend_from_slice(&(view_entries.len() as u32).to_le_bytes());
            for entry in &view_entries {
                ddl_buf.extend_from_slice(&(entry.len() as u32).to_le_bytes());
                ddl_buf.extend_from_slice(entry);
            }

            // Append CRC32 checksum of the entire buffer
            let crc = crc32fast::hash(&ddl_buf);
            ddl_buf.extend_from_slice(&crc.to_le_bytes());

            // Write per-timestamp DDL file so timestamped restores get the correct
            // indexes/views that existed at that snapshot point.
            let ddl_path = snapshot_dir.join(format!("ddl-{}.bin", timestamp));
            let ddl_tmp = snapshot_dir.join(format!("ddl-{}.bin.tmp", timestamp));
            let ddl_result = (|| -> std::io::Result<()> {
                let f = std::fs::File::create(&ddl_tmp)?;
                std::io::Write::write_all(&mut &f, &ddl_buf)?;
                f.sync_all()?;
                std::fs::rename(&ddl_tmp, &ddl_path)?;
                #[cfg(not(windows))]
                if let Ok(dir) = std::fs::File::open(&snapshot_dir) {
                    let _ = dir.sync_all();
                }
                Ok(())
            })();
            if let Err(e) = ddl_result {
                eprintln!("Warning: Failed to write DDL metadata: {}", e);
                let _ = std::fs::remove_file(&ddl_tmp);
            }

            // Write per-batch manifest listing all tables in this snapshot.
            // Used by CLI restore to select a complete, coherent snapshot set
            // instead of guessing from individual table directories.
            let manifest_path = snapshot_dir.join(format!("manifest-{}.json", timestamp));
            let manifest_tmp = snapshot_dir.join(format!("manifest-{}.json.tmp", timestamp));
            let table_list: Vec<&str> = pending_snapshots
                .iter()
                .map(|(_, _, name)| name.as_str())
                .collect();
            let manifest_json = format!(
                "{{\"timestamp\":\"{}\",\"tables\":[{}]}}",
                timestamp,
                table_list
                    .iter()
                    .map(|t| {
                        // Escape JSON-special characters in table names
                        let escaped = t.replace('\\', "\\\\").replace('"', "\\\"");
                        format!("\"{}\"", escaped)
                    })
                    .collect::<Vec<_>>()
                    .join(",")
            );
            let manifest_result = (|| -> std::io::Result<()> {
                let f = std::fs::File::create(&manifest_tmp)?;
                std::io::Write::write_all(&mut &f, manifest_json.as_bytes())?;
                f.sync_all()?;
                std::fs::rename(&manifest_tmp, &manifest_path)?;
                Ok(())
            })();
            if let Err(e) = manifest_result {
                eprintln!("Warning: Failed to write snapshot manifest: {}", e);
                let _ = std::fs::remove_file(&manifest_tmp);
            }
        }

        // Phase 5: Cleanup old snapshots (read from live config, not immutable PM)
        let keep_snapshots = self.config.read().persistence.keep_snapshots.max(1) as usize;
        for (_, _, table_name) in &pending_snapshots {
            if schemas.contains_key(table_name) {
                let disk_store = super::snapshot::DiskVersionStore::new(&snapshot_dir, table_name);
                if let Ok(disk_store) = disk_store
                    && let Err(e) = disk_store.cleanup_old_snapshots(keep_snapshots)
                {
                    eprintln!(
                        "Warning: Failed to cleanup old snapshots for {}: {}",
                        table_name, e
                    );
                }
            }
        }

        // Snapshot directories for dropped tables are intentionally preserved.
        // Deleting them would make point-in-time restore unable to reconstruct
        // the database state from before the table was dropped.

        // Phase 6: Cleanup old ddl-*.bin files to match keep_snapshots limit.
        // Each snapshot writes a ddl-{timestamp}.bin; without cleanup these grow unbounded.
        {
            let mut ddl_files: Vec<std::path::PathBuf> = std::fs::read_dir(&snapshot_dir)
                .ok()
                .map(|entries| {
                    entries
                        .filter_map(|e| e.ok())
                        .map(|e| e.path())
                        .filter(|p| {
                            p.file_name()
                                .and_then(|n| n.to_str())
                                .is_some_and(|n| n.starts_with("ddl-") && n.ends_with(".bin"))
                        })
                        .collect()
                })
                .unwrap_or_default();
            if ddl_files.len() > keep_snapshots {
                ddl_files.sort();
                for old_ddl in &ddl_files[..ddl_files.len() - keep_snapshots] {
                    let _ = std::fs::remove_file(old_ddl);
                }
            }
        }

        // Cleanup old manifest-*.json files to match keep_snapshots limit.
        {
            let mut manifest_files: Vec<std::path::PathBuf> = std::fs::read_dir(&snapshot_dir)
                .ok()
                .map(|entries| {
                    entries
                        .filter_map(|e| e.ok())
                        .map(|e| e.path())
                        .filter(|p| {
                            p.file_name()
                                .and_then(|n| n.to_str())
                                .is_some_and(|n| n.starts_with("manifest-") && n.ends_with(".json"))
                        })
                        .collect()
                })
                .unwrap_or_default();
            if manifest_files.len() > keep_snapshots {
                manifest_files.sort();
                for old_m in &manifest_files[..manifest_files.len() - keep_snapshots] {
                    let _ = std::fs::remove_file(old_m);
                }
            }
        }

        Ok(())
    }

    /// Restore the database state from backup snapshots.
    /// If timestamp is None, restores from the latest valid snapshot per table.
    /// If timestamp is Some("YYYYMMDD-HHMMSS.fff"), restores from that specific snapshot.
    ///
    /// This is a destructive operation: all current data (hot buffer + volumes) is
    /// Restore indexes and views from a ddl.bin file saved by PRAGMA SNAPSHOT.
    /// Format: "SDDL" (4) + version (1) + index_count (u32) + entries + view_count (u32) + entries
    fn restore_ddl_from_bin(&self, data: &[u8]) {
        // Minimum: magic(4) + version(1) + crc(4)
        if data.len() < 9 || &data[0..4] != b"SDDL" {
            return;
        }

        // Verify CRC32: last 4 bytes are checksum of everything before
        let payload = &data[..data.len() - 4];
        let stored_crc = u32::from_le_bytes(data[data.len() - 4..].try_into().unwrap());
        let computed_crc = crc32fast::hash(payload);
        if stored_crc != computed_crc {
            eprintln!("Warning: ddl.bin CRC mismatch, skipping DDL restore");
            return;
        }

        let mut pos = 5; // skip magic + version

        // Read indexes
        if pos + 4 > data.len() {
            return;
        }
        let index_count = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;

        let stores = self.version_stores.read();
        for _ in 0..index_count {
            if pos + 4 > data.len() {
                break;
            }
            let entry_len = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            if pos + entry_len > data.len() {
                break;
            }
            let entry_data = &data[pos..pos + entry_len];
            pos += entry_len;

            if let Ok(meta) = super::persistence::IndexMetadata::deserialize(entry_data) {
                let table_lower = meta.table_name.to_lowercase();
                if let Some(store) = stores.get(&table_lower) {
                    match store.create_index_from_metadata_with_graph(&meta, false, None) {
                        Err(e) => eprintln!(
                            "Warning: Failed to recreate index '{}' on '{}': {}",
                            meta.name, meta.table_name, e
                        ),
                        // The resolved identity is kept; one from before
                        // identities is issued by the catalog copy that follows
                        Ok(()) => {
                            if let Some(identity) = meta.identity {
                                store.set_index_identity(&meta.name, identity);
                            }
                        }
                    }
                }
            }
        }
        drop(stores);

        // Read views
        if pos + 4 > data.len() {
            return;
        }
        let view_count = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;

        for _ in 0..view_count {
            if pos + 4 > data.len() {
                break;
            }
            let entry_len = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            if pos + entry_len > data.len() {
                break;
            }
            let entry_data = &data[pos..pos + entry_len];
            pos += entry_len;

            let Ok(view_def) = ViewDefinition::deserialize(entry_data) else {
                continue;
            };
            self.views
                .write()
                .insert(view_def.name.clone(), Arc::new(view_def));
        }
    }

    /// Restore the database from a backup snapshot, replacing all current data.
    pub(super) fn restore_from_snapshot(&self, timestamp: Option<&str>) -> Result<String> {
        if !self.is_open() || !self.opened.load(Ordering::Acquire) {
            return Err(Error::EngineNotOpen);
        }
        // A restore replaces every table, and a read-only one takes no change
        for mgr in self.segment_managers.read().values() {
            mgr.check_replaceable()?;
        }

        let pm = match self.persistence.as_ref() {
            Some(pm) if pm.is_enabled() => pm,
            _ => {
                return Err(Error::internal(
                    "PRAGMA RESTORE requires a persistent database",
                ))
            }
        };

        let snapshot_dir = pm.path().join("snapshots");
        if !snapshot_dir.exists() {
            return Err(Error::internal("No snapshots directory found"));
        }

        // Claim the compaction slot so no background compaction can start
        // during restore. A detached compaction thread holds old
        // SegmentManager Arcs and could persist pre-restore segments
        // after we clear the segment manager map.
        while self
            .compaction_running
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            #[allow(clippy::disallowed_methods)]
            // only a background thread holds it; wasm32 has none
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        // Drop guard: release the compaction slot on any early return.
        let _compaction_guard = AtomicBoolGuard(&self.compaction_running);

        // Acquire checkpoint_mutex to prevent concurrent seal/compact/snapshot
        let _checkpoint_guard = self.checkpoint_mutex.lock();

        // Stop accepting new transactions and wait for active ones to drain
        self.registry.stop_accepting_transactions();
        let remaining = self
            .registry
            .wait_for_active_transactions(std::time::Duration::from_secs(5));
        if remaining > 0 {
            self.registry.start_accepting_transactions();
            return Err(Error::internal(format!(
                "Cannot restore: {} active transactions still running",
                remaining
            )));
        }

        // Find matching snapshot files per table
        let mut snapshot_files: Vec<(String, std::path::PathBuf)> = Vec::new();
        let table_dirs = match std::fs::read_dir(&snapshot_dir) {
            Ok(entries) => entries,
            Err(e) => {
                self.registry.start_accepting_transactions();
                return Err(Error::internal(format!(
                    "Cannot read snapshots directory: {}",
                    e
                )));
            }
        };

        // When no timestamp is given, find the latest manifest-*.json to get the
        // coherent table list from that snapshot batch. This prevents resurrecting
        // tables that were dropped between snapshots.
        let effective_tables: Option<Vec<String>> = if timestamp.is_none() {
            let mut manifests: Vec<std::path::PathBuf> = std::fs::read_dir(&snapshot_dir)
                .ok()
                .into_iter()
                .flatten()
                .flatten()
                .filter_map(|e| {
                    let p = e.path();
                    if p.extension().and_then(|e| e.to_str()) == Some("json")
                        && p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| n.starts_with("manifest-"))
                    {
                        Some(p)
                    } else {
                        None
                    }
                })
                .collect();
            manifests.sort();
            if let Some(latest) = manifests.last() {
                if let Ok(data) = std::fs::read_to_string(latest) {
                    // manifest-*.json is {"timestamp":"...","tables":["t1","t2"]}
                    let parsed: serde_json::Value = serde_json::from_str(&data).unwrap_or_default();
                    let tables: Vec<String> = parsed
                        .get("tables")
                        .and_then(|v| v.as_array())
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|v| v.as_str().map(String::from))
                                .collect()
                        })
                        .unwrap_or_default();
                    if !tables.is_empty() {
                        Some(tables)
                    } else {
                        None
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

        for entry in table_dirs.flatten() {
            if !entry.file_type().map(|ft| ft.is_dir()).unwrap_or(false) {
                continue;
            }
            let table_name = entry.file_name().to_string_lossy().to_string();

            // Skip tables not in the manifest (prevents resurrecting dropped tables)
            if let Some(ref tables) = effective_tables
                && !tables.iter().any(|t| t.eq_ignore_ascii_case(&table_name))
            {
                continue;
            }

            let paths = Self::find_snapshots_newest_first(&entry.path());

            if let Some(ts) = timestamp {
                let target = format!("snapshot-{}.bin", ts);
                if let Some(path) = paths
                    .iter()
                    .find(|p| p.file_name().and_then(|n| n.to_str()) == Some(target.as_str()))
                {
                    snapshot_files.push((table_name, path.clone()));
                }
            } else if let Some(path) = paths.first() {
                snapshot_files.push((table_name, path.clone()));
            }
        }

        if snapshot_files.is_empty() {
            self.registry.start_accepting_transactions();
            return Err(Error::internal("No matching snapshots found"));
        }

        // Every table is read before the destructive step, so a snapshot or
        // volume that cannot be read, or a row no table stores, fails the
        // restore while the WAL and volumes are still there
        let mut restored = Vec::with_capacity(snapshot_files.len());
        for (table_name, path) in &snapshot_files {
            match self.read_backup_table(path) {
                Ok(table) => {
                    // A table of the row identity's name serves DDL alone from the
                    // moment it loads, should the restore stop after it
                    if table.schema.check_column_names().is_err() {
                        self.ddl.reserved_names.store(true, Ordering::Release);
                    }
                    restored.push(table);
                }
                Err(e) => {
                    self.registry.start_accepting_transactions();
                    return Err(Error::internal(format!(
                        "Snapshot validation failed for table {}: {}",
                        table_name, e
                    )));
                }
            }
        }

        if let Err(e) = check_history_pairs(&snapshot_files, &restored) {
            self.registry.start_accepting_transactions();
            return Err(e);
        }

        // === Load DDL metadata (indexes + views) ===
        // Use per-timestamp DDL file (ddl-{ts}.bin) matching the snapshot data.
        // For timestamped restore: use exact match. For latest restore: extract the
        // oldest timestamp from the selected snapshot files (conservative — ensures
        // DDL is never newer than any table data being restored).
        let ddl_data = {
            let effective_ts = if timestamp.is_some() {
                timestamp.map(|s| s.to_string())
            } else {
                // Extract oldest timestamp from selected snapshot filenames.
                // Format: "snapshot-YYYYMMDD-HHMMSS.fff.bin"
                snapshot_files
                    .iter()
                    .filter_map(|(_, path)| {
                        path.file_name()
                            .and_then(|n| n.to_str())
                            .and_then(|n| n.strip_prefix("snapshot-"))
                            .and_then(|n| n.strip_suffix(".bin"))
                            .map(|ts| ts.to_string())
                    })
                    .min()
            };
            let ddl_path = match &effective_ts {
                Some(ts) => snapshot_dir.join(format!("ddl-{}.bin", ts)),
                None => snapshot_dir.join("ddl.bin"),
            };
            if ddl_path.exists() {
                std::fs::read(&ddl_path).ok()
            } else if timestamp.is_some() {
                // Timestamped restore with missing DDL: fail rather than silently
                // using current indexes/views which may not match the snapshot data.
                self.registry.start_accepting_transactions();
                return Err(Error::internal(format!(
                    "DDL metadata file not found for timestamp '{}'. Cannot restore indexes/views accurately.",
                    timestamp.unwrap()
                )));
            } else {
                None
            }
        };

        let ddl = self.ddl_guard();
        if let Err(error) = pm.check_wal_writable() {
            self.registry.start_accepting_transactions();
            return Err(error);
        }

        // Fallback: if no DDL file (latest restore only), save current indexes from memory
        let saved_indexes: Vec<(String, super::persistence::IndexMetadata)> = if ddl_data.is_some()
        {
            Vec::new() // Will use DDL file instead
        } else {
            let stores = self.version_stores.read();
            let mut indexes = Vec::new();
            for (table_name, store) in stores.iter() {
                let _ = store.for_each_index(|index, identity| {
                    if index.index_type() == crate::core::IndexType::PrimaryKey {
                        return Ok(());
                    }
                    indexes.push((
                        table_name.clone(),
                        super::indexes::index_metadata(&**index, table_name, identity),
                    ));
                    Ok(())
                });
            }
            indexes
        };

        // Save current views as fallback (if no ddl.bin)
        let saved_views: Vec<Arc<ViewDefinition>> = if ddl_data.is_some() {
            Vec::new()
        } else {
            let views = self.views.read();
            views.values().cloned().collect()
        };

        // === Destructive step: clear current state ===

        // Close all version stores
        {
            let stores = self.version_stores.read();
            for store in stores.values() {
                store.close();
            }
        }

        // Clear segment managers and delete volume files on disk
        {
            let mut mgrs = self.segment_managers.write();
            for mgr in mgrs.values() {
                mgr.clear();
            }
            mgrs.clear();
        }

        // Delete all volume directories on disk
        let vol_dir = pm.path().join("volumes");
        if vol_dir.exists()
            && let Ok(entries) = std::fs::read_dir(&vol_dir)
        {
            for entry in entries.flatten() {
                if entry.file_type().map(|ft| ft.is_dir()).unwrap_or(false) {
                    let _ = std::fs::remove_dir_all(entry.path());
                }
            }
        }

        // Reset WAL: old entries contain post-snapshot DML that would
        // overwrite restored data if replayed on next open.
        // Truncate with LSN=1 to create a fresh WAL starting from the beginning.
        // The post-restore checkpoint will re-record DDL with correct LSNs.
        if let Err(e) = pm.truncate_wal(1) {
            eprintln!("Warning: WAL reset during restore: {}", e);
        }

        // Clear all in-memory state
        self.schemas.write().clear();
        {
            let mut stores = self.version_stores.write();
            self.ddl.name_leaves();
            stores.clear();
        }
        self.views.write().clear();
        self.txn_version_stores.write().clear();
        self.snapshot_timestamps.write().clear();
        {
            let mut fk_cache = self.fk_reverse_cache.write();
            *fk_cache = (u64::MAX, crate::common::StringMap::default());
        }
        drop(ddl);

        // === Load snapshot data ===
        let mut total_tables = 0u32;
        let mut total_rows = 0u64;

        for ((table_name, _), table) in snapshot_files.iter().zip(restored) {
            let BackupTable {
                schema,
                store,
                volume,
                scratch: _scratch,
                auto_increment,
            } = table;
            // Raises only: the ids the rows hold, synced below, keep the counter above them
            if let Some(counter) = auto_increment {
                store.set_auto_increment_counter(counter);
            }
            let name = schema.table_name_lower.clone();
            let load_result = self
                .install_table(schema, store, true)
                .and_then(|()| match volume {
                    Some(vol_path) => self.register_snapshot_volume(&name, &vol_path),
                    None => Ok(()),
                });
            #[cfg(feature = "test-failpoints")]
            let load_result = match crate::storage::failpoints::volume::restore_load_fails() {
                true => Err(Error::internal("injected restore load failure")),
                false => load_result,
            };

            match load_result {
                Ok(()) => {
                    total_tables += 1;
                    if let Some(store) = self.version_stores.read().get(table_name.as_str()) {
                        total_rows += store.committed_row_count() as u64;
                    }
                    // Also count rows in segment managers (loaded as volume)
                    if let Some(mgr) = self.segment_managers.read().get(table_name.as_str()) {
                        total_rows += mgr.total_row_count() as u64;
                    }
                }
                Err(e) => {
                    // Partial restore failure: some tables loaded, others not.
                    // Persist what we have so a crash doesn't lose everything.
                    if total_tables > 0 {
                        eprintln!(
                            "Warning: partial restore ({} tables loaded), persisting before error return",
                            total_tables
                        );
                        // Drop checkpoint_mutex before calling checkpoint_cycle_inner
                        // to avoid deadlock (it acquires the same mutex internally).
                        drop(_checkpoint_guard);
                        let _ = self.checkpoint_cycle_inner(true);
                    } else {
                        drop(_checkpoint_guard);
                    }
                    self.registry.start_accepting_transactions();
                    return Err(Error::internal(format!(
                        "Failed to restore table {}: {}",
                        table_name, e
                    )));
                }
            }
        }

        // === Post-restore ===

        // Recreate indexes and views from ddl.bin or fallback saved state.
        if let Some(ref data) = ddl_data {
            self.restore_ddl_from_bin(data);
        } else {
            // Fallback: recreate indexes from in-memory saved state
            let stores = self.version_stores.read();
            for (table_name, index_meta) in &saved_indexes {
                if let Some(store) = stores.get(table_name.as_str()) {
                    match store.create_index_from_metadata_with_graph(index_meta, false, None) {
                        Err(e) => eprintln!(
                            "Warning: Failed to recreate index '{}' on '{}': {}",
                            index_meta.name, table_name, e
                        ),
                        Ok(()) => {
                            if let Some(identity) = index_meta.identity {
                                store.set_index_identity(&index_meta.name, identity);
                            }
                        }
                    }
                }
            }
            drop(stores);

            // Fallback: recreate views from in-memory saved state
            for view_def in saved_views {
                self.views.write().insert(view_def.name.clone(), view_def);
            }
        }

        // Populate default values from DEFAULT expressions
        self.populate_schema_defaults();
        self.note_reserved_names();

        // Sync auto-increment counters from segment managers.
        // Without this, tables loaded as volumes would have stale counters
        // and new INSERTs could collide with existing row IDs.
        if let Err(error) = self.sync_auto_increment_from_segments() {
            self.registry.start_accepting_transactions();
            return Err(error);
        }
        self.resume_stamps();
        self.registry.forget_stamp_spans();

        // Increment schema epoch to invalidate all caches
        self.ddl
            .changed_all(self.ddl.schema_epoch.load(Ordering::Acquire) + 1);

        // Re-record DDL to WAL so table schemas survive WAL truncation
        if let Err(e) = self.rerecord_ddl_to_wal() {
            eprintln!(
                "Warning: Failed to re-record DDL to WAL after restore: {}",
                e
            );
        }

        // Drop the checkpoint guard BEFORE calling checkpoint_cycle_inner
        // since it acquires the same mutex internally
        drop(_checkpoint_guard);

        // Release the compaction slot before the forced compaction call.
        // The destructive restore phase is complete — segment managers are
        // repopulated, so a compaction here is safe.
        drop(_compaction_guard);

        // Force checkpoint to persist restored data to volumes BEFORE accepting
        // transactions. WAL was truncated, so data is only in memory until this
        // checkpoint. If this fails, the restored data is non-durable — return
        // an error so the caller knows the restore did not complete safely.
        self.checkpoint_cycle_inner(true).map_err(|e| {
            // Resume transactions so the database is usable even if non-durable
            self.registry.start_accepting_transactions();
            Error::Internal {
                message: format!("Restore data not persisted (crash may lose it): {}", e),
            }
        })?;
        let compaction_result = self.compact_after_checkpoint_forced();

        // Resume accepting transactions only after data is persisted
        self.registry.start_accepting_transactions();
        compaction_result?;

        Ok(format!(
            "Restored {} tables ({} rows) from snapshot",
            total_tables, total_rows
        ))
    }
}
