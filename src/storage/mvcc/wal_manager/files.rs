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

//! The WAL files: their names, starting a new one, truncation, and settling
//! what the swap to a new file left owed

use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use super::append::poisoned_error;
use super::{Cut, Retired, WALManager};
use crate::core::{Error, Result};
use crate::storage::SyncMode;

impl WALManager {
    /// Recover from any interrupted WAL truncation operations
    ///
    /// This is called during WAL manager initialization to handle crash scenarios:
    /// 1. If .bak file exists without corresponding .log file, restore it
    /// 2. If temp files exist, clean them up
    /// 3. If both .bak and new .log exist, the truncation completed - delete .bak
    ///
    /// This ensures no data is lost if a crash occurs during truncation.
    pub(super) fn recover_interrupted_truncation(
        wal_dir: &Path,
        remove_prepared: bool,
    ) -> Result<()> {
        if !wal_dir.exists() {
            return Ok(());
        }

        let entries = match fs::read_dir(wal_dir) {
            Ok(e) => e,
            Err(_) => return Ok(()), // Directory might not exist yet
        };

        // Collect all files first to avoid iterator invalidation
        let mut backup_files = Vec::new();
        let mut temp_files = Vec::new();
        let mut wal_files = Vec::new();

        for entry in entries.filter_map(|e| e.ok()) {
            let name = entry.file_name().to_string_lossy().to_string();
            let path = entry.path();

            if name.ends_with(".log.bak") {
                backup_files.push((name, path));
            } else if (name.starts_with("wal-temp-") && name.ends_with(".log"))
                || (remove_prepared && name.ends_with(".prep"))
            {
                temp_files.push(path);
            } else if name.starts_with("wal-") && name.ends_with(".log") {
                wal_files.push(name);
            }
        }

        // Clean up temp files - they represent incomplete truncations
        for temp_path in temp_files {
            eprintln!(
                "Warning: Removing incomplete truncation temp file: {:?}",
                temp_path
            );
            let _ = fs::remove_file(&temp_path);
        }

        // Process backup files
        for (backup_name, backup_path) in backup_files {
            // Get the original WAL filename (remove .bak suffix)
            let original_name = backup_name.trim_end_matches(".bak");

            // Check if we have any valid WAL files
            let has_valid_wal = wal_files.iter().any(|f| !f.is_empty());

            if !has_valid_wal {
                // No valid WAL files exist - restore from backup
                // This means crash happened after backup but before new file was ready
                let restore_path = wal_dir.join(original_name);
                eprintln!(
                    "Warning: Recovering WAL from backup {:?} -> {:?}",
                    backup_path, restore_path
                );

                if let Err(e) = fs::rename(&backup_path, &restore_path) {
                    return Err(Error::internal(format!(
                        "CRITICAL: Failed to restore WAL from backup {:?}: {}. \
                         Manual intervention required to prevent data loss.",
                        backup_path, e
                    )));
                }

                eprintln!("WAL backup recovery successful");
            } else {
                // Valid WAL file(s) exist - truncation completed successfully
                // The backup is no longer needed, safe to delete
                eprintln!(
                    "Info: Cleaning up stale backup file {:?} (truncation completed)",
                    backup_path
                );
                let _ = fs::remove_file(&backup_path);
            }
        }

        Ok(())
    }

    /// Extract sequence number from WAL filename
    pub(super) fn extract_sequence_from_filename(filename: &str) -> Option<u64> {
        // Try new format: wal_00000001.log
        if filename.starts_with("wal_")
            && let Some(dot_pos) = filename.find('.')
        {
            return filename[4..dot_pos].parse().ok();
        }
        // Try old format: wal-YYYYMMDD-HHMMSS-lsn-N.log (sequence is implicit from LSN)
        if filename.starts_with("wal-")
            && let Some(lsn_pos) = filename.find("lsn-")
            && let Some(dot_pos) = filename[lsn_pos..].find('.')
        {
            // Use LSN as a proxy for sequence
            return filename[lsn_pos + 4..lsn_pos + dot_pos].parse().ok();
        }
        None
    }

    /// Check if WAL file should be rotated based on size
    ///
    /// Returns true if rotation occurred
    pub fn maybe_rotate(&self) -> Result<bool> {
        if !self.running.load(Ordering::Acquire) {
            return Ok(false);
        }

        let current_size = self.current_file_position.load(Ordering::Relaxed);
        if current_size < self.max_wal_size {
            return Ok(false);
        }

        let seen = self.current_wal_file.lock().clone();
        self.start_new_wal_file(&seen)?;
        Ok(true)
    }

    /// Starts a new file unless the current one holds no record yet, so a
    /// checkpoint's catalog copies open the file they land in, and the
    /// truncation after the checkpoint removes the file before them, which
    /// then holds only records the checkpoint covers
    pub fn start_file_for_checkpoint(&self) -> Result<()> {
        if !self.running.load(Ordering::Acquire) {
            return Err(Error::WalNotRunning);
        }
        let seen = self.current_wal_file.lock().clone();
        if Self::extract_lsn_from_filename(&seen) == Some(self.current_lsn.load(Ordering::Acquire))
        {
            return Ok(());
        }
        self.start_new_wal_file(&seen).map(|_| ())
    }

    /// Clean up old rotated WAL files fully covered by a snapshot.
    ///
    /// A WAL file named `lsn-N` contains entries with LSN > N. The file's upper
    /// bound is the NEXT file's start LSN (sorted by embedded LSN). A file is safe
    /// to delete only when ALL its entries are <= `up_to_lsn`, which means the next
    /// file's start LSN must be <= `up_to_lsn`.
    ///
    /// Without this boundary check, files containing entries that straddle
    /// `up_to_lsn` would be deleted, causing data loss if the latest snapshot is
    /// corrupted and recovery falls back to the second-to-last snapshot + WAL.
    fn cleanup_old_wal_files(wal_dir: &Path, current_wal_name: &str, up_to_lsn: u64) {
        let dir_entries = match fs::read_dir(wal_dir) {
            Ok(e) => e,
            Err(_) => return,
        };

        // Collect all WAL files with their embedded LSN
        let mut wal_files: Vec<(PathBuf, u64)> = Vec::new();
        for entry in dir_entries.filter_map(|e| e.ok()) {
            let name = entry.file_name().to_string_lossy().to_string();
            if !((name.starts_with("wal-") || name.starts_with("wal_")) && name.ends_with(".log")) {
                continue;
            }
            if let Some(lsn) = Self::extract_lsn_from_filename(&name) {
                wal_files.push((entry.path(), lsn));
            }
        }

        // Sort by embedded LSN so we can determine each file's upper bound
        wal_files.sort_by_key(|&(_, lsn)| lsn);

        // Delete file[i] only if its upper bound (= file[i+1].lsn) <= up_to_lsn.
        // The last file in the list is the current WAL — never delete it.
        for i in 0..wal_files.len() {
            let (ref path, _) = wal_files[i];
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default();

            // Never delete the current WAL file
            if name == current_wal_name {
                continue;
            }

            // Need a next file to determine upper bound
            let next_lsn = if i + 1 < wal_files.len() {
                wal_files[i + 1].1
            } else {
                // Last non-current file with no successor — keep it (can't prove coverage)
                continue;
            };

            // The file's entries span (file_lsn, next_lsn]. Safe to delete only if
            // all entries are covered: next_lsn <= up_to_lsn.
            if next_lsn <= up_to_lsn
                && let Err(e) = fs::remove_file(path)
            {
                eprintln!(
                    "Warning: Could not remove old rotated WAL file {:?}: {}",
                    path, e
                );
            }
        }
    }

    /// Extract the LSN from a WAL filename containing the pattern `lsn-{N}`.
    pub(super) fn extract_lsn_from_filename(name: &str) -> Option<u64> {
        let lsn_start = name.find("lsn-")?;
        let lsn_str = &name[lsn_start + 4..];
        let dot_pos = lsn_str.find('.')?;
        lsn_str[..dot_pos].parse::<u64>().ok()
    }

    /// Whether the log in `wal_dir` holds every record from the first: a
    /// truncation removes the oldest file first, so its first file is there
    pub(crate) fn holds_log_from_start(wal_dir: &Path) -> bool {
        fs::read_dir(wal_dir).is_ok_and(|entries| {
            entries.filter_map(|entry| entry.ok()).any(|entry| {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                name.starts_with("wal-")
                    && name.ends_with(".log")
                    && Self::extract_lsn_from_filename(&name) == Some(0)
            })
        })
    }

    /// Truncate the WAL up to the given LSN. Files whose every record is at
    /// or below the LSN are removed. A checkpoint starts the file its
    /// catalog copies go into before writing them, so the file before
    /// holds only covered records and goes here; when records landed after
    /// that start, the current file is left as it is and a new one is
    /// started, so nothing is copied and no record appended meanwhile can
    /// be missed. Recovery skips the records below the boundary, which the
    /// caller publishes before this.
    pub fn truncate_wal(&self, up_to_lsn: u64) -> Result<()> {
        if !self.running.load(Ordering::Acquire) {
            return Err(Error::WalNotRunning);
        }
        if self.poisoned.load(Ordering::Acquire) {
            return Err(Error::internal(
                "WAL is poisoned after a write failure; reopen the database",
            ));
        }
        if up_to_lsn == 0 {
            return Err(Error::internal(format!(
                "invalid LSN for WAL truncation: {}",
                up_to_lsn
            )));
        }

        let current_wal_name = self.current_wal_file.lock().clone();
        Self::cleanup_old_wal_files(&self.path, &current_wal_name, up_to_lsn);

        // A file starting at or after the LSN holds nothing to leave behind
        if let Some(current_file_lsn) = Self::extract_lsn_from_filename(&current_wal_name)
            && up_to_lsn <= current_file_lsn
        {
            return Ok(());
        }

        self.start_new_wal_file(&current_wal_name).map(|_| ())
    }

    /// Start a new WAL file, for a rotation or a truncation. The file is
    /// prepared under a name discovery, cleanup and replay ignore. Under
    /// the locks, the buffer is drained into the old file, the prepared
    /// file is renamed by the last LSN the old one holds, the handle is
    /// swapped and the old file retired: its sync and the name's directory
    /// sync are owed by the first sync that follows, `settle_retired`, so
    /// no commit is acknowledged into the new file before both. Records
    /// appended meanwhile land in the old file; nothing is copied. Returns
    /// false when the current file is no longer `seen`: another start got
    /// there first and the prepared file goes.
    fn start_new_wal_file(&self, seen: &str) -> Result<bool> {
        let sequence = self.wal_sequence.fetch_add(1, Ordering::SeqCst) + 1;
        let timestamp = chrono::Utc::now().format("%Y%m%d-%H%M%S").to_string();
        let prepared_path = self
            .path
            .join(format!("wal_{:08}-{}.prep", sequence, timestamp));
        let new_file = OpenOptions::new()
            .create_new(true)
            .read(true)
            .append(true)
            .open(&prepared_path)
            .map_err(|e| Error::internal(format!("failed to create WAL file: {}", e)))?;

        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::persistence::wal_swap_starting();

        {
            let mut wal_file = self.wal_file.lock();
            let mut current_name = self.current_wal_file.lock();
            if *current_name != seen {
                let _ = fs::remove_file(&prepared_path);
                return Ok(false);
            }
            if self.poisoned.load(Ordering::Acquire) {
                let _ = fs::remove_file(&prepared_path);
                self.clean_failure(&wal_file, &current_name, Cut::Keep);
                return Err(poisoned_error());
            }
            if !self.running.load(Ordering::Acquire) || wal_file.is_none() {
                let _ = fs::remove_file(&prepared_path);
                return Err(Error::internal(
                    "WAL manager is not running or file is closed",
                ));
            }
            // A retirement still owed from a start racing this one is
            // paid here, before the old file it belongs to is replaced
            if let Err(e) = self.settle_retired() {
                let _ = fs::remove_file(&prepared_path);
                self.clean_failure(&wal_file, &current_name, Cut::Keep);
                return Err(e);
            }

            // Drained under the buffer lock, so the LSN read after it is
            // the last record the old file holds
            let last_lsn = {
                let mut buffer = self.buffer.lock();
                if let Err(e) = self.drain_locked(&mut wal_file, &mut buffer) {
                    let _ = fs::remove_file(&prepared_path);
                    self.clean_failure(&wal_file, &current_name, self.failed_write_cut());
                    return Err(self.failure_error(e));
                }
                self.current_lsn.load(Ordering::Acquire)
            };

            let new_name = format!("wal_{:08}-{}-lsn-{}.log", sequence, timestamp, last_lsn);
            if let Err(e) = fs::rename(&prepared_path, self.path.join(&new_name)) {
                let _ = fs::remove_file(&prepared_path);
                return Err(Error::internal(format!(
                    "failed to name the new WAL file: {}",
                    e
                )));
            }

            let durable_len = self.synced_position.load(Ordering::Acquire);
            let unsynced = self.current_file_position.load(Ordering::Relaxed) != durable_len;
            let old_file = wal_file.replace(new_file);
            let old_name = std::mem::replace(&mut *current_name, new_name);
            *self.retired.lock() = Some(Retired {
                file: old_file.filter(|_| unsynced),
                path: self.path.join(old_name),
                durable_len,
                last_lsn,
            });

            // Reset position counters inside the same critical section:
            // a commit interleaving between the swap and a late reset
            // could write+fsync to the new file and then have its
            // durable floor zeroed underneath it.
            self.current_file_position.store(0, Ordering::Release);
            self.synced_position.store(0, Ordering::Release);
        }

        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::persistence::wal_swapped();

        if let Err(e) = self.settle_retired() {
            let wal_file = self.wal_file.lock();
            let name = self.current_wal_file.lock().clone();
            self.clean_failure(&wal_file, &name, Cut::Keep);
            return Err(e);
        }
        Ok(true)
    }

    /// Pay what a file start left owed: the retired file's unsynced tail,
    /// Normal mode's interval, and the new name's directory entry. Held
    /// across the syncs, so a sync of the current file that arrives
    /// meanwhile waits for them: a commit's marker in the new file is
    /// never durable before its records in the old one, and never before
    /// the name. A failed sync leaves the old file's durability
    /// unknowable, as for the current file: the WAL is poisoned.
    pub(super) fn settle_retired(&self) -> Result<()> {
        let mut retired = self.retired.lock();
        // A settlement that failed while this one waited poisoned the WAL
        // and left nothing to take: its failure is this caller's too
        if self.poisoned.load(Ordering::Acquire) {
            return Err(poisoned_error());
        }
        let Some(Retired {
            file,
            path,
            durable_len,
            last_lsn,
        }) = retired.take()
        else {
            return Ok(());
        };
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::persistence::retired_settling();
        #[cfg(any(test, feature = "test-failpoints"))]
        let synced = if crate::storage::failpoints::persistence::RETIRED_WAL_SYNC_FAIL
            .load(std::sync::atomic::Ordering::Acquire)
        {
            Err(Error::internal("failpoint: retired WAL sync"))
        } else {
            let length = crate::storage::failpoints::persistence::length_to_sync(file.as_ref());
            Self::sync_retired(file.as_ref(), &self.path).inspect(|()| {
                crate::storage::failpoints::persistence::file_synced(path.clone(), length);
            })
        };
        #[cfg(not(any(test, feature = "test-failpoints")))]
        let synced = Self::sync_retired(file.as_ref(), &self.path);
        if let Err(e) = synced {
            // Full mode acknowledged nothing above the durable length, and
            // a failed commit's marker there must not replay; Normal mode
            // acknowledged the tail when it was written, so it stays
            self.poisoned.store(true, Ordering::Release);
            if let Some(file) = file.as_ref().filter(|_| self.sync_mode == SyncMode::Full)
                && shorten_wal_file(file, &path, durable_len).is_err()
            {
                self.retired_cut_failed.store(true, Ordering::Release);
            }
            return Err(e);
        }
        self.synced_lsn.fetch_max(last_lsn, Ordering::AcqRel);
        Ok(())
    }

    /// The old file's tail, when it has one, then the directory: the new
    /// name is owed by every start, a clean old file or not.
    fn sync_retired(file: Option<&File>, dir: &Path) -> Result<()> {
        if let Some(file) = file {
            file.sync_all()
                .map_err(|e| Error::internal(format!("failed to sync WAL file: {}", e)))?;
        }
        Self::sync_directory(dir)
    }

    /// Makes the log file at `path` durable, ordered before later syncs,
    /// through a handle opened to write, as Windows asks for a sync
    pub(super) fn sync_replayed(path: &Path) -> Result<()> {
        let sync_error =
            |e: io::Error| Error::internal(format!("failed to sync WAL file {:?}: {}", path, e));
        let file = OpenOptions::new()
            .append(true)
            .open(path)
            .map_err(sync_error)?;
        #[cfg(any(test, feature = "test-failpoints"))]
        let length = crate::storage::failpoints::persistence::length_to_sync(Some(&file));
        crate::storage::volume::io::sync_ordered(&file).map_err(sync_error)?;
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::persistence::file_synced(path.to_path_buf(), length);
        Ok(())
    }

    /// Make a directory's entries durable, ordered before later syncs.
    pub(super) fn sync_directory(dir: &Path) -> Result<()> {
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::persistence::wal_directory_syncing();
        #[cfg(not(windows))]
        {
            let d = File::open(dir)
                .map_err(|e| Error::internal(format!("failed to open WAL directory: {}", e)))?;
            crate::storage::volume::io::sync_ordered(&d)
                .map_err(|e| Error::internal(format!("failed to sync WAL directory: {}", e)))?;
        }
        #[cfg(windows)]
        let _ = dir;
        Ok(())
    }
}

/// Cuts the open WAL file at `path` to `len` and syncs it, through that
/// handle, so the cut needs no new descriptor
#[cfg(not(windows))]
pub(super) fn shorten_wal_file(file: &File, _path: &Path, len: u64) -> io::Result<()> {
    #[cfg(any(test, feature = "test-failpoints"))]
    if crate::storage::failpoints::persistence::wal_cut_fails() {
        return Err(io::Error::other("failpoint: WAL cut"));
    }
    file.set_len(len)?;
    file.sync_all()
}

/// Cuts the open WAL file at `path` to `len` and syncs it, through a handle
/// opened to write: one opened to append may not change the length
#[cfg(windows)]
pub(super) fn shorten_wal_file(_file: &File, path: &Path, len: u64) -> io::Result<()> {
    #[cfg(any(test, feature = "test-failpoints"))]
    if crate::storage::failpoints::persistence::wal_cut_fails() {
        return Err(io::Error::other("failpoint: WAL cut"));
    }
    let file = OpenOptions::new().write(true).open(path)?;
    file.set_len(len)?;
    file.sync_all()
}
