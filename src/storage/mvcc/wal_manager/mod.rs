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

//! Write-Ahead Log (WAL) Manager
//!
//! Provides durable logging of database operations for crash recovery.
//! Implements the WAL protocol with configurable sync modes.
//!

use crate::common::time_compat::{SystemTime, UNIX_EPOCH};
use parking_lot::Mutex;
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};

use crate::core::{Error, Result};
use crate::storage::{PersistenceConfig, SyncMode};

mod append;
mod checkpoint;
mod files;
#[cfg(not(target_arch = "wasm32"))]
mod full_commit;
mod record;
mod replay;
mod scan;
#[cfg(test)]
mod tests;

pub use checkpoint::{CheckpointMetadata, CheckpointSectionType, CommittedTxnInfo};
pub use record::{WALEntry, WALOperationType, WalFlags, MARKER_TXN_ID};
pub use replay::TwoPhaseRecoveryInfo;

use append::poisoned_error;
use scan::{scan_wal, ScannedWal};

/// Default maximum WAL file size before rotation (64MB)
pub const DEFAULT_WAL_MAX_SIZE: u64 = 64 * 1024 * 1024;

/// Default flush trigger size (32KB)
pub const DEFAULT_WAL_FLUSH_TRIGGER: u64 = 32 * 1024;

/// Default buffer size (64KB)
pub const DEFAULT_WAL_BUFFER_SIZE: usize = 64 * 1024;

/// What a file start left owed: the new name's directory entry, and the
/// old file's handle while its tail was unsynced, with the durable length
/// a failed settlement cuts it back to.
struct Retired {
    file: Option<File>,
    path: PathBuf,
    durable_len: u64,
    /// The LSN of the last record the old file holds
    last_lsn: u64,
}

/// What a caller's record needs before its call can succeed
#[derive(Clone, Copy, PartialEq, Eq)]
enum Need {
    Written,
    Synced,
    /// The call's own sync must succeed: an explicit sync, a checkpoint's,
    /// a close's. A record synced earlier does not stand in for it
    OwnSync,
}

/// How a failure cleanup treats the current file in Normal mode; Full mode
/// always goes back to its synced floor
enum Cut {
    Keep,
    Back { len: u64, lsn: u64 },
}

/// Write-Ahead Log Manager
pub struct WALManager {
    /// Base path for WAL files
    path: PathBuf,
    /// Current WAL file
    wal_file: Mutex<Option<File>>,
    /// Current WAL file name
    current_wal_file: Mutex<String>,
    /// Held while a checkpoint's publication writes checkpoint.meta.
    /// Taken before `wal_file`, never after it.
    checkpoint_meta: Mutex<()>,
    /// What the last file start left owed; see `settle_retired`. Taken
    /// after `wal_file` when both are held.
    retired: Mutex<Option<Retired>>,
    /// Current Log Sequence Number
    current_lsn: AtomicU64,
    /// Previous LSN for entry chaining (enables backward traversal)
    previous_lsn: AtomicU64,
    /// Write buffer
    buffer: Mutex<Vec<u8>>,
    /// Flush trigger size
    flush_trigger: u64,
    /// Maximum WAL file size
    max_wal_size: u64,
    /// Last checkpoint LSN
    last_checkpoint: AtomicU64,
    /// Sync mode
    sync_mode: SyncMode,
    /// Running flag
    running: AtomicBool,
    /// Set after a WAL write failure; all further appends/flushes fail.
    /// See flush_and_maybe_sync for why retrying is never safe.
    poisoned: AtomicBool,
    /// The highest LSN wholly written, to whichever file
    written_lsn: AtomicU64,
    /// The highest LSN durable: its file and every earlier one synced
    synced_lsn: AtomicU64,
    #[cfg(not(target_arch = "wasm32"))]
    full_commits: full_commit::Rounds,
    /// The LSN of the last record put in the buffer, read where it drains
    buffered_lsn: AtomicU64,
    /// Once the failure that poisoned the log is cleaned up: whether every
    /// cut it needed held. Taken after `wal_file`, before `retired`
    failure_cleaned: Mutex<Option<bool>>,
    /// A failed settlement could not cut the retired file back
    retired_cut_failed: AtomicBool,
    /// Last sync time in nanoseconds (legacy, kept for API compatibility)
    last_sync_time: AtomicI64,
    /// Sync interval in nanoseconds (legacy, kept for API compatibility)
    sync_interval: i64,
    /// Current file position (for rotation check)
    current_file_position: AtomicU64,
    /// Byte offset up to which the current WAL file is known fsynced.
    /// On poison the file is truncated back to this durable floor, so
    /// unsynced markers of failed commits can never persist.
    synced_position: AtomicU64,
    /// WAL file sequence number (for rotation)
    wal_sequence: AtomicU64,
    /// The current file as `cut_torn_tail` read it, for the replay that
    /// follows to use instead of reading it again
    current_scan: Mutex<Option<(String, ScannedWal)>>,
}

impl WALManager {
    /// Create a new WAL manager with default config
    pub fn new(path: impl AsRef<Path>, sync_mode: SyncMode) -> Result<Self> {
        Self::with_config(path, sync_mode, None)
    }

    /// Create a new WAL manager with custom config
    ///
    /// This allows configuring:
    /// - `sync_interval_ms`: Minimum time between syncs in milliseconds (SyncNormal mode)
    /// - `wal_flush_trigger`: Buffer size that triggers a flush
    /// - `wal_buffer_size`: Initial buffer size
    /// - `wal_max_size`: Maximum WAL file size before rotation
    pub fn with_config(
        path: impl AsRef<Path>,
        sync_mode: SyncMode,
        config: Option<&PersistenceConfig>,
    ) -> Result<Self> {
        Self::open(path, sync_mode, config, true)
    }

    /// Like `with_config`, but leaves the current file's last LSN to
    /// `cut_torn_tail`, which reads the file once the database lock is held
    pub(crate) fn with_config_unread(
        path: impl AsRef<Path>,
        sync_mode: SyncMode,
        config: Option<&PersistenceConfig>,
    ) -> Result<Self> {
        Self::open(path, sync_mode, config, false)
    }

    fn open(
        path: impl AsRef<Path>,
        sync_mode: SyncMode,
        config: Option<&PersistenceConfig>,
        read_current: bool,
    ) -> Result<Self> {
        let path = path.as_ref().to_path_buf();

        // Create WAL directory if it doesn't exist
        fs::create_dir_all(&path)
            .map_err(|e| Error::internal(format!("failed to create WAL directory: {}", e)))?;

        // CRITICAL: Recover from any interrupted truncation before proceeding
        // This ensures data integrity if a crash happened during WAL truncation
        // A prepared file may be a running rotation's until the database's
        // lock is taken, so the unread open leaves it to `cut_torn_tail`
        Self::recover_interrupted_truncation(&path, read_current)?;

        let mut wal_file: Option<File> = None;
        let mut initial_lsn: u64 = 0;
        let mut wal_filename = String::new();

        // checkpoint.meta carries the boundary; the current file is the
        // newest by the LSN in its name, since a rotation or a truncation
        // starts a file without rewriting checkpoint.meta
        let checkpoint_path = path.join("checkpoint.meta");
        if let Ok(checkpoint) = CheckpointMetadata::read_from_file(&checkpoint_path) {
            initial_lsn = checkpoint.lsn;
        }

        {
            let mut wal_files: Vec<String> = Vec::new();

            if let Ok(entries) = fs::read_dir(&path) {
                for entry in entries.filter_map(|e| e.ok()) {
                    let name = entry.file_name().to_string_lossy().to_string();
                    if (name.starts_with("wal-") || name.starts_with("wal_"))
                        && name.ends_with(".log")
                    {
                        wal_files.push(name);
                    }
                }
            }

            // Sort by embedded LSN so we pick the file with the highest LSN
            wal_files.sort_by_key(|name| Self::extract_lsn_from_filename(name).unwrap_or(0));

            if let Some(newest) = wal_files.last() {
                wal_filename = newest.clone();
                let wal_path = path.join(newest);

                // Try to extract LSN from filename
                if let Some(lsn_start) = wal_filename.find("lsn-")
                    && let Some(lsn_end) = wal_filename[lsn_start + 4..].find('.')
                    && let Ok(lsn) =
                        wal_filename[lsn_start + 4..lsn_start + 4 + lsn_end].parse::<u64>()
                {
                    initial_lsn = initial_lsn.max(lsn);
                }

                if let Ok(mut file) = OpenOptions::new().read(true).append(true).open(&wal_path) {
                    // Read only: another process may own the file until the
                    // engine's lock is taken, and `cut_torn_tail` runs then
                    if read_current
                        && let Ok(scanned) = scan_wal(&mut file, &mut 0, |_, _| {})
                        && scanned.last_lsn > initial_lsn
                    {
                        initial_lsn = scanned.last_lsn;
                    }
                    wal_file = Some(file);
                }
            }
        }

        // Create new WAL file if none exists
        if wal_file.is_none() {
            let timestamp = chrono::Utc::now().format("%Y%m%d-%H%M%S").to_string();
            wal_filename = format!("wal-{}-lsn-0.log", timestamp);
            let wal_path = path.join(&wal_filename);

            let file = OpenOptions::new()
                .create(true)
                .read(true)
                .append(true)
                .open(&wal_path)
                .map_err(|e| Error::internal(format!("failed to create WAL file: {}", e)))?;
            wal_file = Some(file);
        }
        // The file's name is owed before any record in it is synced, as a
        // rotation owes the new file's: an open that made it may have
        // stopped before its own sync
        Self::sync_directory(&path)?;

        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as i64)
            .unwrap_or(0);

        // Extract config values with defaults
        let (sync_interval, flush_trigger, buffer_size, max_wal_size) = if let Some(cfg) = config {
            (
                (cfg.sync_interval_ms as i64) * 1_000_000, // ms to ns
                cfg.wal_flush_trigger as u64,
                cfg.wal_buffer_size,
                cfg.wal_max_size as u64,
            )
        } else {
            (
                10_000_000, // 10ms in nanoseconds
                DEFAULT_WAL_FLUSH_TRIGGER,
                DEFAULT_WAL_BUFFER_SIZE,
                DEFAULT_WAL_MAX_SIZE,
            )
        };

        // Get initial file position if we have an existing WAL file
        let initial_file_position = if let Some(ref file) = wal_file {
            file.metadata().map(|m| m.len()).unwrap_or(0)
        } else {
            0
        };

        // Extract sequence number from filename (e.g., "wal_00000001.log" -> 1)
        let initial_sequence = Self::extract_sequence_from_filename(&wal_filename).unwrap_or(0);

        Ok(Self {
            path,
            wal_file: Mutex::new(wal_file),
            current_wal_file: Mutex::new(wal_filename),
            checkpoint_meta: Mutex::new(()),
            retired: Mutex::new(None),
            current_lsn: AtomicU64::new(initial_lsn),
            previous_lsn: AtomicU64::new(initial_lsn),
            buffer: Mutex::new(Vec::with_capacity(buffer_size)),
            flush_trigger,
            max_wal_size,
            last_checkpoint: AtomicU64::new(initial_lsn),
            sync_mode,
            running: AtomicBool::new(true),
            poisoned: AtomicBool::new(false),
            written_lsn: AtomicU64::new(initial_lsn),
            synced_lsn: AtomicU64::new(initial_lsn),
            #[cfg(not(target_arch = "wasm32"))]
            full_commits: full_commit::Rounds::default(),
            buffered_lsn: AtomicU64::new(initial_lsn),
            failure_cleaned: Mutex::new(None),
            retired_cut_failed: AtomicBool::new(false),
            last_sync_time: AtomicI64::new(now),
            sync_interval,
            current_file_position: AtomicU64::new(initial_file_position),
            synced_position: AtomicU64::new(initial_file_position),
            wal_sequence: AtomicU64::new(initial_sequence),
            current_scan: Mutex::new(None),
        })
    }

    /// Check if running
    #[cfg(test)]
    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Acquire)
    }

    /// The error every write gets once a failed write or sync poisoned the WAL
    pub fn check_writable(&self) -> Result<()> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(poisoned_error());
        }
        Ok(())
    }

    /// Get current LSN
    pub fn current_lsn(&self) -> u64 {
        self.current_lsn.load(Ordering::Acquire)
    }

    /// Get previous LSN (last written entry's LSN)
    #[cfg(test)]
    pub fn previous_lsn(&self) -> u64 {
        self.previous_lsn.load(Ordering::Acquire)
    }

    /// Get current WAL file size
    pub fn current_file_size(&self) -> u64 {
        self.current_file_position.load(Ordering::Relaxed)
    }

    /// Get maximum WAL file size
    #[cfg(test)]
    pub fn max_file_size(&self) -> u64 {
        self.max_wal_size
    }

    /// Get current WAL sequence number
    #[cfg(test)]
    pub fn current_sequence(&self) -> u64 {
        self.wal_sequence.load(Ordering::Relaxed)
    }

    /// Close the WAL manager
    pub fn close(&self) -> Result<()> {
        // Check if already closed
        if !self.running.load(Ordering::Acquire) {
            return Ok(()); // Already closed
        }

        // Everything appended is written and synced, unless the log failed:
        // then it is only cleaned up, and the close reports the failure
        // after the handle is released
        let closed = self
            .flush_and_maybe_sync(
                self.current_lsn.load(Ordering::Acquire),
                Need::OwnSync,
                true,
                None,
            )
            .and_then(|()| {
                if self.poisoned.load(Ordering::Acquire) {
                    Err(self.failure_error(poisoned_error()))
                } else {
                    Ok(())
                }
            });

        self.running.store(false, Ordering::SeqCst);
        *self.wal_file.lock() = None;
        closed
    }

    /// Get current WAL file name
    pub fn current_wal_file(&self) -> String {
        self.current_wal_file.lock().clone()
    }
}

impl Drop for WALManager {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
