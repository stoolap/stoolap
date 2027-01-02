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

//! Replaying the log at open: which transactions committed, and the records
//! they apply

use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use super::files::shorten_wal_file;
use super::scan::{
    follows, marker_of, scan_wal, WalIndex, WalRecordHead, WalRecords, WAL_INDEX_BYTES,
};
use super::{CheckpointMetadata, WALEntry, WALManager, WALOperationType, WalFlags};
use crate::common::I64Set;
use crate::core::{Error, Result};

/// Information returned from two-phase WAL recovery
#[derive(Debug, Clone)]
pub struct TwoPhaseRecoveryInfo {
    /// Number of committed transactions found
    pub committed_transactions: usize,
    /// Number of aborted transactions found
    pub aborted_transactions: usize,
    /// Number of WAL entries applied (from committed transactions)
    pub applied_entries: u64,
    /// Number of WAL entries skipped (from aborted/in-doubt transactions)
    pub skipped_entries: u64,
    /// Number of records that did not read whole, which the replay passed over
    pub damaged_records: u64,
    /// Number of log files the replay passed over: ones that did not open,
    /// and directory entries the listing of the log files did not give
    pub unread_files: u64,
    /// Number of signs that the log is not as it was written: a record whose
    /// header does not follow the record before it, a marker flag on a record
    /// of another operation, bytes after a file's last whole record, a file
    /// named by an LSN the files before it do not reach
    pub inconsistencies: u64,
    /// The highest transaction id of any whole record replayed or not
    pub max_txn_id: i64,
}

impl WALManager {
    /// Two-phase WAL replay for crash recovery
    ///
    /// Phase 1 (Analysis): Scan all entries to identify committed/aborted transactions
    ///                     Only stores transaction IDs, not full entries (memory efficient)
    /// Phase 2 (REDO): Re-read WAL and apply only entries from committed transactions
    ///
    /// This ensures that after a crash, only committed transactions are visible.
    /// Uncommitted transactions (those without a COMMIT_MARKER) are discarded.
    ///
    /// Memory optimization: the first pass keeps where each file's records
    /// lie and its markers, up to `WAL_INDEX_BYTES` in all; a file past that
    /// is read through again in each pass, every record checked.
    pub fn replay_two_phase<F>(&self, from_lsn: u64, callback: F) -> Result<TwoPhaseRecoveryInfo>
    where
        F: FnMut(WALEntry) -> Result<()>,
    {
        self.replay_within(from_lsn, WAL_INDEX_BYTES, callback)
    }

    /// `replay_two_phase`, keeping at most `room` bytes of record offsets
    /// and markers across the files
    pub(super) fn replay_within<F>(
        &self,
        from_lsn: u64,
        room: usize,
        mut callback: F,
    ) -> Result<TwoPhaseRecoveryInfo>
    where
        F: FnMut(WALEntry) -> Result<()>,
    {
        // Flush buffer first
        self.flush()?;

        let mut from_lsn = from_lsn;

        // Check for checkpoint — only use checkpoint.lsn when no snapshots were loaded
        // (from_lsn == 0). When snapshots exist, from_lsn already reflects the safe
        // replay point. Using checkpoint.lsn to override would skip WAL entries needed
        // by tables whose snapshots are older (e.g., after a crash during snapshot rename).
        if from_lsn == 0 {
            let checkpoint_path = self.path.join("checkpoint.meta");
            if let Ok(checkpoint) = CheckpointMetadata::read_from_file(&checkpoint_path)
                && checkpoint.lsn > from_lsn
            {
                from_lsn = checkpoint.lsn;
            }
        }

        // Collect WAL files to replay
        let mut wal_files: Vec<PathBuf> = Vec::new();

        let mut unlisted = 0u64;
        match fs::read_dir(&self.path) {
            Ok(entries) => {
                for entry in entries {
                    let Ok(entry) = entry else {
                        unlisted += 1;
                        continue;
                    };
                    let name = entry.file_name().to_string_lossy().to_string();
                    #[cfg(any(test, feature = "test-failpoints"))]
                    if crate::storage::failpoints::persistence::wal_listing_fails_for(&name) {
                        unlisted += 1;
                        continue;
                    }
                    if (name.starts_with("wal-") || name.starts_with("wal_"))
                        && name.ends_with(".log")
                    {
                        wal_files.push(entry.path());
                    }
                }
            }
            Err(_) => unlisted += 1,
        }

        // Sort by embedded LSN for correct replay order.
        // Lexicographic sort would misorder wal- (truncated) and wal_ (rotated)
        // files when both coexist after a crash.
        let start_of = |p: &PathBuf| {
            p.file_name()
                .and_then(|n| n.to_str())
                .and_then(Self::extract_lsn_from_filename)
        };
        wal_files.sort_by_key(|p| start_of(p).unwrap_or(0));
        // A file holds records up to the next greater start: one whose
        // records all lie at or below `from_lsn` is not read at all. A
        // file whose name gives no start is always read
        let starts: Vec<Option<u64>> = wal_files.iter().map(start_of).collect();
        let wal_files: Vec<PathBuf> = (wal_files.into_iter().enumerate())
            .filter(|&(i, _)| {
                let covered = starts[i].is_some_and(|start| {
                    (starts[i + 1..].iter().flatten())
                        .find(|&&next| next > start)
                        .is_some_and(|&next| next <= from_lsn)
                });
                !covered
            })
            .map(|(_, path)| path)
            .collect();

        // =====================================================
        // Phase 1: Analysis - read each file through once, every record
        // checked, and collect the transactions' outcomes
        // =====================================================
        let mut committed_txns: I64Set = I64Set::new();
        let mut aborted_txns: I64Set = I64Set::new();
        let mut last_lsn = from_lsn;
        let read_error = |path: &Path, e: io::Error| {
            Error::internal(format!("failed to read WAL file {:?}: {}", path, e))
        };

        // The scan `cut_torn_tail` kept counts against the room from the start
        let mut current_scan = self.current_scan.lock().take();
        let mut room = match &current_scan {
            Some((_, scanned)) => {
                room.saturating_sub(scanned.index.as_ref().map_or(0, WalIndex::bytes))
            }
            None => room,
        };
        let mut outcome = |lsn: u64, (txn_id, commits): (i64, bool)| {
            if lsn > from_lsn {
                match commits {
                    true => committed_txns.insert(txn_id),
                    false => aborted_txns.insert(txn_id),
                };
            }
        };
        let mut unread_files = unlisted;
        let mut inconsistencies = 0u64;
        let mut before = None;
        let mut scans = Vec::with_capacity(wal_files.len());
        for wal_path in wal_files {
            // The file `cut_torn_tail` read, nothing appended to it since
            let reused = current_scan.take_if(|(name, scanned)| {
                wal_path.file_name().is_some_and(|n| n == name.as_str())
                    && fs::metadata(&wal_path).is_ok_and(|m| m.len() == scanned.valid_end)
            });
            let scanned = match reused {
                // Its markers are in the scan, or read again past the room
                Some((_, scanned)) => {
                    match &scanned.index {
                        Some(index) => {
                            for &(lsn, txn_id, commits) in &index.markers {
                                outcome(lsn, (txn_id, commits));
                            }
                        }
                        None => {
                            let mut file =
                                File::open(&wal_path).map_err(|e| read_error(&wal_path, e))?;
                            let mut records =
                                WalRecords::new(&mut file).map_err(|e| read_error(&wal_path, e))?;
                            while let Some(record) =
                                records.next().map_err(|e| read_error(&wal_path, e))?
                            {
                                if let Some(marker) = marker_of(record.flags, records.body()) {
                                    outcome(record.lsn, marker);
                                }
                            }
                        }
                    }
                    scanned
                }
                None => {
                    let Ok(mut file) = File::open(&wal_path) else {
                        unread_files += 1;
                        continue; // Skip files we can't open
                    };
                    scan_wal(&mut file, &mut room, &mut outcome)
                        .map_err(|e| read_error(&wal_path, e))?
                }
            };
            inconsistencies += scanned.disordered;
            // A file is named by the last LSN written before it, which the
            // files before it, or the boundary when none holds a record, reach
            let reached = before.or((from_lsn > 0).then_some(from_lsn));
            if let (Some(start), Some(reached)) = (start_of(&wal_path), reached)
                && start > reached
            {
                inconsistencies += 1;
            }
            if let Some((lsn, previous_lsn)) = scanned.first {
                if !follows(lsn, previous_lsn, before) {
                    inconsistencies += 1;
                }
                before = Some(scanned.last_lsn);
            }
            if fs::metadata(&wal_path).is_ok_and(|m| m.len() > scanned.valid_end) {
                inconsistencies += 1;
            }
            last_lsn = last_lsn.max(scanned.last_lsn);
            scans.push((wal_path, scanned));
        }

        // =====================================================
        // Phase 2: REDO - apply the committed entries, read again at the
        // offsets phase 1 found them whole, or read through again past the room
        // =====================================================
        let mut applied_count = 0u64;
        let mut skipped_count = 0u64;
        let mut damaged_count = 0u64;
        // Every transaction id a whole record carries, committed or not: a
        // new transaction taking one would commit the old one's records too
        let mut max_txn_id = 0i64;
        let mut apply = |wal_path: &Path, record: &WalRecordHead, body: &[u8]| -> Result<()> {
            // Skip entries at or before from_lsn
            if record.lsn <= from_lsn {
                return Ok(());
            }
            let entry = match WALEntry::decode(record.lsn, record.previous_lsn, record.flags, body)
            {
                Ok(entry) => entry,
                // Its checksum held: what it says is unknown, not torn
                Err(e) => {
                    return Err(Error::internal(format!(
                        "cannot decode the WAL record at LSN {} in {:?}: {}",
                        record.lsn, wal_path, e
                    )));
                }
            };
            max_txn_id = max_txn_id.max(entry.txn_id);
            // The checksum covers the operation and not the flags
            if !entry.is_marker_entry()
                && ((entry.flags.contains(WalFlags::COMMIT_MARKER)
                    && entry.operation != WALOperationType::Commit)
                    || (entry.flags.contains(WalFlags::ABORT_MARKER)
                        && entry.operation != WALOperationType::Rollback))
            {
                inconsistencies += 1;
            }
            // Skip rotation/snapshot markers (internal WAL management), and
            // abort markers: aborted transactions don't need processing
            if entry.is_marker_entry() || entry.is_abort_marker() {
                return Ok(());
            }
            // For commit markers: pass to callback so registry can be updated
            // This is crucial for visibility - without this, committed data is invisible
            if entry.is_commit_marker() {
                if committed_txns.contains(entry.txn_id) {
                    callback(entry)?;
                }
                return Ok(());
            }
            // Apply only committed transactions' data entries
            if committed_txns.contains(entry.txn_id) {
                callback(entry)?;
                applied_count += 1;
            } else {
                // Transaction is aborted or in-doubt (no commit marker)
                // Treat in-doubt as aborted for safety
                skipped_count += 1;
            }
            Ok(())
        };

        for (wal_path, scanned) in scans {
            let mut file = match File::open(&wal_path) {
                Ok(f) => f,
                Err(_) => {
                    unread_files += 1;
                    continue;
                }
            };
            // A process that was killed may have left it written, not synced,
            // and a manifest written after the replay names its commits
            Self::sync_replayed(&wal_path)?;
            let mut records = WalRecords::new(&mut file).map_err(|e| read_error(&wal_path, e))?;
            match &scanned.index {
                Some(index) => {
                    for &(offset, lsn) in &index.records {
                        if lsn <= from_lsn {
                            continue;
                        }
                        let record = records
                            .record_at(offset)
                            .map_err(|e| read_error(&wal_path, e))?;
                        apply(&wal_path, &record, records.body())?;
                    }
                }
                None => {
                    while let Some(record) = records.next().map_err(|e| read_error(&wal_path, e))? {
                        apply(&wal_path, &record, records.body())?;
                    }
                }
            }
            damaged_count += scanned.damaged;
            if scanned.damaged > 0 {
                eprintln!("{}", scanned.damage_warning(&wal_path, from_lsn));
            }
        }

        // Update current LSN if we replayed entries
        if last_lsn > self.current_lsn.load(Ordering::Acquire) {
            self.current_lsn.store(last_lsn, Ordering::Release);
        }

        Ok(TwoPhaseRecoveryInfo {
            committed_transactions: committed_txns.len(),
            aborted_transactions: aborted_txns.len(),
            applied_entries: applied_count,
            skipped_entries: skipped_count,
            damaged_records: damaged_count,
            unread_files,
            inconsistencies,
            max_txn_id,
        })
    }

    /// Drops the bytes after the last record of the current file that reads
    /// whole: a write a crash cut, which records appended after it would be
    /// read from inside. Run once the engine holds the database lock, before
    /// the WAL is replayed or written. A file that cannot be read through
    /// is an error, and nothing is cut then. A prepared file is what a
    /// crash left, and goes
    pub fn cut_torn_tail(&self) -> Result<()> {
        Self::recover_interrupted_truncation(&self.path, true)?;
        let name = self.current_wal_file.lock().clone();
        let mut guard = self.wal_file.lock();
        let Some(file) = guard.as_mut() else {
            return Ok(());
        };
        let check_error =
            |e: io::Error| Error::internal(format!("failed to check WAL file {}: {}", name, e));
        let mut room = WAL_INDEX_BYTES;
        let scanned = scan_wal(file, &mut room, |_, _| {}).map_err(check_error)?;
        let (last_lsn, valid_end) = (scanned.last_lsn, scanned.valid_end);
        let len = file.metadata().map_err(check_error)?.len();
        if len > valid_end {
            // The append handle goes on at the new end
            shorten_wal_file(file, &self.path.join(&name), valid_end).map_err(|e| {
                Error::internal(format!(
                    "failed to cut the torn tail of WAL file {}: {}",
                    name, e
                ))
            })?;
            eprintln!(
                "Warning: WAL file {} ended in {} bytes no whole record holds; they were cut",
                name,
                len - valid_end
            );
            // The file ends there now: a failed write goes back to it, not
            // to the length the cut bytes gave the file
            self.current_file_position
                .store(valid_end, Ordering::Release);
            self.synced_position.store(valid_end, Ordering::Release);
        }
        self.current_lsn.fetch_max(last_lsn, Ordering::AcqRel);
        self.previous_lsn.fetch_max(last_lsn, Ordering::AcqRel);
        // What the file holds is durable once the replay that follows synced it
        for done in [&self.written_lsn, &self.synced_lsn, &self.buffered_lsn] {
            done.fetch_max(last_lsn, Ordering::AcqRel);
        }
        *self.current_scan.lock() = Some((name, scanned));
        Ok(())
    }
}
