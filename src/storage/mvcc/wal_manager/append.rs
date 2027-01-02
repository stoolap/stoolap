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

//! Appending records: buffering, writing, syncing, and the cleanup after a
//! failed write or sync

use parking_lot::MutexGuard;
use std::fs::File;
use std::io::Write;
use std::sync::atomic::Ordering;

use super::files::shorten_wal_file;
use super::record::{RecordData, RecordHead};
use super::{Cut, Need, Retired, WALEntry, WALManager, WALOperationType};
use crate::common::time_compat::{SystemTime, UNIX_EPOCH};
use crate::core::{Error, Result};
use crate::storage::mvcc::version_store::RowVersion;
use crate::storage::SyncMode;

impl WALManager {
    /// Append a WAL entry
    pub fn append_entry(&self, entry: WALEntry) -> Result<u64> {
        self.append(&entry.head(), RecordData::Bytes(&entry.data), true)
    }

    /// Writes `entries` as one unit with one sync: a schema change's record
    /// and marker, or a checkpoint's catalog copies (`always_sync`, whatever
    /// the mode; a schema change under sync_mode=none is only buffered).
    /// No other record lands inside the unit; a failure removes the whole
    /// unit in Normal mode and keeps what was written before it
    pub fn append_unit(&self, entries: Vec<WALEntry>, always_sync: bool) -> Result<Vec<u64>> {
        if !self.running.load(Ordering::Acquire) {
            return Err(Error::WalNotRunning);
        }
        let mut entries: Vec<(WALEntry, Vec<u8>)> = entries
            .into_iter()
            .map(|entry| {
                let encoded = entry.encode();
                (entry, encoded)
            })
            .collect();
        if !always_sync && self.sync_mode == SyncMode::None {
            // Nothing is written or synced at a schema change under
            // sync_mode=none: the unit only enters the buffer whole
            let (lsns, full) = {
                let mut buffer = self.buffer_for_append()?;
                let lsns = self.stamp_unit(&mut buffer, &mut entries)?;
                (lsns, buffer.len() >= self.flush_trigger as usize)
            };
            // Past the trigger the buffer is written, as any append writes it
            if let Some(&last) = lsns.last().filter(|_| full) {
                self.flush_and_maybe_sync(last, Need::Written, false, None)?;
            }
            return Ok(lsns);
        }
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::persistence::wal_sync_starting();
        let mut wal_file = self.wal_file.lock();
        let name = self.current_wal_file.lock().clone();
        if self.poisoned.load(Ordering::Acquire) {
            self.clean_failure(&wal_file, &name, Cut::Keep);
            return Err(self.failure_error(poisoned_error()));
        }
        if wal_file.is_none() {
            return Err(Error::WalNotRunning);
        }
        let mut buffer = self.buffer.lock();
        if let Err(e) = self.drain_locked(&mut wal_file, &mut buffer) {
            self.clean_failure(&wal_file, &name, self.failed_write_cut());
            return Err(self.failure_error(e));
        }
        let start = self.current_file_position.load(Ordering::Relaxed);
        let before = self.written_lsn.load(Ordering::Acquire);
        let lsns = self.stamp_unit(&mut buffer, &mut entries)?;
        // Written while the buffer lock keeps every other record out of it
        let written = self.drain_locked(&mut wal_file, &mut buffer);
        drop(buffer);
        let unit = Cut::Back {
            len: start,
            lsn: before,
        };
        let done = written.and_then(|()| self.sync_with_file(&wal_file));
        if let Err(e) = done {
            self.clean_failure(&wal_file, &name, unit);
            return Err(self.failure_error(e));
        }
        Ok(lsns)
    }

    /// Stamps the unit's records with their LSNs into the held buffer, one
    /// after another; on an LSN overflow the buffer goes back to before them
    fn stamp_unit(
        &self,
        buffer: &mut Vec<u8>,
        entries: &mut [(WALEntry, Vec<u8>)],
    ) -> Result<Vec<u64>> {
        let mark = buffer.len();
        let mut lsns = Vec::with_capacity(entries.len());
        for (entry, encoded) in entries {
            if self.current_lsn.load(Ordering::Acquire) == u64::MAX {
                buffer.truncate(mark);
                return Err(Error::internal(
                    "WAL LSN overflow: maximum sequence number reached. Database requires maintenance.",
                ));
            }
            entry.previous_lsn = self.previous_lsn.load(Ordering::Acquire);
            entry.lsn = self.current_lsn.fetch_add(1, Ordering::SeqCst) + 1;
            self.previous_lsn.store(entry.lsn, Ordering::Release);
            WALEntry::stamp_lsns(encoded, entry.lsn, entry.previous_lsn);
            buffer.extend_from_slice(encoded);
            self.buffered_lsn.store(entry.lsn, Ordering::Release);
            lsns.push(entry.lsn);
        }
        Ok(lsns)
    }

    /// Appends the record of a row that transaction `txn_id` wrote,
    /// serialized from `version` in the thread's buffers
    pub(crate) fn append_row(
        &self,
        txn_id: i64,
        table_name: &str,
        row_id: i64,
        operation: WALOperationType,
        version: &RowVersion,
    ) -> Result<u64> {
        let head = RecordHead::row(txn_id, table_name, row_id, operation);
        self.append(&head, RecordData::Row(version), true)
    }

    fn append(&self, record: &RecordHead<'_>, data: RecordData<'_>, durable: bool) -> Result<u64> {
        // A schema change commits under the one DDL id, whose record or marker
        // written alone could commit a change that failed, or under its own
        // transaction's id, which only that transaction's marker commits
        let operation = record.operation;
        if record.txn_id == crate::storage::mvcc::persistence::DDL_TXN_ID
            || (operation.is_ddl() && record.txn_id <= 0)
        {
            return Err(Error::internal(
                "a schema change is written with its marker as one unit",
            ));
        }

        // Encoded outside the lock; the LSNs are taken and stamped into
        // the header under the one lock the record is buffered under, so a
        // checkpoint cut read under it is never ahead of a record still on
        // its way into the buffer. Flush at commit/DDL boundaries in both
        // durable modes: mid-txn DML needs no independent flush or fsync,
        // the commit-marker flush carries all buffered entries, and
        // recovery discards uncommitted transactions either way.
        // The thread's encoding buffers are free again before any flush.
        let (lsn, needs_flush) = record.encode(data, |encoded| self.buffer_record(encoded))?;
        let force_flush = durable
            && self.sync_mode != SyncMode::None
            && (operation.is_transaction_end() || operation.is_ddl());

        if needs_flush || force_flush {
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::storage::failpoints::persistence::record_buffered();
            // A commit needs its marker synced in Full mode, written in
            // Normal mode
            let need =
                if durable && self.sync_mode == SyncMode::Full && operation.is_transaction_end() {
                    #[cfg(not(target_arch = "wasm32"))]
                    if operation == WALOperationType::Commit {
                        self.finish_full_commit(lsn)?;
                        return Ok(lsn);
                    }
                    Need::Synced
                } else {
                    Need::Written
                };
            let sync = durable && self.should_sync(operation);
            self.flush_and_maybe_sync(lsn, need, sync, Some(operation))?;
        }

        Ok(lsn)
    }

    /// Admits an append under the same lock as the final drain.
    #[inline]
    fn buffer_for_append(&self) -> Result<MutexGuard<'_, Vec<u8>>> {
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::persistence::wal_append_locking();
        let buffer = self.buffer.lock();
        if !self.running.load(Ordering::Acquire) {
            return Err(Error::WalNotRunning);
        }
        if self.poisoned.load(Ordering::Acquire) {
            return Err(poisoned_error());
        }
        Ok(buffer)
    }

    /// Takes an encoded record's LSNs, stamps them into its header and
    /// copies it into the buffer, all under the buffer lock. Returns its LSN
    /// and whether the buffer is due to be written
    fn buffer_record(&self, encoded: &mut [u8]) -> Result<(u64, bool)> {
        let mut buffer = self.buffer_for_append()?;
        let previous_lsn = self.previous_lsn.load(Ordering::Acquire);
        if self.current_lsn.load(Ordering::Acquire) == u64::MAX {
            return Err(Error::internal(
                "WAL LSN overflow: maximum sequence number reached. Database requires maintenance.",
            ));
        }
        let lsn = self.current_lsn.fetch_add(1, Ordering::SeqCst) + 1;
        self.previous_lsn.store(lsn, Ordering::Release);
        WALEntry::stamp_lsns(encoded, lsn, previous_lsn);
        buffer.extend_from_slice(encoded);
        self.buffered_lsn.store(lsn, Ordering::Release);
        Ok((lsn, buffer.len() >= self.flush_trigger as usize))
    }

    /// Drains the buffer and, when `sync`, fsyncs, all under the `wal_file`
    /// lock, so a sync covers every byte appended before it. The call
    /// succeeds once the record at `lsn` meets `need`, even when a later
    /// failure poisoned the log; a failure is cleaned up before any other
    /// outcome is reported. A failed log is never written again
    pub(super) fn flush_and_maybe_sync(
        &self,
        lsn: u64,
        need: Need,
        sync: bool,
        operation: Option<WALOperationType>,
    ) -> Result<()> {
        #[cfg(any(test, feature = "test-failpoints"))]
        if sync {
            crate::storage::failpoints::persistence::wal_sync_starting();
        }
        self.flush_round::<false>(lsn, need, sync, operation)
    }

    #[inline]
    pub(super) fn flush_round<const CLOSE: bool>(
        &self,
        lsn: u64,
        need: Need,
        sync: bool,
        operation: Option<WALOperationType>,
    ) -> Result<()> {
        let mut wal_file = self.wal_file.lock();
        if CLOSE && wal_file.is_none() {
            return Ok(());
        }
        debug_assert!(!CLOSE || (sync && need == Need::OwnSync && operation.is_none()));
        let result = 'flush: {
            // Read only on a failure: a commit's flush allocates nothing for it
            let name = || self.current_wal_file.lock().clone();
            let mut buffer = self.buffer.lock();
            if CLOSE {
                self.running.store(false, Ordering::SeqCst);
            }
            if self.poisoned.load(Ordering::Acquire) {
                drop(buffer);
                if wal_file.is_some() {
                    self.clean_failure(&wal_file, &name(), Cut::Keep);
                }
                break 'flush self.outcome(lsn, need, poisoned_error());
            }
            let drained = self.drain_locked(&mut wal_file, &mut buffer);
            drop(buffer);
            if let Err(e) = drained {
                if wal_file.is_some() {
                    self.clean_failure(&wal_file, &name(), self.failed_write_cut());
                }
                break 'flush self.outcome(lsn, need, e);
            }
            if sync {
                let full_commit =
                    !CLOSE && need == Need::Synced && operation == Some(WALOperationType::Commit);
                if full_commit && lsn <= self.synced_lsn.load(Ordering::Acquire) {
                    break 'flush Ok(());
                }
                if let Err(e) = self.sync_with_file(&wal_file) {
                    // Written bytes stay in Normal mode: a sync is a commit's
                    // requirement only in Full mode, which goes to its floor
                    if wal_file.is_some() {
                        self.clean_failure(&wal_file, &name(), Cut::Keep);
                    }
                    break 'flush self.outcome(lsn, need, e);
                }
                if full_commit {
                    #[cfg(all(
                        not(target_arch = "wasm32"),
                        any(test, feature = "test-failpoints")
                    ))]
                    crate::storage::failpoints::persistence::full_wal_synced();
                    #[cfg(not(target_arch = "wasm32"))]
                    if self.full_commits.has_waiters() {
                        let drained = {
                            let mut buffer = self.buffer.lock();
                            self.drain_locked(&mut wal_file, &mut buffer)
                        };
                        if let Err(e) = drained {
                            self.clean_failure(&wal_file, &name(), self.failed_write_cut());
                            break 'flush self.outcome(lsn, need, e);
                        }
                    }
                    // Give the waiters a turn before draining another batch.
                    parking_lot::MutexGuard::unlock_fair(wal_file);
                    return Ok(());
                }
            }
            Ok(())
        };
        if CLOSE {
            *wal_file = None;
        }
        result
    }

    /// Writes `buffer` to the current file
    fn write_buffer(file: &mut File, buffer: &[u8]) -> Result<()> {
        #[cfg(any(test, feature = "test-failpoints"))]
        if crate::storage::failpoints::persistence::wal_write_fails() {
            return Err(Error::internal("failpoint: WAL write"));
        }
        #[cfg(any(test, feature = "test-failpoints"))]
        if crate::storage::failpoints::persistence::wal_write_is_partial() {
            let _ = file.write_all(&buffer[..buffer.len().saturating_sub(5)]);
            return Err(Error::internal("failpoint: partial WAL write"));
        }
        file.write_all(buffer)
            .map_err(|e| Error::internal(format!("failed to write to WAL: {}", e)))
    }

    /// Writes what the buffer holds under the held `wal_file` lock. A failed
    /// write leaves the position and the written LSN where it started; see
    /// `failed_write_cut`
    pub(super) fn drain_locked(
        &self,
        wal_file: &mut Option<File>,
        buffer: &mut Vec<u8>,
    ) -> Result<()> {
        let Some(file) = wal_file.as_mut() else {
            return Err(Error::WalFileClosed);
        };
        if buffer.is_empty() {
            return Ok(());
        }
        let last = self.buffered_lsn.load(Ordering::Acquire);
        if let Err(e) = Self::write_buffer(file, buffer) {
            buffer.clear();
            return Err(e);
        }
        self.current_file_position
            .fetch_add(buffer.len() as u64, Ordering::Relaxed);
        self.written_lsn.fetch_max(last, Ordering::AcqRel);
        // clear() keeps the allocation for the next flush
        buffer.clear();
        Ok(())
    }

    /// The cut after a failed write: back to where the write started, since
    /// every byte before it is a record already written
    pub(super) fn failed_write_cut(&self) -> Cut {
        Cut::Back {
            len: self.current_file_position.load(Ordering::Relaxed),
            lsn: self.written_lsn.load(Ordering::Acquire),
        }
    }

    fn met(&self, lsn: u64, need: Need) -> bool {
        let done = match need {
            Need::Written => &self.written_lsn,
            Need::Synced => &self.synced_lsn,
            Need::OwnSync => return false,
        };
        lsn <= done.load(Ordering::Acquire)
    }

    /// After a failure: success when the record at `lsn` meets `need`
    fn outcome(&self, lsn: u64, need: Need, error: Error) -> Result<()> {
        if self.met(lsn, need) {
            return Ok(());
        }
        Err(self.failure_error(error))
    }

    /// `error`, or an unknown outcome when a cut of the cleanup failed
    pub(super) fn failure_error(&self, error: Error) -> Error {
        match *self.failure_cleaned.lock() {
            Some(false) => unknown_outcome(&error),
            _ => error,
        }
    }

    /// Poisons the log and, once, under the held `wal_file` lock, removes
    /// what no caller may keep: a retired file still owed (waited for while
    /// its sync runs, cut to its durable length in Full mode), then the
    /// current file by `cut`, or to its synced floor in Full mode. The cuts
    /// never move the completion record forward
    pub(super) fn clean_failure(&self, wal_file: &Option<File>, name: &str, cut: Cut) {
        self.poisoned.store(true, Ordering::Release);
        let mut cleaned = self.failure_cleaned.lock();
        if cleaned.is_some() {
            return;
        }
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::persistence::wal_failure_cleanup_starting();
        let full = self.sync_mode == SyncMode::Full;
        let mut held = true;
        let owed = self.retired.lock().take();
        if let Some(Retired {
            file: Some(file),
            path,
            durable_len,
            ..
        }) = owed.filter(|_| full)
        {
            held &= shorten_wal_file(&file, &path, durable_len).is_ok();
        }
        let cut = if full {
            Cut::Back {
                len: self.synced_position.load(Ordering::Acquire),
                lsn: self.synced_lsn.load(Ordering::Acquire),
            }
        } else {
            cut
        };
        if let Cut::Back { len, lsn } = cut {
            if let Some(file) = wal_file.as_ref() {
                held &= shorten_wal_file(file, &self.path.join(name), len).is_ok();
            }
            self.current_file_position.store(len, Ordering::Release);
            self.written_lsn.fetch_min(lsn, Ordering::AcqRel);
        }
        held &= !self.retired_cut_failed.load(Ordering::Acquire);
        *cleaned = Some(held);
    }

    /// Write a commit marker for two-phase recovery
    pub fn write_commit_marker(&self, txn_id: i64) -> Result<u64> {
        let entry = WALEntry::commit_marker(txn_id);
        self.append_entry(entry)
    }

    /// Write an abort marker for two-phase recovery
    pub fn write_abort_marker(&self, txn_id: i64) -> Result<u64> {
        let entry = WALEntry::abort_marker(txn_id);
        self.append_entry(entry)
    }

    /// Fsync via an already-held `wal_file` guard.
    fn sync_with_file(&self, wal_file: &Option<File>) -> Result<()> {
        let Some(file) = wal_file.as_ref() else {
            return Err(Error::WalFileClosed);
        };

        #[cfg(any(test, feature = "test-failpoints"))]
        if crate::storage::failpoints::persistence::WAL_SYNC_FAIL
            .load(std::sync::atomic::Ordering::Acquire)
            || crate::storage::failpoints::persistence::wal_sync_fails_at(&self.path)
        {
            return Err(Error::internal("failpoint: WAL sync"));
        }

        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::persistence::retired_awaited();
        self.settle_retired()?;
        #[cfg(any(test, feature = "test-failpoints"))]
        let length = crate::storage::failpoints::persistence::length_to_sync(Some(file));
        file.sync_all()
            .map_err(|e| Error::internal(format!("failed to sync WAL: {}", e)))?;
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::persistence::file_synced(
            self.path.join(&*self.current_wal_file.lock()),
            length,
        );
        // Everything written so far is durable, the retired file settled
        // above included; callers hold the wal_file lock, so the position
        // and the written LSN are stable here
        self.synced_position.store(
            self.current_file_position.load(Ordering::Relaxed),
            Ordering::Release,
        );
        self.synced_lsn
            .fetch_max(self.written_lsn.load(Ordering::Acquire), Ordering::AcqRel);

        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as i64)
            .unwrap_or(0);
        self.last_sync_time.store(now, Ordering::Relaxed);

        Ok(())
    }

    /// Public sync method
    pub fn sync(&self) -> Result<()> {
        if !self.running.load(Ordering::Acquire) {
            return Err(Error::WalNotRunning);
        }

        // Everything appended so far, written and synced by this call
        self.flush_and_maybe_sync(
            self.current_lsn.load(Ordering::Acquire),
            Need::OwnSync,
            true,
            None,
        )
    }

    /// Makes durable every commit whose effect the caller has read from
    /// memory. Full mode synced each before it took effect; the others write
    /// and sync what was appended so far, unless a sync already covered it
    pub(crate) fn sync_seen_commits(&self) -> Result<()> {
        self.check_writable()?;
        let last = self.current_lsn.load(Ordering::Acquire);
        if self.sync_mode == SyncMode::Full || last <= self.synced_lsn.load(Ordering::Acquire) {
            return Ok(());
        }
        self.flush_and_maybe_sync(last, Need::Synced, true, None)
    }

    /// Flush buffer to disk without syncing
    pub fn flush(&self) -> Result<()> {
        if !self.running.load(Ordering::Acquire) {
            return Err(Error::WalNotRunning);
        }

        self.flush_and_maybe_sync(
            self.current_lsn.load(Ordering::Acquire),
            Need::Written,
            false,
            None,
        )
    }

    /// Check if we should sync based on operation type
    pub(super) fn should_sync(&self, op: WALOperationType) -> bool {
        match self.sync_mode {
            SyncMode::None => false,
            SyncMode::Normal => {
                // Always sync on DDL operations (schema changes must be durable)
                if op.is_ddl() {
                    return true;
                }
                // Time-based sync: fsync at most once per second.
                // Committed data survives in the OS buffer cache for most crashes
                // (power failure is the exception). Checkpoint (every 60s) moves
                // data to fsynced volume files for full durability.
                // Max data loss on power failure: ~1 second of commits.
                let now = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_nanos() as i64)
                    .unwrap_or(0);
                let last = self.last_sync_time.load(Ordering::Relaxed);
                now - last >= self.sync_interval
            }
            // Sync at transaction end and DDL. Per-entry fsync added no
            // durability (uncommitted entries are discarded at recovery)
            // and cost one fsync per row on multi-row transactions.
            SyncMode::Full => op.is_transaction_end() || op.is_ddl(),
        }
    }
}

pub(super) fn poisoned_error() -> Error {
    Error::internal("WAL is poisoned after a write failure; reopen the database")
}

/// A failure whose cleanup could not cut the log back: what was cut away
/// in memory may still replay
fn unknown_outcome(error: &Error) -> Error {
    Error::WalOutcomeUnknown {
        message: format!(
            "{}; the WAL could not be cut back, so the outcome is unknown until the database reopens",
            error
        ),
    }
}
