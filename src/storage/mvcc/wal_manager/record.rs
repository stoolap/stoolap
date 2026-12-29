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

//! The WAL record: its format, flags, operation types, encoding and decoding

use std::cell::RefCell;

use crate::common::time_compat::{SystemTime, UNIX_EPOCH};
use crate::core::{Error, Result};
use crate::storage::lz4::{append_compressed, decompress_size_prepended, trim_scratch, Compressor};
use crate::storage::mvcc::persistence::serialize_row_version_into;
use crate::storage::mvcc::version_store::RowVersion;

/// Magic bytes for WAL entry marker ("WALE" in ASCII)
/// Used to detect entry boundaries and partial writes
pub(super) const WAL_ENTRY_MAGIC: u32 = 0x454C4157;

/// The smallest data portion a record has, its CRC not counted: txnID(8) +
/// tableNameLen(2) + rowID(8) + op(1) + ts(8) + dataLen(4), as an abort marker
pub(super) const MIN_ENTRY_SIZE: usize = 31;

/// Special transaction ID for marker entries (used after WAL truncation)
pub const MARKER_TXN_ID: i64 = -1000;

// ============================================================================
// WAL Entry Header Format V2 (32 bytes)
// ============================================================================
// Provides extensible header with version field and reserved space for future growth.
//
// Layout:
// ┌─────────────────────────────────────────────────────────────────┐
// │ Magic          (4 bytes)  0x454C4157 "WALE"                     │
// │ Version        (1 byte)   Format version (currently 2)          │
// │ Flags          (1 byte)   Bit flags for entry properties        │
// │ Header Size    (2 bytes)  Total header size (allows growth)     │
// │ LSN            (8 bytes)  Log sequence number                   │
// │ Previous LSN   (8 bytes)  LSN of previous entry (chain link)    │
// │ Entry Size     (4 bytes)  Size of data payload                  │
// │ Reserved       (4 bytes)  Reserved for future use               │
// └─────────────────────────────────────────────────────────────────┘

/// Current WAL entry format version
pub(super) const WAL_FORMAT_VERSION: u8 = 2;

/// WAL entry header size in bytes
pub(super) const WAL_HEADER_SIZE: u16 = 32;

/// Minimum data size to attempt compression (bytes)
/// Data smaller than this is unlikely to benefit from LZ4 compression
const COMPRESSION_THRESHOLD: usize = 64;

thread_local! {
    /// What one thread reuses to encode its records
    static ENCODER: RefCell<RecordEncoder> = RefCell::new(RecordEncoder::new());
}

/// WAL entry flags (stored in 1 byte)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WalFlags(u8);

impl WalFlags {
    /// No flags set
    pub const NONE: WalFlags = WalFlags(0);
    /// Data is compressed (reserved for future use)
    pub const COMPRESSED: WalFlags = WalFlags(1 << 0);
    /// This is a commit record marker
    pub const COMMIT_MARKER: WalFlags = WalFlags(1 << 1);
    /// This is an abort record marker
    pub const ABORT_MARKER: WalFlags = WalFlags(1 << 2);
    /// This is a checkpoint record
    #[cfg(test)]
    pub const CHECKPOINT_MARKER: WalFlags = WalFlags(1 << 3);
    /// Written by a build whose TIMESTAMP holds no leap second. A record
    /// without it is replayed as its build read a text with second 60
    pub const NO_LEAP_SECOND: WalFlags = WalFlags(1 << 4);

    /// Create flags from raw byte
    pub fn from_byte(byte: u8) -> Self {
        WalFlags(byte)
    }

    /// Get raw byte value
    pub fn as_byte(&self) -> u8 {
        self.0
    }

    /// Check if a specific flag is set
    pub fn contains(&self, other: WalFlags) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Set a flag
    pub fn set(&mut self, flag: WalFlags) {
        self.0 |= flag.0;
    }

    /// Clear a flag
    pub fn clear(&mut self, flag: WalFlags) {
        self.0 &= !flag.0;
    }

    /// Combine two flags
    #[cfg(test)]
    pub fn union(self, other: WalFlags) -> WalFlags {
        WalFlags(self.0 | other.0)
    }
}

/// WAL operation type
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum WALOperationType {
    Insert = 1,
    Update = 2,
    Delete = 3,
    Commit = 4,
    Rollback = 5,
    CreateTable = 6,
    DropTable = 7,
    AlterTable = 8,
    CreateIndex = 9,
    DropIndex = 10,
    CreateView = 11,
    DropView = 12,
    TruncateTable = 13,
}

impl WALOperationType {
    /// Convert from u8
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            1 => Some(WALOperationType::Insert),
            2 => Some(WALOperationType::Update),
            3 => Some(WALOperationType::Delete),
            4 => Some(WALOperationType::Commit),
            5 => Some(WALOperationType::Rollback),
            6 => Some(WALOperationType::CreateTable),
            7 => Some(WALOperationType::DropTable),
            8 => Some(WALOperationType::AlterTable),
            9 => Some(WALOperationType::CreateIndex),
            10 => Some(WALOperationType::DropIndex),
            11 => Some(WALOperationType::CreateView),
            12 => Some(WALOperationType::DropView),
            13 => Some(WALOperationType::TruncateTable),
            _ => None,
        }
    }

    /// Check if this is a DDL operation
    pub fn is_ddl(&self) -> bool {
        matches!(
            self,
            WALOperationType::CreateTable
                | WALOperationType::DropTable
                | WALOperationType::AlterTable
                | WALOperationType::CreateIndex
                | WALOperationType::DropIndex
                | WALOperationType::CreateView
                | WALOperationType::DropView
                | WALOperationType::TruncateTable
        )
    }

    /// Check if this is a commit or rollback
    pub fn is_transaction_end(&self) -> bool {
        matches!(self, WALOperationType::Commit | WALOperationType::Rollback)
    }
}

/// Nanoseconds since the epoch, a record's timestamp
fn now_nanos() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as i64)
        .unwrap_or(0)
}

/// What a record holds beside its data, its table named by the caller
pub(super) struct RecordHead<'a> {
    lsn: u64,
    previous_lsn: u64,
    flags: WalFlags,
    pub(super) txn_id: i64,
    table_name: &'a str,
    row_id: i64,
    pub(super) operation: WALOperationType,
    timestamp: i64,
}

/// A record's data: its bytes, or the row they are serialized from
#[derive(Clone, Copy)]
pub(super) enum RecordData<'a> {
    Bytes(&'a [u8]),
    Row(&'a RowVersion),
}

impl<'a> RecordHead<'a> {
    /// The head of a row's record, made now
    pub(super) fn row(
        txn_id: i64,
        table_name: &'a str,
        row_id: i64,
        operation: WALOperationType,
    ) -> Self {
        Self {
            lsn: 0,
            previous_lsn: 0,
            flags: WalFlags::NO_LEAP_SECOND,
            txn_id,
            table_name,
            row_id,
            operation,
            timestamp: now_nanos(),
        }
    }

    /// Encodes the record in the thread's buffers and hands its bytes to
    /// `take`, called once. The buffers are borrowed until it returns:
    /// `take` encodes no record, nor runs what may
    pub(super) fn encode<T>(
        &self,
        data: RecordData<'_>,
        mut take: impl FnMut(&mut [u8]) -> T,
    ) -> T {
        match ENCODER.try_with(|encoder| encoder.borrow_mut().encode(self, data, &mut take)) {
            Ok(taken) => taken,
            // The thread is ending and its buffers are gone: a transaction
            // it kept writes its abort marker now
            Err(_) => RecordEncoder::new().encode(self, data, &mut take),
        }
    }

    /// Writes the record up to its data; returns where the data starts.
    /// `finish` fills in what depends on the data
    fn start(&self, buf: &mut Vec<u8>) -> usize {
        // ========== HEADER (32 bytes) ==========
        // Magic marker (4 bytes)
        buf.extend_from_slice(&WAL_ENTRY_MAGIC.to_le_bytes());

        // Version (1 byte)
        buf.push(WAL_FORMAT_VERSION);

        // Flags (1 byte), see `finish`
        buf.push(0);

        // Header Size (2 bytes)
        buf.extend_from_slice(&WAL_HEADER_SIZE.to_le_bytes());

        // LSN (8 bytes)
        buf.extend_from_slice(&self.lsn.to_le_bytes());

        // Previous LSN (8 bytes)
        buf.extend_from_slice(&self.previous_lsn.to_le_bytes());

        // Entry Size (4 bytes), see `finish`, and Reserved (4 bytes)
        buf.extend_from_slice(&[0u8; 8]);

        // ========== DATA PORTION ==========
        // TxnID (8 bytes)
        buf.extend_from_slice(&self.txn_id.to_le_bytes());

        // Table name length (2 bytes) + table name
        buf.extend_from_slice(&(self.table_name.len() as u16).to_le_bytes());
        buf.extend_from_slice(self.table_name.as_bytes());

        // RowID (8 bytes)
        buf.extend_from_slice(&self.row_id.to_le_bytes());

        // Operation (1 byte)
        buf.push(self.operation as u8);

        // Timestamp (8 bytes)
        buf.extend_from_slice(&self.timestamp.to_le_bytes());

        // Data length (4 bytes), see `finish`
        buf.extend_from_slice(&[0u8; 4]);
        buf.len()
    }

    /// Completes the record whose data, compressed or not, lies in `buf`
    /// from `data_start` on: its flags, its sizes and its CRC
    fn finish(&self, buf: &mut Vec<u8>, data_start: usize, compressed: bool) {
        // COMPRESSED exactly when the data is compressed, so a decoded entry
        // written back raw does not keep the flag it was read with
        let mut flags = self.flags;
        if compressed {
            flags.set(WalFlags::COMPRESSED);
        } else {
            flags.clear(WalFlags::COMPRESSED);
        }
        buf[5] = flags.as_byte();

        // Size of the data portion only
        let entry_size = (buf.len() - WAL_HEADER_SIZE as usize) as u32;
        buf[24..28].copy_from_slice(&entry_size.to_le_bytes());

        // When compressed, the data starts with its decoded size
        let data_len = (buf.len() - data_start) as u32;
        buf[data_start - 4..data_start].copy_from_slice(&data_len.to_le_bytes());

        // ========== CRC32 (4 bytes) ==========
        // Calculate CRC over data portion only (starting after 32-byte header)
        // This allows decode() to verify integrity without needing the header bytes
        let crc = crc32fast::hash(&buf[WAL_HEADER_SIZE as usize..]);
        buf.extend_from_slice(&crc.to_le_bytes());
    }
}

/// The LZ4 compressor and the buffers a thread's records are encoded in,
/// kept from record to record; see `trim_scratch`
struct RecordEncoder {
    /// Made for the first data it compresses: a thread of short records and
    /// markers needs no table
    compressor: Option<Compressor>,
    /// A row's serialized bytes
    payload: Vec<u8>,
    /// The whole record
    frame: Vec<u8>,
}

impl RecordEncoder {
    fn new() -> Self {
        Self {
            compressor: None,
            payload: Vec::new(),
            frame: Vec::new(),
        }
    }

    fn encode<T>(
        &mut self,
        head: &RecordHead<'_>,
        data: RecordData<'_>,
        take: &mut impl FnMut(&mut [u8]) -> T,
    ) -> T {
        let Self {
            compressor,
            payload,
            frame,
        } = self;
        let data = match data {
            RecordData::Bytes(bytes) => bytes,
            RecordData::Row(version) => {
                payload.clear();
                serialize_row_version_into(payload, version);
                payload.as_slice()
            }
        };
        frame.clear();
        let data_start = head.start(frame);
        let compressed = data.len() >= COMPRESSION_THRESHOLD
            && append_compressed(compressor.get_or_insert_with(Compressor::new), data, frame)
            && frame.len() - data_start < data.len();
        if !compressed {
            frame.truncate(data_start);
            frame.extend_from_slice(data);
        }
        head.finish(frame, data_start, compressed);
        let taken = take(frame);
        trim_scratch(payload);
        trim_scratch(frame);
        taken
    }
}

/// WAL entry representing a single operation
#[derive(Debug, Clone)]
pub struct WALEntry {
    /// Log Sequence Number
    pub lsn: u64,
    /// Previous Log Sequence Number (for backward chaining)
    pub previous_lsn: u64,
    /// Entry flags
    pub flags: WalFlags,
    /// Transaction ID
    pub txn_id: i64,
    /// Table name (empty for commits/rollbacks)
    pub table_name: String,
    /// Row ID (0 for commits/rollbacks)
    pub row_id: i64,
    /// Operation type
    pub operation: WALOperationType,
    /// Serialized row data (empty for commits/rollbacks)
    pub data: Vec<u8>,
    /// Operation timestamp (nanoseconds since epoch)
    pub timestamp: i64,
}

impl WALEntry {
    /// Create a new WAL entry
    pub fn new(
        txn_id: i64,
        table_name: String,
        row_id: i64,
        operation: WALOperationType,
        data: Vec<u8>,
    ) -> Self {
        Self {
            lsn: 0,          // Will be assigned by WALManager
            previous_lsn: 0, // Will be assigned by WALManager
            // A record made now is made under this build's reading; one
            // read from a log keeps the flags it was written with
            flags: WalFlags::NO_LEAP_SECOND,
            txn_id,
            table_name,
            row_id,
            operation,
            data,
            timestamp: now_nanos(),
        }
    }

    /// Create a new WAL entry with flags
    pub fn with_flags(
        txn_id: i64,
        table_name: String,
        row_id: i64,
        operation: WALOperationType,
        data: Vec<u8>,
        flags: WalFlags,
    ) -> Self {
        let mut entry = Self::new(txn_id, table_name, row_id, operation, data);
        entry.flags.set(flags);
        entry
    }

    /// Create a commit entry (with COMMIT_MARKER flag for two-phase recovery)
    pub fn commit(txn_id: i64) -> Self {
        // Always set COMMIT_MARKER flag so two-phase recovery can identify commits
        Self::with_flags(
            txn_id,
            String::new(),
            0,
            WALOperationType::Commit,
            Vec::new(),
            WalFlags::COMMIT_MARKER,
        )
    }

    /// Create a commit marker entry (explicit commit record for two-phase recovery)
    /// Note: This is now equivalent to commit() - kept for API compatibility
    pub fn commit_marker(txn_id: i64) -> Self {
        Self::commit(txn_id)
    }

    /// Create a rollback entry (with ABORT_MARKER flag for two-phase recovery)
    pub fn rollback(txn_id: i64) -> Self {
        // Always set ABORT_MARKER flag so two-phase recovery can identify aborts
        Self::with_flags(
            txn_id,
            String::new(),
            0,
            WALOperationType::Rollback,
            Vec::new(),
            WalFlags::ABORT_MARKER,
        )
    }

    /// Create an abort marker entry (explicit abort record for two-phase recovery)
    /// Note: This is now equivalent to rollback() - kept for API compatibility
    pub fn abort_marker(txn_id: i64) -> Self {
        Self::rollback(txn_id)
    }

    /// Check if this entry is a commit marker
    pub fn is_commit_marker(&self) -> bool {
        self.flags.contains(WalFlags::COMMIT_MARKER) || self.operation == WALOperationType::Commit
    }

    /// Check if this entry is an abort marker
    pub fn is_abort_marker(&self) -> bool {
        self.flags.contains(WalFlags::ABORT_MARKER) || self.operation == WALOperationType::Rollback
    }

    /// Encode entry to binary format with integrity protection
    ///
    /// Format V2 (32-byte header with extensibility):
    /// ┌─────────────────────────────────────────────────────────────────┐
    /// │ HEADER (32 bytes)                                               │
    /// ├─────────────────────────────────────────────────────────────────┤
    /// │ Magic          (4 bytes)  0x454C4157 "WALE"                     │
    /// │ Version        (1 byte)   Format version (currently 2)          │
    /// │ Flags          (1 byte)   Entry flags                           │
    /// │ Header Size    (2 bytes)  Total header size (32)                │
    /// │ LSN            (8 bytes)  Log sequence number                   │
    /// │ Previous LSN   (8 bytes)  Previous entry LSN (chain link)       │
    /// │ Entry Size     (4 bytes)  Size of data payload                  │
    /// │ Reserved       (4 bytes)  Reserved for future use               │
    /// ├─────────────────────────────────────────────────────────────────┤
    /// │ DATA PORTION (variable):                                        │
    /// │   - TxnID (8 bytes)                                             │
    /// │   - TableNameLen (2 bytes) + TableName                          │
    /// │   - RowID (8 bytes)                                             │
    /// │   - Operation (1 byte)                                          │
    /// │   - Timestamp (8 bytes)                                         │
    /// │   - DataLen (4 bytes) + Data                                    │
    /// ├─────────────────────────────────────────────────────────────────┤
    /// │ CRC32 (4 bytes): checksum of header + data                      │
    /// └─────────────────────────────────────────────────────────────────┘
    pub fn encode(&self) -> Vec<u8> {
        self.head()
            .encode(RecordData::Bytes(&self.data), |encoded| encoded.to_vec())
    }

    /// The entry's fields beside its data
    pub(super) fn head(&self) -> RecordHead<'_> {
        RecordHead {
            lsn: self.lsn,
            previous_lsn: self.previous_lsn,
            flags: self.flags,
            txn_id: self.txn_id,
            table_name: &self.table_name,
            row_id: self.row_id,
            operation: self.operation,
            timestamp: self.timestamp,
        }
    }

    /// The entry's bytes with `payload` as its data, compressed or not
    #[cfg(test)]
    pub(super) fn encode_payload(&self, payload: &[u8], compressed: bool) -> Vec<u8> {
        let (head, mut buf) = (self.head(), Vec::new());
        let data_start = head.start(&mut buf);
        buf.extend_from_slice(payload);
        head.finish(&mut buf, data_start, compressed);
        buf
    }

    /// Stamp the LSNs into an encoded record's header, after they are
    /// taken under the buffer lock. The CRC covers the data only.
    pub fn stamp_lsns(encoded: &mut [u8], lsn: u64, previous_lsn: u64) {
        encoded[8..16].copy_from_slice(&lsn.to_le_bytes());
        encoded[16..24].copy_from_slice(&previous_lsn.to_le_bytes());
    }

    /// Decode entry from data portion (after header has been parsed)
    ///
    /// Parameters:
    /// - lsn, previous_lsn, flags: extracted from header by caller
    /// - data: data portion + CRC (4 bytes)
    pub fn decode(lsn: u64, previous_lsn: u64, flags: WalFlags, data: &[u8]) -> Result<Self> {
        if data.len() < MIN_ENTRY_SIZE + 4 {
            return Err(Error::internal(format!(
                "data too short for WAL entry: {} bytes",
                data.len()
            )));
        }

        // Verify CRC32 (last 4 bytes)
        let crc_offset = data.len() - 4;
        let stored_crc = u32::from_le_bytes(data[crc_offset..].try_into().unwrap());
        let computed_crc = crc32fast::hash(&data[..crc_offset]);

        if stored_crc != computed_crc {
            return Err(Error::internal(format!(
                "WAL entry checksum mismatch at LSN {}: stored={:#x}, computed={:#x}",
                lsn, stored_crc, computed_crc
            )));
        }

        // Data portion (excluding CRC)
        let data = &data[..crc_offset];
        let mut pos = 0;

        // TxnID (8 bytes)
        if pos + 8 > data.len() {
            return Err(Error::internal("unexpected end of data reading txn_id"));
        }
        let txn_id = i64::from_le_bytes(data[pos..pos + 8].try_into().unwrap());
        pos += 8;

        // Table name length (2 bytes)
        if pos + 2 > data.len() {
            return Err(Error::internal(
                "unexpected end of data reading table name length",
            ));
        }
        let table_name_len = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
        pos += 2;

        // Table name
        if pos + table_name_len > data.len() {
            return Err(Error::internal("unexpected end of data reading table name"));
        }
        let table_name = String::from_utf8(data[pos..pos + table_name_len].to_vec())
            .map_err(|e| Error::internal(format!("invalid table name: {}", e)))?;
        pos += table_name_len;

        // RowID (8 bytes)
        if pos + 8 > data.len() {
            return Err(Error::internal("unexpected end of data reading row_id"));
        }
        let row_id = i64::from_le_bytes(data[pos..pos + 8].try_into().unwrap());
        pos += 8;

        // Operation (1 byte)
        if pos + 1 > data.len() {
            return Err(Error::internal("unexpected end of data reading operation"));
        }
        let operation = WALOperationType::from_u8(data[pos])
            .ok_or_else(|| Error::internal(format!("invalid operation type: {}", data[pos])))?;
        pos += 1;

        // Timestamp (8 bytes)
        if pos + 8 > data.len() {
            return Err(Error::internal("unexpected end of data reading timestamp"));
        }
        let timestamp = i64::from_le_bytes(data[pos..pos + 8].try_into().unwrap());
        pos += 8;

        // Data length (4 bytes)
        if pos + 4 > data.len() {
            return Err(Error::internal(
                "unexpected end of data reading data length",
            ));
        }
        let data_len = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;

        // Data
        if pos + data_len > data.len() {
            return Err(Error::internal("unexpected end of data reading data"));
        }
        let raw_data = &data[pos..pos + data_len];

        // Decompress if COMPRESSED flag is set
        let entry_data = if flags.contains(WalFlags::COMPRESSED) {
            decompress_size_prepended(raw_data).map_err(|e| {
                Error::internal(format!("failed to decompress WAL entry data: {}", e))
            })?
        } else {
            raw_data.to_vec()
        };

        Ok(WALEntry {
            lsn,
            previous_lsn,
            flags,
            txn_id,
            table_name,
            row_id,
            operation,
            data: entry_data,
            timestamp,
        })
    }

    /// Check if this is a marker entry (used after WAL truncation)
    pub fn is_marker_entry(&self) -> bool {
        self.txn_id == MARKER_TXN_ID
    }
}

/// Find the last LSN in a WAL file (32-byte header format)
/// Whether a record's data portion, read with its trailing CRC, matches it
pub(super) fn record_checksum_holds(data: &[u8]) -> bool {
    let Some(crc_offset) = data.len().checked_sub(4) else {
        return false;
    };
    let mut stored = [0u8; 4];
    stored.copy_from_slice(&data[crc_offset..]);
    u32::from_le_bytes(stored) == crc32fast::hash(&data[..crc_offset])
}
