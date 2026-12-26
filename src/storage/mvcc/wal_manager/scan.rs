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

//! Reading a WAL file's records whole, and what one read through it finds

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

use super::record::{record_checksum_holds, MIN_ENTRY_SIZE, WAL_ENTRY_MAGIC};
use super::WalFlags;

/// Bytes a WAL reader asks its file for at a time
pub(super) const WAL_READ_CHUNK: usize = 1 << 20;

/// Bytes of record offsets and markers a replay keeps across the files it
/// reads; a file past them is read through again in each pass
pub(super) const WAL_INDEX_BYTES: usize = 64 << 20;

/// Where a WAL record read whole lies and what its header says; its body
/// is the reader's
pub(super) struct WalRecordHead {
    pub(super) flags: WalFlags,
    pub(super) lsn: u64,
    pub(super) previous_lsn: u64,
    start: u64,
    pub(super) end: u64,
}

/// The fixed fields of the header at a reader's position
struct RawHeader {
    magic: u32,
    header_size: usize,
    entry_size: usize,
    flags: WalFlags,
    lsn: u64,
    previous_lsn: u64,
}

/// Reads a WAL file's records in order, each whole with its checksum. A
/// record that does not read whole (a bad magic or size, cut short, a
/// checksum that fails) is passed over by resuming at the next magic after
/// its start, however far on, since its claimed size may reach into the
/// records after it. An I/O error other than the end of the file is an error
pub(super) struct WalRecords<'a> {
    file: &'a mut File,
    /// Bytes read from the file; `start..filled` are not consumed yet
    buf: Vec<u8>,
    start: usize,
    filled: usize,
    /// The file offset of `buf[0]`
    base: u64,
    /// Where the data portion and CRC of the record last read lie in `buf`
    body: std::ops::Range<usize>,
    /// Records passed over
    pub(super) damaged: u64,
}

impl<'a> WalRecords<'a> {
    pub(super) fn new(file: &'a mut File) -> io::Result<Self> {
        file.seek(SeekFrom::Start(0))?;
        Ok(Self {
            file,
            buf: Vec::new(),
            start: 0,
            filled: 0,
            base: 0,
            body: 0..0,
            damaged: 0,
        })
    }

    /// The data portion and CRC of the record last read
    pub(super) fn body(&self) -> &[u8] {
        &self.buf[self.body.clone()]
    }

    /// The header at `start`, its 32 bytes buffered
    fn header(&self) -> RawHeader {
        let header = &self.buf[self.start..self.start + 32];
        let word = |at: usize| {
            let mut bytes = [0u8; 8];
            bytes.copy_from_slice(&header[at..at + 8]);
            u64::from_le_bytes(bytes)
        };
        RawHeader {
            magic: u32::from_le_bytes([header[0], header[1], header[2], header[3]]),
            header_size: u16::from_le_bytes([header[6], header[7]]) as usize,
            entry_size: u32::from_le_bytes([header[24], header[25], header[26], header[27]])
                as usize,
            flags: WalFlags::from_byte(header[5]),
            lsn: word(8),
            previous_lsn: word(16),
        }
    }

    /// Whether `need` bytes past `start` are buffered, read on until they
    /// are or the file ends; the consumed bytes make room first
    fn fill(&mut self, need: usize) -> io::Result<bool> {
        if self.filled - self.start >= need {
            return Ok(true);
        }
        self.buf.copy_within(self.start..self.filled, 0);
        self.base += self.start as u64;
        self.filled -= self.start;
        self.start = 0;
        let len = need.max(WAL_READ_CHUNK);
        if self.buf.len() < len {
            self.buf.resize(len, 0);
        }
        while self.filled < need {
            match self.file.read(&mut self.buf[self.filled..]) {
                Ok(0) => return Ok(false),
                Ok(read) => self.filled += read,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(true)
    }

    /// Moves to the next record magic at or after `start`, however far on;
    /// false at the end of the file
    fn scan_to_magic(&mut self) -> io::Result<bool> {
        let magic = WAL_ENTRY_MAGIC.to_le_bytes();
        loop {
            #[cfg(any(test, feature = "test-failpoints"))]
            if crate::storage::failpoints::persistence::WAL_SCAN_READ_FAIL
                .load(std::sync::atomic::Ordering::Acquire)
            {
                return Err(io::Error::other("failpoint: WAL scan read"));
            }
            let unread = &self.buf[self.start..self.filled];
            if let Some(at) = unread.windows(4).position(|w| w == magic) {
                self.start += at;
                return Ok(true);
            }
            // The last three bytes may begin a magic the next read ends
            self.start = self.filled.saturating_sub(3).max(self.start);
            if !self.fill(self.filled - self.start + 1)? {
                return Ok(false);
            }
        }
    }

    pub(super) fn next(&mut self) -> io::Result<Option<WalRecordHead>> {
        loop {
            if !self.fill(32)? {
                return Ok(None);
            }
            let head = self.header();
            if head.magic == WAL_ENTRY_MAGIC
                && head.header_size >= 32
                && (MIN_ENTRY_SIZE..=64 * 1024 * 1024).contains(&head.entry_size)
            {
                let len = head.header_size + head.entry_size + 4;
                if self.fill(len)? {
                    let body = self.start + head.header_size..self.start + len;
                    if record_checksum_holds(&self.buf[body.clone()]) {
                        let start = self.base + self.start as u64;
                        self.body = body;
                        self.start += len;
                        return Ok(Some(WalRecordHead {
                            flags: head.flags,
                            lsn: head.lsn,
                            previous_lsn: head.previous_lsn,
                            start,
                            end: start + len as u64,
                        }));
                    }
                }
            }
            self.damaged += 1;
            self.start += 1;
            if !self.scan_to_magic()? {
                return Ok(None);
            }
        }
    }

    /// The record at `offset`, which an earlier read of the file found
    /// whole, so its checksum is not checked again. Offsets come in file order
    pub(super) fn record_at(&mut self, offset: u64) -> io::Result<WalRecordHead> {
        let position = self.base + self.start as u64;
        debug_assert!(offset >= position, "WAL record offsets in file order");
        let ahead = offset - position;
        if ahead <= (self.filled - self.start) as u64 {
            self.start += ahead as usize;
        } else {
            self.file.seek(SeekFrom::Start(offset))?;
            (self.base, self.start, self.filled) = (offset, 0, 0);
        }
        let gone = || {
            io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("the record at offset {} is gone", offset),
            )
        };
        if !self.fill(32)? {
            return Err(gone());
        }
        let head = self.header();
        let len = head.header_size + head.entry_size + 4;
        if !self.fill(len)? {
            return Err(gone());
        }
        self.body = self.start + head.header_size..self.start + len;
        self.start += len;
        Ok(WalRecordHead {
            flags: head.flags,
            lsn: head.lsn,
            previous_lsn: head.previous_lsn,
            start: offset,
            end: offset + len as u64,
        })
    }
}

/// A WAL file read through once, every record checked: what the torn tail
/// cut and both replay passes need of it
pub(super) struct ScannedWal {
    /// The LSN of the last record that read whole, and the offset past it:
    /// bytes after it are a write a crash cut
    pub(super) last_lsn: u64,
    pub(super) valid_end: u64,
    /// Records passed over
    pub(super) damaged: u64,
    /// The first run of bytes between whole records that held none, and
    /// how many such runs the file has
    pub(super) passed_over: Option<PassedOver>,
    pub(super) places: u64,
    /// Records whose header does not follow the record before them in the file
    pub(super) disordered: u64,
    /// The LSN and the previous LSN of the file's first record
    pub(super) first: Option<(u64, u64)>,
    /// None when keeping it would have passed the room the scan was given
    pub(super) index: Option<WalIndex>,
}

/// Bytes of a WAL file that hold no whole record, with the records around them
#[derive(Debug, PartialEq)]
pub(super) struct PassedOver {
    pub(super) offset: u64,
    pub(super) bytes: u64,
    /// The LSN of the whole record before them, None at the start of the file
    pub(super) after: Option<u64>,
    /// The LSN of the whole record that follows them
    pub(super) until: u64,
}

impl ScannedWal {
    /// What a replay that started after `from_lsn` says of the bytes of
    /// `path` it passed over
    pub(super) fn damage_warning(&self, path: &Path, from_lsn: u64) -> String {
        let Some(first) = &self.passed_over else {
            return format!(
                "Warning: WAL file {:?}: the bytes after offset {}, past the last whole \
                 record (LSN {}), hold no whole record. What they logged is lost. \
                 Recovery read on past them.",
                path, self.valid_end, self.last_lsn
            );
        };
        let place = match first.after {
            Some(after) => format!(
                "between the records at LSN {} and LSN {}",
                after, first.until
            ),
            None => format!("before the record at LSN {}", first.until),
        };
        let more = match self.places {
            0 | 1 => String::new(),
            places => format!(", as do bytes in {} more of its places", places - 1),
        };
        let effect = if self.places == 1 && first.until <= from_lsn {
            format!(
                "They lie before LSN {}, where the replay starts: nothing it needs is lost.",
                from_lsn
            )
        } else {
            "What they logged is lost: a transaction committed there may be missing or \
             applied in part."
                .to_string()
        };
        format!(
            "Warning: WAL file {:?}: {} bytes at offset {}, {}, hold no whole record{}. {} \
             Recovery read on past them.",
            path, first.bytes, first.offset, place, more, effect
        )
    }
}

/// Where a scanned file's records lie, and its commit and abort markers
#[derive(Default)]
pub(super) struct WalIndex {
    /// Offset and LSN of each record that read whole, in file order
    pub(super) records: Vec<(u64, u64)>,
    /// LSN, transaction id and whether it commits, of each commit or abort marker
    pub(super) markers: Vec<(u64, i64, bool)>,
}

impl WalIndex {
    /// The bytes its lists hold
    pub(super) fn bytes(&self) -> usize {
        self.records.capacity() * std::mem::size_of::<(u64, u64)>()
            + self.markers.capacity() * std::mem::size_of::<(u64, i64, bool)>()
    }

    /// Adds a record, and its marker when it is one, growing the lists only
    /// as far as `room` allows; false, the index unusable, when they do not fit
    fn push_within(
        &mut self,
        record: (u64, u64),
        marker: Option<(u64, i64, bool)>,
        room: usize,
    ) -> bool {
        let markers = self.markers.capacity() * std::mem::size_of::<(u64, i64, bool)>();
        if !push_within(&mut self.records, record, room.saturating_sub(markers)) {
            return false;
        }
        let records = self.records.capacity() * std::mem::size_of::<(u64, u64)>();
        marker.is_none_or(|marker| push_within(&mut self.markers, marker, room - records))
    }
}

/// Pushes `item` onto `list`, whose capacity may take at most `room` bytes:
/// a full list grows to twice its capacity or to what `room` holds, the
/// smaller; false, nothing pushed, when not even one more item fits
fn push_within<T>(list: &mut Vec<T>, item: T, room: usize) -> bool {
    if list.len() == list.capacity() {
        let fits = room / std::mem::size_of::<T>();
        let grown = (list.capacity() * 2).max(64).min(fits);
        if grown <= list.len() {
            return false;
        }
        list.reserve_exact(grown - list.len());
    }
    list.push(item);
    true
}

/// The transaction a commit or abort marker's body names, and whether the
/// marker commits it; None for any other record
pub(super) fn marker_of(flags: WalFlags, body: &[u8]) -> Option<(i64, bool)> {
    let commits = flags.contains(WalFlags::COMMIT_MARKER);
    if !(commits || flags.contains(WalFlags::ABORT_MARKER)) || body.len() < 12 {
        return None;
    }
    let mut txn_id = [0u8; 8];
    txn_id.copy_from_slice(&body[..8]);
    Some((i64::from_le_bytes(txn_id), commits))
}

/// Reads `file` through, keeping its index while it fits in `room`, which
/// it then takes from, and handing each marker's LSN and outcome to `marker`
pub(super) fn scan_wal(
    file: &mut File,
    room: &mut usize,
    mut marker: impl FnMut(u64, (i64, bool)),
) -> io::Result<ScannedWal> {
    let mut records = WalRecords::new(file)?;
    let mut index = Some(WalIndex::default());
    let (mut last_lsn, mut valid_end) = (0, 0);
    let (mut disordered, mut first, mut before) = (0, None, None);
    let (mut passed_over, mut places) = (None, 0);
    while let Some(record) = records.next()? {
        if !follows(record.lsn, record.previous_lsn, before) {
            disordered += 1;
        }
        if record.start > valid_end {
            places += 1;
            passed_over.get_or_insert(PassedOver {
                offset: valid_end,
                bytes: record.start - valid_end,
                after: before,
                until: record.lsn,
            });
        }
        first.get_or_insert((record.lsn, record.previous_lsn));
        before = Some(record.lsn);
        last_lsn = last_lsn.max(record.lsn);
        valid_end = record.end;
        let outcome = marker_of(record.flags, records.body());
        if let Some(outcome) = outcome {
            marker(record.lsn, outcome);
        }
        if let Some(kept) = &mut index {
            let marker = outcome.map(|(txn_id, commits)| (record.lsn, txn_id, commits));
            if !kept.push_within((record.start, record.lsn), marker, *room) {
                index = None;
            }
        }
    }
    if let Some(kept) = &index {
        *room -= kept.bytes();
    }
    Ok(ScannedWal {
        last_lsn,
        valid_end,
        damaged: records.damaged,
        passed_over,
        places,
        disordered,
        first,
        index,
    })
}

/// Whether a record's header agrees with the record before it: its LSN is
/// past that one's and past its own previous LSN, which is that one's or 0
pub(super) fn follows(lsn: u64, previous_lsn: u64, before: Option<u64>) -> bool {
    previous_lsn < lsn
        && before.is_none_or(|before| lsn > before && (previous_lsn == 0 || previous_lsn == before))
}
