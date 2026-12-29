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

use std::io::{Read, Write};
use std::path::Path;
use std::sync::Arc;

use super::directory::{entry_components, BytePages, ColumnDirectory, Directory};
use super::pages::{
    byte_key, parse_byte_keys, verified_entries, Held, PageContent, PageKind, Reservation,
    INDEX_DIRECTORIES, INDEX_PAGES,
};
use super::side_index::{float_of_key, Capability, Domain, KeyKind, Outcome, SideTarget};
use super::writer::VolumeFile;
use super::{
    invalid, is_refused, refused, BYTE_KEYS_PER_PAGE, FOOTER_LEN, HEADER_LEN, HEAVY_SLOTS,
    KEYS_PER_PAGE, KEY_ENTRY, MAGIC, PAGE_BYTES, POSITIONS_PER_PAGE, POS_ENTRY, SCAN_SHARE,
    VERSION, VERSION_WITHOUT_HEAVY_KEYS, VERSION_WITH_HEAVY_KEYS,
};

// =============================================================================
// The open file: directory resident, pages on demand
// =============================================================================

/// A side file opened at one generation: its directory, resident and
/// charged to the directories ledger for the file's life, and the handle
/// its pages are read through. No descriptor is held between reads; every
/// page read checks the header's generation against the one the directory
/// was read at.
pub struct IndexFile {
    file: Arc<VolumeFile>,
    pub(super) file_id: u64,
    pub(super) directory: Directory,
    _charges: Vec<Held>,
}

impl IndexFile {
    /// Opens `path` through the process's handle of it. `file_id`
    /// distinguishes files in the page cache; the segment id is the
    /// natural choice.
    pub fn open(path: &Path, file_id: u64) -> std::io::Result<Self> {
        Self::open_through(&VolumeFile::shared(path), file_id)
    }

    /// Opens the file through its handle, whose open holds the path lock
    /// so a rename cannot land between the two, and reads the header,
    /// footer and directory, checking their consistency. The file keeps
    /// the handle: a page read opens through it, and the file on disk
    /// goes with the last holder once retired.
    pub fn open_through(handle: &Arc<VolumeFile>, file_id: u64) -> std::io::Result<Self> {
        let mut file = handle.open()?;
        let file_len = file.metadata()?.len();
        if file_len < HEADER_LEN + FOOTER_LEN {
            return Err(invalid("file shorter than header and footer"));
        }
        let mut header = [0u8; HEADER_LEN as usize];
        file.read_exact(&mut header)?;
        if header[..4] != MAGIC {
            return Err(invalid("bad magic"));
        }
        let version = u32::from_le_bytes(header[4..8].try_into().expect("4 bytes"));
        if !matches!(
            version,
            VERSION | VERSION_WITH_HEAVY_KEYS | VERSION_WITHOUT_HEAVY_KEYS
        ) {
            return Err(invalid("version unsupported"));
        }
        let generation = u64::from_le_bytes(header[8..16].try_into().expect("8 bytes"));
        let mut footer = [0u8; FOOTER_LEN as usize];
        read_exact_at(&file, &mut footer, file_len - FOOTER_LEN)?;
        if footer[16..] != MAGIC {
            return Err(invalid("bad footer magic"));
        }
        let dir_offset = u64::from_le_bytes(footer[..8].try_into().expect("8 bytes"));
        let dir_len = u32::from_le_bytes(footer[8..12].try_into().expect("4 bytes")) as u64;
        let dir_crc = u32::from_le_bytes(footer[12..16].try_into().expect("4 bytes"));
        if dir_offset < HEADER_LEN || dir_offset + dir_len != file_len - FOOTER_LEN {
            return Err(invalid("directory location out of bounds"));
        }
        // The raw directory is charged while it is read and parsed
        let raw_charge = INDEX_DIRECTORIES.charge(dir_len as usize);
        let mut dir = vec![0u8; dir_len as usize];
        read_exact_at(&file, &mut dir, dir_offset)?;
        if crc32fast::hash(&dir) != dir_crc {
            return Err(invalid("directory checksum mismatch"));
        }
        let (directory, charges) = Directory::decode(version, generation, &dir, dir_offset)?;
        drop(dir);
        drop(raw_charge);
        Ok(Self {
            file: Arc::clone(handle),
            file_id,
            directory,
            _charges: charges,
        })
    }

    pub fn directory(&self) -> &Directory {
        &self.directory
    }

    pub fn generation(&self) -> u64 {
        self.directory.generation
    }

    /// The format the file was written in: the current version, or one
    /// of the earlier ones still read
    pub fn version(&self) -> u32 {
        self.directory.version
    }

    /// The handle the pages are read through
    pub fn handle(&self) -> &Arc<VolumeFile> {
        &self.file
    }

    /// Whether the file holds a built entry for the index definition with
    /// `identity`, over the physical columns `physical` in key order, whose
    /// keys provide `capability`
    pub fn covers(&self, identity: u64, physical: &[usize], capability: Capability) -> bool {
        self.directory.entry(identity).is_some_and(|c| {
            c.outcome == Outcome::Built
                && entry_components(c)
                    .map(|(column, _)| column as usize)
                    .eq(physical.iter().copied())
                && c.kind.provides(capability)
        })
    }

    /// Whether the file records `target`'s entry, built or unsupported, of
    /// its kind over its columns and domains; an entry of a version 4 or 5
    /// file records no domain and is taken at the volume's
    pub fn records(&self, target: &SideTarget) -> bool {
        self.directory.entry(target.identity).is_some_and(|c| {
            c.kind == target.kind
                && entry_components(c).eq(target.components.iter().map(|&(column, domain)| {
                    let recorded = if c.domain.is_none() { 0 } else { domain.code() };
                    (column as u32, recorded)
                }))
        })
    }

    /// The file through its kept descriptor, checked to still be the
    /// generation the directory was read from. A descriptor kept from a
    /// file since written over at the path goes, and the path is opened again
    fn open_checked(&self) -> std::io::Result<Arc<std::fs::File>> {
        for reopened in [false, true] {
            let file = self.file.block_reader()?;
            let mut header = [0u8; HEADER_LEN as usize];
            read_exact_at(&file, &mut header, 0)?;
            if header[..4] != MAGIC {
                return Err(invalid("bad magic"));
            }
            let generation = u64::from_le_bytes(header[8..16].try_into().expect("8 bytes"));
            if generation == self.directory.generation {
                return Ok(file);
            }
            if !reopened {
                self.file.drop_reader();
            }
        }
        Err(invalid("generation changed"))
    }

    /// Reads one page's raw bytes into `buf`, whose capacity the caller
    /// reserved
    fn read_page_into(&self, offset: u64, len: u32, buf: &mut Vec<u8>) -> std::io::Result<()> {
        let file = self.open_checked()?;
        buf.clear();
        buf.resize(len as usize, 0);
        read_exact_at(&file, buf, offset)
    }

    /// Copies the pages of the entry for `target` to `out` at `offset`, one
    /// at a time through `buf` with its checksum checked, and returns the
    /// entry with its pages where they now lie, and the offset after. A
    /// version 4 or 5 entry takes the target's components, and a version 4
    /// entry its heavy keys from the key pages it copies
    pub(super) fn copy_entry<W: Write>(
        &self,
        target: &SideTarget,
        out: &mut W,
        offset: u64,
        buf: &mut Vec<u8>,
    ) -> std::io::Result<(ColumnDirectory, u64)> {
        let source = self
            .directory
            .entry(target.identity)
            .ok_or_else(|| invalid("index has no entry"))?;
        let mut heavy = (source.heavy_keys.is_none() && source.kind == KeyKind::OrderedI64)
            .then(|| Vec::with_capacity(HEAVY_SLOTS));
        // Each kind's pages lie in ascending order: walked as one sequence
        let span = |n: [usize; 3]| {
            [
                source.key_pages.get(n[0]).map(|p| (p.offset, p.len)),
                source.bytes.pages.get(n[1]).map(|p| (p.offset, p.len)),
                source.pos_pages.get(n[2]).map(|p| (p.offset, p.len)),
            ]
        };
        let mut at = [0usize; 3];
        let mut file = None;
        let (mut first, mut next) = (None, 0);
        while let Some((kind, (start, len))) = span(at)
            .into_iter()
            .enumerate()
            .filter_map(|(kind, s)| Some((kind, s?)))
            .min_by_key(|&(_, (start, _))| start)
        {
            if first.is_some_and(|_| start != next) || len as usize > PAGE_BYTES {
                return Err(invalid("an entry's pages do not follow one another"));
            }
            let file = match &file {
                Some(file) => file,
                None => file.insert(self.open_checked()?),
            };
            buf.clear();
            buf.resize(len as usize, 0);
            read_exact_at(file, buf, start)?;
            let (n, entries) = verified_entries(buf)?;
            if let (0, Some(heavy)) = (kind, heavy.as_mut()) {
                if entries.len() != n * KEY_ENTRY {
                    return Err(invalid("key page length does not match its count"));
                }
                let mut before = source.key_pages[at[0]].pos_start;
                for entry in entries.as_chunks::<KEY_ENTRY>().0 {
                    let (mut key, mut end) = ([0u8; 8], [0u8; 4]);
                    key.copy_from_slice(&entry[..8]);
                    end.copy_from_slice(&entry[8..]);
                    let end = u32::from_le_bytes(end) as u64;
                    let count = end.saturating_sub(before);
                    before = end;
                    if count * SCAN_SHARE > source.n_positions {
                        if heavy.len() == HEAVY_SLOTS {
                            return Err(invalid("more heavy keys than a share allows"));
                        }
                        heavy.push((i64::from_le_bytes(key), count));
                    }
                }
            }
            out.write_all(buf)?;
            first.get_or_insert(start);
            next = start + len as u64;
            at[kind] += 1;
        }
        let mut entry = source.clone();
        if heavy.is_some() {
            entry.heavy_keys = heavy;
        }
        if entry.components.is_empty() {
            let components = target.components.iter();
            entry.components = components.map(|&(c, d)| (c as u32, d)).collect();
            entry.domain = target.components.first().map(|&(_, domain)| domain);
        }
        let Some(first) = first else {
            return Ok((entry, offset));
        };
        let moved = |at: &mut u64| *at = *at - first + offset;
        entry
            .key_pages
            .iter_mut()
            .for_each(|p| moved(&mut p.offset));
        entry
            .bytes
            .pages
            .iter_mut()
            .for_each(|p| moved(&mut p.offset));
        entry
            .pos_pages
            .iter_mut()
            .for_each(|p| moved(&mut p.offset));
        Ok((entry, offset + (next - first)))
    }

    pub(super) fn read_page(&self, offset: u64, len: u32) -> std::io::Result<Vec<u8>> {
        let mut raw = Vec::new();
        self.read_page_into(offset, len, &mut raw)?;
        Ok(raw)
    }

    /// The position index range `[start, end)` of `key` in the entry for
    /// `identity`, or None when the key is absent; reads at most one key
    /// page, through the cache alone: a page the cache refuses is this
    /// call's error.
    pub fn equal(&self, identity: u64, key: i64) -> std::io::Result<Option<(u64, u64)>> {
        equal_with(
            &Cached {
                file: self,
                identity,
            },
            key,
        )
    }

    /// The upper bound the directory alone gives on the positions of keys
    /// in `[low, high]`: every position of every key page the range
    /// touches, boundary pages whole.
    #[cfg(test)]
    pub fn candidate_bound(&self, identity: u64, low: i64, high: i64) -> std::io::Result<u64> {
        let col = self
            .directory
            .entry(identity)
            .ok_or_else(|| invalid("index has no entry"))?;
        if low > high {
            return Ok(0);
        }
        let first = col.key_pages.partition_point(|p| p.last_key < low);
        let last = col.key_pages.partition_point(|p| p.first_key <= high);
        if first >= last {
            return Ok(0);
        }
        let start = col.key_pages[first].pos_start;
        let end = col
            .key_pages
            .get(last)
            .map_or(col.n_positions, |p| p.pos_start);
        Ok(end - start)
    }

    /// What the directory alone says of the positions of keys in
    /// `[low, high]`, without reading a page: None when no key page touches
    /// the range; else the positions of the pages inside the range exactly
    /// and of the boundary pages by key interpolation, one at least
    pub fn candidate_estimate(
        &self,
        identity: u64,
        low: i64,
        high: i64,
    ) -> std::io::Result<Option<u64>> {
        let col = self
            .directory
            .entry(identity)
            .ok_or_else(|| invalid("index has no entry"))?;
        if low > high {
            return Ok(None);
        }
        let first = col.key_pages.partition_point(|p| p.last_key < low);
        let last = col.key_pages.partition_point(|p| p.first_key <= high);
        if first >= last {
            return Ok(None);
        }
        let positions_of = |page: usize| -> u64 {
            let start = col.key_pages[page].pos_start;
            col.key_pages
                .get(page + 1)
                .map_or(col.n_positions, |p| p.pos_start)
                - start
        };
        let share_of = |page: usize| -> u64 {
            let p = &col.key_pages[page];
            let (low, high) = (low.max(p.first_key), high.min(p.last_key));
            // Float keys are far from linear in their values: the share is
            // taken over the values when the page spans a finite range
            if col.domain == Some(Domain::Float) {
                let span = float_of_key(p.last_key) - float_of_key(p.first_key);
                if span.is_finite() && span > 0.0 {
                    let overlap = float_of_key(high) - float_of_key(low);
                    return (positions_of(page) as f64 * (overlap / span)) as u64;
                }
            }
            let span = (p.last_key as i128 - p.first_key as i128 + 1) as u128;
            let overlap = (high as i128 - low as i128 + 1) as u128;
            (positions_of(page) as u128 * overlap / span) as u64
        };
        let estimate = if last - first == 1 {
            share_of(first)
        } else {
            let interior = col.key_pages[last - 1].pos_start - col.key_pages[first + 1].pos_start;
            share_of(first) + interior + share_of(last - 1)
        };
        Ok(Some(estimate.max(1)))
    }

    /// Whether the pages a probe of `[low, high]` touches (the key pages
    /// the range spans and the position pages under them) are cached or
    /// would fit in the cache beside a reader's reservation of `reserve`
    /// bytes without an eviction
    pub fn pages_admissible(
        &self,
        identity: u64,
        low: i64,
        high: i64,
        reserve: usize,
    ) -> std::io::Result<bool> {
        let col = self
            .directory
            .entry(identity)
            .ok_or_else(|| invalid("index has no entry"))?;
        let first = col.key_pages.partition_point(|p| p.last_key < low);
        let last = col.key_pages.partition_point(|p| p.first_key <= high);
        if first >= last {
            return Ok(true);
        }
        let start = col.key_pages[first].pos_start;
        let end = col
            .key_pages
            .get(last)
            .map_or(col.n_positions, |p| p.pos_start);
        let pos_first = col
            .pos_pages
            .partition_point(|p| p.pos_start <= start)
            .saturating_sub(1);
        let pos_last = col.pos_pages.partition_point(|p| p.pos_start < end);
        let pages = (first..last)
            .map(|n| (PageKind::Keys, n))
            .chain((pos_first..pos_last).map(|n| (PageKind::Positions, n)));
        INDEX_PAGES.admits(self, identity, pages, reserve)
    }

    /// The exact position index range of keys in `[low, high]`; reads the
    /// boundary key pages through the cache alone.
    #[cfg(test)]
    pub fn range(&self, identity: u64, low: i64, high: i64) -> std::io::Result<(u64, u64)> {
        range_with(
            &Cached {
                file: self,
                identity,
            },
            low,
            high,
        )
    }

    /// The exact position index range of an ordered-bytes entry's keys in
    /// `[lower, upper)`; reads the boundary key pages through the cache alone
    pub fn range_bytes(
        &self,
        identity: u64,
        lower: &[u8],
        upper: Option<&[u8]>,
    ) -> std::io::Result<(u64, u64)> {
        range_bytes_with(
            &Cached {
                file: self,
                identity,
            },
            lower,
            upper,
        )
    }

    /// `candidate_estimate` for an ordered-bytes entry's `[lower, upper)`
    pub fn byte_candidate_estimate(
        &self,
        identity: u64,
        lower: &[u8],
        upper: Option<&[u8]>,
    ) -> std::io::Result<Option<u64>> {
        let col = self
            .directory
            .entry(identity)
            .ok_or_else(|| invalid("index has no entry"))?;
        Ok(byte_candidate_estimate(col, lower, upper))
    }

    /// `pages_admissible` for an ordered-bytes entry's `[lower, upper)`
    pub fn byte_pages_admissible(
        &self,
        identity: u64,
        lower: &[u8],
        upper: Option<&[u8]>,
        reserve: usize,
    ) -> std::io::Result<bool> {
        let col = self
            .directory
            .entry(identity)
            .ok_or_else(|| invalid("index has no entry"))?;
        let bytes = &col.bytes;
        let (first, last) = byte_pages_touched(bytes, lower, upper);
        if first >= last {
            return Ok(true);
        }
        let start = bytes.page(first).pos_start;
        let end = bytes
            .pages
            .get(last)
            .map_or(col.n_positions, |p| p.pos_start);
        let pos_first = col
            .pos_pages
            .partition_point(|p| p.pos_start <= start)
            .saturating_sub(1);
        let pos_last = col.pos_pages.partition_point(|p| p.pos_start < end);
        let pages = (first..last)
            .map(|n| (PageKind::Keys, n))
            .chain((pos_first..pos_last).map(|n| (PageKind::Positions, n)));
        INDEX_PAGES.admits(self, identity, pages, reserve)
    }

    /// A cursor over the positions at index range `[start, end)` of the
    /// entry for `identity`, yielding them in windows of at most `window`
    /// positions, each window sorted ascending; the window is the cursor's
    /// whole workspace, reserved before it is allocated, for its life.
    #[cfg(test)]
    pub fn cursor(
        &self,
        identity: u64,
        range: (u64, u64),
        window: usize,
    ) -> std::io::Result<Cursor<'_>> {
        let window = window.max(1);
        let reservation = INDEX_PAGES
            .try_reserve(window * POS_ENTRY)
            .ok_or_else(|| refused("a cursor window"))?;
        Ok(Cursor {
            pages: Cached {
                file: self,
                identity,
            },
            next: range.0,
            end: range.1,
            window,
            buffer: Vec::with_capacity(window),
            _reservation: reservation,
        })
    }

    /// A reader of the entry for `identity` with one working reservation for its whole
    /// walk: a window of `window` positions, a raw page buffer and a
    /// parsed page of each kind, taken before its first row. Refused, the
    /// caller serves the volume through the scan (`is_refused`). Admitted,
    /// the reader always progresses: a page comes from the cache when the
    /// cache admits it and through the reader's own buffers when it does
    /// not, so a cache that admits nothing or a budget lowered afterwards
    /// never stops it.
    pub fn reader(self: &Arc<Self>, identity: u64, window: usize) -> std::io::Result<Reader> {
        let mut space = ReaderSpace::default();
        self.reader_in(identity, window, &mut space)
    }

    /// A reader built on `space`, which it empties: the buffers and the
    /// reservation that covers them move into the reader, and back with
    /// `Reader::release_into`. A buffer smaller than the reader needs is
    /// grown, the growth admitted to the ledger before it happens; the
    /// reservation covers the buffers at their capacity, and a smaller
    /// window later shrinks nothing.
    pub fn reader_in(
        self: &Arc<Self>,
        identity: u64,
        window: usize,
        space: &mut ReaderSpace,
    ) -> std::io::Result<Reader> {
        let window = window.max(1);
        // Only the key page buffers of the entry's own kind are taken
        let ordered_bytes = self
            .directory
            .entry(identity)
            .is_some_and(|c| c.kind == KeyKind::OrderedBytes);
        let (keys, data, starts) = if ordered_bytes {
            (0, PAGE_BYTES, BYTE_KEYS_PER_PAGE)
        } else {
            (KEYS_PER_PAGE, 0, 0)
        };
        let wanted = space.buffer.capacity().max(window) * POS_ENTRY
            + space.raw.capacity().max(PAGE_BYTES)
            + space.keys.capacity().max(keys) * std::mem::size_of::<i64>()
            + space.data.capacity().max(data)
            + space.starts.capacity().max(starts) * std::mem::size_of::<u32>()
            + space.ends.capacity().max(keys.max(starts)) * std::mem::size_of::<u64>()
            + space.positions.capacity().max(POSITIONS_PER_PAGE) * std::mem::size_of::<u32>();
        let held = space.reservation.as_ref().map_or(0, Reservation::bytes);
        if wanted > held {
            let grown = INDEX_PAGES
                .try_reserve(wanted - held)
                .ok_or_else(|| refused("a reader's working reservation"))?;
            match space.reservation.as_mut() {
                Some(reservation) => reservation.absorb(grown),
                None => space.reservation = Some(grown),
            }
        }
        let Some(mut reservation) = space.reservation.take() else {
            return Err(invalid("a reader's space holds no reservation"));
        };
        space.buffer.clear();
        space.buffer.reserve_exact(window);
        space.raw.clear();
        space.raw.reserve_exact(PAGE_BYTES);
        if ordered_bytes {
            space.data.clear();
            space.data.reserve_exact(data);
            space.starts.clear();
            space.starts.reserve_exact(starts);
        } else {
            space.keys.clear();
            space.keys.reserve_exact(keys);
        }
        space.ends.clear();
        space.ends.reserve_exact(keys.max(starts));
        space.positions.clear();
        space.positions.reserve_exact(POSITIONS_PER_PAGE);
        // The allocator may hand out more than asked; what is owned is charged
        let owned = space.owned_bytes();
        if owned > reservation.bytes() {
            reservation.grow(owned - reservation.bytes());
        }
        let key_page = if ordered_bytes {
            PageContent::ByteKeys {
                data: std::mem::take(&mut space.data),
                starts: std::mem::take(&mut space.starts),
                ends: std::mem::take(&mut space.ends),
            }
        } else {
            PageContent::Keys {
                keys: std::mem::take(&mut space.keys),
                ends: std::mem::take(&mut space.ends),
            }
        };
        Ok(Reader {
            file: Arc::clone(self),
            identity,
            next: 0,
            end: 0,
            window,
            buffer: std::mem::take(&mut space.buffer),
            own: std::cell::RefCell::new(OwnPages {
                raw: std::mem::take(&mut space.raw),
                keys: key_page,
                positions: PageContent::Positions(std::mem::take(&mut space.positions)),
                pages: 0,
            }),
            _reservation: reservation,
        })
    }
}

/// A reader's buffers between two readers, with the reservation that
/// covers them at their capacity: a caller that probes key after key hands
/// them from the reader it releases to the one it builds next, so no probe
/// allocates a reader's working space again, and the ledger sees the
/// memory for as long as it is held. Dropping the space releases both.
#[derive(Default)]
pub struct ReaderSpace {
    buffer: Vec<u32>,
    raw: Vec<u8>,
    keys: Vec<i64>,
    /// An ordered-bytes key page's bytes and key starts
    data: Vec<u8>,
    starts: Vec<u32>,
    ends: Vec<u64>,
    positions: Vec<u32>,
    reservation: Option<Reservation>,
}

impl ReaderSpace {
    /// The bytes the buffers own at their capacity
    fn owned_bytes(&self) -> usize {
        self.buffer.capacity() * POS_ENTRY
            + self.raw.capacity()
            + self.keys.capacity() * std::mem::size_of::<i64>()
            + self.data.capacity()
            + self.starts.capacity() * std::mem::size_of::<u32>()
            + self.ends.capacity() * std::mem::size_of::<u64>()
            + self.positions.capacity() * std::mem::size_of::<u32>()
    }

    /// The bytes the ledger holds for this space
    pub fn reserved_bytes(&self) -> usize {
        self.reservation.as_ref().map_or(0, Reservation::bytes)
    }
}

/// A probe's encoded TEXT key, kept between probes: its bytes are charged
/// to the page ledger at their capacity, admitted before they grow, and
/// released with the buffer
#[derive(Default)]
pub struct KeyBuffer {
    pub(super) bytes: Vec<u8>,
    reservation: Option<Reservation>,
}

impl KeyBuffer {
    /// The key last encoded
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// The bytes the ledger holds for this buffer
    pub fn reserved_bytes(&self) -> usize {
        self.reservation.as_ref().map_or(0, Reservation::bytes)
    }

    /// Room for `len` bytes, admitted to the ledger before the buffer grows;
    /// false when the ledger refuses
    fn admit(&mut self, len: usize) -> bool {
        self.bytes.clear();
        if self.bytes.capacity() < len {
            let more = len.saturating_sub(self.reserved_bytes());
            if more > 0 {
                let Some(grown) = INDEX_PAGES.try_reserve(more) else {
                    return false;
                };
                match self.reservation.as_mut() {
                    Some(reservation) => reservation.absorb(grown),
                    None => self.reservation = Some(grown),
                }
            }
            self.bytes.reserve_exact(len);
        }
        // The allocator may hand out more than asked; what is owned is charged
        let owned = self.bytes.capacity();
        if owned > self.reserved_bytes() {
            match self.reservation.as_mut() {
                Some(reservation) => reservation.grow(owned - reservation.bytes()),
                None => self.reservation = Some(INDEX_PAGES.reserve(owned)),
            }
        }
        true
    }

    /// Encodes `text`, whose key takes `len` bytes; false when the ledger
    /// refuses the room
    pub fn text(&mut self, text: &[u8], len: usize) -> bool {
        if !self.admit(len) {
            return false;
        }
        super::side_index::push_text(&mut self.bytes, text);
        true
    }

    /// Encodes `text`, whose key takes `len` bytes, and after it the bound
    /// just above it; gives where the bound starts, None when the ledger
    /// refuses the room
    pub fn text_range(&mut self, text: &[u8], len: usize) -> Option<usize> {
        if !self.admit(2 * len) {
            return None;
        }
        Some(super::side_index::push_text_range(&mut self.bytes, text))
    }
}

/// A reader with its own working space: the cursor window and one page
/// of each kind, so an admitted walk completes whatever the cache admits.
/// It holds its file, so a scanner can carry it across its rows.
pub struct Reader {
    file: Arc<IndexFile>,
    identity: u64,
    next: u64,
    end: u64,
    window: usize,
    buffer: Vec<u32>,
    own: std::cell::RefCell<OwnPages>,
    _reservation: Reservation,
}

/// The reader's own page buffers, filled when the cache refuses a page
struct OwnPages {
    raw: Vec<u8>,
    keys: PageContent,
    positions: PageContent,
    /// Pages read through these buffers rather than the cache
    pages: u64,
}

impl Reader {
    /// Pages this reader read through its own buffers
    #[cfg(test)]
    pub(super) fn own_pages(&self) -> u64 {
        self.own.borrow().pages
    }

    /// Hands the reader's buffers and its reservation to `space`, for the
    /// next reader built there; the ledger's charge stays with the buffers
    pub fn release_into(self, space: &mut ReaderSpace) {
        let Reader {
            buffer,
            own,
            _reservation,
            ..
        } = self;
        let own = own.into_inner();
        // The other kind's key buffers stay in the space, covered by the
        // reservation the reader took; the reader's replace what the space
        // held, which `reader_in` emptied
        match own.keys {
            PageContent::Keys { keys, ends } => {
                space.keys = keys;
                space.ends = ends;
            }
            PageContent::ByteKeys { data, starts, ends } => {
                space.data = data;
                space.starts = starts;
                space.ends = ends;
            }
            PageContent::Positions(_) => {}
        }
        if let PageContent::Positions(positions) = own.positions {
            space.positions = positions;
        }
        space.buffer = buffer;
        space.raw = own.raw;
        space.reservation = Some(_reservation);
    }

    /// The position index range `[start, end)` of `key`, or None when the
    /// key is absent; reads at most one key page.
    pub fn equal(&self, key: i64) -> std::io::Result<Option<(u64, u64)>> {
        equal_with(self, key)
    }

    /// The first index in `[start, end)`, one key's range, whose position is
    /// at least `position`, `end` when none is; reads the position pages a
    /// binary search over the range meets
    pub fn first_at_least(&self, (start, end): (u64, u64), position: u32) -> std::io::Result<u64> {
        let col = column_of(self)?;
        let (mut low, mut high) = (start, end);
        while low < high {
            let mid = low + (high - low) / 2;
            let page_no = col
                .pos_pages
                .partition_point(|p| p.pos_start <= mid)
                .checked_sub(1)
                .ok_or_else(|| invalid("position index before the first page"))?;
            let page_start = col.pos_pages[page_no].pos_start;
            let from = low.max(page_start);
            let (at, to) = self.with_page(PageKind::Positions, page_no, |content| {
                let PageContent::Positions(positions) = content else {
                    return Err(invalid("expected a position page"));
                };
                let to = high.min(page_start + positions.len() as u64);
                if to <= mid {
                    return Err(invalid("position page does not cover its index"));
                }
                let held = &positions[(from - page_start) as usize..(to - page_start) as usize];
                let before = held.partition_point(|&held| held < position);
                Ok((from + before as u64, to))
            })??;
            // Inside the page, or in one before or after it
            if at == from {
                high = from;
            } else if at == to {
                low = to;
            } else {
                return Ok(at);
            }
        }
        Ok(low)
    }

    /// The exact position index range of keys in `[low, high]`; reads the
    /// boundary key pages.
    pub fn range(&self, low: i64, high: i64) -> std::io::Result<(u64, u64)> {
        range_with(self, low, high)
    }

    /// The exact position index range of ordered-bytes keys in
    /// `[lower, upper)`; reads the boundary key pages
    pub fn range_bytes(&self, lower: &[u8], upper: Option<&[u8]>) -> std::io::Result<(u64, u64)> {
        range_bytes_with(self, lower, upper)
    }

    /// Hands each key page's keys to `each`, in key order, until `each`
    /// returns false
    pub fn each_key_page(&self, mut each: impl FnMut(&[i64]) -> bool) -> std::io::Result<()> {
        for page in 0..column_of(self)?.key_pages.len() {
            let more = self.with_page(PageKind::Keys, page, |content| match content {
                PageContent::Keys { keys, .. } => Ok(each(keys)),
                _ => Err(invalid("expected a key page")),
            })??;
            if !more {
                break;
            }
        }
        Ok(())
    }

    /// Hands `each` every key with a position `shown` holds, in key order,
    /// and returns how many positions `shown` holds. The copy of a key page
    /// is charged first: a refusal comes before any key. `more` is asked
    /// before each run of positions with its length; false stops the walk
    pub fn each_shown_key(
        &self,
        shown: impl Fn(u32) -> bool,
        mut each: impl FnMut(i64),
        mut more: impl FnMut(u64) -> bool,
    ) -> std::io::Result<u64> {
        let col = column_of(self)?;
        let room = KEYS_PER_PAGE.min(col.n_keys as usize);
        #[cfg(feature = "test-failpoints")]
        if crate::storage::failpoints::volume::key_copies_refused() {
            return Err(refused("a key page's copy, by the test"));
        }
        let _copies = INDEX_PAGES
            .try_reserve(room * (std::mem::size_of::<i64>() + std::mem::size_of::<u64>()))
            .ok_or_else(|| refused("a key page's copy"))?;
        let (mut keys, mut ends) = (Vec::with_capacity(room), Vec::with_capacity(room));
        let mut count = 0u64;
        for (number, meta) in col.key_pages.iter().enumerate() {
            self.with_page(PageKind::Keys, number, |content| match content {
                PageContent::Keys { keys: k, .. } if k.len() > room => {
                    Err(invalid("key page longer than its entry"))
                }
                PageContent::Keys { keys: k, ends: e } => {
                    keys.clear();
                    keys.extend_from_slice(k);
                    ends.clear();
                    ends.extend_from_slice(e);
                    Ok(())
                }
                _ => Err(invalid("expected a key page")),
            })??;
            let (mut i, mut at, mut held) = (0, meta.pos_start, false);
            let end = ends.last().copied().unwrap_or(at);
            while at < end {
                let page = col
                    .pos_pages
                    .partition_point(|p| p.pos_start <= at)
                    .checked_sub(1)
                    .ok_or_else(|| invalid("a key starts before its positions"))?;
                let first = col.pos_pages[page].pos_start;
                let stop = col
                    .pos_pages
                    .get(page + 1)
                    .map_or(col.n_positions, |p| p.pos_start)
                    .min(end);
                if !more(stop - at) {
                    return Ok(count);
                }
                self.with_page(PageKind::Positions, page, |content| {
                    let PageContent::Positions(positions) = content else {
                        return Err(invalid("expected a position page"));
                    };
                    while at < stop {
                        let until = ends[i].min(stop);
                        let span = (at - first) as usize..(until - first) as usize;
                        let Some(span) = positions.get(span) else {
                            return Err(invalid("position page shorter than its keys"));
                        };
                        let n = span.iter().filter(|&&p| shown(p)).count() as u64;
                        (count, held, at) = (count + n, held || n > 0, until);
                        if at == ends[i] {
                            if std::mem::take(&mut held) {
                                each(keys[i]);
                            }
                            i += 1;
                        }
                    }
                    Ok(())
                })??;
            }
        }
        Ok(count)
    }

    /// Starts a walk over the position index range `[start, end)`
    pub fn walk(&mut self, range: (u64, u64)) {
        self.next = range.0;
        self.end = range.1;
    }

    /// Positions left to yield, including the current window
    pub fn remaining(&self) -> u64 {
        self.end.saturating_sub(self.next)
    }

    /// The window last returned by `next_window`, in the reader's own
    /// reserved space
    pub fn window(&self) -> &[u32] {
        &self.buffer
    }

    /// The next window of the walk, sorted ascending, or None at the end.
    /// A page that fails to read leaves the walk where the window began.
    pub fn next_window(&mut self) -> std::io::Result<Option<&[u32]>> {
        let mut buffer = std::mem::take(&mut self.buffer);
        let filled = next_window_with(self, self.next, self.end, self.window, &mut buffer);
        if filled.is_err() {
            // A failed window is no window: the walk stays where it began
            buffer.clear();
        }
        self.buffer = buffer;
        match filled? {
            Some(advanced) => {
                self.next = advanced;
                Ok(Some(&self.buffer))
            }
            None => Ok(None),
        }
    }
}

impl Pages for Reader {
    fn file(&self) -> &IndexFile {
        &self.file
    }

    fn identity(&self) -> u64 {
        self.identity
    }

    /// From the cache when it admits the page, else read and parsed into
    /// the reader's own buffers. A real read or checksum error is the
    /// walk's error.
    fn with_page<R>(
        &self,
        kind: PageKind,
        number: usize,
        f: impl FnOnce(&PageContent) -> R,
    ) -> std::io::Result<R> {
        match INDEX_PAGES.load(&self.file, self.identity, kind, number) {
            Ok(page) => return Ok(f(page.content())),
            Err(error) if is_refused(&error) => {}
            Err(error) => return Err(error),
        }
        let (offset, len, ordered_bytes) =
            self.file
                .directory
                .page_location(self.identity, kind, number)?;
        let mut own = self.own.borrow_mut();
        let own = &mut *own;
        self.file.read_page_into(offset, len, &mut own.raw)?;
        let (n, entries) = verified_entries(&own.raw)?;
        let content = match kind {
            PageKind::Keys if ordered_bytes => {
                let PageContent::ByteKeys { data, starts, ends } = &mut own.keys else {
                    return Err(invalid("expected an ordered-bytes key page"));
                };
                parse_byte_keys(n, entries, data, starts, ends)?;
                &own.keys
            }
            PageKind::Keys => {
                if entries.len() != n * KEY_ENTRY {
                    return Err(invalid("key page length does not match its count"));
                }
                let PageContent::Keys { keys, ends } = &mut own.keys else {
                    return Err(invalid("expected a key page"));
                };
                keys.clear();
                ends.clear();
                for entry in entries.as_chunks::<KEY_ENTRY>().0 {
                    keys.push(i64::from_le_bytes(entry[..8].try_into().expect("8 bytes")));
                    ends.push(u32::from_le_bytes(entry[8..].try_into().expect("4 bytes")) as u64);
                }
                if keys.windows(2).any(|w| w[0] >= w[1]) || ends.windows(2).any(|w| w[0] >= w[1]) {
                    return Err(invalid("key page is not in order"));
                }
                &own.keys
            }
            PageKind::Positions => {
                if entries.len() != n * POS_ENTRY {
                    return Err(invalid("position page length does not match its count"));
                }
                let PageContent::Positions(positions) = &mut own.positions else {
                    return Err(invalid("expected a position page"));
                };
                positions.clear();
                positions.extend(
                    entries
                        .as_chunks::<POS_ENTRY>()
                        .0
                        .iter()
                        .map(|e| u32::from_le_bytes(*e)),
                );
                &own.positions
            }
        };
        own.pages += 1;
        Ok(f(content))
    }
}

/// Where a search or a walk gets its pages: the file, the entry's
/// identity, and one page at a time, however it is held. The search and
/// the walk are written once over this.
trait Pages {
    fn file(&self) -> &IndexFile;
    fn identity(&self) -> u64;
    fn with_page<R>(
        &self,
        kind: PageKind,
        number: usize,
        f: impl FnOnce(&PageContent) -> R,
    ) -> std::io::Result<R>;
}

/// Pages through the cache alone: a page the cache refuses is an error
struct Cached<'a> {
    file: &'a IndexFile,
    identity: u64,
}

impl Pages for Cached<'_> {
    fn file(&self) -> &IndexFile {
        self.file
    }

    fn identity(&self) -> u64 {
        self.identity
    }

    fn with_page<R>(
        &self,
        kind: PageKind,
        number: usize,
        f: impl FnOnce(&PageContent) -> R,
    ) -> std::io::Result<R> {
        let page = INDEX_PAGES.load(self.file, self.identity, kind, number)?;
        Ok(f(page.content()))
    }
}

fn column_of(pages: &impl Pages) -> std::io::Result<&ColumnDirectory> {
    pages
        .file()
        .directory
        .entry(pages.identity())
        .ok_or_else(|| invalid("index has no entry"))
}

/// The position index range `[start, end)` of `key`, or None when the
/// key is absent; reads at most one key page.
fn equal_with(pages: &impl Pages, key: i64) -> std::io::Result<Option<(u64, u64)>> {
    let col = column_of(pages)?;
    let page_no = col.key_pages.partition_point(|p| p.last_key < key);
    let Some(meta) = col.key_pages.get(page_no) else {
        return Ok(None);
    };
    if key < meta.first_key {
        return Ok(None);
    }
    let pos_start = meta.pos_start;
    pages.with_page(PageKind::Keys, page_no, |content| {
        let PageContent::Keys { keys, ends } = content else {
            return Err(invalid("expected a key page"));
        };
        let Ok(i) = keys.binary_search(&key) else {
            return Ok(None);
        };
        let start = if i == 0 { pos_start } else { ends[i - 1] };
        Ok(Some((start, ends[i])))
    })?
}

/// The exact position index range of keys in `[low, high]`; reads the
/// boundary key pages.
fn range_with(pages: &impl Pages, low: i64, high: i64) -> std::io::Result<(u64, u64)> {
    let col = column_of(pages)?;
    if low > high {
        return Ok((0, 0));
    }
    let first = col.key_pages.partition_point(|p| p.last_key < low);
    let last = col.key_pages.partition_point(|p| p.first_key <= high);
    if first >= last {
        return Ok((0, 0));
    }
    let first_meta = col.key_pages[first].clone();
    let last_meta = col.key_pages[last - 1].clone();
    let after_last = col
        .key_pages
        .get(last)
        .map_or(col.n_positions, |p| p.pos_start);
    let start = if low <= first_meta.first_key {
        first_meta.pos_start
    } else {
        pages.with_page(PageKind::Keys, first, |content| {
            let PageContent::Keys { keys, ends } = content else {
                return Err(invalid("expected a key page"));
            };
            let i = keys.partition_point(|&k| k < low);
            Ok(if i == 0 {
                first_meta.pos_start
            } else {
                ends[i - 1]
            })
        })??
    };
    let end = if high >= last_meta.last_key {
        after_last
    } else {
        pages.with_page(PageKind::Keys, last - 1, |content| {
            let PageContent::Keys { keys, ends } = content else {
                return Err(invalid("expected a key page"));
            };
            let i = keys.partition_point(|&k| k <= high);
            Ok(if i == 0 {
                last_meta.pos_start
            } else {
                ends[i - 1]
            })
        })??
    };
    Ok((start, end.max(start)))
}

/// The key pages an ordered-bytes probe of `[lower, upper)` touches, as
/// `first..last`, empty when none; no upper bound reaches the last page
fn byte_pages_touched(bytes: &BytePages, lower: &[u8], upper: Option<&[u8]>) -> (usize, usize) {
    let n = bytes.len();
    let first = partition(n, |p| bytes.upper(p) < lower);
    let last = upper.map_or(n, |upper| partition(n, |p| bytes.lower(p) < upper));
    (first, last)
}

/// The least index in `0..n` where `before` turns false, `before` being
/// true on a prefix of the indexes
fn partition(n: usize, before: impl Fn(usize) -> bool) -> usize {
    let (mut low, mut high) = (0, n);
    while low < high {
        let mid = low + (high - low) / 2;
        if before(mid) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    low
}

/// The exact position index range of ordered-bytes keys in
/// `[lower, upper)`, no upper bound meaning every key from `lower` on;
/// reads the boundary key pages
fn range_bytes_with(
    pages: &impl Pages,
    lower: &[u8],
    upper: Option<&[u8]>,
) -> std::io::Result<(u64, u64)> {
    let col = column_of(pages)?;
    let bytes = &col.bytes;
    let (first, last) = byte_pages_touched(bytes, lower, upper);
    if first >= last {
        return Ok((0, 0));
    }
    // The position index the first key at or above `bound` on `page`
    // starts at
    let start_in = |page: usize, bound: &[u8]| -> std::io::Result<u64> {
        let pos_start = bytes.page(page).pos_start;
        pages.with_page(PageKind::Keys, page, |content| {
            let PageContent::ByteKeys { data, starts, ends } = content else {
                return Err(invalid("expected an ordered-bytes key page"));
            };
            let i = partition(starts.len(), |i| byte_key(data, starts, i) < bound);
            Ok(if i == 0 { pos_start } else { ends[i - 1] })
        })?
    };
    let start = if lower <= bytes.lower(first) {
        bytes.page(first).pos_start
    } else {
        start_in(first, lower)?
    };
    let end = match upper {
        Some(upper) if upper <= bytes.upper(last - 1) => start_in(last - 1, upper)?,
        _ => bytes
            .pages
            .get(last)
            .map_or(col.n_positions, |p| p.pos_start),
    };
    Ok((start, end.max(start)))
}

/// What the directory alone says of the positions of ordered-bytes keys in
/// `[lower, upper)`: None when no key page touches it; else the positions
/// of the pages inside it exactly and one key's share of each boundary
/// page, one at least. The boundary pages' exact count decides after
fn byte_candidate_estimate(
    col: &ColumnDirectory,
    lower: &[u8],
    upper: Option<&[u8]>,
) -> Option<u64> {
    let bytes = &col.bytes;
    let (first, last) = byte_pages_touched(bytes, lower, upper);
    if first >= last {
        return None;
    }
    let per_key = |page: usize| {
        let next = bytes.pages.get(page + 1);
        let positions = next.map_or(col.n_positions, |p| p.pos_start) - bytes.page(page).pos_start;
        let keys = next.map_or(col.n_keys, |p| p.key_start) - bytes.page(page).key_start;
        positions / keys.max(1)
    };
    let estimate = if last - first == 1 {
        per_key(first)
    } else {
        let interior = bytes.page(last - 1).pos_start - bytes.page(first + 1).pos_start;
        per_key(first) + interior + per_key(last - 1)
    };
    Some(estimate.max(1))
}

/// Fills `buffer` with the next window of at most `window` positions of
/// the walk at `next` towards `end`, sorted ascending, and returns where
/// the walk stands after it; None at the end. Progress is reported only
/// for a window filled whole: a page that failed leaves the walk where
/// the window began.
fn next_window_with(
    pages: &impl Pages,
    next: u64,
    end: u64,
    window: usize,
    buffer: &mut Vec<u32>,
) -> std::io::Result<Option<u64>> {
    if next >= end {
        return Ok(None);
    }
    buffer.clear();
    let stop = (next + window as u64).min(end);
    let col = column_of(pages)?;
    let mut cursor = next;
    while cursor < stop {
        let page_no = col
            .pos_pages
            .partition_point(|p| p.pos_start <= cursor)
            .checked_sub(1)
            .ok_or_else(|| invalid("position index before the first page"))?;
        let page_start = col.pos_pages[page_no].pos_start;
        cursor = pages.with_page(PageKind::Positions, page_no, |content| {
            let PageContent::Positions(positions) = content else {
                return Err(invalid("expected a position page"));
            };
            let from = (cursor - page_start) as usize;
            let to = ((stop - page_start) as usize).min(positions.len());
            if from >= to {
                return Err(invalid("position page does not cover its index"));
            }
            buffer.extend_from_slice(&positions[from..to]);
            Ok(page_start + to as u64)
        })??;
    }
    buffer.sort_unstable();
    Ok(Some(cursor))
}

fn read_exact_at(file: &std::fs::File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    #[cfg(any(test, feature = "test-failpoints"))]
    crate::storage::failpoints::volume::side_file_read();
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0;
        while done < buf.len() {
            let n = file.seek_read(&mut buf[done..], offset + done as u64)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "side index file ends inside a page",
                ));
            }
            done += n;
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        // WASI has no stable positional read; every caller reads through a
        // handle it opened itself, so moving its cursor moves no one else's
        use std::io::{Read, Seek, SeekFrom};
        let mut file = file;
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(buf)
    }
}

/// Positions of one key or one range, a bounded window at a time, the
/// pages through the cache alone.
#[cfg(test)]
pub struct Cursor<'a> {
    pages: Cached<'a>,
    next: u64,
    end: u64,
    window: usize,
    buffer: Vec<u32>,
    _reservation: Reservation,
}

#[cfg(test)]
impl Cursor<'_> {
    /// Positions left to yield, including the current window
    pub fn remaining(&self) -> u64 {
        self.end - self.next
    }

    /// The next window, sorted ascending, or None at the end. Pages the
    /// window spans are loaded one at a time and released as the window
    /// moves on.
    pub fn next_window(&mut self) -> std::io::Result<Option<&[u32]>> {
        let mut buffer = std::mem::take(&mut self.buffer);
        let (next, end, window) = (self.next, self.end, self.window);
        let filled = next_window_with(&self.pages, next, end, window, &mut buffer);
        if filled.is_err() {
            buffer.clear();
        }
        self.buffer = buffer;
        match filled? {
            Some(advanced) => {
                self.next = advanced;
                Ok(Some(&self.buffer))
            }
            None => Ok(None),
        }
    }
}
