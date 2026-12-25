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

#[cfg(any(test, feature = "test-failpoints"))]
use std::path::Path;

use super::pages::{Held, PageKind, INDEX_DIRECTORIES};
use super::side_index::{Domain, KeyKind, Outcome, SideTarget};
use super::{
    invalid, BYTE_DIR_ENTRY, COLUMN_ENTRY, COMPONENT_ENTRY, ENTRY_COUNTS, ENTRY_HEAD, HEAVY_ENTRY,
    HEAVY_SLOTS, KEY_DIR_ENTRY, KEY_I64, PAGE_BYTES, POS_DIR_ENTRY, VERSION,
    VERSION_WITHOUT_HEAVY_KEYS,
};
#[cfg(any(test, feature = "test-failpoints"))]
use super::{FOOTER_LEN, MAGIC, VERSION_WITH_HEAVY_KEYS};

// =============================================================================
// Directory
// =============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyPageMeta {
    pub first_key: i64,
    pub last_key: i64,
    pub(super) offset: u64,
    pub(super) len: u32,
    /// Index of the page's first key among the column's keys
    pub key_start: u64,
    /// Position index the page's first key starts at
    pub pos_start: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PosPageMeta {
    pub(super) offset: u64,
    pub(super) len: u32,
    /// Position index of the page's first entry
    pub pos_start: u64,
}

/// A key page of an ordered-bytes entry: its boundaries as spans of the
/// entry's arena, its location, and where its keys and positions start
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BytePageMeta {
    pub(super) lower: (u32, u16),
    pub(super) upper: (u32, u16),
    pub(super) offset: u64,
    pub(super) len: u32,
    pub key_start: u64,
    pub pos_start: u64,
}

/// The key pages and heavy keys of an ordered-bytes entry, their bytes in
/// one arena. A page's lower boundary is the shortest string above the
/// previous page's last key and at most its own first key, so boundaries
/// strictly ascend; its upper boundary is its last key whole
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BytePages {
    pub(super) arena: Vec<u8>,
    pub(super) pages: Vec<BytePageMeta>,
    pub(super) heavy: Vec<(u32, u16, u64)>,
}

impl BytePages {
    fn span(&self, (at, len): (u32, u16)) -> &[u8] {
        &self.arena[at as usize..at as usize + len as usize]
    }

    pub fn len(&self) -> usize {
        self.pages.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pages.is_empty()
    }

    pub fn lower(&self, page: usize) -> &[u8] {
        self.span(self.pages[page].lower)
    }

    pub fn upper(&self, page: usize) -> &[u8] {
        self.span(self.pages[page].upper)
    }

    pub fn page(&self, page: usize) -> &BytePageMeta {
        &self.pages[page]
    }

    /// The heavy keys with their counts, by key ascending
    pub fn heavy(&self) -> impl Iterator<Item = (&[u8], u64)> {
        self.heavy
            .iter()
            .map(|&(at, len, count)| (self.span((at, len)), count))
    }

    pub(super) fn push_bytes(&mut self, bytes: &[u8]) -> (u32, u16) {
        let at = self.arena.len() as u32;
        self.arena.extend_from_slice(bytes);
        (at, bytes.len() as u16)
    }

    fn bytes(&self) -> usize {
        self.arena.capacity()
            + self.pages.capacity() * std::mem::size_of::<BytePageMeta>()
            + self.heavy.capacity() * std::mem::size_of::<(u32, u16, u64)>()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnDirectory {
    pub column: u32,
    /// The identity of the index definition the column was built for:
    /// the LSN of the catalog record that created the index. Zero is no
    /// identity, and such a column is never served
    pub identity: u64,
    pub n_keys: u64,
    pub n_positions: u64,
    pub key_pages: Vec<KeyPageMeta>,
    pub pos_pages: Vec<PosPageMeta>,
    /// The keys holding more than one in `SCAN_SHARE` of the positions, with
    /// their counts, by key ascending: every key past that share of the
    /// volume's rows is among them. None in a version 4 file
    pub heavy_keys: Option<Vec<(i64, u64)>>,
    pub kind: KeyKind,
    pub outcome: Outcome,
    /// The domain the keys are encoded in; None in a version 4 or 5 file,
    /// whose keys are in the volume's integer or timestamp column's domain
    pub domain: Option<Domain>,
    /// Every component's physical column and domain, in key order: the
    /// first is `column` and `domain`. Empty in a version 4 or 5 file
    pub components: Vec<(u32, Domain)>,
    /// The key pages and heavy keys of an ordered-bytes entry
    pub bytes: BytePages,
}

impl ColumnDirectory {
    /// Bytes the entry's vectors take resident
    fn heap_bytes(&self) -> usize {
        self.key_pages.capacity() * std::mem::size_of::<KeyPageMeta>()
            + self.bytes.bytes()
            + self.components.capacity() * std::mem::size_of::<(u32, Domain)>()
            + self.pos_pages.capacity() * std::mem::size_of::<PosPageMeta>()
            + self
                .heavy_keys
                .as_ref()
                .map_or(0, |keys| keys.capacity() * HEAVY_ENTRY)
    }
}

/// Bytes a copy of `source` for `target` takes resident: its vectors, and
/// the heavy keys and components a version 4 or 5 entry gains
pub(super) fn copied_bytes(source: &ColumnDirectory, target: &SideTarget) -> usize {
    let mut bytes = source.heap_bytes();
    if source.heavy_keys.is_none() {
        bytes += HEAVY_SLOTS * HEAVY_ENTRY;
    }
    if source.components.is_empty() {
        bytes += target.components.len() * std::mem::size_of::<(u32, Domain)>();
    }
    bytes
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Directory {
    pub generation: u64,
    /// The format the file was written in: the current version, or one
    /// of the earlier ones a reader still opens
    pub version: u32,
    pub columns: Vec<ColumnDirectory>,
}

impl Directory {
    /// The entry built for the index definition with `identity`; zero is no
    /// identity and finds nothing
    pub fn entry(&self, identity: u64) -> Option<&ColumnDirectory> {
        if identity == 0 {
            return None;
        }
        self.columns.iter().find(|c| c.identity == identity)
    }

    /// Where page `kind`/`number` of the entry for `identity` lies, and
    /// whether its keys are ordered bytes
    pub(super) fn page_location(
        &self,
        identity: u64,
        kind: PageKind,
        number: usize,
    ) -> std::io::Result<(u64, u32, bool)> {
        let col = self
            .entry(identity)
            .ok_or_else(|| invalid("index has no entry"))?;
        let ordered_bytes = col.kind == KeyKind::OrderedBytes;
        match kind {
            PageKind::Keys if ordered_bytes => {
                col.bytes.pages.get(number).map(|p| (p.offset, p.len))
            }
            PageKind::Keys => col.key_pages.get(number).map(|p| (p.offset, p.len)),
            PageKind::Positions => col.pos_pages.get(number).map(|p| (p.offset, p.len)),
        }
        .map(|(offset, len)| (offset, len, ordered_bytes))
        .ok_or_else(|| invalid("page number out of range"))
    }

    /// Bytes the directory's vectors take resident
    pub fn bytes(&self) -> usize {
        self.columns
            .iter()
            .map(ColumnDirectory::heap_bytes)
            .sum::<usize>()
            + self.columns.capacity() * std::mem::size_of::<ColumnDirectory>()
    }

    pub(super) fn encoded_len(&self) -> usize {
        4 + self
            .columns
            .iter()
            .map(|c| {
                let bytes = &c.bytes;
                ENTRY_HEAD
                    + entry_components(c).count() * COMPONENT_ENTRY
                    + ENTRY_COUNTS
                    + c.key_pages.len() * KEY_DIR_ENTRY
                    + (0..bytes.len())
                        .map(|p| BYTE_DIR_ENTRY + bytes.lower(p).len() + bytes.upper(p).len())
                        .sum::<usize>()
                    + c.pos_pages.len() * POS_DIR_ENTRY
                    + 1
                    + c.heavy_keys.as_ref().map_or(0, Vec::len) * HEAVY_ENTRY
                    + bytes.heavy().map(|(key, _)| 10 + key.len()).sum::<usize>()
            })
            .sum::<usize>()
    }

    /// Encodes the directory in the current version's layout
    pub(super) fn encode_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&(self.columns.len() as u32).to_le_bytes());
        for c in &self.columns {
            debug_assert!(c.domain.is_some(), "a built entry records its domain");
            out.extend_from_slice(&c.identity.to_le_bytes());
            out.push(c.kind.code());
            out.push(c.outcome.code());
            out.extend_from_slice(&(entry_components(c).count() as u32).to_le_bytes());
            for (column, domain) in entry_components(c) {
                out.extend_from_slice(&column.to_le_bytes());
                out.push(domain);
            }
            let key_pages = c.key_pages.len().max(c.bytes.len());
            out.extend_from_slice(&c.n_keys.to_le_bytes());
            out.extend_from_slice(&c.n_positions.to_le_bytes());
            out.extend_from_slice(&(key_pages as u32).to_le_bytes());
            out.extend_from_slice(&(c.pos_pages.len() as u32).to_le_bytes());
            for p in &c.key_pages {
                out.extend_from_slice(&p.first_key.to_le_bytes());
                out.extend_from_slice(&p.last_key.to_le_bytes());
                out.extend_from_slice(&p.offset.to_le_bytes());
                out.extend_from_slice(&p.len.to_le_bytes());
                out.extend_from_slice(&p.key_start.to_le_bytes());
                out.extend_from_slice(&p.pos_start.to_le_bytes());
            }
            for (number, p) in c.bytes.pages.iter().enumerate() {
                for bound in [c.bytes.lower(number), c.bytes.upper(number)] {
                    out.extend_from_slice(&(bound.len() as u16).to_le_bytes());
                    out.extend_from_slice(bound);
                }
                out.extend_from_slice(&p.offset.to_le_bytes());
                out.extend_from_slice(&p.len.to_le_bytes());
                out.extend_from_slice(&p.key_start.to_le_bytes());
                out.extend_from_slice(&p.pos_start.to_le_bytes());
            }
            for p in &c.pos_pages {
                out.extend_from_slice(&p.offset.to_le_bytes());
                out.extend_from_slice(&p.len.to_le_bytes());
                out.extend_from_slice(&p.pos_start.to_le_bytes());
            }
            if c.kind == KeyKind::OrderedBytes {
                out.push(c.bytes.heavy.len() as u8);
                for (key, count) in c.bytes.heavy() {
                    out.extend_from_slice(&(key.len() as u16).to_le_bytes());
                    out.extend_from_slice(key);
                    out.extend_from_slice(&count.to_le_bytes());
                }
                continue;
            }
            // Only a build encodes, and a build always lists them
            debug_assert!(
                c.heavy_keys.is_some(),
                "a built column lists its heavy keys"
            );
            let heavy = c.heavy_keys.as_deref().unwrap_or_default();
            out.push(heavy.len() as u8);
            for (key, count) in heavy {
                out.extend_from_slice(&key.to_le_bytes());
                out.extend_from_slice(&count.to_le_bytes());
            }
        }
    }

    /// Decodes the directory, charging each column's vectors at their
    /// capacity to the directories ledger before they are allocated; the
    /// charges come back with it.
    pub(super) fn decode(
        version: u32,
        generation: u64,
        data: &[u8],
        file_len: u64,
    ) -> std::io::Result<(Self, Vec<Held>)> {
        let mut pos = 0usize;
        let count = read_u32(data, &mut pos)? as usize;
        if count > 4096 {
            return Err(invalid("too many columns"));
        }
        let mut charges = Vec::with_capacity(count + 1);
        charges.push(INDEX_DIRECTORIES.charge(count * std::mem::size_of::<ColumnDirectory>()));
        let mut columns = Vec::with_capacity(count);
        for _ in 0..count {
            let (column, identity, kind, outcome, domain, components) = if version == VERSION {
                let head = Self::decode_head(data, &mut pos)?;
                charges.push(
                    INDEX_DIRECTORIES
                        .charge(head.5.capacity() * std::mem::size_of::<(u32, Domain)>()),
                );
                head
            } else {
                if data.len() < pos + COLUMN_ENTRY {
                    return Err(invalid("directory truncated"));
                }
                let column = read_u32(data, &mut pos)?;
                let tag = data[pos];
                pos += 1;
                if tag != KEY_I64 {
                    return Err(invalid("key type unsupported"));
                }
                let identity = read_u64(data, &mut pos)?;
                let legacy = (KeyKind::OrderedI64, Outcome::Built, None, Vec::new());
                (column, identity, legacy.0, legacy.1, legacy.2, legacy.3)
            };
            let n_keys = read_u64(data, &mut pos)?;
            let n_positions = read_u64(data, &mut pos)?;
            let key_pages = read_u32(data, &mut pos)? as usize;
            let pos_pages = read_u32(data, &mut pos)? as usize;
            if outcome == Outcome::Unsupported
                && (n_keys != 0 || n_positions != 0 || key_pages != 0 || pos_pages != 0)
            {
                return Err(invalid("an unsupported entry holds keys"));
            }
            let (key_pages_i64, mut bytes) = if kind == KeyKind::OrderedBytes {
                let bytes =
                    Self::decode_byte_pages(data, &mut pos, key_pages, file_len, &mut charges)?;
                (0, bytes)
            } else {
                (key_pages, BytePages::default())
            };
            let key_pages = key_pages_i64;
            if data.len() < pos + key_pages * KEY_DIR_ENTRY + pos_pages * POS_DIR_ENTRY {
                return Err(invalid("directory shorter than its page counts"));
            }
            charges.push(INDEX_DIRECTORIES.charge(
                key_pages * std::mem::size_of::<KeyPageMeta>()
                    + pos_pages * std::mem::size_of::<PosPageMeta>(),
            ));
            let mut kp = Vec::with_capacity(key_pages);
            for _ in 0..key_pages {
                let first_key = read_u64(data, &mut pos)? as i64;
                let last_key = read_u64(data, &mut pos)? as i64;
                let offset = read_u64(data, &mut pos)?;
                let len = read_u32(data, &mut pos)?;
                let key_start = read_u64(data, &mut pos)?;
                let pos_start = read_u64(data, &mut pos)?;
                if first_key > last_key
                    || offset + len as u64 > file_len
                    || len as usize > PAGE_BYTES
                {
                    return Err(invalid("key page entry out of bounds"));
                }
                kp.push(KeyPageMeta {
                    first_key,
                    last_key,
                    offset,
                    len,
                    key_start,
                    pos_start,
                });
            }
            let mut pp = Vec::with_capacity(pos_pages);
            for _ in 0..pos_pages {
                let offset = read_u64(data, &mut pos)?;
                let len = read_u32(data, &mut pos)?;
                let pos_start = read_u64(data, &mut pos)?;
                if offset + len as u64 > file_len || len as usize > PAGE_BYTES {
                    return Err(invalid("position page entry out of bounds"));
                }
                pp.push(PosPageMeta {
                    offset,
                    len,
                    pos_start,
                });
            }
            if kp
                .windows(2)
                .any(|w| w[0].last_key >= w[1].first_key || w[0].pos_start > w[1].pos_start)
                || pp.windows(2).any(|w| w[0].pos_start >= w[1].pos_start)
            {
                return Err(invalid("directory pages are not in order"));
            }
            let heavy_keys = if kind == KeyKind::OrderedBytes {
                Self::decode_byte_heavy(data, &mut pos, &mut bytes, &mut charges)?;
                if outcome == Outcome::Unsupported && !bytes.heavy.is_empty() {
                    return Err(invalid("an unsupported entry holds keys"));
                }
                None
            } else if version == VERSION_WITHOUT_HEAVY_KEYS {
                None
            } else {
                let count = *data
                    .get(pos)
                    .ok_or_else(|| invalid("directory truncated"))?
                    as usize;
                pos += 1;
                if count > HEAVY_SLOTS || data.len() < pos + count * HEAVY_ENTRY {
                    return Err(invalid("heavy keys out of bounds"));
                }
                charges.push(INDEX_DIRECTORIES.charge(count * HEAVY_ENTRY));
                let mut keys = Vec::with_capacity(count);
                for _ in 0..count {
                    let key = read_u64(data, &mut pos)? as i64;
                    keys.push((key, read_u64(data, &mut pos)?));
                }
                if keys.windows(2).any(|w| w[0].0 >= w[1].0) {
                    return Err(invalid("heavy keys are not in order"));
                }
                if outcome == Outcome::Unsupported && !keys.is_empty() {
                    return Err(invalid("an unsupported entry holds keys"));
                }
                Some(keys)
            };
            columns.push(ColumnDirectory {
                column,
                identity,
                n_keys,
                n_positions,
                key_pages: kp,
                pos_pages: pp,
                heavy_keys,
                kind,
                outcome,
                domain,
                components,
                bytes,
            });
        }
        if pos != data.len() {
            return Err(invalid("directory has trailing bytes"));
        }
        Ok((
            Self {
                generation,
                version,
                columns,
            },
            charges,
        ))
    }

    /// A version 6 entry's identity, kind, outcome and components, the
    /// first component also as `column` and `domain`. An unknown kind,
    /// outcome or domain is refused, and the volume is scanned
    #[allow(clippy::type_complexity)]
    fn decode_head(
        data: &[u8],
        pos: &mut usize,
    ) -> std::io::Result<(
        u32,
        u64,
        KeyKind,
        Outcome,
        Option<Domain>,
        Vec<(u32, Domain)>,
    )> {
        if data.len() < *pos + ENTRY_HEAD {
            return Err(invalid("directory truncated"));
        }
        let identity = read_u64(data, pos)?;
        let kind = KeyKind::from_code(data[*pos]).ok_or_else(|| invalid("key kind unknown"))?;
        let outcome =
            Outcome::from_code(data[*pos + 1]).ok_or_else(|| invalid("entry outcome unknown"))?;
        *pos += 2;
        let count = read_u32(data, pos)? as usize;
        // An ordered i64 key has exactly one component, ordered bytes one or more
        let fits = match kind {
            KeyKind::OrderedI64 => count == 1,
            KeyKind::OrderedBytes => count >= 1,
        };
        if !fits || data.len().saturating_sub(*pos) / COMPONENT_ENTRY < count {
            return Err(invalid("components do not fit the key kind"));
        }
        let mut components = Vec::with_capacity(count);
        for _ in 0..count {
            let column = read_u32(data, pos)?;
            let domain = Domain::from_code(data[*pos]).ok_or_else(|| invalid("domain unknown"))?;
            *pos += 1;
            components.push((column, domain));
        }
        let (column, domain) = components[0];
        Ok((column, identity, kind, outcome, Some(domain), components))
    }

    /// The key page entries of an ordered-bytes entry: their boundaries'
    /// bytes are counted first, so the arena is charged before it is made
    fn decode_byte_pages(
        data: &[u8],
        pos: &mut usize,
        pages: usize,
        file_len: u64,
        charges: &mut Vec<Held>,
    ) -> std::io::Result<BytePages> {
        let mut scan = *pos;
        let mut bound_bytes = 0usize;
        for _ in 0..pages {
            for _ in 0..2 {
                let len = data
                    .get(scan..scan + 2)
                    .map(|b| u16::from_le_bytes([b[0], b[1]]) as usize)
                    .ok_or_else(|| invalid("directory truncated"))?;
                bound_bytes += len;
                scan += 2 + len;
            }
            scan += BYTE_DIR_ENTRY - 4;
            if scan > data.len() {
                return Err(invalid("directory shorter than its page counts"));
            }
        }
        charges.push(
            INDEX_DIRECTORIES.charge(bound_bytes + pages * std::mem::size_of::<BytePageMeta>()),
        );
        let mut bytes = BytePages {
            arena: Vec::with_capacity(bound_bytes),
            pages: Vec::with_capacity(pages),
            heavy: Vec::new(),
        };
        for _ in 0..pages {
            let mut bound = || -> std::io::Result<(u32, u16)> {
                let len = u16::from_le_bytes([data[*pos], data[*pos + 1]]) as usize;
                *pos += 2;
                let span = bytes.push_bytes(&data[*pos..*pos + len]);
                *pos += len;
                Ok(span)
            };
            let lower = bound()?;
            let upper = bound()?;
            let offset = read_u64(data, pos)?;
            let len = read_u32(data, pos)?;
            let key_start = read_u64(data, pos)?;
            let pos_start = read_u64(data, pos)?;
            if offset + len as u64 > file_len || len as usize > PAGE_BYTES {
                return Err(invalid("key page entry out of bounds"));
            }
            bytes.pages.push(BytePageMeta {
                lower,
                upper,
                offset,
                len,
                key_start,
                pos_start,
            });
        }
        let ordered = (0..pages).all(|p| bytes.lower(p) <= bytes.upper(p))
            && (1..pages).all(|p| {
                bytes.upper(p - 1) < bytes.lower(p)
                    && bytes.page(p - 1).pos_start <= bytes.page(p).pos_start
            });
        if !ordered {
            return Err(invalid("directory pages are not in order"));
        }
        Ok(bytes)
    }

    /// The heavy keys of an ordered-bytes entry, into its arena
    fn decode_byte_heavy(
        data: &[u8],
        pos: &mut usize,
        bytes: &mut BytePages,
        charges: &mut Vec<Held>,
    ) -> std::io::Result<()> {
        let count = *data
            .get(*pos)
            .ok_or_else(|| invalid("directory truncated"))? as usize;
        *pos += 1;
        if count > HEAVY_SLOTS {
            return Err(invalid("heavy keys out of bounds"));
        }
        let mut scan = *pos;
        let mut key_bytes = 0usize;
        for _ in 0..count {
            let len = data
                .get(scan..scan + 2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]) as usize)
                .ok_or_else(|| invalid("heavy keys out of bounds"))?;
            key_bytes += len;
            scan += 2 + len + 8;
        }
        if scan > data.len() {
            return Err(invalid("heavy keys out of bounds"));
        }
        charges.push(
            INDEX_DIRECTORIES.charge(key_bytes + count * std::mem::size_of::<(u32, u16, u64)>()),
        );
        bytes.arena.reserve_exact(key_bytes);
        bytes.heavy.reserve_exact(count);
        for _ in 0..count {
            let len = u16::from_le_bytes([data[*pos], data[*pos + 1]]) as usize;
            *pos += 2;
            let (at, len) = bytes.push_bytes(&data[*pos..*pos + len]);
            *pos += len as usize;
            let count = read_u64(data, pos)?;
            bytes.heavy.push((at, len, count));
        }
        let mut keys = bytes.heavy();
        let mut previous = keys.next().map(|(key, _)| key);
        for (key, _) in keys {
            if previous.is_some_and(|p| p >= key) {
                return Err(invalid("heavy keys are not in order"));
            }
            previous = Some(key);
        }
        Ok(())
    }
}

/// An entry's components as the directory records them: its own list, or
/// the one column of an entry read from an older file
pub(super) fn entry_components(c: &ColumnDirectory) -> impl Iterator<Item = (u32, u8)> + '_ {
    let single = c
        .components
        .is_empty()
        .then(|| (c.column, c.domain.map_or(0, Domain::code)));
    single.into_iter().chain(
        c.components
            .iter()
            .map(|&(column, domain)| (column, domain.code())),
    )
}

fn read_u64(data: &[u8], pos: &mut usize) -> std::io::Result<u64> {
    let end = *pos + 8;
    let bytes = data.get(*pos..end).ok_or_else(|| invalid("truncated"))?;
    *pos = end;
    Ok(u64::from_le_bytes(bytes.try_into().expect("8 bytes")))
}

fn read_u32(data: &[u8], pos: &mut usize) -> std::io::Result<u32> {
    let end = *pos + 4;
    let bytes = data.get(*pos..end).ok_or_else(|| invalid("truncated"))?;
    *pos = end;
    Ok(u32::from_le_bytes(bytes.try_into().expect("4 bytes")))
}

/// Rewrites a built side file in the version 5 layout, the format of the
/// release before the current one, as a database upgraded from that
/// release holds beside its volumes: a test's way to give a volume a side
/// file of an older format
#[cfg(any(test, feature = "test-failpoints"))]
pub fn rewrite_as_legacy(path: &Path) {
    rewrite_in_legacy_layout(path, VERSION_WITH_HEAVY_KEYS)
}

/// Rewrites a built file of ordered i64 entries in the version 5
/// layout, or the version 4 one without heavy keys, as the releases
/// before the current version wrote them
#[cfg(any(test, feature = "test-failpoints"))]
pub(super) fn rewrite_in_legacy_layout(path: &Path, version: u32) {
    let mut bytes = std::fs::read(path).unwrap();
    let footer = bytes.len() - FOOTER_LEN as usize;
    let dir_offset = u64::from_le_bytes(bytes[footer..footer + 8].try_into().unwrap());
    let dir_len = u32::from_le_bytes(bytes[footer + 8..footer + 12].try_into().unwrap());
    let start = dir_offset as usize;
    let (directory, _) = Directory::decode(
        VERSION,
        0,
        &bytes[start..start + dir_len as usize],
        dir_offset,
    )
    .unwrap();
    let mut dir = (directory.columns.len() as u32).to_le_bytes().to_vec();
    for c in &directory.columns {
        dir.extend_from_slice(&c.column.to_le_bytes());
        dir.push(KEY_I64);
        dir.extend_from_slice(&c.identity.to_le_bytes());
        dir.extend_from_slice(&c.n_keys.to_le_bytes());
        dir.extend_from_slice(&c.n_positions.to_le_bytes());
        dir.extend_from_slice(&(c.key_pages.len() as u32).to_le_bytes());
        dir.extend_from_slice(&(c.pos_pages.len() as u32).to_le_bytes());
        for p in &c.key_pages {
            for v in [p.first_key as u64, p.last_key as u64, p.offset] {
                dir.extend_from_slice(&v.to_le_bytes());
            }
            dir.extend_from_slice(&p.len.to_le_bytes());
            dir.extend_from_slice(&p.key_start.to_le_bytes());
            dir.extend_from_slice(&p.pos_start.to_le_bytes());
        }
        for p in &c.pos_pages {
            dir.extend_from_slice(&p.offset.to_le_bytes());
            dir.extend_from_slice(&p.len.to_le_bytes());
            dir.extend_from_slice(&p.pos_start.to_le_bytes());
        }
        if version == VERSION_WITH_HEAVY_KEYS {
            let heavy = c.heavy_keys.as_deref().unwrap_or_default();
            dir.push(heavy.len() as u8);
            for (key, count) in heavy {
                dir.extend_from_slice(&key.to_le_bytes());
                dir.extend_from_slice(&count.to_le_bytes());
            }
        }
    }
    bytes.truncate(start);
    bytes[4..8].copy_from_slice(&version.to_le_bytes());
    let crc = crc32fast::hash(&dir);
    let len = dir.len() as u32;
    bytes.extend_from_slice(&dir);
    bytes.extend_from_slice(&dir_offset.to_le_bytes());
    bytes.extend_from_slice(&len.to_le_bytes());
    bytes.extend_from_slice(&crc.to_le_bytes());
    bytes.extend_from_slice(&MAGIC);
    std::fs::write(path, bytes).unwrap();
}
