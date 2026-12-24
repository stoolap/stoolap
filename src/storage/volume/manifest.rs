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

//! Table manifest: the source of truth for a table's segment state.
//!
//! The manifest tracks which immutable segments (frozen volumes) exist for a
//! table, along with a tombstone set of cold row_ids that have been deleted
//! or superseded by hot buffer versions.
//!
//! # Persistence
//!
//! The manifest is written atomically (tmp + rename) to a single file
//! per table. On recovery, the manifest is loaded first, then segments
//! are loaded from the paths recorded in the manifest.

use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::common::{KeyMap, KeySet};
use parking_lot::RwLock;

use crate::storage::mvcc::next_write_order;
use crate::storage::mvcc::version_store::EVERY_WRITE;

/// The pending tombstones a read sees: those of the transaction `txn_id`
/// made by the write order `cut`
#[derive(Clone, Copy, Debug)]
pub struct Pending {
    pub txn_id: i64,
    pub cut: i64,
}

impl Pending {
    /// Every pending tombstone of `txn_id`
    pub fn of(txn_id: i64) -> Self {
        Self {
            txn_id,
            cut: EVERY_WRITE,
        }
    }
}

use crate::common::SmartString;
use crate::core::{Result, Value};

use super::writer::FrozenVolume;

/// A cold segment: immutable volume + pre-computed column mapping.
/// The mapping is computed once at registration (seal/compaction/load) and
/// recomputed on ALTER TABLE. No per-scan computation, no lock contention.
#[derive(Clone)]
pub struct ColdSegment {
    pub volume: Arc<FrozenVolume>,
    pub mapping: super::writer::ColumnMapping,
    /// Schema version when this volume was created. Used with dropped_columns
    /// to correctly mask stale data only from volumes older than a column drop.
    pub schema_version: u64,
    /// Per-row visibility bitmap: bit i is set when row i is the authoritative
    /// (newest) version across all overlapping volumes. None when this is the
    /// only segment (all rows visible) or when there is no overlap.
    /// Arc so ColdSegment::clone() is O(1) — scanners share the same bitmap.
    pub visible: Option<Arc<Vec<u64>>>,
    /// Sorted positions of copies a seal built that never got authority, the
    /// manifest's entry for this segment, their bits always clear in
    /// `visible`; None when every copy has authority
    pub dead: Option<Arc<[u32]>>,
    /// Keeps the file alive for captured readers and follows table renames.
    /// Acquired before registration; absent for a database without files.
    pub file: Option<Arc<super::writer::VolumeFile>>,
    /// The volume's secondary index side file, opened before registration
    /// and released with the segment's last holder; absent for an
    /// uncovered volume
    pub side: Option<Arc<super::secondary::IndexFile>>,
    /// The commit that published the volume's rows, which a read sees them
    /// by; None once every reader sees them, as for a seal's volume
    pub born: Option<i64>,
}

impl ColdSegment {
    /// The side file that may serve `def` for `capability`: the key's
    /// column is resolved through this segment's captured mapping alone,
    /// the volume must store it in the key's domain, and the attached side
    /// file must hold the definition's entry over that physical column.
    /// None sends the volume through the scan.
    pub fn side_for(
        &self,
        def: &super::side_index::SideIndexDef,
        capability: super::side_index::Capability,
    ) -> Option<&Arc<super::secondary::IndexFile>> {
        let side = self.side.as_ref()?;
        let entry = side.directory().entry(def.identity)?;
        let recorded = entry.components.len().max(1);
        if entry.outcome != super::side_index::Outcome::Built
            || entry.kind != def.kind
            || !entry.kind.provides(capability)
            || recorded != def.components.len()
        {
            return None;
        }
        for (at, component) in def.components.iter().enumerate() {
            let column = self.physical_column(component.column as usize)?;
            let stored = self.volume.meta.column_types.get(column).copied()?;
            if super::side_index::Domain::of(stored) != Some(component.domain) {
                return None;
            }
            // Its keys are nanoseconds, not the words a lookup resolves to
            if self.volume.meta.legacy_timestamps.contains(&column) {
                return None;
            }
            // A version 6 entry records its components' domains; an older
            // one is taken at the volume's
            let (held, domain) = match entry.components.get(at) {
                Some(&(held, domain)) => (held, Some(domain)),
                None => (entry.column, entry.domain),
            };
            if held as usize != column || domain.is_some_and(|d| d != component.domain) {
                return None;
            }
        }
        Some(side)
    }

    /// The physical column holding schema column `column` in this volume,
    /// through the captured mapping; None for a default or an unmapped one
    pub fn physical_column(&self, column: usize) -> Option<usize> {
        match self.mapping.sources.get(column) {
            Some(super::writer::ColSource::Volume(physical)) => Some(*physical),
            Some(super::writer::ColSource::Default(_)) => None,
            None if self.mapping.is_identity && column < self.volume.columns.len() => Some(column),
            None => None,
        }
    }

    /// Check whether row at position `idx` in this volume is the authoritative
    /// (newest) copy across all overlapping volumes.
    #[inline]
    pub fn is_visible(&self, idx: usize) -> bool {
        match &self.visible {
            None => true,
            Some(bits) => (bits[idx >> 6] >> (idx & 63)) & 1 == 1,
        }
    }

    /// Whether the copy at `idx` is one a seal built that never got authority
    #[inline]
    pub fn is_dead(&self, idx: usize) -> bool {
        self.dead
            .as_ref()
            .is_some_and(|dead| dead.binary_search(&(idx as u32)).is_ok())
    }

    /// The position of `row_id`'s copy in this volume, when that copy has
    /// authority
    #[inline]
    pub fn locate_authoritative(&self, row_id: i64) -> Option<usize> {
        self.volume.locate(row_id).filter(|&idx| !self.is_dead(idx))
    }
}

/// Row `idx` of `vol` through `mapping`, only the columns `needed` marks
/// read, the others null
fn row_of(
    vol: &FrozenVolume,
    idx: usize,
    mapping: &super::writer::ColumnMapping,
    needed: Option<&[bool]>,
) -> std::io::Result<crate::core::Row> {
    match (needed, mapping.is_identity) {
        (None, true) => vol.get_row(idx),
        (None, false) => vol.get_row_mapped(idx, mapping),
        (Some(needed), true) => vol.get_row_needed(idx, needed),
        (Some(needed), false) => vol.get_row_mapped_needed(idx, mapping, needed),
    }
}

/// A bitmap over `row_count` rows with every bit set but `dead`'s
fn bits_without(row_count: usize, dead: &[u32]) -> Vec<u64> {
    let mut bits = vec![!0u64; row_count.div_ceil(64)];
    if !row_count.is_multiple_of(64) {
        bits[row_count / 64] = (1u64 << (row_count % 64)) - 1;
    }
    clear_dead(&mut bits, dead);
    bits
}

/// One built unique index of a volume: its column set and its entries
type BuiltUniqueIndex = (Vec<usize>, Arc<Vec<super::writer::UniqueEntry>>);

/// Gives `into` every unique index `from` has built that `into` has not,
/// sharing the entries; the guards are never held together
fn merge_unique_indices(into: &FrozenVolume, from: &FrozenVolume) {
    if Arc::ptr_eq(&into.unique_indices, &from.unique_indices) {
        return;
    }
    let built: smallvec::SmallVec<[BuiltUniqueIndex; 2]> = from
        .unique_indices
        .read()
        .iter()
        .map(|(key, entries)| (key.clone(), Arc::clone(entries)))
        .collect();
    if built.is_empty() {
        return;
    }
    let mut own = into.unique_indices.write();
    for (key, entries) in built {
        own.entry(key).or_insert(entries);
    }
}

fn clear_dead(bits: &mut [u64], dead: &[u32]) {
    for &pos in dead {
        let pos = pos as usize;
        bits[pos >> 6] &= !(1u64 << (pos & 63));
    }
}

/// Each segment's (id, smallest row id, largest row id), newest first, with
/// the segment map and the tombstones of the same moment
pub type BoundedColdSnapshot = (
    Vec<(u64, i64, i64)>,
    Arc<KeyMap<u64, ColdSegment>>,
    Arc<KeyMap<i64, u64>>,
);

/// Whether a reader sees the commit with the given sequence
pub(crate) type SeesCommit<'a> = &'a dyn Fn(u64) -> bool;

/// Consistent segment order, visibility and tombstones for cold reads.
/// Captured segments keep their file owners alive across compaction.
pub struct ColdSnapshot {
    pub seg_ids: smallvec::SmallVec<[u64; 4]>,
    pub segs: Arc<KeyMap<u64, ColdSegment>>,
    pub ts: Arc<KeyMap<i64, u64>>,
}

impl ColdSnapshot {
    pub(super) fn file(&self, seg_id: u64) -> Option<&Arc<super::writer::VolumeFile>> {
        self.segs.get(&seg_id)?.file.as_ref()
    }

    /// Captured volumes, newest first.
    pub(super) fn volumes(&self) -> impl Iterator<Item = (u64, &ColdSegment)> {
        self.seg_ids
            .iter()
            .filter_map(|&id| self.segs.get(&id).map(|cs| (id, cs)))
    }
}

// Manifest file magic: "STMF" (SToolap ManiFest)
const MANIFEST_MAGIC: [u8; 4] = *b"STMF";
const MANIFEST_VERSION: u32 = 9;
/// The last version without the table's id, still read
const MANIFEST_VERSION_V8: u32 = 8;
/// The last version without file identities and with a CRC-32 IEEE, still read
const MANIFEST_VERSION_V7: u32 = 7;
/// The last version without dead copies, still read
const MANIFEST_VERSION_V6: u32 = 6;
/// A segment entry's fixed fields before V8
const SEGMENT_FIELDS_V7: usize = 56;
/// A V8 segment entry: the V7 fields, then the file identity (whether it
/// is known, the section table CRC, the length and the nonce)
const SEGMENT_ENTRY_V8: usize = SEGMENT_FIELDS_V7 + 24;

/// The manifest's checksum: CRC-32C from V8, CRC-32 IEEE before
fn manifest_crc(version: u32, payload: &[u8]) -> u32 {
    if version >= MANIFEST_VERSION_V8 {
        crc32c::crc32c(payload)
    } else {
        crc32fast::hash(payload)
    }
}

/// A table's identity, given once when the table is created; its files
/// live in the directory named after it, whatever the table is called
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TableId(std::num::NonZeroU128);

impl TableId {
    /// A new random id
    pub fn generate() -> Self {
        let bits = std::num::NonZeroU128::new(rand::random::<u128>());
        Self(bits.unwrap_or(std::num::NonZeroU128::MIN))
    }

    /// The id with these bits, None for zero
    pub fn from_bits(bits: u128) -> Option<Self> {
        std::num::NonZeroU128::new(bits).map(Self)
    }

    pub fn to_bits(self) -> u128 {
        self.0.get()
    }

    /// The id a directory name spells, as `Display` writes it
    pub fn parse(name: &str) -> Option<Self> {
        if name.len() != 32 || !name.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            return None;
        }
        u128::from_str_radix(name, 16)
            .ok()
            .and_then(Self::from_bits)
    }
}

impl std::fmt::Display for TableId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:032x}", self.0.get())
    }
}

/// Metadata for a single immutable segment (frozen volume).
#[derive(Debug, Clone)]
pub struct SegmentMeta {
    /// Unique segment identifier (monotonically increasing).
    pub segment_id: u64,
    /// Path to the segment file on disk (relative to volume dir).
    pub file_path: PathBuf,
    /// Number of rows in this segment.
    pub row_count: usize,
    /// Minimum row_id in this segment.
    pub min_row_id: i64,
    /// Maximum row_id in this segment.
    pub max_row_id: i64,
    /// WAL LSN at which this segment was created (for recovery).
    pub creation_lsn: u64,
    /// Commit sequence at which this volume was sealed. Used to gate compaction:
    /// volumes sealed past what every open snapshot and view sees are not compacted.
    /// Old volumes (pre-tracking) have seal_seq=0, treated as "always safe".
    pub seal_seq: u64,
    /// Schema version when this segment was created. Used with dropped_columns
    /// to correctly mask stale data only from volumes older than a column drop.
    pub schema_version: u64,
}

/// The manifest for a single table: tracks its live segments.
///
/// This is the source of truth for what segments exist. The committed
/// tombstones live in the segment manager's map alone and are written with
/// the manifest; they are not a field here.
#[derive(Debug, Clone)]
pub struct TableManifest {
    /// Table name.
    pub table_name: SmartString,
    /// The table's id (V9); None for a table created before ids, whose
    /// directory is named after the table
    pub table_id: Option<TableId>,
    /// Live segments (ordered by segment_id, oldest first).
    pub segments: Vec<SegmentMeta>,
    /// Next segment ID to assign.
    pub next_segment_id: u64,
    /// WAL LSN of the last checkpoint that included this manifest.
    pub checkpoint_lsn: u64,
    /// Column rename history: (old_name, new_name) pairs.
    /// Applied as aliases to cold volumes on load so pre-rename data
    /// is visible through the new schema column name.
    pub column_renames: Vec<(SmartString, SmartString)>,
    /// Columns that have been dropped (and possibly re-added with same name).
    /// Each entry is (column_name, schema_version_at_drop). Old volumes sealed
    /// before the drop (schema_version <= drop_version) have stale data masked.
    /// Cleared during compaction (new volumes don't have stale data).
    pub dropped_columns: Vec<(SmartString, u64)>,
    /// Per segment, the sorted positions of copies a seal built that never
    /// got authority: no reader sees them. Absent for a fully authoritative
    /// segment, and gone with the segment.
    pub dead_copies: KeyMap<u64, Arc<[u32]>>,
    /// Per segment, the identity of the V5 file it was written to (V8); an
    /// open refuses a file that is not that one
    pub identities: KeyMap<u64, super::writer::FileIdentity>,
}

impl TableManifest {
    /// Create an empty manifest for a table.
    pub fn new(table_name: &str) -> Self {
        Self {
            table_name: SmartString::from(table_name),
            table_id: None,
            segments: Vec::new(),
            next_segment_id: 1,
            checkpoint_lsn: 0,
            column_renames: Vec::new(),
            dropped_columns: Vec::new(),
            dead_copies: KeyMap::default(),
            identities: KeyMap::default(),
        }
    }

    /// Allocate a new segment ID.
    #[cfg(test)]
    pub fn allocate_segment_id(&mut self) -> u64 {
        let id = self.next_segment_id;
        self.next_segment_id += 1;
        id
    }

    /// Add a segment to the manifest.
    pub fn add_segment(&mut self, meta: SegmentMeta) {
        self.segments.push(meta);
    }

    /// Remove segments by ID (after compaction).
    pub fn remove_segments(&mut self, ids: &[u64]) {
        let id_set: KeySet<u64> = ids.iter().copied().collect();
        self.segments.retain(|s| !id_set.contains(&s.segment_id));
        self.dead_copies.retain(|id, _| !id_set.contains(id));
    }

    /// Serialize the manifest with the table's committed tombstones, as
    /// (row_id, commit_seq), to bytes (V6 format).
    pub fn serialize(&self, tombstones: &KeyMap<i64, u64>) -> io::Result<Vec<u8>> {
        let mut buf = Vec::with_capacity(256);

        // Header
        buf.write_all(&MANIFEST_MAGIC)?;
        buf.write_all(&MANIFEST_VERSION.to_le_bytes())?;
        buf.write_all(&self.next_segment_id.to_le_bytes())?;
        buf.write_all(&self.checkpoint_lsn.to_le_bytes())?;

        // Table name
        let name_bytes = self.table_name.as_bytes();
        buf.write_all(&(name_bytes.len() as u32).to_le_bytes())?;
        buf.write_all(name_bytes)?;
        buf.write_all(&self.table_id.map_or(0, TableId::to_bits).to_le_bytes())?;

        // Segments
        buf.write_all(&(self.segments.len() as u32).to_le_bytes())?;
        for seg in &self.segments {
            buf.write_all(&(SEGMENT_ENTRY_V8 as u32).to_le_bytes())?;
            buf.write_all(&seg.segment_id.to_le_bytes())?;
            buf.write_all(&(seg.row_count as u64).to_le_bytes())?;
            buf.write_all(&seg.min_row_id.to_le_bytes())?;
            buf.write_all(&seg.max_row_id.to_le_bytes())?;
            buf.write_all(&seg.creation_lsn.to_le_bytes())?;
            buf.write_all(&seg.seal_seq.to_le_bytes())?;
            buf.write_all(&seg.schema_version.to_le_bytes())?;
            let identity = self.identities.get(&seg.segment_id);
            buf.write_all(&[u8::from(identity.is_some()), 0, 0, 0])?;
            buf.write_all(&identity.map_or(0, |i| i.table_crc).to_le_bytes())?;
            buf.write_all(&identity.map_or(0, |i| i.len).to_le_bytes())?;
            buf.write_all(&identity.map_or(0, |i| i.nonce).to_le_bytes())?;

            // File path as UTF-8 string
            let path_str = seg.file_path.to_string_lossy();
            let path_bytes = path_str.as_bytes();
            buf.write_all(&(path_bytes.len() as u32).to_le_bytes())?;
            buf.write_all(path_bytes)?;
        }

        // The rest in one reservation: tombstones, renames, drops and the CRC
        let renames: usize = self
            .column_renames
            .iter()
            .map(|(o, n)| 4 + o.len() + n.len())
            .sum();
        let drops: usize = self.dropped_columns.iter().map(|(n, _)| 10 + n.len()).sum();
        let dead: usize = self.dead_copies.values().map(|p| 12 + p.len() * 4).sum();
        buf.reserve(8 + tombstones.len() * 16 + 4 + renames + 4 + drops + 4 + dead + 4);

        // Tombstones: (row_id, commit_seq) pairs, in no set order
        buf.write_all(&(tombstones.len() as u64).to_le_bytes())?;
        for (&row_id, &commit_seq) in tombstones {
            buf.write_all(&row_id.to_le_bytes())?;
            buf.write_all(&commit_seq.to_le_bytes())?;
        }

        // Column renames: (old_name, new_name) pairs
        buf.write_all(&(self.column_renames.len() as u32).to_le_bytes())?;
        for (old_name, new_name) in &self.column_renames {
            let ob = old_name.as_bytes();
            buf.write_all(&(ob.len() as u16).to_le_bytes())?;
            buf.write_all(ob)?;
            let nb = new_name.as_bytes();
            buf.write_all(&(nb.len() as u16).to_le_bytes())?;
            buf.write_all(nb)?;
        }

        // Dropped columns: (name, schema_version) pairs
        buf.write_all(&(self.dropped_columns.len() as u32).to_le_bytes())?;
        for (name, version) in &self.dropped_columns {
            let nb = name.as_bytes();
            buf.write_all(&(nb.len() as u16).to_le_bytes())?;
            buf.write_all(nb)?;
            buf.write_all(&version.to_le_bytes())?;
        }

        // Dead copies (V7): per segment, the positions that never got authority
        buf.write_all(&(self.dead_copies.len() as u32).to_le_bytes())?;
        for (seg_id, positions) in &self.dead_copies {
            buf.write_all(&seg_id.to_le_bytes())?;
            buf.write_all(&(positions.len() as u32).to_le_bytes())?;
            for pos in positions.iter() {
                buf.write_all(&pos.to_le_bytes())?;
            }
        }

        // Trailing CRC-32C over the entire payload
        let crc = manifest_crc(MANIFEST_VERSION, &buf);
        buf.write_all(&crc.to_le_bytes())?;

        Ok(buf)
    }

    /// Deserialize a manifest and its tombstones from bytes. Only V6 format
    /// is supported.
    pub fn deserialize(data: &[u8]) -> io::Result<StoredManifest> {
        if data.len() < 28 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "manifest too small",
            ));
        }
        if data[0..4] != MANIFEST_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid manifest magic",
            ));
        }
        let mut pos = 4;

        let version = read_u32(data, &mut pos)?;
        if !(MANIFEST_VERSION_V6..=MANIFEST_VERSION).contains(&version) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unsupported manifest version {} (expected {} to {})",
                    version, MANIFEST_VERSION_V6, MANIFEST_VERSION
                ),
            ));
        }

        // Verify trailing CRC32 before parsing the rest.
        let payload = &data[..data.len() - 4];
        let stored_crc = u32::from_le_bytes(
            data[data.len() - 4..]
                .try_into()
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "bad CRC bytes"))?,
        );
        let computed_crc = manifest_crc(version, payload);
        if stored_crc != computed_crc {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "manifest CRC mismatch: stored={:#010x}, computed={:#010x}",
                    stored_crc, computed_crc
                ),
            ));
        }

        let next_segment_id = read_u64(data, &mut pos)?;
        let checkpoint_lsn = read_u64(data, &mut pos)?;

        // Table name
        let name_len = read_u32(data, &mut pos)? as usize;
        if pos + name_len > data.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "manifest truncated at table name",
            ));
        }
        let table_name = std::str::from_utf8(&data[pos..pos + name_len])
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        pos += name_len;
        let table_id = if version >= MANIFEST_VERSION {
            let bytes = data.get(pos..pos + 16).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "manifest truncated at table id")
            })?;
            pos += 16;
            bytes
                .try_into()
                .ok()
                .and_then(|bytes| TableId::from_bits(u128::from_le_bytes(bytes)))
        } else {
            None
        };

        // Segments: fixed fields, from V8 behind their own length, then the
        // variable-length path
        let seg_count = read_u32(data, &mut pos)? as usize;
        let mut segments = Vec::with_capacity(seg_count);
        let mut identities = KeyMap::default();
        for _ in 0..seg_count {
            let entry = if version >= MANIFEST_VERSION_V8 {
                read_u32(data, &mut pos)? as usize
            } else {
                SEGMENT_FIELDS_V7
            };
            if entry < SEGMENT_FIELDS_V7 || entry > data.len() - pos {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "manifest truncated at segment",
                ));
            }
            let entry_end = pos + entry;
            let segment_id = read_u64(data, &mut pos)?;
            let row_count = read_u64(data, &mut pos)? as usize;
            let min_row_id = read_i64(data, &mut pos)?;
            let max_row_id = read_i64(data, &mut pos)?;
            let creation_lsn = read_u64(data, &mut pos)?;
            let seal_seq = read_u64(data, &mut pos)?;
            let schema_version = read_u64(data, &mut pos)?;
            if entry >= SEGMENT_ENTRY_V8 && data[pos] != 0 {
                let mut at = pos + 4;
                let table_crc = read_u32(data, &mut at)?;
                let len = read_u64(data, &mut at)?;
                let nonce = read_u64(data, &mut at)?;
                let identity = super::writer::FileIdentity {
                    len,
                    nonce,
                    table_crc,
                };
                identities.insert(segment_id, identity);
            }
            // Fields a later writer appended are skipped
            pos = entry_end;

            let path_len = read_u32(data, &mut pos)? as usize;
            if pos + path_len > data.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "manifest truncated at path",
                ));
            }
            let path_str = std::str::from_utf8(&data[pos..pos + path_len])
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            pos += path_len;

            segments.push(SegmentMeta {
                segment_id,
                file_path: PathBuf::from(path_str),
                row_count,
                min_row_id,
                max_row_id,
                creation_lsn,
                seal_seq,
                schema_version,
            });
        }

        // Last 4 bytes are CRC, so stop before them.
        let data_end = data.len() - 4;

        // Tombstones: (row_id: i64, commit_seq: u64) pairs
        let mut tombstones = Vec::new();
        if pos + 8 <= data_end {
            let tombstone_count = read_u64(data, &mut pos)? as usize;
            tombstones.reserve(tombstone_count);
            for _ in 0..tombstone_count {
                if pos + 16 > data_end {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "manifest truncated at tombstone entry",
                    ));
                }
                let row_id = read_i64(data, &mut pos)?;
                let commit_seq = read_u64(data, &mut pos)?;
                tombstones.push((row_id, commit_seq));
            }
        }

        // Column renames: (old_name, new_name) pairs
        let mut column_renames = Vec::new();
        if pos + 4 <= data_end {
            let rename_count = read_u32(data, &mut pos)? as usize;
            column_renames.reserve(rename_count);
            for _ in 0..rename_count {
                if pos + 2 > data_end {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "manifest truncated at column rename entry",
                    ));
                }
                let old_len = u16::from_le_bytes(data[pos..pos + 2].try_into().map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidData, "truncated rename old_name len")
                })?) as usize;
                pos += 2;
                if pos + old_len > data_end {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "manifest truncated at column rename old_name",
                    ));
                }
                let old_name = std::str::from_utf8(&data[pos..pos + old_len])
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                pos += old_len;
                if pos + 2 > data_end {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "manifest truncated at column rename new_name len",
                    ));
                }
                let new_len = u16::from_le_bytes(data[pos..pos + 2].try_into().map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidData, "truncated rename new_name len")
                })?) as usize;
                pos += 2;
                if pos + new_len > data_end {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "manifest truncated at column rename new_name",
                    ));
                }
                let new_name = std::str::from_utf8(&data[pos..pos + new_len])
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                pos += new_len;
                column_renames.push((SmartString::from(old_name), SmartString::from(new_name)));
            }
        }

        // Dropped columns: (name, schema_version) pairs
        let mut dropped_columns = Vec::new();
        if pos + 4 <= data_end {
            let count = read_u32(data, &mut pos)? as usize;
            for _ in 0..count {
                if pos + 2 > data_end {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "manifest truncated at dropped column entry",
                    ));
                }
                let nlen = u16::from_le_bytes(data[pos..pos + 2].try_into().map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidData, "truncated dropped col name")
                })?) as usize;
                pos += 2;
                if pos + nlen > data_end {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "manifest truncated at dropped column name",
                    ));
                }
                let name = std::str::from_utf8(&data[pos..pos + nlen])
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                pos += nlen;
                let drop_version = read_u64(data, &mut pos)?;
                dropped_columns.push((SmartString::from(name), drop_version));
            }
        }

        // Dead copies: from V7; a V6 manifest's segments are fully authoritative
        let mut dead_copies: KeyMap<u64, Arc<[u32]>> = KeyMap::default();
        if version >= MANIFEST_VERSION_V7 {
            let count = read_u32(data, &mut pos)? as usize;
            for _ in 0..count {
                let seg_id = read_u64(data, &mut pos)?;
                let n = read_u32(data, &mut pos)? as usize;
                if pos + n * 4 > data_end {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "manifest truncated at dead copies",
                    ));
                }
                let positions: Arc<[u32]> = (0..n)
                    .map(|i| {
                        let at = pos + i * 4;
                        u32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]])
                    })
                    .collect();
                pos += n * 4;
                dead_copies.insert(seg_id, positions);
            }
        }

        Ok(StoredManifest {
            manifest: Self {
                table_name: SmartString::from(table_name),
                table_id,
                segments,
                next_segment_id,
                checkpoint_lsn,
                column_renames,
                dropped_columns,
                dead_copies,
                identities,
            },
            tombstones,
        })
    }

    /// Write the manifest with the table's committed tombstones to disk
    /// atomically.
    pub fn write_to_disk(&self, path: &Path, tombstones: &KeyMap<i64, u64>) -> Result<()> {
        let data = self.serialize(tombstones).map_err(|e| {
            crate::core::Error::internal(format!("failed to serialize manifest: {}", e))
        })?;

        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| {
                crate::core::Error::internal(format!("failed to create manifest dir: {}", e))
            })?;
        }

        // Write to tmp file and fsync BEFORE rename for crash safety.
        let tmp_path = path.with_extension("manifest.tmp");
        {
            use std::io::Write;
            let mut f = std::fs::File::create(&tmp_path).map_err(|e| {
                crate::core::Error::internal(format!("failed to create manifest tmp file: {}", e))
            })?;
            f.write_all(&data).map_err(|e| {
                crate::core::Error::internal(format!("failed to write manifest: {}", e))
            })?;
            super::io::sync_ordered(&f).map_err(|e| {
                crate::core::Error::internal(format!("failed to fsync manifest: {}", e))
            })?;
        }
        std::fs::rename(&tmp_path, path).map_err(|e| {
            crate::core::Error::internal(format!("failed to rename manifest: {}", e))
        })?;
        // The full sync of the directory makes the rename durable, and
        // with it everything the publication ordered before this point.
        // Windows does not support opening directories for fsync;
        // NTFS metadata is flushed with the file's sync_all().
        #[cfg(not(windows))]
        if let Some(parent) = path.parent() {
            let d = std::fs::File::open(parent).map_err(|e| {
                crate::core::Error::internal(format!("failed to open dir for fsync: {}", e))
            })?;
            d.sync_all().map_err(|e| {
                crate::core::Error::internal(format!("failed to fsync manifest dir: {}", e))
            })?;
        }
        Ok(())
    }

    /// Read a manifest and its tombstones from disk.
    pub fn read_from_disk(path: &Path) -> Result<StoredManifest> {
        let data = std::fs::read(path)
            .map_err(|e| crate::core::Error::internal(format!("failed to read manifest: {}", e)))?;
        Self::deserialize(&data).map_err(|e| {
            crate::core::Error::internal(format!("failed to deserialize manifest: {}", e))
        })
    }
}

/// A manifest as read from disk, with the tombstones stored beside it as
/// (row_id, commit_seq). The list is for building the tombstone map at open.
#[derive(Debug)]
pub struct StoredManifest {
    pub manifest: TableManifest,
    pub tombstones: Vec<(i64, u64)>,
}

/// Makes the entries of directory `path` durable; Windows flushes them
/// with the files and opens no directory for a sync
fn sync_dir(path: &Path) -> std::io::Result<()> {
    #[cfg(not(windows))]
    std::fs::File::open(path)?.sync_all()?;
    #[cfg(windows)]
    let _ = path;
    Ok(())
}

/// Makes durable, in this order, the entries of each of `table_dirs` (a
/// manifest renamed into one), their own entries in `volume_dir`, and the
/// entry of `volume_dir` in the database directory
pub fn sync_table_directories(volume_dir: &Path, table_dirs: &[PathBuf]) -> Result<()> {
    let above = [Some(volume_dir), volume_dir.parent()];
    for dir in table_dirs
        .iter()
        .map(|dir| Some(dir.as_path()))
        .chain(above)
    {
        let Some(dir) = dir else { continue };
        sync_dir(dir).map_err(|e| {
            crate::core::Error::internal(format!("failed to sync {}: {e}", dir.display()))
        })?;
    }
    Ok(())
}

/// The directory under `volume_dir` whose manifest is of table
/// `table_name`, as the manifest was last written: a table created with an
/// id keeps its files under the id, not its name
pub fn table_dir_named(volume_dir: &Path, table_name: &str) -> Option<PathBuf> {
    let entries = std::fs::read_dir(volume_dir).ok()?;
    entries.flatten().map(|entry| entry.path()).find(|dir| {
        TableManifest::read_from_disk(&dir.join("manifest.bin"))
            .is_ok_and(|stored| stored.manifest.table_name.eq_ignore_ascii_case(table_name))
    })
}

#[cfg(test)]
thread_local! {
    /// Entries a tombstone cleanup looked at on this thread
    static CLEANUP_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Rows a visibility computation read on this thread
    static VISIBILITY_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[inline]
fn count_visibility_visits(_rows: usize) {
    #[cfg(test)]
    VISIBILITY_VISITS.with(|v| v.set(v.get() + _rows));
}

#[inline]
fn count_cleanup_visit() {
    #[cfg(test)]
    CLEANUP_VISITS.with(|v| v.set(v.get() + 1));
}

/// Removes the tombstones `doomed` accepts. The candidates are walked when
/// they have fewer buckets than the map, else the map is. A shared map is
/// first searched and copied only when something goes; a map held alone is
/// walked once. Returns whether anything went.
fn remove_tombstones_where<I: Iterator<Item = i64>>(
    ts: &mut Arc<KeyMap<i64, u64>>,
    candidates_capacity: usize,
    candidates: impl Fn() -> I,
    doomed: impl Fn(i64, u64) -> bool,
) -> bool {
    let hit = |map: &KeyMap<i64, u64>, rid: i64| {
        count_cleanup_visit();
        map.get(&rid).is_some_and(|&seq| doomed(rid, seq))
    };
    let walk_candidates = candidates_capacity < ts.capacity();
    if Arc::get_mut(ts).is_none() {
        let any = if walk_candidates {
            candidates().any(|rid| hit(ts, rid))
        } else {
            ts.iter().any(|(&rid, &seq)| {
                count_cleanup_visit();
                doomed(rid, seq)
            })
        };
        if !any {
            return false;
        }
    }
    let map = Arc::make_mut(ts);
    let before = map.len();
    if walk_candidates {
        for rid in candidates() {
            if hit(map, rid) {
                map.remove(&rid);
            }
        }
    } else {
        map.retain(|&rid, &mut seq| {
            count_cleanup_visit();
            !doomed(rid, seq)
        });
    }
    map.len() != before
}

/// Recompute the visibility bitmaps for all segments in `segments`, ordered
/// as `seg_order` (ascending), `bounds` the id range of each from the
/// manifest: every segment masked by the live copies of the segments after it
fn compute_visibility_bitmaps(
    seg_order: &[u64],
    bounds: &crate::common::KeyMap<u64, (i64, i64)>,
    segments: &mut crate::common::KeyMap<u64, ColdSegment>,
) {
    mask_segments(seg_order, |_| true, bounds, segments);
}

/// The visibility of a compaction's `outputs` in `segments`, ordered as
/// `seg_order` (ascending), `bounds` the id range of each from the manifest:
/// each output masked by the live copies of the segments after it. The
/// others keep theirs: the batch is closed over overlap and no copy outside
/// it outlives a tombstone it applies, so nothing that masked them is gone
fn mask_outputs(
    seg_order: &[u64],
    outputs: &[u64],
    bounds: &crate::common::KeyMap<u64, (i64, i64)>,
    segments: &mut crate::common::KeyMap<u64, ColdSegment>,
) {
    mask_segments(
        seg_order,
        |seg_id| outputs.contains(seg_id),
        bounds,
        segments,
    );
    debug_assert!(
        same_as_full_pass(seg_order, bounds, segments),
        "a compaction's publication changed a bitmap the full pass would set otherwise"
    );
}

/// A segment's volume and dead positions, taken out of the map for a pass
type HeldCopies = Option<(Arc<FrozenVolume>, Option<Arc<[u32]>>)>;

/// Sets the visibility of each segment of `seg_order` that `target` names:
/// its dead positions, and each position whose id a later segment holds a
/// live copy of. Only rows where a target's id range meets another segment's
/// are read, each a bounded number of times however many segments overlap.
/// A dead copy takes no part in precedence; an untouched target keeps no bitmap
fn mask_segments(
    seg_order: &[u64],
    target: impl Fn(&u64) -> bool,
    bounds: &crate::common::KeyMap<u64, (i64, i64)>,
    segments: &mut crate::common::KeyMap<u64, ColdSegment>,
) {
    let held: Vec<HeldCopies> = (seg_order.iter())
        .map(|id| (segments.get(id)).map(|cs| (Arc::clone(&cs.volume), cs.dead.clone())))
        .collect();
    let ranges: Vec<Option<(i64, i64)>> = (seg_order.iter().zip(&held))
        .map(|(id, held)| {
            let (volume, _) = held.as_ref()?;
            bounds.get(id).copied().or_else(|| volume.id_bounds())
        })
        .collect();
    let targets: Vec<bool> = seg_order.iter().map(&target).collect();
    // Per position: the parts of its range a later segment shares, read when
    // it is a target, and the parts an earlier target shares, where its live
    // copies can hide one
    let newer: Vec<Box<[(i64, i64)]>> = (0..seg_order.len())
        .map(|p| match targets[p] {
            true => covered(ranges[p], ranges[p + 1..].iter().flatten().copied()),
            false => Box::default(),
        })
        .collect();
    let older: Vec<Box<[(i64, i64)]>> = (0..seg_order.len())
        .map(|p| {
            covered(
                ranges[p],
                (0..p).filter(|&q| targets[q]).filter_map(|q| ranges[q]),
            )
        })
        .collect();
    let mut bits: Vec<Option<Vec<u64>>> = (held.iter().zip(&targets))
        .map(|(held, &is_target)| {
            let (volume, dead) = held.as_ref().filter(|_| is_target)?;
            (dead.as_deref()).map(|dead| bits_without(volume.meta.row_count, dead))
        })
        .collect();
    let mut shared = (held.iter().enumerate())
        .filter(|&(p, _)| !newer[p].is_empty() || !older[p].is_empty())
        .filter_map(|(_, held)| held.as_ref())
        .peekable();
    if shared.peek().is_some() {
        if shared.all(|(volume, _)| ascends(volume)) {
            merge_copies(&held, &newer, &older, &mut bits);
        } else {
            hash_copies(&held, &newer, &older, &mut bits);
        }
    }
    for ((seg_id, &is_target), bits) in seg_order.iter().zip(&targets).zip(bits) {
        if is_target && let Some(cs) = segments.get_mut(seg_id) {
            cs.visible = bits.map(Arc::new);
        }
    }
}

/// Masks the targets when every volume sharing ids holds them ascending: one
/// merge of their shared rows, by id and newest copy first, with no set
fn merge_copies(
    held: &[HeldCopies],
    newer: &[Box<[(i64, i64)]>],
    older: &[Box<[(i64, i64)]>],
    bits: &mut [Option<Vec<u64>>],
) {
    use std::cmp::Reverse;
    // Per position: the row slices its shared parts cut, and where it stands
    let mut slices: Vec<Vec<(usize, usize)>> = Vec::with_capacity(held.len());
    let mut at = vec![(0usize, 0usize); held.len()];
    let mut heap = std::collections::BinaryHeap::new();
    for (p, held) in held.iter().enumerate() {
        let mut rows = Vec::new();
        if let Some((volume, _)) = held {
            let ids = &volume.meta.row_ids;
            for (lo, hi) in merged(newer[p].iter().chain(&older[p]).copied().collect()) {
                let start = ids.first_at_least(0..ids.len(), lo);
                let end = hi
                    .checked_add(1)
                    .map_or(ids.len(), |past| ids.first_at_least(0..ids.len(), past));
                if start < end {
                    rows.push((start, end));
                }
            }
            if let Some(&(start, _)) = rows.first() {
                at[p] = (0, start);
                heap.push(Reverse((ids.at(start), Reverse(p))));
            }
        }
        slices.push(rows);
    }
    let (mut current, mut newer_live) = (None, false);
    while let Some(Reverse((id, Reverse(p)))) = heap.pop() {
        count_visibility_visits(1);
        let Some((volume, dead)) = &held[p] else {
            continue;
        };
        let (slice, pos) = at[p];
        if current != Some(id) {
            (current, newer_live) = (Some(id), false);
        }
        // Only a target reads a later segment's parts
        if newer_live && !newer[p].is_empty() {
            hide(&mut bits[p], volume.meta.row_count, pos);
        }
        if dead
            .as_deref()
            .is_none_or(|dead| dead.binary_search(&(pos as u32)).is_err())
        {
            newer_live = true;
        }
        // Rows below every other cursor's id have no other copy: skipped
        let Some(&Reverse((least, _))) = heap.peek() else {
            break;
        };
        let ids = &volume.meta.row_ids;
        let mut next = None;
        for (s, &(start, end)) in slices[p].iter().enumerate().skip(slice) {
            let from = if s == slice { pos + 1 } else { start };
            let skip = skip_below(ids, from..end, least);
            if skip < end {
                next = Some((s, skip));
                break;
            }
        }
        if let Some((slice, pos)) = next {
            at[p] = (slice, pos);
            heap.push(Reverse((ids.at(pos), Reverse(p))));
        }
    }
}

/// Masks the targets newest segment first by a set of the live ids that can
/// hide an earlier target, for volumes whose ids do not all ascend
fn hash_copies(
    held: &[HeldCopies],
    newer: &[Box<[(i64, i64)]>],
    older: &[Box<[(i64, i64)]>],
    bits: &mut [Option<Vec<u64>>],
) {
    let mut newer_live: crate::common::KeySet<i64> = crate::common::KeySet::default();
    for (p, held) in held.iter().enumerate().rev() {
        let Some((volume, dead)) = held else {
            continue;
        };
        let ids = &volume.meta.row_ids;
        if !newer[p].is_empty() && !newer_live.is_empty() {
            for (pos, id) in ids.iter().enumerate() {
                count_visibility_visits(1);
                if within(&newer[p], id) && newer_live.contains(&id) {
                    hide(&mut bits[p], volume.meta.row_count, pos);
                }
            }
        }
        if !older[p].is_empty() {
            let mut dead = dead.as_deref().unwrap_or(&[]).iter().peekable();
            for (pos, id) in ids.iter().enumerate() {
                count_visibility_visits(1);
                if dead.next_if_eq(&&(pos as u32)).is_none() && within(&older[p], id) {
                    newer_live.insert(id);
                }
            }
        }
    }
}

/// Clears `pos` in a bitmap over `row_count` rows, made full on first use
fn hide(bits: &mut Option<Vec<u64>>, row_count: usize, pos: usize) {
    let bits = bits.get_or_insert_with(|| bits_without(row_count, &[]));
    bits[pos >> 6] &= !(1u64 << (pos & 63));
}

/// Whether `volume` holds its ids ascending, from the decided order when
/// there is one, else by a scan that decides nothing
fn ascends(volume: &FrozenVolume) -> bool {
    match volume.meta.row_order.get() {
        Some(order) => order.is_none(),
        None => {
            count_visibility_visits(volume.meta.row_count);
            volume.meta.row_ids.ascends()
        }
    }
}

/// The parts of `range` that `others` cover, sorted and merged; none of an
/// absent range
fn covered(
    range: Option<(i64, i64)>,
    others: impl Iterator<Item = (i64, i64)>,
) -> Box<[(i64, i64)]> {
    let Some(range) = range else {
        return Box::default();
    };
    merged(
        others
            .filter(|&(lo, hi)| lo <= range.1 && range.0 <= hi)
            .map(|(lo, hi)| (lo.max(range.0), hi.min(range.1)))
            .collect(),
    )
}

/// `parts` sorted, with the ones that meet or touch made one, holding no
/// room for the parts merged away
fn merged(mut parts: Vec<(i64, i64)>) -> Box<[(i64, i64)]> {
    parts.sort_unstable();
    parts.dedup_by(|next, kept| {
        let joins = next.0 <= kept.1.saturating_add(1);
        if joins {
            kept.1 = kept.1.max(next.1);
        }
        joins
    });
    parts.into_boxed_slice()
}

/// The first of `rows` whose id is `least` or larger, in ids that ascend:
/// steps that double from the start, then a search inside the last step,
/// so skipping k rows reads O(log k) ids and skipping none reads one
fn skip_below(ids: &super::row_ids::RowIds, rows: std::ops::Range<usize>, least: i64) -> usize {
    let (mut below, mut step) = (rows.start, 1);
    loop {
        if below >= rows.end {
            return rows.end;
        }
        count_visibility_visits(1);
        if ids.at(below) >= least {
            return below;
        }
        let probe = below.saturating_add(step).min(rows.end);
        if probe == rows.end || {
            count_visibility_visits(1);
            ids.at(probe) >= least
        } {
            count_visibility_visits(search_reads(probe - below));
            return ids.first_at_least(below + 1..probe, least);
        }
        (below, step) = (probe + 1, step * 2);
    }
}

/// The ids a binary search over `len` positions reads
fn search_reads(len: usize) -> usize {
    (usize::BITS - len.leading_zeros()) as usize
}

/// Whether `id` falls in one of the sorted, merged `parts`
fn within(parts: &[(i64, i64)], id: i64) -> bool {
    let i = parts.partition_point(|&(_, hi)| hi < id);
    parts.get(i).is_some_and(|&(lo, _)| lo <= id)
}

/// The id range each manifest entry records, by segment
fn segment_bounds<'a>(
    metas: impl IntoIterator<Item = &'a SegmentMeta>,
) -> crate::common::KeyMap<u64, (i64, i64)> {
    metas
        .into_iter()
        .map(|m| (m.segment_id, (m.min_row_id, m.max_row_id)))
        .collect()
}

/// Whether every segment's visibility equals what `compute_visibility_bitmaps`
/// gives the same map, an absent bitmap and a full one counting as one
#[cfg(debug_assertions)]
fn same_as_full_pass(
    seg_order: &[u64],
    bounds: &crate::common::KeyMap<u64, (i64, i64)>,
    segments: &crate::common::KeyMap<u64, ColdSegment>,
) -> bool {
    let bits_of = |cs: &ColdSegment| match &cs.visible {
        Some(bits) => (**bits).clone(),
        None => bits_without(cs.volume.meta.row_count, &[]),
    };
    let mut full = segments.clone();
    compute_visibility_bitmaps(seg_order, bounds, &mut full);
    segments
        .iter()
        .all(|(id, cs)| full.get(id).is_some_and(|f| bits_of(f) == bits_of(cs)))
}

#[cfg(not(debug_assertions))]
fn same_as_full_pass(
    _: &[u64],
    _: &crate::common::KeyMap<u64, (i64, i64)>,
    _: &crate::common::KeyMap<u64, ColdSegment>,
) -> bool {
    true
}

/// Positions of `cs` whose copy is visible
fn visible_positions(cs: &ColdSegment) -> usize {
    let n = cs.volume.meta.row_ids.len();
    let Some(bits) = &cs.visible else {
        return n;
    };
    let full: usize = bits
        .iter()
        .take(n / 64)
        .map(|w| w.count_ones() as usize)
        .sum();
    let tail = bits
        .get(n / 64)
        .filter(|_| !n.is_multiple_of(64))
        .map_or(0, |w| (w & ((1u64 << (n % 64)) - 1)).count_ones() as usize);
    full + tail
}

/// One search in a volume of `n` rows, in walked ids: a step that misses
/// the cache costs about what four ids walked in order do
fn search_cost(n: usize) -> usize {
    4 * (usize::BITS - n.leading_zeros()) as usize
}

/// Visible copies in `segments` of the ids `tombstones` holds. A segment no
/// tombstone falls in by its `bounds` (sorted by segment id) is skipped, one
/// whose order is decided is searched when that is cheaper, any other is
/// walked; no order is decided. Tombstones too many, or a map too sparse, to
/// search or sort out cheaper walk them all
fn tombstoned_visible(
    segments: &KeyMap<u64, ColdSegment>,
    tombstones: &KeyMap<i64, u64>,
    bounds: &[(u64, i64, i64)],
) -> usize {
    let rows: usize = segments.values().map(|cs| cs.volume.meta.row_count).sum();
    let widest = segments.values().map(|cs| cs.volume.meta.row_count).max();
    // A pass over the keys visits every slot, so it costs the capacity
    let pass = tombstones.capacity();
    let search = tombstones
        .len()
        .saturating_mul(search_cost(widest.unwrap_or(0)));
    let narrow = pass.saturating_mul(segments.len()).saturating_add(search) <= rows;
    let range_of = |id: &u64| {
        let k = bounds
            .binary_search_by(|b| {
                #[cfg(feature = "test-failpoints")]
                crate::test_failpoints::count_bounds_probe();
                b.0.cmp(id)
            })
            .ok()?;
        bounds.get(k).map(|b| (b.1, b.2))
    };
    let mut hits = 0;
    for (id, cs) in segments.iter() {
        if let Some((lo, hi)) = narrow.then(|| range_of(id)).flatten() {
            let in_range = || tombstones.keys().filter(move |t| (lo..=hi).contains(*t));
            let found = in_range().count();
            if found == 0 {
                continue;
            }
            let vol = &cs.volume;
            let n = vol.meta.row_count;
            let searched = found.saturating_mul(search_cost(n)).saturating_add(pass);
            if vol.meta.row_order.get().is_some() && searched < n {
                hits += in_range()
                    .filter_map(|&t| vol.locate(t))
                    .filter(|&i| cs.is_visible(i))
                    .count();
                continue;
            }
        }
        let ids = &cs.volume.meta.row_ids;
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::count_ids_walk(ids.len());
        let mut live = 0usize;
        for (i, row_id) in ids.iter().enumerate() {
            if !cs.is_visible(i) {
                continue;
            }
            if tombstones.contains_key(&row_id) {
                continue;
            }
            live += 1;
        }
        hits += visible_positions(cs).saturating_sub(live);
    }
    hits
}

/// Whether `count` is what a walk over every visible, untombstoned
/// position of the same captured segments gives
#[cfg(debug_assertions)]
fn same_as_walk(
    count: usize,
    segments: &KeyMap<u64, ColdSegment>,
    tombstones: &KeyMap<i64, u64>,
) -> bool {
    let walked: usize = segments
        .values()
        .map(|cs| {
            let ids = &cs.volume.meta.row_ids;
            ids.iter()
                .enumerate()
                .filter(|&(i, id)| cs.is_visible(i) && !tombstones.contains_key(&id))
                .count()
        })
        .sum();
    walked == count
}

#[cfg(not(debug_assertions))]
fn same_as_walk(_: usize, _: &KeyMap<u64, ColdSegment>, _: &KeyMap<i64, u64>) -> bool {
    true
}

/// Clears, in `bits` (made from `base` on the first clear), the rows of
/// `old` whose ids `new` holds again, within the range both span, and
/// records in `hidden` each (id, position) that was visible in `base`.
/// The smaller side is walked and the other located, except that an `old`
/// whose order is not decided is walked against a set of `new`'s ids
fn mask_shared_ids(
    old: &FrozenVolume,
    (old_lo, old_hi): (i64, i64),
    new: &FrozenVolume,
    base: &Option<Arc<Vec<u64>>>,
    bits: &mut Option<Vec<u64>>,
    hidden: &mut Vec<(i64, u32)>,
) {
    let Some((new_lo, new_hi)) = new.id_bounds() else {
        return;
    };
    if old_hi < new_lo || new_hi < old_lo {
        return;
    }
    let (lo, hi) = (old_lo.max(new_lo), old_hi.min(new_hi));
    let row_count = old.meta.row_count;
    let mut clear = |pos: usize, id: i64| {
        if base
            .as_ref()
            .is_none_or(|visible| visible[pos >> 6] & (1u64 << (pos & 63)) != 0)
        {
            hidden.push((id, pos as u32));
        }
        let bits = bits.get_or_insert_with(|| match base {
            Some(visible) => (**visible).clone(),
            None => {
                let mut all = vec![!0u64; row_count.div_ceil(64)];
                if !row_count.is_multiple_of(64) {
                    all[row_count / 64] = (1u64 << (row_count % 64)) - 1;
                }
                all
            }
        });
        bits[pos >> 6] &= !(1u64 << (pos & 63));
    };
    if row_count < new.meta.row_count {
        for (pos, id) in old.meta.row_ids.iter().enumerate() {
            if (lo..=hi).contains(&id) && new.locate(id).is_some() {
                clear(pos, id);
            }
        }
    } else if old.meta.row_order.get().is_none() {
        // Locating in a volume whose order is not decided yet would sort it
        // and keep the permutation, so its ids are walked against a set
        let shared: crate::common::KeySet<i64> = new
            .meta
            .row_ids
            .iter()
            .filter(|id| (lo..=hi).contains(id))
            .collect();
        if shared.is_empty() {
            return;
        }
        for (pos, id) in old.meta.row_ids.iter().enumerate() {
            if shared.contains(&id) {
                clear(pos, id);
            }
        }
    } else {
        for id in new.meta.row_ids.iter() {
            if (lo..=hi).contains(&id)
                && let Some(pos) = old.locate(id)
            {
                clear(pos, id);
            }
        }
    }
}

/// Sets back, in `bits`, the positions of `hidden` (sorted by id) whose ids
/// are in `dead_ids`: a new copy that got no authority masks none
fn unmask_dead_ids(hidden: &[(i64, u32)], bits: &mut [u64], dead_ids: &[i64]) {
    for &id in dead_ids {
        if let Ok(at) = hidden.binary_search_by_key(&id, |&(id, _)| id) {
            let pos = hidden[at].1 as usize;
            bits[pos >> 6] |= 1u64 << (pos & 63);
        }
    }
}

/// The bitmap each segment of `order` (id and manifest id bounds, so an
/// older segment's ids are read only where a new volume's range meets
/// them) gets when `volumes`, newer than all of them, are registered,
/// with the bitmap it replaces
fn visibility_changes(
    order: impl Iterator<Item = (u64, i64, i64)>,
    segments: &crate::common::KeyMap<u64, ColdSegment>,
    volumes: &[Arc<FrozenVolume>],
) -> Vec<VisibilityChange> {
    let mut changes = Vec::new();
    for (seg_id, lo, hi) in order {
        let Some(cs) = segments.get(&seg_id) else {
            continue;
        };
        let mut bits = None;
        let mut hidden = Vec::new();
        for volume in volumes {
            mask_shared_ids(
                &cs.volume,
                (lo, hi),
                volume,
                &cs.visible,
                &mut bits,
                &mut hidden,
            );
        }
        if let Some(bits) = bits {
            hidden.sort_unstable_by_key(|&(id, _)| id);
            changes.push((seg_id, cs.visible.clone(), Arc::new(bits), hidden));
        }
    }
    changes
}

/// A sealed volume to publish: its segment id, the volume, its manifest
/// entry, its file's handle, its side file and the sorted positions of its
/// copies that get no authority
pub(crate) type SealedEntry = (
    u64,
    Arc<FrozenVolume>,
    SegmentMeta,
    Option<Arc<super::writer::VolumeFile>>,
    Option<Arc<super::secondary::IndexFile>>,
    Option<Arc<[u32]>>,
);

/// A publication: whether the preparation was fresh, or the preparation
/// handed back to be prepared again
type Publication = std::result::Result<bool, PreparedPublication>;

/// A seal's registration: the published preparation, or the volumes and a
/// preparation the segments moved under
pub(crate) type SealRegistration =
    std::result::Result<PreparedRegistration, (Vec<SealedEntry>, PreparedRegistration)>;

/// What a seal's registration changes in the older segments, decided
/// outside the locks: each segment whose rows the new volumes hold again,
/// with the bitmap it had and the one it gets
pub struct PreparedRegistration {
    order: Vec<u64>,
    changes: Vec<VisibilityChange>,
}

/// A segment, the bitmap it had, the one a registration gives it and the
/// (id, position) of each row it hides, sorted by id
type VisibilityChange = (u64, Option<Arc<Vec<u64>>>, Arc<Vec<u64>>, Vec<(i64, u32)>);

/// Whether two visibility bitmaps are the same published one
fn same_visible(a: &Option<Arc<Vec<u64>>>, b: &Option<Arc<Vec<u64>>>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        _ => false,
    }
}

/// What an output owns before it is published: its file's handle and its
/// side file
type Owners = (
    Option<Arc<super::writer::VolumeFile>>,
    Option<Arc<super::secondary::IndexFile>>,
);

/// What a replacement is prepared from: the outputs, the inputs' ids and
/// the outputs' side files
pub type ReplacementParts = (
    Vec<(u64, Arc<FrozenVolume>, SegmentMeta)>,
    Vec<u64>,
    Vec<Option<Arc<super::secondary::IndexFile>>>,
);

/// A replacement prepared outside the caller's DDL coordination and
/// committed under it (`SegmentManager::prepare_replacement`,
/// `commit_replacement`)
pub struct PreparedReplacement {
    new_volumes: Vec<(u64, Arc<FrozenVolume>, SegmentMeta)>,
    old_segment_ids: Vec<u64>,
    owners: Vec<Owners>,
    prepared: PreparedPublication,
}

impl PreparedReplacement {
    /// The outputs' side files, by segment id
    pub fn sides(&self) -> impl Iterator<Item = (u64, &Arc<super::secondary::IndexFile>)> {
        self.new_volumes
            .iter()
            .zip(&self.owners)
            .filter_map(|((id, _, _), owner)| owner.1.as_ref().map(|side| (*id, side)))
    }

    /// What a stale replacement was prepared from, to prepare it again:
    /// the outputs, the inputs' ids and the outputs' side files still in
    pub fn into_parts(self) -> ReplacementParts {
        let sides = self.owners.into_iter().map(|(_, side)| side).collect();
        (self.new_volumes, self.old_segment_ids, sides)
    }

    /// Takes output `segment_id`'s side file out of the publication: the
    /// segment is published uncovered, and the file is the caller's to
    /// discard
    pub fn uncover(&mut self, segment_id: u64) -> Option<Arc<super::secondary::IndexFile>> {
        let at = self
            .new_volumes
            .iter()
            .position(|(id, _, _)| *id == segment_id)?;
        if let Some(segment) = self.prepared.map.get_mut(&segment_id) {
            segment.side = None;
        }
        self.owners[at].1.take()
    }
}

/// A publication built outside the locks: the segments it was built on,
/// their manifest order then, and the map to swap in
struct PreparedPublication {
    snapshot: Arc<KeyMap<u64, ColdSegment>>,
    order: Vec<u64>,
    map: KeyMap<u64, ColdSegment>,
}

/// The manifest order after `old` leave and `new` take the first one's place
fn published_order(
    order: &[u64],
    new_volumes: &[(u64, Arc<FrozenVolume>, SegmentMeta)],
    old: &[u64],
) -> Vec<u64> {
    let insert_pos = order
        .iter()
        .position(|id| old.contains(id))
        .unwrap_or(order.len());
    let mut kept: Vec<u64> = order
        .iter()
        .copied()
        .filter(|id| !old.contains(id))
        .collect();
    let insert_pos = insert_pos.min(kept.len());
    for (i, (id, _, _)) in new_volumes.iter().enumerate() {
        kept.insert(insert_pos + i, *id);
    }
    kept
}

/// Per-table segment manager.
///
/// The mapping a segment is published with: computed against `schema`
/// from the manifest's history and the segment's own version, or the
/// identity when the caller vouches the volume matches the schema. Taken
/// under the manifest lock the publication holds, so the mapping and the
/// segment appear together
fn mapping_for(
    manifest: &TableManifest,
    volume: &FrozenVolume,
    schema_version: u64,
    schema: Option<&crate::core::Schema>,
) -> crate::core::Result<super::writer::ColumnMapping> {
    match schema {
        Some(schema) => super::writer::compute_column_mapping_with_drops(
            schema,
            volume,
            &manifest.dropped_columns,
            schema_version,
            &manifest.column_renames,
        ),
        None => Ok(identity_mapping(volume)),
    }
}

/// A copy of a manifest's drops and renames, for a column change to try
/// against the volumes before it records itself
pub struct ColumnHistory {
    dropped: Vec<(SmartString, u64)>,
    renames: Vec<(SmartString, SmartString)>,
}

impl ColumnHistory {
    pub fn drop_column(&mut self, name: &str, schema_version: u64) {
        drop_into(&mut self.dropped, name, schema_version);
    }

    pub fn add_column(&mut self, name: &str, schema_version: u64) {
        add_into(&mut self.dropped, name, schema_version);
    }

    pub fn rename_column(&mut self, old_name: &str, new_name: &str, schema_version: u64) {
        rename_into(
            &mut self.dropped,
            &mut self.renames,
            old_name,
            new_name,
            schema_version,
        );
    }
}

/// Records the drop of `name` at `schema_version`, replacing an earlier
/// drop of the name (a DROP, ADD, DROP sequence)
fn drop_into(dropped: &mut Vec<(SmartString, u64)>, name: &str, schema_version: u64) {
    let lower = SmartString::from(name.to_lowercase());
    dropped.retain(|(name, _)| name.as_str() != lower.as_str());
    dropped.push((lower, schema_version));
}

/// Records that a column was added as `name` at `schema_version`, beside
/// an earlier add of the name: each bounds the column it made
fn add_into(dropped: &mut Vec<(SmartString, u64)>, name: &str, schema_version: u64) {
    let marker = SmartString::from(super::writer::add_marker(name).as_str());
    dropped.push((marker, schema_version));
}

/// Records a rename at `schema_version`. The version goes into the drop
/// list under a name no column can carry, so the order of renames against
/// drops survives without a change of format; a reader that does not know
/// the marker never matches it against a column
fn rename_into(
    dropped: &mut Vec<(SmartString, u64)>,
    renames: &mut Vec<(SmartString, SmartString)>,
    old_name: &str,
    new_name: &str,
    schema_version: u64,
) {
    let ordinal = renames.len();
    renames.push((SmartString::from(old_name), SmartString::from(new_name)));
    dropped.push((
        SmartString::from(super::writer::rename_marker(ordinal).as_str()),
        schema_version,
    ));
}

/// The newest birth among the segments `ids` an output replaces: a reader
/// that does not see it reads none of the output, as of the source
fn newest_birth(segments: &KeyMap<u64, ColdSegment>, ids: &[u64]) -> Option<i64> {
    ids.iter()
        .filter_map(|id| segments.get(id).and_then(|cs| cs.born))
        .max()
}

/// Every volume column read as the schema column at its position
fn identity_mapping(volume: &FrozenVolume) -> super::writer::ColumnMapping {
    super::writer::ColumnMapping {
        sources: (0..volume.columns.len())
            .map(super::writer::ColSource::Volume)
            .collect(),
        names: Vec::new(),
        is_identity: true,
    }
}

/// Owns the manifest, loaded segments, and tombstone set for one table.
/// Tombstones track cold row_ids that have been deleted or superseded
/// by hot buffer versions. They are persisted in the manifest and used
/// during scans to skip stale cold rows.
///
/// Thread safety: the manager uses interior mutability via RwLock for
/// concurrent read access (queries) and exclusive write access (seal, compaction).
/// Statement-scoped consistent view of cold state (see
/// `SegmentManager::statement_snapshot`).
pub struct StatementSnapshot {
    /// Manifest segment ids, newest first, captured with `segs`.
    pub seg_ids_newest_first: Vec<u64>,
    pub segs: Arc<KeyMap<u64, ColdSegment>>,
    /// Committed tombstones as of capture.
    pub tombstones: Arc<KeyMap<i64, u64>>,
    /// Whether a captured volume is cold, read with `segs` under one guard
    pub has_cold: bool,
    loads: std::cell::RefCell<StatementLoads>,
}

/// The cold volumes a statement read through their captured file owners
#[derive(Default)]
struct StatementLoads {
    loaded: Vec<LoadedVolume>,
}

/// A cold volume read through the owner its statement captured
pub(crate) struct LoadedVolume {
    seg_id: u64,
    file: Option<Arc<super::writer::VolumeFile>>,
    volume: Arc<FrozenVolume>,
}

/// Where a lookup reads a cold volume its view captured: through the
/// captured file owner, without publishing the volume
pub(crate) trait CapturedVolumes {
    fn volume(
        &self,
        mgr: &SegmentManager,
        seg_id: u64,
        cs: &ColdSegment,
    ) -> crate::core::Result<Arc<FrozenVolume>>;
}

impl CapturedVolumes for StatementSnapshot {
    fn volume(
        &self,
        mgr: &SegmentManager,
        seg_id: u64,
        cs: &ColdSegment,
    ) -> crate::core::Result<Arc<FrozenVolume>> {
        StatementSnapshot::volume(self, mgr, seg_id, cs)
    }
}

/// The cold volumes one INSERT round read through its cold snapshot's
/// captured files, each read once; it allocates only once a volume is cold
#[derive(Default)]
pub struct ColdLoads(std::cell::RefCell<Vec<LoadedVolume>>);

impl ColdLoads {
    /// The volumes read, for publication
    pub(crate) fn take(&self) -> Vec<LoadedVolume> {
        std::mem::take(&mut *self.0.borrow_mut())
    }
}

impl CapturedVolumes for ColdLoads {
    fn volume(
        &self,
        mgr: &SegmentManager,
        seg_id: u64,
        cs: &ColdSegment,
    ) -> crate::core::Result<Arc<FrozenVolume>> {
        if !cs.volume.is_cold() {
            cs.volume.mark_accessed();
            return Ok(Arc::clone(&cs.volume));
        }
        // The captured file owner names the volume across tables, a segment id does not
        let same = |l: &LoadedVolume| {
            l.seg_id == seg_id
                && matches!((&l.file, &cs.file), (Some(a), Some(b)) if Arc::ptr_eq(a, b))
        };
        if let Some(loaded) = self.0.borrow().iter().find(|l| same(l)) {
            return Ok(Arc::clone(&loaded.volume));
        }
        let volume = mgr.load_captured(seg_id, cs)?;
        self.0.borrow_mut().push(LoadedVolume {
            seg_id,
            file: cs.file.clone(),
            volume: Arc::clone(&volume),
        });
        Ok(volume)
    }
}

/// The recorded seal generation of a transaction with a write whose keys
/// were not checked against the volumes; never a generation a seal reaches
const UNCHECKED_WRITES: u64 = u64::MAX;

impl StatementSnapshot {
    /// Newest-first (id, segment) list from the snapshot alone, cold
    /// volumes as captured; `volume` gives a cold one's columns.
    pub fn volumes_newest_first(&self) -> Vec<(u64, ColdSegment)> {
        self.seg_ids_newest_first
            .iter()
            .filter_map(|&id| self.segs.get(&id).map(|cs| (id, cs.clone())))
            .collect()
    }

    /// The captured volume of `seg_id` with its columns: a cold one is read
    /// through its captured owner, once per statement.
    pub fn volume(
        &self,
        mgr: &SegmentManager,
        seg_id: u64,
        cs: &ColdSegment,
    ) -> crate::core::Result<Arc<FrozenVolume>> {
        if !cs.volume.is_cold() {
            cs.volume.mark_accessed();
            return Ok(Arc::clone(&cs.volume));
        }
        let mut loads = self.loads.borrow_mut();
        if let Some(loaded) = loads.loaded.iter().find(|l| l.seg_id == seg_id) {
            return Ok(Arc::clone(&loaded.volume));
        }
        let volume = mgr.load_captured(seg_id, cs)?;
        loads.loaded.push(LoadedVolume {
            seg_id,
            file: cs.file.clone(),
            volume: Arc::clone(&volume),
        });
        Ok(volume)
    }

    /// Takes the volumes an earlier snapshot of the statement read whose
    /// segment this one captured with the same file owner
    pub(crate) fn adopt(&self, earlier: Vec<LoadedVolume>) {
        let mut loads = self.loads.borrow_mut();
        for loaded in earlier {
            let same = self.segs.get(&loaded.seg_id).is_some_and(|cs| {
                cs.volume.is_cold()
                    && match (&cs.file, &loaded.file) {
                        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                        (None, None) => true,
                        _ => false,
                    }
            });
            if same {
                loads.loaded.push(loaded);
            }
        }
    }

    /// Every volume the statement read, for `SegmentManager::publish_loaded`
    pub(crate) fn take_loaded(&self) -> Vec<LoadedVolume> {
        std::mem::take(&mut self.loads.borrow_mut().loaded)
    }
}

/// The read side of the seal fence; a test build counts how deep the
/// current thread holds it
pub struct SealRead<'a> {
    _guard: parking_lot::RwLockReadGuard<'a, ()>,
}

impl Drop for SealRead<'_> {
    #[inline]
    fn drop(&mut self) {
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::test_failpoints::seal_fence_left();
    }
}

/// Keeps a destructive publication marked for as long as it runs, including
/// on the error path.
pub struct Destruction<'a> {
    mgr: &'a SegmentManager,
}

impl Drop for Destruction<'_> {
    fn drop(&mut self) {
        self.mgr
            .destruction_count
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

/// Marks a compaction from before it publishes its outputs until it has
/// removed the tombstones it applied, including on the error path.
pub struct CleanupWindow<'a> {
    mgr: &'a SegmentManager,
}

impl Drop for CleanupWindow<'_> {
    fn drop(&mut self) {
        self.mgr
            .cleanups_done
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        self.mgr
            .cleanups_open
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

pub(crate) struct ColumnSchemaChange {
    mgr: Option<Arc<SegmentManager>>,
    changed: bool,
}

impl ColumnSchemaChange {
    pub(crate) fn hot_only() -> Self {
        Self {
            mgr: None,
            changed: false,
        }
    }

    pub(crate) fn mark_changed(&mut self) {
        self.changed = true;
    }

    pub(crate) fn finish(mut self) {
        self.changed = false;
    }
}

impl Drop for ColumnSchemaChange {
    fn drop(&mut self) {
        if !self.changed
            && let Some(mgr) = &self.mgr
        {
            mgr.schema_generation
                .fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    }
}

/// The verdict key for a volume's row id order, which no key's physical
/// columns can equal
const ROW_ID_ORDER: [usize; 1] = [usize::MAX];

/// What an open decided a table may not do until the process ends
enum Restriction {
    /// A listed volume did not load: no statement reads or writes the
    /// table, and it may be dropped
    Unloaded(String),
    /// Its files are whole and are read; nothing writes it or its files
    ReadOnly(String),
    /// Which of two sets of volumes its manifest lists is not known: no
    /// statement reads or writes it, and neither set of files is touched
    Unsettled(String),
}

pub struct SegmentManager {
    /// Table name; a rename changes it under every open handle
    table_name: RwLock<SmartString>,
    /// The manifest (source of truth for segment state).
    manifest: RwLock<TableManifest>,
    /// Loaded segments with pre-computed column mappings, keyed by segment_id.
    /// CoW via Arc: readers clone the Arc (O(1) atomic increment, ~5ns),
    /// writers clone the inner map, modify, and swap the Arc.
    /// The ColumnMapping is computed once at registration and recomputed on ALTER TABLE.
    /// This eliminates per-scan compute_column_mapping overhead and lock contention.
    segments: RwLock<Arc<KeyMap<u64, ColdSegment>>>,
    /// Base directory for volume files (None for memory-only databases).
    volume_dir: Option<PathBuf>,
    /// Fast atomic flag: true if any segments are loaded.
    has_segments_flag: std::sync::atomic::AtomicBool,
    /// True while a segment's `born` commit is one some reader may not see
    has_unborn: std::sync::atomic::AtomicBool,
    /// Current eviction epoch. Updated by evict_idle_volumes.
    pub current_eviction_epoch: std::sync::atomic::AtomicU64,
    /// True when any segment in the map is cold (metadata only, needs reload).
    has_cold: std::sync::atomic::AtomicBool,
    /// What the open decided the table may not do, for the rest of the
    /// process; the store's `cold_unavailable` and `cold_read_only` mirror it
    restriction: std::sync::OnceLock<Restriction>,
    /// Recluster requests, one at construction and one per key change, and
    /// the last request a full check of the volumes closed
    recluster_requested: std::sync::atomic::AtomicU64,
    recluster_done: std::sync::atomic::AtomicU64,
    /// Per segment, the volume columns checked for order and the verdict;
    /// volumes are immutable, so a verdict stands until the segment goes
    key_order_verdicts: parking_lot::Mutex<KeyMap<u64, (Vec<usize>, bool)>>,
    /// Serializes reload attempts. Concurrent callers block on this mutex
    /// instead of spinning, preventing CPU waste during disk I/O.
    reloading: parking_lot::Mutex<()>,
    /// Held by a persist from its capture to its write, so an older
    /// capture never lands on disk after a newer one
    persisting: parking_lot::Mutex<()>,
    /// Set under `persisting` once the table is dropped and its manifest
    /// removed: a persist that still holds the manager writes nothing
    retired: std::sync::atomic::AtomicBool,
    /// Committed tombstone map: cold row_id → commit_seq (when the tombstone was created).
    /// Built from manifest tombstones on startup, updated at commit time.
    /// Wrapped in Arc for cheap O(1) reads — most callers only need to check
    /// membership, not mutate. Writers swap the Arc on mutation.
    /// The commit_seq enables snapshot isolation: a snapshot sees a tombstone
    /// only when its commit was complete as the snapshot began.
    tombstones: RwLock<Arc<KeyMap<i64, u64>>>,
    /// Per-transaction pending tombstones: txn_id → list of cold row_ids to tombstone.
    /// Applied to the shared tombstone set on commit, discarded on rollback.
    /// This lives on the SegmentManager (not SegmentedTable) because the commit
    /// path in engine/txn_ops.rs creates fresh MVCCTable instances that don't have
    /// access to SegmentedTable state.
    /// Each row_id carries the timestamp it was tombstoned at, so a savepoint
    /// rollback can discard the tombstones made after the savepoint.
    pending_txn_tombstones: RwLock<KeyMap<i64, KeyMap<i64, i64>>>,
    // Unique constraint checks use per-volume hash indices (on FrozenVolume).
    // No global cache needed. Each volume builds its index lazily on first
    // unique check and never invalidates (volumes are immutable).
    // Zone maps + bloom filters prune volumes before hash lookup.
    /// Bumped after each published segment or tombstone change, so a count
    /// cached at an older epoch is stale
    count_epoch: std::sync::atomic::AtomicU64,
    /// The last live row count, with the epoch read before computing it
    cached_count: parking_lot::Mutex<Option<(u64, usize)>>,
    /// Per-table fence that serializes seal with cold-check + hot insert.
    /// INSERTs take a shared guard while checking cold constraints and
    /// publishing into hot; seal takes the exclusive guard while moving rows.
    seal_fence: RwLock<()>,
    /// Monotonic counter incremented on every register_segment. Used at
    /// commit time to detect whether a seal happened since statement time.
    /// If unchanged, the commit-time cold recheck is skipped (fast path).
    seal_generation: std::sync::atomic::AtomicU64,
    /// Per-txn seal generation at INSERT time. Small map — only active
    /// transactions with pending inserts on this table.
    txn_seal_gens: parking_lot::Mutex<crate::common::KeyMap<i64, u64>>,
    /// Number of rows currently being sealed (exist in both hot and cold).
    /// Set to N before register_segment, cleared after remove_moved_rows.
    /// Subtracted from row_count() to prevent double-counting during the seal window.
    seal_overlap_count: std::sync::atomic::AtomicUsize,
    /// Destructive publications in flight. Unlike the overlap count, this
    /// says nothing about how many rows moved: it marks the interval in which
    /// rows are leaving, so a reader that captured inside it is not answered.
    destruction_count: std::sync::atomic::AtomicUsize,
    /// Destructive publications ever begun, so a reader can tell one that
    /// started and ended inside its read from a seal or a compaction
    destructions_begun: std::sync::atomic::AtomicU64,
    /// A column type change is durable in the log and its manifest is not
    /// written: no checkpoint may move recovery past the change's record
    incomplete_change: std::sync::atomic::AtomicBool,
    /// Compactions inside their cleanup window, and those that finished it:
    /// a count across either change cannot take the single-segment shortcut
    cleanups_open: std::sync::atomic::AtomicUsize,
    cleanups_done: std::sync::atomic::AtomicU64,
    /// Whether every tombstone was seen with a visible copy since they were
    /// loaded: a manifest written inside a cleanup window can hold one without
    shortcut_trusted: std::sync::atomic::AtomicBool,
    /// Even when column schema and mappings agree, odd during or after failed DDL.
    schema_generation: std::sync::atomic::AtomicU64,
    /// Advanced, under the DDL guard, by every change of a column's
    /// definition; never taken back, so work prepared before one never
    /// publishes after it
    definition_epoch: std::sync::atomic::AtomicU64,
    /// The table's id; unset for a table created before ids until `take_id`
    table_id: std::sync::OnceLock<TableId>,
    /// The table has its id and its files still lie in the directory named
    /// after it: the log may not restate the table with the id yet
    awaits_move: std::sync::atomic::AtomicBool,
    /// The engine's DDL guard, which an index build on the table holds: a
    /// seal, a volume load and a compaction publish under it, so the
    /// volumes stay as the build read them. Unset for a manager no engine
    /// opened a table handle over
    ddl: std::sync::OnceLock<Arc<parking_lot::ReentrantMutex<()>>>,
}

impl SegmentManager {
    /// Create a new segment manager for a table.
    pub fn new(table_name: &str, volume_dir: Option<PathBuf>) -> Self {
        Self {
            table_name: RwLock::new(SmartString::from(table_name)),
            manifest: RwLock::new(TableManifest::new(table_name)),
            segments: RwLock::new(Arc::new(KeyMap::default())),
            volume_dir,
            has_segments_flag: std::sync::atomic::AtomicBool::new(false),
            has_unborn: std::sync::atomic::AtomicBool::new(false),
            has_cold: std::sync::atomic::AtomicBool::new(false),
            restriction: std::sync::OnceLock::new(),
            recluster_requested: std::sync::atomic::AtomicU64::new(1),
            recluster_done: std::sync::atomic::AtomicU64::new(0),
            key_order_verdicts: parking_lot::Mutex::new(KeyMap::default()),
            current_eviction_epoch: std::sync::atomic::AtomicU64::new(0),
            reloading: parking_lot::Mutex::new(()),
            persisting: parking_lot::Mutex::new(()),
            retired: std::sync::atomic::AtomicBool::new(false),
            tombstones: RwLock::new(Arc::new(KeyMap::default())),
            schema_generation: std::sync::atomic::AtomicU64::new(0),
            definition_epoch: std::sync::atomic::AtomicU64::new(0),
            pending_txn_tombstones: RwLock::new(KeyMap::default()),
            count_epoch: std::sync::atomic::AtomicU64::new(0),
            cached_count: parking_lot::Mutex::new(None),
            seal_fence: RwLock::new(()),
            seal_generation: std::sync::atomic::AtomicU64::new(0),
            txn_seal_gens: parking_lot::Mutex::new(crate::common::KeyMap::default()),
            seal_overlap_count: std::sync::atomic::AtomicUsize::new(0),
            destruction_count: std::sync::atomic::AtomicUsize::new(0),
            destructions_begun: std::sync::atomic::AtomicU64::new(0),
            incomplete_change: std::sync::atomic::AtomicBool::new(false),
            cleanups_open: std::sync::atomic::AtomicUsize::new(0),
            cleanups_done: std::sync::atomic::AtomicU64::new(0),
            shortcut_trusted: std::sync::atomic::AtomicBool::new(true),
            table_id: std::sync::OnceLock::new(),
            awaits_move: std::sync::atomic::AtomicBool::new(false),
            ddl: std::sync::OnceLock::new(),
        }
    }

    /// A manager for table `table_name` created now with id `table_id`
    pub fn with_id(table_name: &str, table_id: TableId, volume_dir: Option<PathBuf>) -> Self {
        let mut mgr = Self::new(table_name, volume_dir);
        mgr.table_id = std::sync::OnceLock::from(table_id);
        mgr.manifest.get_mut().table_id = Some(table_id);
        mgr
    }

    /// Create from a manifest loaded from disk. Its tombstone list becomes
    /// the tombstone map and is let go.
    pub fn from_manifest(stored: StoredManifest, volume_dir: Option<PathBuf>) -> Self {
        let StoredManifest {
            manifest,
            tombstones,
        } = stored;
        let table_name = manifest.table_name.clone();
        let table_id = (manifest.table_id).map_or_else(std::sync::OnceLock::new, Into::into);
        let tombstone_map: KeyMap<i64, u64> = tombstones.into_iter().collect();
        let trusted = tombstone_map.is_empty();
        Self {
            table_name: RwLock::new(table_name),
            manifest: RwLock::new(manifest),
            segments: RwLock::new(Arc::new(KeyMap::default())),
            volume_dir,
            has_segments_flag: std::sync::atomic::AtomicBool::new(false),
            has_unborn: std::sync::atomic::AtomicBool::new(false),
            has_cold: std::sync::atomic::AtomicBool::new(false),
            restriction: std::sync::OnceLock::new(),
            recluster_requested: std::sync::atomic::AtomicU64::new(1),
            recluster_done: std::sync::atomic::AtomicU64::new(0),
            key_order_verdicts: parking_lot::Mutex::new(KeyMap::default()),
            current_eviction_epoch: std::sync::atomic::AtomicU64::new(0),
            reloading: parking_lot::Mutex::new(()),
            persisting: parking_lot::Mutex::new(()),
            retired: std::sync::atomic::AtomicBool::new(false),
            tombstones: RwLock::new(Arc::new(tombstone_map)),
            schema_generation: std::sync::atomic::AtomicU64::new(0),
            definition_epoch: std::sync::atomic::AtomicU64::new(0),
            pending_txn_tombstones: RwLock::new(KeyMap::default()),
            count_epoch: std::sync::atomic::AtomicU64::new(0),
            cached_count: parking_lot::Mutex::new(None),
            seal_fence: RwLock::new(()),
            seal_generation: std::sync::atomic::AtomicU64::new(0),
            txn_seal_gens: parking_lot::Mutex::new(crate::common::KeyMap::default()),
            seal_overlap_count: std::sync::atomic::AtomicUsize::new(0),
            destruction_count: std::sync::atomic::AtomicUsize::new(0),
            destructions_begun: std::sync::atomic::AtomicU64::new(0),
            incomplete_change: std::sync::atomic::AtomicBool::new(false),
            cleanups_open: std::sync::atomic::AtomicUsize::new(0),
            cleanups_done: std::sync::atomic::AtomicU64::new(0),
            shortcut_trusted: std::sync::atomic::AtomicBool::new(trusted),
            table_id,
            awaits_move: std::sync::atomic::AtomicBool::new(false),
            ddl: std::sync::OnceLock::new(),
        }
    }

    /// Hands the manager the engine's DDL guard, once
    pub(crate) fn note_ddl_guard(&self, ddl: &Arc<parking_lot::ReentrantMutex<()>>) {
        if self.ddl.get().is_none() {
            let _ = self.ddl.set(Arc::clone(ddl));
        }
    }

    /// The DDL guard an index build holds, so the volumes stay as it read
    /// them and no seal moves hot rows out from under it; None when no
    /// engine handed one over. Err when another thread holds it for `wait`:
    /// a seal holding it may wait for a read this thread holds
    pub(crate) fn hold_volumes(
        &self,
        wait: std::time::Duration,
    ) -> std::result::Result<Option<parking_lot::ReentrantMutexGuard<'_, ()>>, ()> {
        let Some(ddl) = self.ddl.get() else {
            return Ok(None);
        };
        #[cfg(not(target_arch = "wasm32"))]
        let held = ddl.try_lock_for(wait);
        // Single-threaded: a guard held now is held by this thread
        #[cfg(target_arch = "wasm32")]
        let held = {
            let _ = wait;
            ddl.try_lock()
        };
        held.map(Some).ok_or(())
    }

    /// Get the table name.
    pub fn table_name(&self) -> SmartString {
        self.table_name.read().clone()
    }

    /// The table's id; None for a table created before ids
    pub fn table_id(&self) -> Option<TableId> {
        self.table_id.get().copied()
    }

    pub(crate) fn schema_generation(&self) -> u64 {
        self.schema_generation
            .load(std::sync::atomic::Ordering::Acquire)
    }

    pub(crate) fn definition_epoch(&self) -> u64 {
        self.definition_epoch
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Called under the DDL guard, before the change closes the table
    pub(crate) fn advance_definition_epoch(&self) {
        self.definition_epoch
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }

    pub(crate) fn begin_column_change(self: &Arc<Self>) -> Result<ColumnSchemaChange> {
        self.check_writable()?;
        let generation = self.schema_generation();
        if generation & 1 != 0
            || self
                .schema_generation
                .compare_exchange(
                    generation,
                    generation + 1,
                    std::sync::atomic::Ordering::AcqRel,
                    std::sync::atomic::Ordering::Acquire,
                )
                .is_err()
        {
            return Err(crate::core::Error::SchemaChanged {
                table: self.table_name().to_string(),
            });
        }
        Ok(ColumnSchemaChange {
            mgr: Some(Arc::clone(self)),
            changed: false,
        })
    }

    pub(crate) fn check_schema_generation(&self, generation: u64) -> Result<()> {
        if !self.schema_generation_is(generation) {
            return Err(self.schema_changed());
        }
        Ok(())
    }

    /// Marks the table unreadable for the rest of the process: the open could
    /// not load a segment the manifest lists, for `reason`
    pub(crate) fn mark_unavailable(&self, reason: String) {
        let _ = self.restriction.set(Restriction::Unloaded(reason));
    }

    /// Marks the table read-only for the rest of the process, for `reason`:
    /// its files are whole and are read as they are, and nothing writes them
    pub(crate) fn mark_read_only(&self, reason: String) {
        let _ = self.restriction.set(Restriction::ReadOnly(reason));
    }

    /// Marks the table unreadable for the rest of the process, its files
    /// kept as they are: what its manifest lists is not known, for `reason`
    pub(crate) fn mark_unsettled(&self, reason: String) {
        let _ = self.restriction.set(Restriction::Unsettled(reason));
    }

    /// Whether the open left the table unread: a listed segment unloaded,
    /// or what its manifest lists not known
    pub(crate) fn is_unavailable(&self) -> bool {
        matches!(
            self.restriction.get(),
            Some(Restriction::Unloaded(_) | Restriction::Unsettled(_))
        )
    }

    /// Why the table was left unsettled, if it was
    pub(crate) fn unsettled_reason(&self) -> Option<String> {
        match self.restriction.get() {
            Some(Restriction::Unsettled(reason)) => Some(reason.clone()),
            _ => None,
        }
    }

    /// Whether the open left the table's files to stay as they are: no
    /// manifest of it is written and none of its files goes
    pub(crate) fn keeps_its_files(&self) -> bool {
        matches!(
            self.restriction.get(),
            Some(Restriction::ReadOnly(_) | Restriction::Unsettled(_))
        )
    }

    /// Whether the open left the table restricted in any way: no seal,
    /// compaction, cleanup or side file build touches it
    pub(crate) fn is_restricted(&self) -> bool {
        self.restriction.get().is_some()
    }

    /// An error while no statement may read the table: a listed segment
    /// did not load, or what its manifest lists is not known
    pub(crate) fn check_available(&self) -> Result<()> {
        let tail = match self.restriction.get() {
            Some(Restriction::Unloaded(reason)) => {
                format!("{reason}; refusing to serve partial data")
            }
            Some(Restriction::Unsettled(reason)) => reason.clone(),
            _ => return Ok(()),
        };
        Err(crate::core::Error::Internal {
            message: format!("table '{}' is unavailable: {tail}", self.table_name.read()),
        })
    }

    /// An error while the table's entry and files may not be replaced: it
    /// was left read-only or unsettled. A table whose volume did not load
    /// passes: it may still be dropped
    pub(crate) fn check_replaceable(&self) -> Result<()> {
        match self.restriction.get() {
            Some(Restriction::ReadOnly(reason)) => Err(crate::core::Error::TableReadOnly {
                table: self.table_name.read().to_string(),
                reason: reason.clone(),
            }),
            Some(Restriction::Unsettled(_)) => self.check_available(),
            _ => Ok(()),
        }
    }

    /// An error while the open left the table restricted in any way: asked
    /// before a statement changes its rows, its schema or its indexes
    pub(crate) fn check_writable(&self) -> Result<()> {
        self.check_available()?;
        self.check_replaceable()
    }

    /// Whether `generation` is the settled schema generation now; allocates
    /// nothing, so it decides under the seal fence
    pub(crate) fn schema_generation_is(&self, generation: u64) -> bool {
        generation & 1 == 0 && self.schema_generation() == generation
    }

    pub(crate) fn schema_changed(&self) -> crate::core::Error {
        crate::core::Error::SchemaChanged {
            table: self.table_name().to_string(),
        }
    }

    /// Ensure all volumes have column data before column access.
    /// Reloads cold segments (in map with metadata only, columns missing).
    fn ensure_columns(&self) {
        if !self.has_cold.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        let _guard = self.reloading.lock();
        if !self.has_cold.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        let cold_ids: Vec<u64> = {
            let segs = self.segments.read();
            segs.iter()
                .filter(|(_, cs)| cs.volume.is_cold())
                .map(|(&id, _)| id)
                .collect()
        };
        if !cold_ids.is_empty() {
            self.reload_cold_volumes(cold_ids);
        }
    }

    /// Get segments in order, metadata only (no cold volume reload).
    /// Use when callers only need vol.meta (stats, zone maps, row_ids).
    /// Does NOT mark volumes as accessed — metadata reads should not
    /// prevent eviction of column data.
    pub fn get_segments_ordered_meta(&self) -> Vec<Arc<FrozenVolume>> {
        let (seg_ids, segments) = {
            let manifest = self.manifest.read();
            let seg_ids: Vec<u64> = manifest.segments.iter().map(|m| m.segment_id).collect();
            let segments = Arc::clone(&*self.segments.read());
            (seg_ids, segments)
        };
        seg_ids
            .iter()
            .filter_map(|id| segments.get(id).map(|cs| Arc::clone(&cs.volume)))
            .collect()
    }

    /// Get volumes in newest-first order (by segment_id, descending).
    /// Used for building per-volume skip sets in SegmentedTable.scan().
    /// Segments are always appended in ascending order, so reverse gives
    /// newest-first in O(n) instead of O(n log n) sort.
    pub fn get_volumes_newest_first(&self) -> crate::core::Result<Arc<Vec<(u64, ColdSegment)>>> {
        self.ensure_columns();
        let mut result = self.build_volumes_newest_first();
        // Race check: eviction may have created cold volumes between
        // ensure_columns (fast-path has_cold=false) and segments.read().
        // Retry once — eviction runs once per ~30s checkpoint cycle.
        if result.iter().any(|(_, cs)| cs.volume.is_cold()) {
            self.ensure_columns();
            result = self.build_volumes_newest_first();
            // Still cold after retry = persistent reload failure. Serving
            // the surviving subset silently returns short scan results and
            // lets DML skip rows while reporting success; fail closed.
            let cold: Vec<(u64, usize)> = result
                .iter()
                .filter(|(_, cs)| cs.volume.is_cold())
                .map(|(id, cs)| (*id, cs.volume.meta.row_count))
                .collect();
            if !cold.is_empty() {
                return Err(crate::core::Error::Internal {
                    message: format!(
                        "table '{}': cold volume reload failed for segment(s) {:?}; \
                         refusing to serve partial data",
                        self.table_name.read(),
                        cold.iter().map(|(id, _)| *id).collect::<Vec<_>>()
                    ),
                });
            }
        }
        // Mark all volumes accessed. Direct-iteration callers (aggregate
        // pushdown, DML) access column data without zone-map pruning, so
        // they need protection from eviction. Scanner paths that prune
        // first use get_volumes_newest_first_lazy() instead.
        for (_, cs) in &result {
            cs.volume.mark_accessed();
        }
        result.reverse();
        Ok(Arc::new(result))
    }

    /// Build the raw newest-first volume list from manifest + segments.
    fn build_volumes_newest_first(&self) -> Vec<(u64, ColdSegment)> {
        let (seg_ids, segs) = {
            let manifest = self.manifest.read();
            let seg_ids: Vec<u64> = manifest.segments.iter().map(|m| m.segment_id).collect();
            let segs = Arc::clone(&*self.segments.read());
            (seg_ids, segs)
        };
        seg_ids
            .iter()
            .filter_map(|&id| segs.get(&id).map(|cs| (id, cs.clone())))
            .collect()
    }

    /// Same as get_volumes_newest_first but without ensure_columns.
    /// Used by scanner paths that prune by zone maps/bloom filters before
    /// accessing column data. Cold volumes are loaded on demand via
    /// ensure_volume after pruning, avoiding full cold-set reload.
    /// Does NOT mark volumes — only volumes that survive pruning get marked
    /// by the scanner constructor or explicit per-volume mark_accessed.
    pub fn get_volumes_newest_first_lazy(&self) -> Arc<Vec<(u64, ColdSegment)>> {
        let (seg_ids, segs) = {
            let manifest = self.manifest.read();
            let seg_ids: Vec<u64> = manifest.segments.iter().map(|m| m.segment_id).collect();
            let segs = Arc::clone(&*self.segments.read());
            (seg_ids, segs)
        };
        let mut result: Vec<(u64, ColdSegment)> = seg_ids
            .iter()
            .filter_map(|&id| segs.get(&id).map(|cs| (id, cs.clone())))
            .collect();
        result.reverse();
        Arc::new(result)
    }

    /// Capture a consistent, statement-scoped view of the cold state:
    /// newest-first segment ids, the segment map, and the committed
    /// tombstone set, all under ONE manifest lock hold, with every volume
    /// verified warm (fail-closed like `segments_snapshot`). DML uses this
    /// for the whole statement and never re-reads live manager state after
    /// mutating the hot buffer: eviction and compaction copy-on-write new
    /// maps/Arcs, so nothing in the snapshot can go cold or disappear.
    /// Statement-snapshot variant of `find_row_id_by_values`: runs entirely
    /// against the statement's captured view, a cold candidate read through
    /// its captured owner, so it neither observes concurrent compaction nor
    /// skips a segment the live map dropped.
    pub fn find_row_id_by_values_in(
        &self,
        snap: &StatementSnapshot,
        col_indices: &[usize],
        values: &[&Value],
        column_defaults: &[Value],
    ) -> crate::core::Result<Option<i64>> {
        self.find_key_holder_in(snap, col_indices, values, column_defaults, &|_| false)
    }

    /// [`Self::find_row_id_by_values_in`], a row whose tombstone's commit
    /// sequence `held` accepts found as if it had none: its commit is not
    /// yet visible, and the row still holds its key
    pub fn find_key_holder_in(
        &self,
        snap: &StatementSnapshot,
        col_indices: &[usize],
        values: &[&Value],
        column_defaults: &[Value],
        held: &dyn Fn(u64) -> bool,
    ) -> crate::core::Result<Option<i64>> {
        self.find_row_id_by_values_impl(
            &snap.seg_ids_newest_first,
            &snap.segs,
            &snap.tombstones,
            col_indices,
            values,
            column_defaults,
            Some(snap as &dyn CapturedVolumes),
            held,
        )
    }

    /// Segment order, segment map and tombstones of one moment, cold volumes
    /// left cold: a statement reads a cold one through `StatementSnapshot::volume`
    pub fn statement_snapshot(&self) -> StatementSnapshot {
        let manifest = self.manifest.read();
        let mut seg_ids_newest_first: Vec<u64> =
            manifest.segments.iter().map(|m| m.segment_id).collect();
        seg_ids_newest_first.reverse();
        // The flag is written with the map under the write guard, so read
        // under one read guard it describes this map
        let (segs, has_cold) = {
            let segments = self.segments.read();
            let segs = Arc::clone(&*segments);
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::test_failpoints::cold_map_captured();
            (
                segs,
                self.has_cold.load(std::sync::atomic::Ordering::Relaxed),
            )
        };
        let tombstones = Arc::clone(&*self.tombstones.read());
        drop(manifest);
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::test_failpoints::statement_captured();
        StatementSnapshot {
            seg_ids_newest_first,
            segs,
            tombstones,
            has_cold,
            loads: std::cell::RefCell::default(),
        }
    }

    /// Reads a captured cold volume through the owner its segment captured,
    /// outside every lock, without publishing it
    pub(crate) fn load_captured(
        &self,
        seg_id: u64,
        cs: &ColdSegment,
    ) -> crate::core::Result<Arc<FrozenVolume>> {
        let volume = self
            .read_volume_for(seg_id, cs.file.as_ref())
            .map_err(|e| self.reload_error(seg_id, e))?;
        debug_assert_eq!(volume.meta.row_count, cs.volume.meta.row_count);
        debug_assert_eq!(volume.meta.row_ids.first(), cs.volume.meta.row_ids.first());
        debug_assert_eq!(volume.meta.row_ids.last(), cs.volume.meta.row_ids.last());
        // The unique indexes and row order the cold entry kept serve the
        // statement's first lookup instead of being built again
        merge_unique_indices(&volume, &cs.volume);
        volume.inherit_row_order(&cs.volume);
        volume.mark_accessed();
        Ok(volume)
    }

    /// Puts the volumes a statement read in the map, with one copy of it: an
    /// entry is replaced only while it still holds the same file owner and
    /// is still cold, so a view published meanwhile stays
    pub(crate) fn publish_loaded(&self, loaded: Vec<LoadedVolume>) {
        if loaded.is_empty() {
            return;
        }
        let mut segments = self.segments.write();
        let replaceable = |map: &KeyMap<u64, ColdSegment>, l: &LoadedVolume| {
            map.get(&l.seg_id).is_some_and(|cs| {
                cs.volume.is_cold()
                    && match (&cs.file, &l.file) {
                        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                        (None, None) => true,
                        _ => false,
                    }
            })
        };
        if !loaded.iter().any(|l| replaceable(&segments, l)) {
            return;
        }
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::test_failpoints::segment_map_cloned();
        let mut new_map = (**segments).clone();
        for l in loaded {
            if !replaceable(&new_map, &l) {
                continue;
            }
            if let Some(cs) = new_map.get_mut(&l.seg_id) {
                // Sets the statement built stay; the entry's others join them
                merge_unique_indices(&l.volume, &cs.volume);
                l.volume.inherit_row_order(&cs.volume);
                cs.volume = l.volume;
            }
        }
        let still_cold = new_map.values().any(|cs| cs.volume.is_cold());
        *segments = Arc::new(new_map);
        if !still_cold {
            self.has_cold
                .store(false, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Check if there are any segments. O(1) atomic read, no lock.
    pub fn has_segments(&self) -> bool {
        self.has_segments_flag
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Whether a segment's rows may be hidden from some reader by the
    /// commit that published them; the shortcuts over every volume stand
    /// down while it is
    pub fn has_unborn(&self) -> bool {
        self.has_unborn.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Lets every segment published at or below `floor`, a commit each
    /// reader sees, be read as a seal's volume is
    pub(crate) fn retire_births(&self, floor: i64) {
        if !self.has_unborn() {
            return;
        }
        let mut segments = self.segments.write();
        let retired = |cs: &ColdSegment| cs.born.is_some_and(|seq| seq <= floor);
        if segments.values().any(retired) {
            let mut map = (**segments).clone();
            for cs in map.values_mut().filter(|cs| retired(cs)) {
                cs.born = None;
            }
            *segments = Arc::new(map);
        }
        if segments.values().all(|cs| cs.born.is_none()) {
            self.has_unborn
                .store(false, std::sync::atomic::Ordering::Release);
        }
    }

    /// Capture segment order, visibility, file owners and tombstones together.
    /// Reuses the segment map and tombstone set without loading volume data.
    pub fn cold_snapshot(&self) -> ColdSnapshot {
        let manifest = self.manifest.read();
        let seg_ids: smallvec::SmallVec<[u64; 4]> = manifest
            .segments
            .iter()
            .rev()
            .map(|m| m.segment_id)
            .collect();
        let segs = Arc::clone(&*self.segments.read());
        let ts = Arc::clone(&*self.tombstones.read());
        drop(manifest);
        ColdSnapshot { seg_ids, segs, ts }
    }

    /// `cold_snapshot` with each segment's id bounds in place of its id,
    /// newest first, for a lookup of one id that skips the volumes it lies
    /// outside of
    pub fn bounded_cold_snapshot(&self) -> BoundedColdSnapshot {
        let manifest = self.manifest.read();
        let bounds: Vec<(u64, i64, i64)> = (manifest.segments.iter().rev())
            .map(|m| (m.segment_id, m.min_row_id, m.max_row_id))
            .collect();
        let segs = Arc::clone(&*self.segments.read());
        let ts = Arc::clone(&*self.tombstones.read());
        drop(manifest);
        (bounds, segs, ts)
    }

    /// The directory of the table's files, None for a memory-only database
    pub fn table_dir(&self) -> Option<PathBuf> {
        let dir = self.volume_dir.as_ref()?;
        Some(self.dir_in(dir, self.table_name.read().as_str()))
    }

    /// The table's directory under `volume_dir`: its id's, or `table_name`'s
    /// for a table created before ids and for one that awaits its move
    fn dir_in(&self, volume_dir: &Path, table_name: &str) -> PathBuf {
        match self.table_id().filter(|_| !self.awaits_move()) {
            Some(id) => volume_dir.join(id.to_string()),
            None => volume_dir.join(table_name),
        }
    }

    /// Makes the directory of a table created now, which no other table
    /// had, and its empty manifest durable, with the directory's entry and
    /// the entry of `volumes/`, which an earlier attempt may have made
    /// without syncing: from then on a table whose record carries the id
    /// has a manifest
    pub fn create_files(&self) -> Result<()> {
        let (Some(volume_dir), Some(table_dir)) = (self.volume_dir.as_ref(), self.table_dir())
        else {
            return Ok(());
        };
        let fail = |what: &str, path: &Path, e: std::io::Error| {
            crate::core::Error::internal(format!("failed to {what} {}: {e}", path.display()))
        };
        std::fs::create_dir_all(volume_dir).map_err(|e| fail("create", volume_dir, e))?;
        std::fs::create_dir(&table_dir).map_err(|e| fail("create", &table_dir, e))?;
        self.persist_manifest_only()?;
        sync_dir(volume_dir).map_err(|e| fail("sync", volume_dir, e))?;
        if let Some(root) = volume_dir.parent() {
            sync_dir(root).map_err(|e| fail("sync", root, e))?;
        }
        Ok(())
    }

    /// Resolve a file owner while table renames are excluded.
    pub(crate) fn file_of(&self, seg_id: u64) -> Option<Arc<super::writer::VolumeFile>> {
        let _reload = self.reloading.lock();
        let path = self.table_dir()?.join(format!("vol_{:016x}.vol", seg_id));
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::test_failpoints::volume_file_path_resolved();
        Some(super::writer::VolumeFile::shared(&path))
    }

    /// Check if a value exists using a pre-captured snapshot (no lock
    /// acquisition); a cold volume is read through the owner the snapshot
    /// captured and kept in `loads`
    pub fn check_value_exists_with_snapshot(
        &self,
        snapshot: &ColdSnapshot,
        loads: &ColdLoads,
        col_idx: usize,
        value: &crate::core::Value,
    ) -> crate::core::Result<Option<i64>> {
        self.check_value_seen_with_snapshot(snapshot, loads, col_idx, value, None)
    }

    /// `check_value_exists_with_snapshot` that, with `sees`, also finds a
    /// row the reader sees whose tombstone's commit it does not see: one in
    /// a volume whose publishing commit it sees
    pub(crate) fn check_value_seen_with_snapshot(
        &self,
        snapshot: &ColdSnapshot,
        loads: &ColdLoads,
        col_idx: usize,
        value: &crate::core::Value,
        sees: Option<SeesCommit<'_>>,
    ) -> crate::core::Result<Option<i64>> {
        self.check_value_exists_impl(
            &snapshot.seg_ids,
            &snapshot.segs,
            (&snapshot.ts, sees),
            col_idx,
            value,
            Some(loads as &dyn CapturedVolumes),
        )
    }

    /// Statement-snapshot variant of `check_value_exists_in_segments`: a cold
    /// candidate, and the newer copies of its row, read through the
    /// statement's captured owners
    pub fn check_value_exists_in(
        &self,
        snap: &StatementSnapshot,
        col_idx: usize,
        value: &crate::core::Value,
    ) -> crate::core::Result<Option<i64>> {
        self.check_value_exists_impl(
            &snap.seg_ids_newest_first,
            &snap.segs,
            (&snap.tombstones, None),
            col_idx,
            value,
            Some(snap as &dyn CapturedVolumes),
        )
    }

    /// Resolve the current value at a logical column for a given row_id.
    /// Iterates newest-first with per-volume physical mapping. Used by
    /// overlap verification to check the authoritative version after
    /// UPDATE changes a PK value + seal (schema-evolution safe).
    /// Resolve against the CALLER'S segment view (newest-first ids + map)
    /// so statement-snapshot flows never re-read live state here.
    /// With `stmt` a cold volume is read through the owner the statement
    /// captured; without it, through the live map
    fn get_authoritative_value(
        &self,
        seg_ids: &[u64],
        segments: &KeyMap<u64, ColdSegment>,
        row_id: i64,
        col_idx: usize,
        stmt: Option<&dyn CapturedVolumes>,
    ) -> crate::core::Result<Option<crate::core::Value>> {
        for seg_id in seg_ids {
            if let Some(cold) = segments.get(seg_id)
                && let Some(idx) = cold.locate_authoritative(row_id)
            {
                let pi = if cold.mapping.is_identity {
                    col_idx
                } else if col_idx < cold.mapping.sources.len() {
                    match &cold.mapping.sources[col_idx] {
                        super::writer::ColSource::Volume(vi) => *vi,
                        super::writer::ColSource::Default(val) => return Ok(Some(val.clone())),
                    }
                } else {
                    return Ok(None);
                };
                if cold.volume.is_cold() {
                    let vol = match stmt {
                        Some(snap) => snap.volume(self, *seg_id, cold)?,
                        None => match self.ensure_volume(*seg_id)? {
                            Some(vol) => vol,
                            None => return Ok(None),
                        },
                    };
                    return Ok(Some(vol.cell(pi, idx)?));
                }
                cold.volume.mark_accessed();
                return Ok(Some(cold.volume.cell(pi, idx)?));
            }
        }
        Ok(None)
    }

    fn check_value_exists_impl(
        &self,
        seg_ids: &[u64],
        segs: &KeyMap<u64, ColdSegment>,
        (ts, sees): (&KeyMap<i64, u64>, Option<SeesCommit<'_>>),
        col_idx: usize,
        value: &crate::core::Value,
        stmt: Option<&dyn CapturedVolumes>,
    ) -> crate::core::Result<Option<i64>> {
        let mut seen = KeySet::default();
        let live = |rid: &i64, cold: &ColdSegment| {
            ts.get(rid).is_none_or(|&seq| {
                sees.is_some_and(|sees| {
                    !sees(seq) && cold.born.is_none_or(|born| sees(born as u64))
                })
            })
        };

        for &seg_id in seg_ids {
            let Some(cold) = segs.get(&seg_id) else {
                continue;
            };
            let vol = &cold.volume;
            // Resolve logical col_idx to physical index via per-volume mapping.
            // After DROP COLUMN, older volumes may store the column at a
            // different position than the current schema ordinal.
            let pi = if cold.mapping.is_identity {
                if col_idx >= vol.columns.len() {
                    continue;
                }
                col_idx
            } else if col_idx < cold.mapping.sources.len() {
                match &cold.mapping.sources[col_idx] {
                    super::writer::ColSource::Volume(vi) => *vi,
                    super::writer::ColSource::Default(_) => continue,
                }
            } else {
                continue;
            };
            if pi >= vol.meta.zone_maps.len()
                || !vol.meta.zone_maps[pi].may_contain_eq(value, vol.meta.nan_count(pi) != Some(0))
            {
                continue;
            }
            // Zone map passed — need column data. Load cold volumes on demand.
            let loaded: Arc<FrozenVolume>;
            let vol = if vol.is_cold() {
                loaded = match stmt {
                    Some(snap) => snap.volume(self, seg_id, cold)?,
                    None => match self.ensure_volume(seg_id)? {
                        Some(v) => v,
                        None => continue,
                    },
                };
                &*loaded
            } else {
                vol.mark_accessed();
                vol
            };
            let target = match value {
                crate::core::Value::Integer(int_val) => Some(*int_val),
                crate::core::Value::Timestamp(ts_val) => crate::core::value::timestamp_code(ts_val),
                _ => None,
            };
            if let Some(target) = target {
                let row_ids = vol.row_ids()?;
                // The column is read a group at a time; a sorted column
                // from the group its first candidate is in
                let first = if vol.is_sorted(pi) {
                    match vol.first_index_ge(pi, target)? {
                        Some(first) => first,
                        None => continue,
                    }
                } else {
                    0
                };
                let mut found: Option<i64> = None;
                vol.for_each_group_from::<crate::core::Error>(pi, first, |start, col| {
                    let local_first = first.saturating_sub(start);
                    for i in local_first..col.len() {
                        let global = start + i;
                        if vol.is_sorted(pi) && (col.is_null(i) || col.get_i64(i) != target) {
                            return Ok(false);
                        }
                        let rid = row_ids.at(global);
                        if cold.is_dead(global) || !seen.insert(rid) {
                            continue;
                        }
                        if !col.is_null(i) && col.get_i64(i) == target && live(&rid, cold) {
                            if seg_ids.len() > 1
                                && let Some(current_val) =
                                    self.get_authoritative_value(seg_ids, segs, rid, col_idx, stmt)?
                                && &current_val != value
                            {
                                continue;
                            }
                            found = Some(rid);
                            return Ok(false);
                        }
                    }
                    Ok(true)
                })?;
                if found.is_some() {
                    return Ok(found);
                }
            }
        }
        Ok(None)
    }

    /// Find a visible cold row ID matching the given column values.
    /// Uses a three-tier pruning strategy per volume (newest first):
    ///   1. Zone map: skip if value outside [min, max] for any column
    ///   2. Bloom filter: skip if any column says "definitely not"
    ///   3. Per-volume hash index: O(1) lookup (lazily built, never invalidated)
    ///
    /// No global cache. Each volume's hash index is built once on first use
    /// and lives on the immutable FrozenVolume. Zero invalidation cost.
    /// Find row by values using a pre-captured snapshot (no lock acquisition).
    /// With `loads`, a cold candidate is read through the owner `snapshot`
    /// captured and kept in `loads`; without, through the live map
    pub fn find_row_id_by_values_with_snapshot(
        &self,
        snapshot: &ColdSnapshot,
        loads: Option<&ColdLoads>,
        col_indices: &[usize],
        values: &[&Value],
        column_defaults: &[Value],
    ) -> crate::core::Result<Option<i64>> {
        self.find_key_holder_with_snapshot(
            snapshot,
            loads,
            col_indices,
            values,
            column_defaults,
            &|_| false,
        )
    }

    /// [`Self::find_row_id_by_values_with_snapshot`], a row whose
    /// tombstone's commit sequence `held` accepts found as if it had none:
    /// its commit is not yet visible, and the row still holds its key
    pub fn find_key_holder_with_snapshot(
        &self,
        snapshot: &ColdSnapshot,
        loads: Option<&ColdLoads>,
        col_indices: &[usize],
        values: &[&Value],
        column_defaults: &[Value],
        held: &dyn Fn(u64) -> bool,
    ) -> crate::core::Result<Option<i64>> {
        self.find_row_id_by_values_impl(
            &snapshot.seg_ids,
            &snapshot.segs,
            &snapshot.ts,
            col_indices,
            values,
            column_defaults,
            loads.map(|loads| loads as &dyn CapturedVolumes),
            held,
        )
    }

    /// With `stmt` a cold candidate is read through the owner the statement
    /// captured, so none is skipped; without it, through the live map
    #[allow(clippy::too_many_arguments)]
    fn find_row_id_by_values_impl(
        &self,
        seg_ids: &[u64],
        segs: &KeyMap<u64, ColdSegment>,
        ts: &KeyMap<i64, u64>,
        col_indices: &[usize],
        values: &[&Value],
        column_defaults: &[Value],
        stmt: Option<&dyn CapturedVolumes>,
        held: &dyn Fn(u64) -> bool,
    ) -> crate::core::Result<Option<i64>> {
        // A tombstone frees its row's key once its commit is visible
        let deleted = |rid: i64| ts.get(&rid).is_some_and(|&seq| !held(seq));
        if col_indices.is_empty() || col_indices.len() != values.len() {
            return Ok(None);
        }

        if seg_ids.is_empty() {
            return Ok(None);
        }

        let bloom_hashes: smallvec::SmallVec<[Option<u64>; 4]> = values
            .iter()
            .map(|v| super::column::ColumnBloomFilter::probe_hash(v))
            .collect();

        // Track seen row_ids for newest-first dedup across overlapping volumes.
        let mut seen = KeySet::default();

        for &seg_id in seg_ids {
            let Some(cold) = segs.get(&seg_id) else {
                continue;
            };
            let vol = &cold.volume;
            // Derive remap from ColdSegment.mapping (already cached per volume).
            // Maps schema column indices to volume column indices.
            // Missing columns (ColSource::Default) are usize::MAX.
            let mut vol_col_indices: smallvec::SmallVec<[usize; 4]> =
                smallvec::SmallVec::with_capacity(col_indices.len());
            let mut has_missing = false;
            let mut skip_vol = false;
            for (i, &ci) in col_indices.iter().enumerate() {
                if ci < cold.mapping.sources.len() {
                    match &cold.mapping.sources[ci] {
                        super::writer::ColSource::Volume(vi) => {
                            vol_col_indices.push(*vi);
                        }
                        super::writer::ColSource::Default(_) => {
                            has_missing = true;
                            // Column missing from volume. If searched value
                            // doesn't match default, no row can match.
                            if *values[i] != column_defaults[i] {
                                skip_vol = true;
                                break;
                            }
                            vol_col_indices.push(usize::MAX);
                        }
                    }
                } else {
                    // Schema column index out of range for this mapping
                    has_missing = true;
                    if *values[i] != column_defaults[i] {
                        skip_vol = true;
                        break;
                    }
                    vol_col_indices.push(usize::MAX);
                }
            }
            if skip_vol {
                continue;
            }

            // Tier 1: Zone map pruning
            let mut zone_skip = false;
            for (i, &vi) in vol_col_indices.iter().enumerate() {
                if vi < vol.meta.zone_maps.len()
                    && !vol.meta.zone_maps[vi]
                        .may_contain_eq(values[i], vol.meta.nan_count(vi) != Some(0))
                {
                    zone_skip = true;
                    break;
                }
            }
            if zone_skip {
                continue;
            }

            // Tier 2: Bloom filter pruning
            let mut bloom_skip = false;
            for (i, &vi) in vol_col_indices.iter().enumerate() {
                if let Some(h) = bloom_hashes[i]
                    && !vol.blooms.might_contain_hash(vi, h)?
                {
                    bloom_skip = true;
                    break;
                }
            }
            if bloom_skip {
                continue;
            }

            // Zone map + bloom passed — need column data. Load cold on demand.
            let loaded: Arc<FrozenVolume>;
            let vol = if vol.is_cold() {
                loaded = match stmt {
                    Some(snap) => snap.volume(self, seg_id, cold)?,
                    None => match self.ensure_volume(seg_id)? {
                        Some(v) => v,
                        None => continue,
                    },
                };
                &*loaded
            } else {
                vol.mark_accessed();
                vol
            };
            // Tier 3: Per-volume hash index
            let row_ids = vol.row_ids()?;
            let mut vol_result: Option<i64> = None;
            if !has_missing {
                // Common path: no schema evolution, pass values directly (zero alloc)
                vol.unique_lookup_all(&vol_col_indices, values, |row_idx| {
                    let rid = row_ids.at(row_idx as usize);
                    if cold.is_dead(row_idx as usize) || deleted(rid) {
                        false
                    } else if seen.insert(rid) {
                        vol_result = Some(rid);
                        true
                    } else {
                        false
                    }
                })?;
            } else {
                // Schema-evolved volume: some columns missing (default matches).
                // Check only the columns that exist in the volume, cell by
                // cell through the row's group
                let present: Vec<(usize, usize)> = vol_col_indices
                    .iter()
                    .enumerate()
                    .filter(|&(_, &vi)| vi != usize::MAX)
                    .map(|(i, &vi)| (i, vi))
                    .collect();
                for (i, rid) in row_ids.iter().enumerate() {
                    if cold.is_dead(i) || deleted(rid) || !seen.insert(rid) {
                        continue;
                    }
                    let mut matches = true;
                    for &(val_idx, vi) in &present {
                        let v = vol.cell(vi, i)?;
                        if v.is_null() || v != *values[val_idx] {
                            matches = false;
                            break;
                        }
                    }
                    if matches {
                        vol_result = Some(rid);
                        break;
                    }
                }
            }
            if let Some(rid) = vol_result {
                // Verify this is the authoritative version. After UPDATE old→new
                // + seal, overlapping volumes can have the same row_id with
                // different values. The older volume's stale value is not
                // tombstoned (tombstone cleared when row_id appeared in the newer
                // volume). get_cold_row returns the newest version (newest-first).
                // Use column_defaults for columns missing from schema-evolved volumes.
                if seg_ids.len() > 1 {
                    let mut still_matches = true;
                    for (i, &ci) in col_indices.iter().enumerate() {
                        let ok = match self.get_authoritative_value(seg_ids, segs, rid, ci, stmt)? {
                            Some(v) => !v.is_null() && v == *values[i],
                            None => column_defaults[i] == *values[i],
                        };
                        if !ok {
                            still_matches = false;
                            break;
                        }
                    }
                    if !still_matches {
                        continue; // stale value in older volume, skip
                    }
                }
                return Ok(Some(rid));
            }
        }
        Ok(None)
    }

    /// Get the number of segments.
    pub fn segment_count(&self) -> usize {
        self.manifest.read().segments.len()
    }

    /// Get the number of committed tombstones.
    pub fn tombstone_count(&self) -> usize {
        self.tombstones.read().len()
    }

    /// Get the maximum row_count across all segments.
    pub fn max_segment_row_count(&self) -> usize {
        let manifest = self.manifest.read();
        manifest
            .segments
            .iter()
            .map(|s| s.row_count)
            .max()
            .unwrap_or(0)
    }

    /// Each listed segment backed by a file: its id, the file's handle and
    /// the identity the manifest records for it, for PRAGMA VERIFY to read
    /// once the locks are let go; the handle keeps the file in place. A
    /// segment that did not load at open is named by its file's path
    #[allow(clippy::type_complexity)]
    pub fn verify_targets(
        &self,
    ) -> Vec<(
        u64,
        Arc<super::writer::VolumeFile>,
        Option<super::writer::FileIdentity>,
    )> {
        // Taken under the locks; a path is resolved after them, since
        // `file_of` takes the reload lock, which is taken before them
        let listed: Vec<_> = {
            let manifest = self.manifest.read();
            let segments = self.segments.read();
            manifest
                .segments
                .iter()
                .filter_map(|meta| {
                    let file = match segments.get(&meta.segment_id) {
                        Some(segment) => Some(Arc::clone(segment.file.as_ref()?)),
                        None => None,
                    };
                    let recorded = manifest.identities.get(&meta.segment_id).copied();
                    Some((meta.segment_id, file, recorded))
                })
                .collect()
        };
        listed
            .into_iter()
            .filter_map(|(segment_id, file, recorded)| {
                let file = match file {
                    Some(file) => file,
                    None => self.file_of(segment_id)?,
                };
                Some((segment_id, file, recorded))
            })
            .collect()
    }

    /// Per-volume statistics for PRAGMA VOLUME_STATS.
    /// Returns (segment_id, tier, row_count, memory_bytes, idle_cycles) for each volume.
    pub fn volume_stats(&self) -> Vec<(u64, &'static str, usize, usize, u64)> {
        let current_epoch = self
            .current_eviction_epoch
            .load(std::sync::atomic::Ordering::Relaxed);
        let manifest = self.manifest.read();
        let segments = self.segments.read();
        let mut stats = Vec::with_capacity(manifest.segments.len());
        for meta in &manifest.segments {
            let seg_id = meta.segment_id;
            if let Some(cs) = segments.get(&seg_id) {
                let vol = &cs.volume;
                let tier = if vol.columns.is_eager() {
                    "hot"
                } else if let Some(store) = vol.columns.compressed_store() {
                    if store.is_file_backed() {
                        "file"
                    } else {
                        "warm"
                    }
                } else {
                    "cold"
                };
                let row_count = vol.meta.row_ids.len();
                let memory_bytes = vol.memory_size();
                let last_epoch = vol
                    .last_access_epoch
                    .load(std::sync::atomic::Ordering::Relaxed);
                let idle_cycles = if last_epoch == u64::MAX || current_epoch == 0 {
                    0
                } else {
                    current_epoch.saturating_sub(last_epoch)
                };
                stats.push((seg_id, tier, row_count, memory_bytes, idle_cycles));
            }
        }
        stats
    }

    /// Evict idle volumes to save memory. Three-tier transitions:
    ///
    /// - Hot → Warm (drop decompressed columns, keep compressed blocks in RAM)
    /// - Warm → Cold (drop compressed blocks, remove from map, track for disk reload)
    ///
    /// Volumes must be idle for MIN_IDLE_CYCLES before each transition.
    /// Metadata is shared via Arc, zero allocation for hot→warm and warm→cold.
    /// A file-backed volume stops at warm unless `file_backed_to_cold`, which
    /// only tests set to reach the reload path.
    pub fn evict_idle_volumes(&self, current_epoch: u64, file_backed_to_cold: bool) {
        const MIN_IDLE_CYCLES: u64 = 3;

        // Publish current epoch so scanners can stamp volumes correctly.
        self.current_eviction_epoch
            .store(current_epoch, std::sync::atomic::Ordering::Relaxed);

        // Identify targets under read lock. Reset accessed volumes' epochs
        // so their idle counter starts from this cycle.
        let mut has_targets = false;
        let mut idle_indexes = Vec::new();
        // (segment, to warm, to cold, with its loaded bloom filters let go)
        let targets: Vec<(u64, bool, bool, bool)> = {
            let segs = self.segments.read();
            segs.iter()
                .filter_map(|(&seg_id, cs)| {
                    // Unique indexes no lookup used, through any form of the
                    // volume, go; a lookup builds them again
                    let indexes = &cs.volume.unique_indices;
                    if indexes.idle_for(current_epoch, MIN_IDLE_CYCLES) {
                        idle_indexes.push(Arc::clone(indexes));
                    }
                    // Filters no probe used go with the volume's next form
                    let idle_blooms = cs.volume.blooms.idle_for(current_epoch, MIN_IDLE_CYCLES);
                    let vol_epoch = cs
                        .volume
                        .last_access_epoch
                        .load(std::sync::atomic::Ordering::Relaxed);
                    if vol_epoch == u64::MAX {
                        cs.volume
                            .last_access_epoch
                            .store(current_epoch, std::sync::atomic::Ordering::Relaxed);
                        return None;
                    }
                    let delta = current_epoch.saturating_sub(vol_epoch);
                    if delta < MIN_IDLE_CYCLES {
                        return None;
                    }
                    let columns = &cs.volume.columns;
                    let is_hot = columns.is_eager();
                    let file_backed = columns
                        .compressed_store()
                        .is_some_and(|store| store.is_file_backed());
                    // A file-backed store holds no blocks; cold would only force a reload
                    let is_warm = cs.volume.is_warm() && (file_backed_to_cold || !file_backed);
                    // A file-backed volume drops its cached reads and keeps its store
                    let rewarm = !is_hot
                        && !is_warm
                        && file_backed
                        && (columns.holds_reads() || idle_blooms);
                    if is_hot || is_warm || rewarm {
                        has_targets = true;
                        Some((seg_id, is_hot || rewarm, is_warm, idle_blooms))
                    } else {
                        None // already cold
                    }
                })
                .collect()
        };
        for indexes in idle_indexes {
            indexes.release_if_unused(current_epoch, MIN_IDLE_CYCLES);
        }

        if !has_targets {
            return;
        }

        // Hold reloading mutex across the cold-creation writes. This serializes
        // with ensure_columns/segments_snapshot so callers never see a cold
        // volume that ensure_columns' has_cold check just missed.
        let _reload_guard = self.reloading.lock();

        let warming: Vec<_> = {
            let segments = self.segments.read();
            targets
                .iter()
                .filter_map(|&(id, hot, _, idle_blooms)| {
                    let cs = segments.get(&id)?;
                    hot.then(|| (id, Arc::clone(&cs.volume), cs.file.clone(), idle_blooms))
                })
                .collect()
        };
        let warmed: Vec<_> = warming
            .into_iter()
            .filter_map(|(id, old, file, idle_blooms)| {
                let mut warm = old.to_warm()?;
                if idle_blooms {
                    warm.blooms = Arc::new(old.blooms.unloaded());
                }
                let warm = Arc::new(warm);
                if let Some(file) = file {
                    file.remember(&warm);
                }
                Some((id, old, warm))
            })
            .collect();

        // Apply transitions under write lock. Arc<VolumeMetadata> is shared
        // (zero-copy), only LazyColumns is replaced.
        let mut segments = self.segments.write();
        let mut new_map = (**segments).clone();
        for (id, old, warm) in warmed {
            if let Some(cs) = new_map.get_mut(&id)
                && Arc::ptr_eq(&old, &cs.volume)
            {
                cs.volume = warm;
            }
        }
        for &(seg_id, _, is_warm, idle_blooms) in &targets {
            if is_warm {
                // Warm → Cold: drop compressed blocks, keep metadata in map.
                // Zone maps, stats, row_ids stay available for fast paths.
                // Only column access triggers disk reload via ensure_loaded.
                if let Some(cs) = new_map.get_mut(&seg_id) {
                    let mut cold = cs.volume.to_cold();
                    if idle_blooms {
                        cold.blooms = Arc::new(cs.volume.blooms.unloaded());
                    }
                    cs.volume = Arc::new(cold);
                    self.has_cold
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
        *segments = Arc::new(new_map);
    }

    /// Reload cold volumes (metadata-only, in segments map) from disk.
    /// Replaces them in-place with full deferred volumes.
    fn reload_cold_volumes(&self, ids: Vec<u64>) {
        if self.volume_dir.is_none() {
            return;
        }
        let mut reloaded = Vec::new();
        let mut failed = Vec::new();
        for &id in &ids {
            match self.read_volume_for(id, None) {
                Ok(volume) => {
                    reloaded.push((id, volume));
                }
                Err(e) => {
                    eprintln!(
                        "Warning: Failed to reload cold volume {} seg={}: {}",
                        self.table_name.read(),
                        id,
                        e
                    );
                    failed.push(id);
                }
            }
        }
        if reloaded.is_empty() {
            // Nothing loaded (all failed or empty list). Leave cold volumes
            // in place — next access retries. Don't remove from manifest
            // (transient I/O errors shouldn't cause permanent data loss).
            return;
        }
        let mut segments = self.segments.write();
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::test_failpoints::segment_map_cloned();
        let mut new_map = (**segments).clone();
        for (id, volume) in reloaded {
            if let Some(cs) = new_map.get_mut(&id) {
                if !Arc::ptr_eq(&volume.unique_indices, &cs.volume.unique_indices)
                    && !cs.volume.unique_indices.read().is_empty()
                {
                    *volume.unique_indices.write() =
                        std::mem::take(&mut *cs.volume.unique_indices.write());
                }
                volume.inherit_row_order(&cs.volume);
                volume.mark_accessed();
                cs.volume = volume;
            }
        }
        let still_cold = new_map.values().any(|cs| cs.volume.is_cold());
        *segments = Arc::new(new_map);
        if !still_cold {
            self.has_cold
                .store(false, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// The recluster request still open, if any: not every volume has been
    /// checked against the table's key since the request was opened
    pub fn recluster_request(&self) -> Option<u64> {
        let requested = self
            .recluster_requested
            .load(std::sync::atomic::Ordering::Acquire);
        let done = self
            .recluster_done
            .load(std::sync::atomic::Ordering::Acquire);
        (requested != done).then_some(requested)
    }

    /// Whether each of `rows` has a copy with authority in a volume after
    /// volume `after` that every reader sees: reads take the newest copy, so
    /// no reader reads its copies at or before `after`
    pub fn hidden_after(&self, rows: &[i64], after: u64) -> bool {
        // The order and the map under the guards; a lookup may read a file
        let (segments, newer) = {
            let manifest = self.manifest.read();
            let segments = Arc::clone(&*self.segments.read());
            let Some(at) = manifest.segments.iter().position(|m| m.segment_id == after) else {
                return false;
            };
            let newer: Vec<(u64, i64, i64)> = manifest.segments[at + 1..]
                .iter()
                .map(|m| (m.segment_id, m.min_row_id, m.max_row_id))
                .collect();
            (segments, newer)
        };
        rows.iter().all(|&row_id| {
            newer.iter().any(|&(id, min, max)| {
                (min..=max).contains(&row_id)
                    && segments.get(&id).is_some_and(|cs| {
                        cs.born.is_none() && cs.locate_authoritative(row_id).is_some()
                    })
            })
        })
    }

    /// Whether a recluster request is open
    pub fn recluster_pending(&self) -> bool {
        self.recluster_request().is_some()
    }

    /// Open a request: the key changed
    pub fn request_recluster(&self) {
        self.recluster_requested
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }

    /// Close `request`: every volume was checked against the key it was
    /// opened for. A request opened since stays open
    pub fn recluster_done(&self, request: u64) {
        self.recluster_done
            .fetch_max(request, std::sync::atomic::Ordering::AcqRel);
    }

    /// The key as the volume of `seg_id` holds it: each schema column
    /// through the volume's column mapping. A column the volume predates
    /// holds one value for every row and orders nothing, so it is left
    /// out. None when the segment is not registered
    fn volume_key(&self, seg_id: u64, key: &[usize]) -> Option<Vec<usize>> {
        use super::writer::ColSource;
        let segs = self.segments.read();
        let mapping = &segs.get(&seg_id)?.mapping;
        Some(
            key.iter()
                .filter_map(|&column| {
                    if mapping.is_identity {
                        return Some(column);
                    }
                    match mapping.sources.get(column) {
                        Some(ColSource::Volume(v)) => Some(*v),
                        _ => None,
                    }
                })
                .collect(),
        )
    }

    /// The verdict decided earlier for the volume of `seg_id` under `key`
    pub fn known_key_order(&self, seg_id: u64, key: &[usize]) -> Option<bool> {
        if key.is_empty() {
            // Without a key the order is the row id order; the writer records it
            let known = self
                .segments
                .read()
                .get(&seg_id)
                .map(|cs| cs.volume.meta.row_order.get().map(Option::is_none));
            return match known {
                None => Some(true),
                Some(Some(ascending)) => Some(ascending),
                Some(None) => self.cached_key_order(seg_id, &ROW_ID_ORDER),
            };
        }
        let columns = self.volume_key(seg_id, key)?;
        self.cached_key_order(seg_id, &columns)
    }

    fn cached_key_order(&self, seg_id: u64, columns: &[usize]) -> Option<bool> {
        self.key_order_verdicts
            .lock()
            .get(&seg_id)
            .and_then(|(checked, verdict)| (checked[..] == *columns).then_some(*verdict))
    }

    /// Decide whether the volume of `seg_id` holds its rows in `key` order,
    /// loading a cold volume to do it, and keep the verdict; a segment no
    /// longer registered is in order
    pub fn decide_key_order(&self, seg_id: u64, key: &[usize]) -> crate::core::Result<bool> {
        if key.is_empty() {
            return Ok(self.decide_row_id_order(seg_id));
        }
        let Some(columns) = self.volume_key(seg_id, key) else {
            return Ok(true);
        };
        let volume = {
            let segs = self.segments.read();
            segs.get(&seg_id).map(|cs| Arc::clone(&cs.volume))
        };
        let volume = match volume {
            Some(v) if !v.is_cold() => Some(v),
            Some(_) => self.ensure_volume(seg_id)?,
            None => None,
        };
        let Some(volume) = volume else {
            return Ok(true);
        };
        let verdict = volume.in_key_order(&columns)?;
        self.key_order_verdicts
            .lock()
            .insert(seg_id, (columns, verdict));
        Ok(verdict)
    }

    /// Scan the row ids of a volume read from disk once, outside the
    /// segments lock, and keep whether they ascend; a segment no longer
    /// registered is in order
    fn decide_row_id_order(&self, seg_id: u64) -> bool {
        let volume = self
            .segments
            .read()
            .get(&seg_id)
            .map(|cs| Arc::clone(&cs.volume));
        let Some(volume) = volume else {
            return true;
        };
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::test_failpoints::row_id_order_scanned();
        let verdict = volume.meta.row_ids.ascends();
        self.key_order_verdicts
            .lock()
            .insert(seg_id, (ROW_ID_ORDER.to_vec(), verdict));
        verdict
    }

    /// Keep that the volume of `seg_id` was written in the order of its own
    /// `columns`: the physical positions, which the writer knows, not a
    /// schema key, which the mapping current at the time would resolve
    /// against a schema the volume may no longer match
    pub fn record_key_order(&self, seg_id: u64, columns: &[usize]) {
        self.key_order_verdicts
            .lock()
            .insert(seg_id, (columns.to_vec(), true));
    }

    /// Drop the verdicts of segments that are gone
    fn forget_key_order(&self, segment_ids: &[u64]) {
        let mut verdicts = self.key_order_verdicts.lock();
        for id in segment_ids {
            verdicts.remove(id);
        }
    }

    /// Count segments below the target row count (sub-target volumes that need merging).
    pub fn sub_target_segment_count(&self, target_rows: usize) -> usize {
        let manifest = self.manifest.read();
        manifest
            .segments
            .iter()
            .filter(|s| s.row_count < target_rows)
            .count()
    }

    /// Check if a segment with the given ID is already registered (loaded in memory).
    pub fn has_segment(&self, segment_id: u64) -> bool {
        self.segments.read().contains_key(&segment_id)
    }

    /// Check if a segment exists in the manifest (source of truth for what should be loaded).
    /// Cheaper than `load_volume_for_existing_segment` — no volume data needed.
    pub fn manifest_has_segment(&self, segment_id: u64) -> bool {
        self.manifest
            .read()
            .segments
            .iter()
            .any(|s| s.segment_id == segment_id)
    }

    /// Register a new segment, acquiring its file owner before publication.
    pub fn register_segment(
        &self,
        segment_id: u64,
        volume: Arc<FrozenVolume>,
        meta: SegmentMeta,
        schema: Option<&crate::core::Schema>,
    ) -> crate::core::Result<()> {
        let file = volume.file_owner().or_else(|| self.file_of(segment_id));
        if let Some(file) = &file {
            file.remember(&volume);
        }
        self.register_segment_with_owner(segment_id, volume, meta, schema, file, None)
    }

    /// Attaches a side file to the segment registered under `segment_id`,
    /// by the copy-on-write swap registration uses: a reader holding an
    /// older snapshot keeps the segment as it was. None when the segment
    /// is no longer registered; else the side attached before, if any,
    /// which is the caller's to retire
    pub(crate) fn attach_side(
        &self,
        segment_id: u64,
        side: Arc<super::secondary::IndexFile>,
    ) -> Option<Option<Arc<super::secondary::IndexFile>>> {
        let mut segments = self.segments.write();
        segments.get(&segment_id)?;
        let mut new_map = (**segments).clone();
        let before = new_map
            .get_mut(&segment_id)
            .and_then(|segment| segment.side.replace(side));
        *segments = Arc::new(new_map);
        Some(before)
    }

    /// Takes the side file out of every registered segment `stale` says
    /// so of, by the same copy-on-write swap: a reader holding an older
    /// snapshot keeps the segments as they were. The files taken out are
    /// the caller's to discard
    pub(crate) fn uncover_where(
        &self,
        stale: impl Fn(&ColdSegment) -> bool,
    ) -> Vec<Arc<super::secondary::IndexFile>> {
        let mut segments = self.segments.write();
        let ids: Vec<u64> = segments
            .iter()
            .filter(|(_, segment)| segment.side.is_some() && stale(segment))
            .map(|(id, _)| *id)
            .collect();
        if ids.is_empty() {
            return Vec::new();
        }
        let mut new_map = (**segments).clone();
        let taken = ids
            .iter()
            .filter_map(|id| new_map.get_mut(id).and_then(|segment| segment.side.take()))
            .collect();
        *segments = Arc::new(new_map);
        taken
    }

    /// Register with a prepared file owner and side file; no path or
    /// registry lookup occurs.
    pub(crate) fn register_segment_with_owner(
        &self,
        segment_id: u64,
        volume: Arc<FrozenVolume>,
        meta: SegmentMeta,
        schema: Option<&crate::core::Schema>,
        file: Option<Arc<super::writer::VolumeFile>>,
        side: Option<Arc<super::secondary::IndexFile>>,
    ) -> crate::core::Result<()> {
        // Both manifest and segments must be updated atomically under write locks.
        // The bitmap computation runs inside the critical section — this is safe
        // because the segments write lock only blocks other writers (readers clone
        // the Arc), and concurrent writers are already serialized by seal_fence.
        {
            let seg_schema_version = meta.schema_version;
            let mut manifest = self.manifest.write();
            let mapping = mapping_for(&manifest, &volume, seg_schema_version, schema)?;
            if segment_id >= manifest.next_segment_id {
                manifest.next_segment_id = segment_id + 1;
            }
            manifest.add_segment(meta);
            let cold = ColdSegment {
                volume,
                mapping,
                schema_version: seg_schema_version,
                visible: None,
                dead: None,
                file,
                side,
                born: None,
            };
            let seg_ids: Vec<u64> = manifest.segments.iter().map(|m| m.segment_id).collect();
            let bounds = segment_bounds(&manifest.segments);
            let mut segments = self.segments.write();
            let mut new_map = (**segments).clone();
            new_map.insert(segment_id, cold);
            compute_visibility_bitmaps(&seg_ids, &bounds, &mut new_map);
            // Before the segment is visible, so a reader that sees the volume
            // sees the generation that published it
            self.seal_generation
                .fetch_add(1, std::sync::atomic::Ordering::Release);
            *segments = Arc::new(new_map);
        }
        self.invalidate_count();
        self.has_segments_flag
            .store(true, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// The visibility a seal's registration of `volumes` changes in the
    /// segments as they stand, decided without holding the publication
    /// locks. Each volume is newer than every segment and holds ids the
    /// others do not, so only the older segments' rows are masked
    pub fn prepare_registration(&self, volumes: &[Arc<FrozenVolume>]) -> PreparedRegistration {
        let (order, segments) = {
            let manifest = self.manifest.read();
            let order: Vec<(u64, i64, i64)> = manifest
                .segments
                .iter()
                .map(|m| (m.segment_id, m.min_row_id, m.max_row_id))
                .collect();
            (order, Arc::clone(&*self.segments.read()))
        };
        let changes = visibility_changes(order.iter().copied(), &segments, volumes);
        PreparedRegistration {
            order: order.into_iter().map(|(seg_id, _, _)| seg_id).collect(),
            changes,
        }
    }

    /// Publishes a seal's volumes in one step with the visibility `prepared`
    /// decided, when the segment order and every bitmap it replaces still
    /// stand. Otherwise nothing is published and the volumes and the
    /// preparation come back, for the caller to let the preparation go and
    /// prepare again outside its locks. A published preparation comes back
    /// too, for the caller to let its buffers go outside its locks
    pub(crate) fn register_sealed(
        &self,
        volumes: Vec<SealedEntry>,
        mut prepared: PreparedRegistration,
        schema: Option<&crate::core::Schema>,
        born: Option<i64>,
    ) -> crate::core::Result<SealRegistration> {
        {
            let mut manifest = self.manifest.write();
            let mut segments = self.segments.write();
            let fresh = manifest.segments.len() == prepared.order.len()
                && manifest
                    .segments
                    .iter()
                    .zip(&prepared.order)
                    .all(|(m, id)| m.segment_id == *id)
                && prepared.changes.iter().all(|(id, base, _, _)| {
                    segments
                        .get(id)
                        .is_some_and(|cs| same_visible(&cs.visible, base))
                });
            #[cfg(feature = "test-failpoints")]
            let fresh = fresh && !crate::test_failpoints::seal_registration_forced_stale();
            if !fresh {
                return Ok(Err((volumes, prepared)));
            }
            let mappings = volumes
                .iter()
                .map(|(_, volume, meta, _, _, _)| {
                    mapping_for(&manifest, volume, meta.schema_version, schema)
                })
                .collect::<crate::core::Result<Vec<_>>>()?;
            let mut dead_ids: Vec<i64> = volumes
                .iter()
                .flat_map(|(_, volume, _, _, _, dead)| {
                    let ids = &volume.meta.row_ids;
                    dead.iter()
                        .flat_map(|dead| dead.iter().map(|&pos| ids.at(pos as usize)))
                })
                .collect();
            dead_ids.sort_unstable();
            let mut new_map = (**segments).clone();
            for ((segment_id, volume, meta, file, side, dead), mapping) in
                volumes.into_iter().zip(mappings)
            {
                if segment_id >= manifest.next_segment_id {
                    manifest.next_segment_id = segment_id + 1;
                }
                let seg_schema_version = meta.schema_version;
                manifest.add_segment(meta);
                if let Some(dead) = &dead {
                    manifest.dead_copies.insert(segment_id, Arc::clone(dead));
                }
                let visible = dead
                    .as_ref()
                    .map(|dead| Arc::new(bits_without(volume.meta.row_count, dead)));
                new_map.insert(
                    segment_id,
                    ColdSegment {
                        volume,
                        mapping,
                        schema_version: seg_schema_version,
                        visible,
                        dead,
                        file,
                        side,
                        born,
                    },
                );
            }
            for (id, _, bits, hidden) in prepared.changes.iter_mut() {
                if let Some(cs) = new_map.get_mut(id) {
                    if !dead_ids.is_empty() && !hidden.is_empty() {
                        unmask_dead_ids(hidden, Arc::make_mut(bits).as_mut_slice(), &dead_ids);
                    }
                    cs.visible = Some(Arc::clone(bits));
                }
            }
            // Before the segments are visible, so a reader that sees a volume
            // sees the generation that published it
            self.seal_generation
                .fetch_add(1, std::sync::atomic::Ordering::Release);
            if born.is_some() {
                self.has_unborn
                    .store(true, std::sync::atomic::Ordering::Release);
            }
            *segments = Arc::new(new_map);
        }
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::test_failpoints::seal_generation_moved();
        self.invalidate_count();
        self.has_segments_flag
            .store(true, std::sync::atomic::Ordering::Relaxed);
        Ok(Ok(prepared))
    }

    /// Load a volume into the segments map for an existing manifest entry.
    /// Returns true if the segment_id was found in the manifest and loaded,
    /// false if the segment_id is not in the manifest.
    /// This avoids adding duplicate segment metadata when the manifest was
    /// pre-loaded from disk and volumes are loaded separately.
    /// Whether `volume` was read from the file the manifest recorded for the
    /// segment; true when it recorded none (written before V8, or V4)
    pub fn is_recorded_file(&self, segment_id: u64, volume: &FrozenVolume) -> bool {
        match self.manifest.read().identities.get(&segment_id) {
            Some(recorded) => volume.meta.file_identity.get() == Some(recorded),
            None => true,
        }
    }

    pub fn load_volume_for_existing_segment(
        &self,
        segment_id: u64,
        volume: Arc<FrozenVolume>,
        side: Option<Arc<super::secondary::IndexFile>>,
    ) -> bool {
        let manifest = self.manifest.read();
        let seg_schema_version = manifest
            .segments
            .iter()
            .find(|s| s.segment_id == segment_id)
            .map(|s| s.schema_version);
        // Loaded with the segment, before any visibility is computed
        let dead = manifest.dead_copies.get(&segment_id).cloned();
        // Column renames are already merged into column_name_map before Arc
        // wrapping in load_standalone_volumes.
        drop(manifest);

        if let Some(schema_version) = seg_schema_version {
            // A file-backed volume carries the handle it was opened with;
            // only a memory-backed one has to resolve a path here
            let file = volume.file_owner().or_else(|| self.file_of(segment_id));
            if let Some(file) = &file {
                file.remember(&volume);
            }
            let cold = ColdSegment {
                mapping: super::writer::ColumnMapping {
                    sources: (0..volume.columns.len())
                        .map(super::writer::ColSource::Volume)
                        .collect(),
                    names: Vec::new(),
                    is_identity: true,
                },
                volume,
                schema_version,
                visible: None,
                dead,
                file,
                side,
                born: None,
            };
            let mut segments = self.segments.write();
            let mut new_map = (**segments).clone();
            new_map.insert(segment_id, cold);
            *segments = Arc::new(new_map);
            self.has_segments_flag
                .store(true, std::sync::atomic::Ordering::Relaxed);

            true
        } else {
            false
        }
    }

    /// Rename this segment manager's table (for ALTER TABLE RENAME).
    pub fn rename(&self, new_name: &str) {
        *self.table_name.write() = SmartString::from(new_name);
        self.manifest.write().table_name = SmartString::from(new_name);
    }

    /// Renames the table and moves its files as one step under the
    /// reload lock: `move_dir` moves the directory and moves every
    /// holder's path with it, and the name changes only once the move
    /// succeeded, so a reload meanwhile waits and then looks in the
    /// right place. A failed move leaves the name and the files as they
    /// were
    pub fn rename_with(
        &self,
        new_name: &str,
        move_dir: impl FnOnce() -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        let _reload = self.reloading.lock();
        move_dir()?;
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::test_failpoints::rename_directory_moved();
        self.rename(new_name);
        Ok(())
    }

    /// Whether the table has its id while its files lie under its name
    pub fn awaits_move(&self) -> bool {
        self.awaits_move.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Notes that this manager was loaded from the directory named after
    /// its table though its manifest carries an id: `take_id` stopped there
    pub fn loaded_under_name(&self) {
        self.awaits_move
            .store(true, std::sync::atomic::Ordering::Release);
    }

    /// Gives a table created before ids the id `id`, written into its
    /// manifest where it lies. The directory moves by `move_to_id_directory`,
    /// once the log restates the table with the id
    pub fn take_id(&self, id: TableId) -> Result<()> {
        self.loaded_under_name();
        self.manifest.write().table_id = Some(id);
        let _ = self.table_id.set(id);
        self.persist_manifest_only()?;
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::test_failpoints::adoption_manifest_written();
        Ok(())
    }

    /// Moves the directory named after the table to its id's, under the
    /// reload lock, every holder of a file with it
    pub fn move_to_id_directory(&self) -> Result<()> {
        let (Some(volume_dir), Some(old_dir), Some(id)) =
            (self.volume_dir.as_ref(), self.table_dir(), self.table_id())
        else {
            return Ok(());
        };
        let new_dir = volume_dir.join(id.to_string());
        let _reload = self.reloading.lock();
        super::writer::VolumeFile::relocate(&old_dir, &new_dir, || {
            std::fs::rename(&old_dir, &new_dir)
        })
        .and_then(|()| sync_dir(volume_dir))
        .map_err(|e| {
            crate::core::Error::internal(format!(
                "failed to move {} to {}: {}",
                old_dir.display(),
                new_dir.display(),
                e
            ))
        })?;
        self.awaits_move
            .store(false, std::sync::atomic::Ordering::Release);
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::test_failpoints::adoption_directory_moved();
        Ok(())
    }

    /// Add tombstone row_ids with their commit_seq (when the tombstone was created).
    /// Lock order: manifest FIRST, then tombstones (matches read paths like
    /// deduped_row_count, total_row_count, check_value_exists_in_segments).
    /// The commit_seq enables snapshot isolation: older snapshots don't see
    /// newer tombstones, so the original cold row remains visible to them.
    pub fn add_tombstones(&self, row_ids: &[i64], commit_seq: u64) {
        if row_ids.is_empty() {
            return;
        }
        let _manifest = self.manifest.write();
        let mut ts_guard = self.tombstones.write();
        let ts = Arc::make_mut(&mut *ts_guard);
        let mut changed = false;
        for &rid in row_ids {
            // An existing tombstone takes the new commit_seq when it differs,
            // so repeated seal-skip tombstones get a fresh sequence that
            // won't match an older compaction snapshot
            if ts.insert(rid, commit_seq) != Some(commit_seq) {
                changed = true;
            }
        }
        if changed {
            self.invalidate_count();
        }
    }

    /// Remove tombstones only for row_ids that were in the compacted volumes.
    /// Used by partial compaction (merging a subset of volumes) where tombstones
    /// for unmerged volumes must remain.
    pub fn remove_tombstones_for_rows(&self, row_ids: &KeySet<i64>) {
        if row_ids.is_empty() {
            return;
        }
        let _manifest = self.manifest.write();
        let mut ts_guard = self.tombstones.write();
        let removed = remove_tombstones_where(
            &mut ts_guard,
            row_ids.capacity(),
            || row_ids.iter().copied(),
            |rid, _| row_ids.contains(&rid),
        );
        if removed {
            self.invalidate_count();
        }
    }

    /// Remove the tombstones a compaction applied, given as (row_id,
    /// commit_seq): each goes only while its commit_seq is still that one,
    /// so a newer stamp stays. A shared map is copied only when one goes.
    pub fn remove_applied_tombstones(&self, applied: &[(i64, u64)]) {
        if applied.is_empty() {
            return;
        }
        let _manifest = self.manifest.write();
        let mut ts_guard = self.tombstones.write();
        let current = |map: &KeyMap<i64, u64>, &(rid, seq): &(i64, u64)| {
            count_cleanup_visit();
            map.get(&rid) == Some(&seq)
        };
        if Arc::get_mut(&mut ts_guard).is_none() && !applied.iter().any(|p| current(&ts_guard, p)) {
            return;
        }
        let map = Arc::make_mut(&mut ts_guard);
        let before = map.len();
        for pair in applied {
            if current(map, pair) {
                map.remove(&pair.0);
            }
        }
        if map.len() != before {
            self.invalidate_count();
        }
    }

    /// Get an Arc reference to the tombstone map. O(1) — no data clone.
    /// Use this for read-only access (membership checks, iteration).
    /// Keys are row_ids, values are commit_seq (for snapshot filtering).
    pub fn tombstone_set_arc(&self) -> Arc<KeyMap<i64, u64>> {
        Arc::clone(&*self.tombstones.read())
    }

    /// Check if the tombstone set is empty without cloning.
    pub fn is_tombstone_set_empty(&self) -> bool {
        self.tombstones.read().is_empty()
    }

    // ---- Per-transaction pending tombstones ----

    /// Track a cold row_id as pending tombstone for a transaction.
    /// Called during DML (UPDATE/DELETE of cold rows).
    pub fn add_pending_tombstone(&self, txn_id: i64, row_id: i64) {
        self.pending_txn_tombstones
            .write()
            .entry(txn_id)
            .or_default()
            .entry(row_id)
            .or_insert_with(next_write_order);
    }

    /// Get pending tombstone row_ids for a transaction (for WAL recording).
    pub fn get_pending_tombstones(&self, txn_id: i64) -> Vec<i64> {
        self.pending_txn_tombstones
            .read()
            .get(&txn_id)
            .map(|set| set.keys().copied().collect())
            .unwrap_or_default()
    }

    /// Insert pending tombstones for a transaction directly into a set (no Vec clone).
    pub fn insert_pending_tombstones_into(
        &self,
        of: Pending,
        dest: &mut crate::common::KeySet<i64>,
    ) {
        if let Some(ids) = self.pending_txn_tombstones.read().get(&of.txn_id) {
            for (&id, &at) in ids {
                if at <= of.cut {
                    dest.insert(id);
                }
            }
        }
    }

    /// Get the count of pending tombstones for a transaction without cloning.
    pub fn pending_tombstone_count(&self, of: Pending) -> usize {
        let pending = self.pending_txn_tombstones.read();
        let Some(ids) = pending.get(&of.txn_id) else {
            return 0;
        };
        match of.cut {
            EVERY_WRITE => ids.len(),
            cut => ids.values().filter(|&&at| at <= cut).count(),
        }
    }

    /// Check if a specific row_id is a pending tombstone for a transaction.
    /// O(1) with KeySet (was O(n) with Vec).
    pub fn is_pending_tombstone(&self, of: Pending, row_id: i64) -> bool {
        self.pending_txn_tombstones
            .read()
            .get(&of.txn_id)
            .and_then(|set| set.get(&row_id))
            .is_some_and(|&at| at <= of.cut)
    }

    /// The ids among `ids` with a pending tombstone of `of`; none looked
    /// up when the transaction has no pending set. Room for more than fit
    /// inline is made with the lock released, then the ids are read again
    pub(crate) fn pending_among(
        &self,
        of: Pending,
        ids: impl Iterator<Item = i64> + Clone,
    ) -> smallvec::SmallVec<[i64; 4]> {
        let mut found = smallvec::SmallVec::new();
        loop {
            let pending = self.pending_txn_tombstones.read();
            #[cfg(feature = "test-failpoints")]
            let locked = crate::test_failpoints::PendingSetLock::enter();
            found.clear();
            let Some(set) = pending.get(&of.txn_id) else {
                return found;
            };
            let held = |id: &i64| set.get(id).is_some_and(|&at| at <= of.cut);
            let mut needed = 0;
            for id in ids.clone().filter(held) {
                if found.len() < found.capacity() {
                    found.push(id);
                }
                needed += 1;
            }
            if needed <= found.capacity() {
                return found;
            }
            #[cfg(feature = "test-failpoints")]
            drop(locked);
            drop(pending);
            found.reserve_exact(needed);
        }
    }

    /// Commit pending tombstones: move from per-txn pending to shared tombstone set.
    /// The commit_seq is the transaction's commit sequence, used for snapshot
    /// isolation: older snapshots won't see these tombstones.
    pub fn commit_pending_tombstones(&self, txn_id: i64, commit_seq: u64) {
        let pending = self.pending_txn_tombstones.write().remove(&txn_id);
        if let Some(ids) = pending
            && !ids.is_empty()
        {
            let id_vec: Vec<i64> = ids.into_keys().collect();
            self.add_tombstones(&id_vec, commit_seq);
        }
    }

    /// Rollback pending tombstones: discard without applying.
    pub fn rollback_pending_tombstones(&self, txn_id: i64) {
        self.pending_txn_tombstones.write().remove(&txn_id);
    }

    /// Discard the pending tombstones made after a timestamp (savepoint rollback)
    /// and return the row_ids discarded, so their row claims can be released.
    pub fn rollback_pending_tombstones_after(&self, txn_id: i64, timestamp: i64) -> Vec<i64> {
        let mut discarded = Vec::new();
        if let Some(ids) = self.pending_txn_tombstones.write().get_mut(&txn_id) {
            ids.retain(|&row_id, tombstoned_at| {
                let keep = *tombstoned_at <= timestamp;
                if !keep {
                    discarded.push(row_id);
                }
                keep
            });
        }
        discarded
    }

    /// Check if a txn has any pending tombstones (for has_local_changes):
    /// whatever their order, so a read at a cut declines a shortcut too
    pub fn has_pending_tombstones(&self, txn_id: i64) -> bool {
        self.pending_txn_tombstones
            .read()
            .get(&txn_id)
            .is_some_and(|v| !v.is_empty())
    }

    /// Check if a row_id is tombstoned (any commit_seq).
    pub fn is_tombstoned(&self, row_id: i64) -> bool {
        self.tombstones.read().contains_key(&row_id)
    }

    /// Check if a row_id exists in any segment (not tombstoned).
    ///
    /// Used for constraint checking (PK/UNIQUE).
    pub fn row_exists(&self, row_id: i64) -> Result<bool> {
        let ts = Arc::clone(&*self.tombstones.read());
        if ts.contains_key(&row_id) {
            return Ok(false);
        }
        // Metadata-only check (binary search on row_ids). Does not access
        // column data, so no mark_accessed — should not pin volumes.
        let (seg_ids, segments) = {
            let manifest = self.manifest.read();
            let seg_ids: Vec<(u64, i64, i64)> = manifest
                .segments
                .iter()
                .map(|m| (m.segment_id, m.min_row_id, m.max_row_id))
                .collect();
            let segments = Arc::clone(&*self.segments.read());
            (seg_ids, segments)
        };
        for (seg_id, min_id, max_id) in &seg_ids {
            if row_id < *min_id || row_id > *max_id {
                continue;
            }
            if let Some(cold) = segments.get(seg_id)
                && cold.locate_authoritative(row_id).is_some()
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// The cold rows of `row_ids`, normalized to the current schema, added to
    /// `out`. After ALTER TABLE ADD COLUMN, cold volumes may have fewer columns;
    /// the defaults fill them. The tombstones and volumes are taken once, so
    /// every id answers for one state; newest-first, so an overlapping id
    /// gives its newest copy. A volume whose publishing commit `cut` does not
    /// count holds no row yet. Only the target cold volume is reloaded.
    pub fn get_cold_rows_normalized(
        &self,
        row_ids: impl IntoIterator<Item = i64>,
        needed: Option<&[bool]>,
        cut: &crate::storage::mvcc::registry::CommitCut,
        out: &mut crate::core::RowVec,
    ) -> crate::core::Result<()> {
        let ts = Arc::clone(&*self.tombstones.read());
        let (seg_ids, segments) = {
            let manifest = self.manifest.read();
            let seg_ids: Vec<(u64, i64, i64)> = manifest
                .segments
                .iter()
                .rev()
                .map(|m| (m.segment_id, m.min_row_id, m.max_row_id))
                .collect();
            let segments = Arc::clone(&*self.segments.read());
            (seg_ids, segments)
        };
        #[cfg(feature = "test-failpoints")]
        let mut looked_up = false;
        'ids: for row_id in row_ids {
            #[cfg(feature = "test-failpoints")]
            if std::mem::replace(&mut looked_up, true) {
                crate::test_failpoints::cold_row_fetched();
            }
            // A tombstone of a commit `cut` does not count hides nothing yet
            if ts.get(&row_id).is_some_and(|&seq| cut.sees(seq as i64)) {
                continue;
            }
            for (seg_id, min_id, max_id) in &seg_ids {
                if row_id < *min_id || row_id > *max_id {
                    continue;
                }
                if let Some(cold) = segments.get(seg_id)
                    && cold.born.is_none_or(|seq| cut.sees(seq))
                    && let Some(idx) = cold.locate_authoritative(row_id)
                {
                    let vol = if cold.volume.is_cold() {
                        // Through the file this capture pinned, so a segment a
                        // compaction dropped since is still the one read
                        let loaded = match &cold.file {
                            Some(handle) => self.ensure_pinned_volume(*seg_id, handle)?,
                            None => self.ensure_volume(*seg_id)?,
                        };
                        match loaded {
                            Some(v) => v,
                            None => {
                                // A segment without a pinned file that compaction
                                // removed, which takes no born volume: fresh state
                                if let Some(row) =
                                    self.get_cold_row_normalized_retry(row_id, needed, cut)?
                                {
                                    out.push((row_id, row));
                                }
                                continue 'ids;
                            }
                        }
                    } else {
                        cold.volume.mark_accessed();
                        Arc::clone(&cold.volume)
                    };
                    out.push((row_id, row_of(&vol, idx, &cold.mapping, needed)?));
                    continue 'ids;
                }
            }
        }
        Ok(())
    }

    /// Retry get_cold_row_normalized with a fresh consistent snapshot after compaction.
    fn get_cold_row_normalized_retry(
        &self,
        row_id: i64,
        needed: Option<&[bool]>,
        cut: &crate::storage::mvcc::registry::CommitCut,
    ) -> crate::core::Result<Option<crate::core::Row>> {
        self.ensure_columns();
        let (seg_ids, segments) = {
            let manifest = self.manifest.read();
            let seg_ids: Vec<u64> = manifest
                .segments
                .iter()
                .rev()
                .map(|m| m.segment_id)
                .collect();
            let segments = Arc::clone(&*self.segments.read());
            (seg_ids, segments)
        };
        for seg_id in &seg_ids {
            if let Some(cold) = segments.get(seg_id)
                && cold.born.is_none_or(|seq| cut.sees(seq))
                && let Some(idx) = cold.locate_authoritative(row_id)
            {
                if cold.volume.is_cold() {
                    return Err(crate::core::Error::Internal {
                        message: format!(
                            "table '{}': cold volume reload failed for segment {}; \
                                 refusing to serve partial data",
                            self.table_name.read(),
                            seg_id
                        ),
                    });
                }
                cold.volume.mark_accessed();
                return Ok(Some(row_of(&cold.volume, idx, &cold.mapping, needed)?));
            }
        }
        Ok(None)
    }

    /// Check if a row_id actually exists in any loaded volume.
    /// Does NOT check tombstones. Used for idempotent WAL replay.
    /// Uses binary search on the volume's row_ids for O(log n) per segment.
    pub fn is_row_id_in_volume(&self, row_id: i64) -> Result<bool> {
        let (seg_ids, segments) = {
            let manifest = self.manifest.read();
            let seg_ids: Vec<(u64, i64, i64)> = manifest
                .segments
                .iter()
                .map(|m| (m.segment_id, m.min_row_id, m.max_row_id))
                .collect();
            let segments = Arc::clone(&*self.segments.read());
            (seg_ids, segments)
        };
        for (seg_id, min_id, max_id) in &seg_ids {
            if row_id < *min_id || row_id > *max_id {
                continue;
            }
            if let Some(cold) = segments.get(seg_id)
                && cold.locate_authoritative(row_id).is_some()
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Get the total live row count across all segments (minus tombstones).
    /// NOTE: This is a fast estimate that does not deduplicate overlapping row_ids.
    /// Use `deduped_row_count()` for an exact count.
    pub fn total_row_count(&self) -> usize {
        let manifest = self.manifest.read();
        let ts_count = self.tombstones.read().len();
        let total: usize = manifest.segments.iter().map(|s| s.row_count).sum();
        let dead: usize = manifest.dead_copies.values().map(|d| d.len()).sum();
        total.saturating_sub(ts_count).saturating_sub(dead)
    }

    /// Whether any segment holds copies that never got authority: volume
    /// statistics count them, so a stats shortcut must not be taken
    pub fn has_dead_copies(&self) -> bool {
        !self.manifest.read().dead_copies.is_empty()
    }

    /// Whether a volume is in a V4 file, which compaction rewrites as V5
    pub fn has_v4_volumes(&self) -> bool {
        self.segments
            .read()
            .values()
            .any(|cs| cs.file.as_ref().is_some_and(|file| file.is_v4()))
    }

    /// Get the exact deduplicated row count across all segments.
    /// Uses a cached value that is invalidated on segment/tombstone changes.
    pub fn deduped_row_count(&self) -> Result<usize> {
        // Read before the maps are captured, so a change published after
        // the capture leaves the stored count stale
        let epoch = self.count_epoch.load(std::sync::atomic::Ordering::Acquire);
        if let Some((at, count)) = *self.cached_count.lock()
            && at == epoch
        {
            return Ok(count);
        }
        let count = self.compute_deduped_row_count()?;
        *self.cached_count.lock() = Some((epoch, count));
        Ok(count)
    }

    /// Make every cached count stale; called after the change is published
    fn invalidate_count(&self) {
        self.count_epoch
            .fetch_add(1, std::sync::atomic::Ordering::Release);
    }

    /// Acquire a shared guard while performing a cold check + hot insert.
    /// Seal takes the exclusive guard so it cannot move rows between the
    /// cold visibility check and hot publication.
    #[inline]
    pub fn acquire_seal_read(&self) -> SealRead<'_> {
        let guard = self.seal_fence.read();
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::test_failpoints::seal_fence_entered();
        SealRead { _guard: guard }
    }

    /// Acquire the exclusive guard for the seal critical section.
    #[inline]
    pub fn acquire_seal_write(&self) -> parking_lot::RwLockWriteGuard<'_, ()> {
        self.seal_fence.write()
    }

    /// The exclusive guard, waited for up to `wait`; None when a reader
    /// still holds the fence. A caller holding the DDL guard waits no
    /// longer: the reader may be a setter waiting for that guard, or a
    /// statement on the caller's own thread
    pub(crate) fn try_seal_write(
        &self,
        wait: std::time::Duration,
    ) -> Option<parking_lot::RwLockWriteGuard<'_, ()>> {
        #[cfg(not(target_arch = "wasm32"))]
        let held = self.seal_fence.try_write_for(wait);
        // Single-threaded: a reader now is on this thread
        #[cfg(target_arch = "wasm32")]
        let held = {
            let _ = wait;
            self.seal_fence.try_write()
        };
        held
    }

    /// Current generation of the segment set. Incremented when a segment is
    /// registered and when the set is cleared, so a reader that took it before
    /// sees every change that can take a row away.
    #[inline]
    pub fn seal_generation(&self) -> u64 {
        self.seal_generation
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// The seal generation of a settled state, read under the fence: a
    /// seal halfway through its publication, its segment registered and
    /// its hot rows not yet removed, is never taken for done
    pub fn settled_seal_generation(&self) -> u64 {
        let _fence = self.acquire_seal_read();
        self.seal_generation()
    }

    /// `settled_seal_generation` when the fence is free to read now; None
    /// rather than waiting, for a caller that may already hold it
    pub(crate) fn try_settled_seal_generation(&self) -> Option<u64> {
        let _fence = self.seal_fence.try_read()?;
        Some(self.seal_generation())
    }

    /// Record the current seal generation for a transaction. Called under
    /// the seal read fence during INSERT so the value is consistent.
    /// Stores the minimum (earliest) generation seen by this txn, so that
    /// a later INSERT within the same txn cannot hide an earlier seal.
    #[inline]
    pub fn record_txn_seal_generation(&self, txn_id: i64) {
        let seal_gen = self.seal_generation();
        let mut map = self.txn_seal_gens.lock();
        map.entry(txn_id)
            .and_modify(|existing| {
                if seal_gen < *existing && *existing != UNCHECKED_WRITES {
                    *existing = seal_gen;
                }
            })
            .or_insert(seal_gen);
    }

    /// A write whose keys were not checked against the volumes: the commit
    /// rechecks them, whatever any later statement records
    #[inline]
    pub fn mark_txn_unchecked(&self, txn_id: i64) {
        self.txn_seal_gens.lock().insert(txn_id, UNCHECKED_WRITES);
    }

    /// The generation the transaction's writes were checked at, the unchecked
    /// mark if any write was not, or None when no write recorded one
    pub fn txn_recorded_generation(&self, txn_id: i64) -> Option<u64> {
        self.txn_seal_gens.lock().get(&txn_id).copied()
    }

    /// Remove the seal generation record for a transaction (on commit/rollback).
    #[inline]
    pub fn clear_txn_seal_generation(&self, txn_id: i64) {
        self.txn_seal_gens.lock().remove(&txn_id);
    }

    /// Count visible rows using pre-computed visibility bitmaps.
    /// Falls back to hash-based dedup only when bitmaps are not available.
    fn compute_deduped_row_count(&self) -> Result<usize> {
        use std::sync::atomic::Ordering::Acquire;
        let done_before = self.cleanups_done.load(Acquire);
        // Tombstones first: they are removed only after the segment change
        // that takes their rows away is published
        let tombstones = Arc::clone(&*self.tombstones.read());
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::between_count_captures_reached();
        let segments = Arc::clone(&*self.segments.read());
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::count_captured();
        if segments.is_empty() {
            return Ok(0);
        }
        // Every tombstone has a visible copy in a lone segment, except while
        // a compaction holds tombstones its outputs no longer have rows for
        let lone = segments.len() == 1 && segments.values().all(|cs| cs.dead.is_none());
        let rows: usize = segments
            .values()
            .map(|cs| cs.volume.meta.row_ids.len())
            .sum();
        if lone && self.shortcut_trusted.load(Acquire) {
            // Open before done: a window closes counting done first
            let quiet = self.cleanups_open.load(Acquire) == 0
                && self.cleanups_done.load(Acquire) == done_before;
            if quiet {
                let count = rows.saturating_sub(tombstones.len());
                debug_assert!(same_as_walk(count, &segments, &tombstones));
                return Ok(count);
            }
        }
        let visible: usize = segments.values().map(visible_positions).sum();
        let count = if tombstones.is_empty() {
            visible
        } else {
            let mut bounds: Vec<(u64, i64, i64)> = self
                .manifest
                .read()
                .segments
                .iter()
                .map(|m| (m.segment_id, m.min_row_id, m.max_row_id))
                .collect();
            bounds.sort_unstable_by_key(|b| b.0);
            visible.saturating_sub(tombstoned_visible(&segments, &tombstones, &bounds))
        };
        debug_assert!(same_as_walk(count, &segments, &tombstones));
        if lone && visible == rows && count + tombstones.len() == rows {
            self.shortcut_trusted
                .store(true, std::sync::atomic::Ordering::Release);
        }
        Ok(count)
    }

    /// Get the cached column mapping for a volume. Computes on first call,
    /// returns cached on subsequent calls. Handles dropped columns + renames
    /// automatically. Call invalidate_mappings() on ALTER TABLE.
    pub fn get_volume_mapping(
        &self,
        seg_id: u64,
        _schema: &crate::core::Schema,
    ) -> super::writer::ColumnMapping {
        let segs = self.segments.read();
        if let Some(cold) = segs.get(&seg_id) {
            cold.mapping.clone()
        } else {
            super::writer::ColumnMapping {
                sources: Vec::new(),
                names: Vec::new(),
                is_identity: true,
            }
        }
    }

    /// Recompute all column mappings for loaded volumes.
    /// Called on ALTER TABLE (rename/drop/add column).
    /// Every mapping or none: a volume whose mapping cannot be computed
    /// leaves them all as they were
    pub fn invalidate_mappings(&self, schema: &crate::core::Schema) -> crate::core::Result<()> {
        let manifest = self.manifest.read();
        let drops = manifest.dropped_columns.clone();
        let renames = manifest.column_renames.clone();
        drop(manifest);
        let mut segs = self.segments.write();
        let mut new_map = (**segs).clone();
        for cold in new_map.values_mut() {
            cold.mapping = super::writer::compute_column_mapping_with_drops(
                schema,
                &cold.volume,
                &drops,
                cold.schema_version,
                &renames,
            )?;
        }
        *segs = Arc::new(new_map);
        Ok(())
    }

    /// Whether every volume's mapping can be computed under `schema` once
    /// `change` is applied to a copy of the history; nothing is changed. A
    /// column change asks before it records itself
    pub fn mappings_hold_after(
        &self,
        schema: &crate::core::Schema,
        change: impl FnOnce(&mut ColumnHistory),
    ) -> crate::core::Result<()> {
        let mut history = {
            let manifest = self.manifest.read();
            ColumnHistory {
                dropped: manifest.dropped_columns.clone(),
                renames: manifest.column_renames.clone(),
            }
        };
        change(&mut history);
        for cold in self.segments.read().values() {
            super::writer::compute_column_mapping_with_drops(
                schema,
                &cold.volume,
                &history.dropped,
                cold.schema_version,
                &history.renames,
            )?;
        }
        Ok(())
    }

    /// Record a column drop so old volumes don't leak stale data.
    /// `schema_version` is the current schema epoch at drop time. Only volumes
    /// with schema_version <= this value will have the column masked.
    pub fn record_column_drop(&self, col_name: &str, schema_version: u64, ddl_lsn: Option<u64>) {
        let mut manifest = self.manifest.write();
        drop_into(&mut manifest.dropped_columns, col_name, schema_version);
        if let Some(lsn) = ddl_lsn {
            Self::note_ddl_lsn_in(&mut manifest, lsn);
        }
    }

    /// Records that a column was added as `name` at `schema_version`, so
    /// that a volume sealed before reads none of its columns for this one.
    /// A statement records it before its log record, to read the rows
    /// already there through it, and gives the record's position after
    pub fn record_column_add(&self, name: &str, schema_version: u64, ddl_lsn: Option<u64>) {
        let mut manifest = self.manifest.write();
        add_into(&mut manifest.dropped_columns, name, schema_version);
        if let Some(lsn) = ddl_lsn {
            Self::note_ddl_lsn_in(&mut manifest, lsn);
        }
    }

    /// Takes back the last add recorded for `name`: the change was refused
    pub fn forget_column_add(&self, name: &str) {
        let marker = super::writer::add_marker(name);
        let mut manifest = self.manifest.write();
        let last = (manifest.dropped_columns.iter()).rposition(|(name, _)| name.as_str() == marker);
        if let Some(last) = last {
            manifest.dropped_columns.remove(last);
        }
    }

    /// Notes that the manifest holds every column change up to `lsn`
    pub fn note_ddl_lsn(&self, lsn: u64) {
        Self::note_ddl_lsn_in(&mut self.manifest.write(), lsn);
    }

    /// Forgets every rename, drop and add: each volume is one written under
    /// the schema's names since. The log position the history reached stays
    pub fn clear_column_history(&self) {
        let mut manifest = self.manifest.write();
        manifest.column_renames.clear();
        (manifest.dropped_columns)
            .retain(|(name, _)| name.as_str() == super::writer::DDL_LSN_MARKER);
    }

    /// The log position up to which this manifest holds every rename and
    /// drop, kept in the drop list under a name no column can carry; a
    /// change replayed from the log at or below it is already here
    pub fn ddl_recorded_lsn(&self) -> u64 {
        self.manifest
            .read()
            .dropped_columns
            .iter()
            .find(|(name, _)| name.as_str() == super::writer::DDL_LSN_MARKER)
            .map_or(0, |(_, lsn)| *lsn)
    }

    fn note_ddl_lsn_in(manifest: &mut TableManifest, lsn: u64) {
        match manifest
            .dropped_columns
            .iter_mut()
            .find(|(name, _)| name.as_str() == super::writer::DDL_LSN_MARKER)
        {
            Some((_, recorded)) => *recorded = (*recorded).max(lsn),
            None => manifest
                .dropped_columns
                .push((SmartString::from(super::writer::DDL_LSN_MARKER), lsn)),
        }
    }

    pub fn set_seal_overlap(&self, count: usize) {
        self.seal_overlap_count
            .store(count, std::sync::atomic::Ordering::Release);
    }

    /// Clear the seal overlap count. Called AFTER remove_moved_rows completes.
    pub fn clear_seal_overlap(&self) {
        self.seal_overlap_count
            .store(0, std::sync::atomic::Ordering::Release);
    }

    /// Get the current seal overlap count (for row_count correction).
    pub fn seal_overlap(&self) -> usize {
        self.seal_overlap_count
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Mark the start of an interval in which rows are leaving the table, and
    /// the end of it when the returned guard drops. A reader that took its
    /// view inside the interval cannot be answered from it: the rows it names
    /// may already be gone while the generation still reads the same.
    pub fn begin_destruction(&self) -> Destruction<'_> {
        self.destruction_count
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        self.destructions_begun
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        Destruction { mgr: self }
    }

    /// Destructive publications begun so far; a reader compares it before and
    /// after its read, with `is_destruction_in_progress` at both ends
    pub fn destructions_begun(&self) -> u64 {
        self.destructions_begun
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Set, under the DDL guard, once a column type change's record is
    /// durable and while its manifest is not written
    pub(crate) fn set_incomplete_change(&self, incomplete: bool) {
        self.incomplete_change
            .store(incomplete, std::sync::atomic::Ordering::Release);
    }

    /// Whether a column type change is durable and its manifest not written
    pub(crate) fn has_incomplete_change(&self) -> bool {
        self.incomplete_change
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Mark a compaction from before it publishes its outputs until the
    /// returned guard drops, after it removed the tombstones it applied
    pub(crate) fn open_cleanup(&self) -> CleanupWindow<'_> {
        self.cleanups_open
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        CleanupWindow { mgr: self }
    }

    /// Whether a destructive publication is in flight.
    pub fn is_destruction_in_progress(&self) -> bool {
        self.destruction_count
            .load(std::sync::atomic::Ordering::Acquire)
            > 0
    }

    /// Persist the manifest to disk (includes tombstones).
    pub fn persist(&self) -> Result<()> {
        self.persist_manifest_only()
    }

    /// Persist only the manifest.
    pub fn persist_manifest_only(&self) -> Result<()> {
        let Some(ref vol_dir) = self.volume_dir else {
            return Ok(());
        };

        // The manifest and the tombstones are taken together, manifest first;
        // the list is built and written outside both locks
        let _persisting = self.persisting.lock();
        if self.retired.load(std::sync::atomic::Ordering::Acquire) {
            return Ok(());
        }
        let loaded = Arc::clone(&*self.segments.read());
        let (manifest, tombstones) = {
            let mut manifest = self.manifest.write();
            // A segment's identity is recorded once, from the volume first
            // seen with it; a volume reloaded later never replaces it
            let TableManifest {
                segments,
                identities,
                ..
            } = &mut *manifest;
            let mut recorded = KeyMap::default();
            recorded.reserve(segments.len());
            for seg in segments.iter() {
                let identity = identities.get(&seg.segment_id).copied().or_else(|| {
                    loaded
                        .get(&seg.segment_id)
                        .and_then(|s| s.volume.meta.file_identity.get().copied())
                });
                if let Some(identity) = identity {
                    recorded.insert(seg.segment_id, identity);
                }
            }
            *identities = recorded;
            let tombstones = Arc::clone(&*self.tombstones.read());
            (manifest.clone(), tombstones)
        };
        drop(loaded);
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::test_failpoints::manifest_captured();
        #[cfg(feature = "test-failpoints")]
        if crate::test_failpoints::MANIFEST_WRITE_FAIL.load(std::sync::atomic::Ordering::Acquire) {
            return Err(crate::core::Error::internal(
                "failpoint: manifest write failed",
            ));
        }
        let table_dir = self.dir_in(vol_dir, manifest.table_name.as_str());
        std::fs::create_dir_all(&table_dir).map_err(|e| {
            crate::core::Error::internal(format!("failed to create table dir: {}", e))
        })?;

        let manifest_path = table_dir.join("manifest.bin");
        manifest.write_to_disk(&manifest_path, &tombstones)?;

        Ok(())
    }

    /// Removes the manifest of a dropped table, after its volumes: from then
    /// on no persist of this manager writes one again
    pub fn retire(&self) -> Result<()> {
        let _persisting = self.persisting.lock();
        self.retired
            .store(true, std::sync::atomic::Ordering::Release);
        let Some(table_dir) = self.table_dir() else {
            return Ok(());
        };
        let path = table_dir.join("manifest.bin");
        match std::fs::remove_file(&path) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(
                crate::core::Error::internal(format!("failed to remove {:?}: {}", path, e)),
            ),
            _ => Ok(()),
        }
    }

    /// Record a column rename. The caller must call invalidate_mappings()
    /// afterwards to recompute column mappings with the new rename.
    pub fn record_column_rename(
        &self,
        old_name: &str,
        new_name: &str,
        schema_version: u64,
        ddl_lsn: Option<u64>,
    ) {
        let mut manifest = self.manifest.write();
        let TableManifest {
            dropped_columns,
            column_renames,
            ..
        } = &mut *manifest;
        rename_into(
            dropped_columns,
            column_renames,
            old_name,
            new_name,
            schema_version,
        );
        if let Some(lsn) = ddl_lsn {
            Self::note_ddl_lsn_in(&mut manifest, lsn);
        }
    }

    /// Whether a rename carries no version: a build before the markers
    /// recorded it, and which volume column a name stands for is not known
    pub fn has_unversioned_renames(&self) -> bool {
        let manifest = self.manifest.read();
        (0..manifest.column_renames.len()).any(|ordinal| {
            let marker = super::writer::rename_marker(ordinal);
            !manifest
                .dropped_columns
                .iter()
                .any(|(name, _)| name.as_str() == marker)
        })
    }

    /// The largest schema version this table's manifest carries: of its
    /// segments, its drops and its rename markers. The engine's schema
    /// epoch restarts above it after an open, so versions recorded from
    /// then on order against the persisted ones
    pub fn max_schema_version(&self) -> u64 {
        let manifest = self.manifest.read();
        let segments = manifest.segments.iter().map(|s| s.schema_version);
        let drops = manifest
            .dropped_columns
            .iter()
            .filter(|(name, _)| name.as_str() != super::writer::DDL_LSN_MARKER)
            .map(|(_, v)| *v);
        segments.chain(drops).max().unwrap_or(0)
    }

    /// Load manifest from disk.
    pub fn load_from_disk(table_name: &str, volume_dir: &Path) -> Result<Option<Self>> {
        let table_dir = volume_dir.join(table_name);
        let manifest_path = table_dir.join("manifest.bin");

        if !manifest_path.try_exists()? {
            return Ok(None);
        }

        let stored = TableManifest::read_from_disk(&manifest_path)?;
        let manager = Self::from_manifest(stored, Some(volume_dir.to_path_buf()));

        Ok(Some(manager))
    }

    /// Remove all segments and tombstones (for DROP TABLE / TRUNCATE).
    pub fn clear(&self) {
        let _destruction = self.begin_destruction();
        {
            // The tombstones go while the manifest is held, so a persist
            // never takes the emptied segments with the old tombstones, and
            // after the segments, as a recount reads them the other way round
            let mut manifest = self.manifest.write();
            manifest.segments.clear();
            manifest.dead_copies.clear();
            {
                // The cold flag is written with the map it describes
                let mut segments = self.segments.write();
                *segments = Arc::new(KeyMap::default());
                self.has_cold
                    .store(false, std::sync::atomic::Ordering::Relaxed);
            }
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::segments_clearing();
            *self.tombstones.write() = Arc::new(KeyMap::default());
        }
        self.key_order_verdicts.lock().clear();
        self.invalidate_count();
        self.has_segments_flag
            .store(false, std::sync::atomic::Ordering::Relaxed);
        self.has_unborn
            .store(false, std::sync::atomic::Ordering::Release);
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::clear_before_generation();
        // Clearing takes rows away as much as a seal does, so a reader that
        // took the generation before it must see the change after
        self.seal_generation
            .fetch_add(1, std::sync::atomic::Ordering::Release);
    }

    /// Whether the manifest still lists every one of `ids`
    pub fn holds_all(&self, ids: &[u64]) -> bool {
        let mut sorted = ids.to_vec();
        sorted.sort_unstable();
        let manifest = self.manifest.read();
        let held = (manifest.segments.iter())
            .filter(|m| sorted.binary_search(&m.segment_id).is_ok())
            .count();
        held == sorted.len()
    }

    /// Remove specific segments after compaction.
    pub fn remove_segments(&self, segment_ids: &[u64]) {
        self.remove_segments_inner(segment_ids, true);
    }

    fn remove_segments_inner(&self, segment_ids: &[u64], _invalidate_cache: bool) {
        let (seg_ids, bounds): (Vec<u64>, _) = {
            let mut manifest = self.manifest.write();
            manifest.remove_segments(segment_ids);
            (
                manifest.segments.iter().map(|m| m.segment_id).collect(),
                segment_bounds(&manifest.segments),
            )
        };
        {
            let mut segments = self.segments.write();
            let mut new_map = (**segments).clone();
            for &id in segment_ids {
                new_map.remove(&id);
            }
            compute_visibility_bitmaps(&seg_ids, &bounds, &mut new_map);
            if self.has_cold.load(std::sync::atomic::Ordering::Relaxed)
                && !new_map.values().any(|cs| cs.volume.is_cold())
            {
                self.has_cold
                    .store(false, std::sync::atomic::Ordering::Relaxed);
            }
            *segments = Arc::new(new_map);
        }
        self.forget_key_order(segment_ids);
        self.invalidate_count();
    }

    /// Atomically replace old segments with multiple new ones, `sides`
    /// the outputs' side files in their order, opened before this call.
    /// Used by compaction-with-split when the merged output exceeds target_volume_rows.
    pub fn replace_segments_atomic_multi(
        &self,
        new_volumes: Vec<(u64, Arc<FrozenVolume>, SegmentMeta)>,
        old_segment_ids: &[u64],
        schema: Option<&crate::core::Schema>,
        sides: Vec<Option<Arc<super::secondary::IndexFile>>>,
    ) -> crate::core::Result<()> {
        if new_volumes.is_empty() {
            return self.replace_segments_atomic_remove_only(old_segment_ids);
        }
        self.publish_with(new_volumes, old_segment_ids, schema, sides, |_| {})
            .map(|_| ())
    }

    /// A replacement prepared outside the caller's DDL coordination: the
    /// outputs' owners taken, every row's visibility decided. The caller
    /// may take a side file out before it commits (`uncover`), and commits
    /// with `commit_replacement`.
    pub fn prepare_replacement(
        &self,
        new_volumes: Vec<(u64, Arc<FrozenVolume>, SegmentMeta)>,
        old_segment_ids: &[u64],
        sides: Vec<Option<Arc<super::secondary::IndexFile>>>,
    ) -> PreparedReplacement {
        let owners = self.output_owners(&new_volumes, sides);
        let prepared = self.prepare_publication(&new_volumes, old_segment_ids, &owners);
        PreparedReplacement {
            new_volumes,
            old_segment_ids: old_segment_ids.to_vec(),
            owners,
            prepared,
        }
    }

    /// Commits a prepared replacement whose preparation still stands. The
    /// decision is made under the publication's own write locks, before
    /// anything changes: a preparation the segments moved under since (a
    /// seal, a column change, a reload or an eviction) is handed back
    /// untouched, and the caller prepares again outside its locks
    /// (`into_parts`).
    pub fn commit_replacement(
        &self,
        replacement: PreparedReplacement,
        schema: Option<&crate::core::Schema>,
    ) -> crate::core::Result<std::result::Result<(), Box<PreparedReplacement>>> {
        self.commit_replacement_with(replacement, schema, || {})
    }

    /// `commit_replacement`, running `before_visible` once the replacement
    /// is decided and mapped, under those locks, just before the change is made
    pub(crate) fn commit_replacement_with(
        &self,
        replacement: PreparedReplacement,
        schema: Option<&crate::core::Schema>,
        before_visible: impl FnOnce(),
    ) -> crate::core::Result<std::result::Result<(), Box<PreparedReplacement>>> {
        let PreparedReplacement {
            new_volumes,
            old_segment_ids,
            owners,
            prepared,
        } = replacement;
        match self.commit_publication(
            prepared,
            &new_volumes,
            &old_segment_ids,
            schema,
            &owners,
            false,
            before_visible,
        )? {
            Ok(_) => {
                self.forget_key_order(&old_segment_ids);
                self.invalidate_count();
                Ok(Ok(()))
            }
            Err(prepared) => Ok(Err(Box::new(PreparedReplacement {
                new_volumes,
                old_segment_ids,
                owners,
                prepared,
            }))),
        }
    }

    /// The publication in its two steps, `between` run after the first
    /// and before the second; a test puts a seal there
    fn publish_with(
        &self,
        new_volumes: Vec<(u64, Arc<FrozenVolume>, SegmentMeta)>,
        old_segment_ids: &[u64],
        schema: Option<&crate::core::Schema>,
        sides: Vec<Option<Arc<super::secondary::IndexFile>>>,
        between: impl FnOnce(&Self),
    ) -> crate::core::Result<bool> {
        let owners = self.output_owners(&new_volumes, sides);
        let prepared = self.prepare_publication(&new_volumes, old_segment_ids, &owners);
        between(self);
        let fresh = self
            .commit_publication(
                prepared,
                &new_volumes,
                old_segment_ids,
                schema,
                &owners,
                true,
                || {},
            )?
            .unwrap_or(false);
        self.forget_key_order(old_segment_ids);
        self.invalidate_count();
        Ok(fresh)
    }

    /// The handle of each output's file, taken once before the publication
    /// locks, and its side file: `file_of` takes the process-wide registry
    /// lock, which a writer holding the seal fence must not wait on
    fn output_owners(
        &self,
        new_volumes: &[(u64, Arc<FrozenVolume>, SegmentMeta)],
        sides: Vec<Option<Arc<super::secondary::IndexFile>>>,
    ) -> Vec<Owners> {
        let mut sides = sides.into_iter();
        new_volumes
            .iter()
            .map(|(seg_id, volume, _)| {
                let file = volume.file_owner().or_else(|| self.file_of(*seg_id));
                if let Some(file) = &file {
                    file.remember(volume);
                }
                (file, sides.next().flatten())
            })
            .collect()
    }

    /// The segments as they will stand after a publication, with every
    /// row's visibility decided, built outside the locks on a snapshot of
    /// the segments; `commit_publication` checks the snapshot still
    /// stands before it swaps the map in
    fn prepare_publication(
        &self,
        new_volumes: &[(u64, Arc<FrozenVolume>, SegmentMeta)],
        old_segment_ids: &[u64],
        owners: &[Owners],
    ) -> PreparedPublication {
        let (snapshot, order, mut bounds, mut map) = {
            let manifest = self.manifest.read();
            let segments = self.segments.read();
            let order: Vec<u64> = manifest.segments.iter().map(|m| m.segment_id).collect();
            let bounds = segment_bounds(&manifest.segments);
            let born = newest_birth(&segments, old_segment_ids);
            let mut map = (**segments).clone();
            for &id in old_segment_ids {
                map.remove(&id);
            }
            for ((seg_id, vol, meta), owner) in new_volumes.iter().zip(owners) {
                map.insert(
                    *seg_id,
                    ColdSegment {
                        mapping: identity_mapping(vol),
                        volume: Arc::clone(vol),
                        schema_version: meta.schema_version,
                        visible: None,
                        dead: None,
                        file: owner.0.clone(),
                        side: owner.1.clone(),
                        born,
                    },
                );
            }
            (Arc::clone(&*segments), order, bounds, map)
        };
        let new_order = published_order(&order, new_volumes, old_segment_ids);
        let outputs: Vec<u64> = new_volumes.iter().map(|(id, _, _)| *id).collect();
        bounds.extend(segment_bounds(new_volumes.iter().map(|(_, _, meta)| meta)));
        mask_outputs(&new_order, &outputs, &bounds, &mut map);
        PreparedPublication {
            snapshot,
            order,
            map,
        }
    }

    /// Publishes what `prepare_publication` built when the segments are
    /// still the snapshot it was built on; otherwise builds the map again
    /// under the locks. True when the prepared map was used
    #[allow(clippy::too_many_arguments)]
    fn commit_publication(
        &self,
        prepared: PreparedPublication,
        new_volumes: &[(u64, Arc<FrozenVolume>, SegmentMeta)],
        old_segment_ids: &[u64],
        schema: Option<&crate::core::Schema>,
        owners: &[Owners],
        rebuild: bool,
        before_visible: impl FnOnce(),
    ) -> crate::core::Result<Publication> {
        let mut manifest = self.manifest.write();
        let mut segments = self.segments.write();
        let current_order: Vec<u64> = manifest.segments.iter().map(|m| m.segment_id).collect();
        let fresh = Arc::ptr_eq(&*segments, &prepared.snapshot) && current_order == prepared.order;
        // The decision is made under the locks the publication uses, before
        // anything is changed: a stale preparation goes back to a caller
        // that prepares again outside its own locks, unless it asked for
        // the rebuild here
        if !fresh && !rebuild {
            return Ok(Err(prepared));
        }
        // The mappings read the manifest's history, which the publication
        // leaves as it is
        let mappings = new_volumes
            .iter()
            .map(|(_, vol, meta)| mapping_for(&manifest, vol, meta.schema_version, schema))
            .collect::<crate::core::Result<Vec<_>>>()?;
        before_visible();
        let born = newest_birth(&segments, old_segment_ids);
        let mut map = if fresh {
            prepared.map
        } else {
            let mut map = (**segments).clone();
            for &id in old_segment_ids {
                map.remove(&id);
            }
            map
        };
        let insert_pos = manifest
            .segments
            .iter()
            .position(|s| old_segment_ids.contains(&s.segment_id))
            .unwrap_or(manifest.segments.len());
        manifest.remove_segments(old_segment_ids);
        let insert_pos = insert_pos.min(manifest.segments.len());
        for (i, ((seg_id, vol, meta), mapping)) in new_volumes.iter().zip(mappings).enumerate() {
            let seg_id = *seg_id;
            if seg_id >= manifest.next_segment_id {
                manifest.next_segment_id = seg_id + 1;
            }
            let seg_schema_version = meta.schema_version;
            manifest.segments.insert(insert_pos + i, meta.clone());
            match map.get_mut(&seg_id) {
                Some(cs) if fresh => cs.mapping = mapping,
                _ => {
                    map.insert(
                        seg_id,
                        ColdSegment {
                            mapping,
                            volume: Arc::clone(vol),
                            schema_version: seg_schema_version,
                            visible: None,
                            dead: None,
                            file: owners[i].0.clone(),
                            side: owners[i].1.clone(),
                            born,
                        },
                    );
                }
            }
        }
        if !fresh {
            let seg_ids: Vec<u64> = manifest.segments.iter().map(|m| m.segment_id).collect();
            let outputs: Vec<u64> = new_volumes.iter().map(|(id, _, _)| *id).collect();
            let bounds = segment_bounds(&manifest.segments);
            mask_outputs(&seg_ids, &outputs, &bounds, &mut map);
        }
        if self.has_cold.load(std::sync::atomic::Ordering::Relaxed)
            && !map.values().any(|cs| cs.volume.is_cold())
        {
            self.has_cold
                .store(false, std::sync::atomic::Ordering::Relaxed);
        }
        // Whether the table has segments is read from the map published,
        // under the locks that publish it
        self.has_segments_flag
            .store(!map.is_empty(), std::sync::atomic::Ordering::Relaxed);
        *segments = Arc::new(map);
        Ok(Ok(fresh))
    }

    /// Atomically remove old segments without adding a replacement.
    /// Used when partial compaction finds all rows in merged volumes are tombstoned.
    pub fn replace_segments_atomic_remove_only(
        &self,
        old_segment_ids: &[u64],
    ) -> crate::core::Result<()> {
        self.publish_with(Vec::new(), old_segment_ids, None, Vec::new(), |_| {})
            .map(|_| ())
    }

    /// Get the manifest for reading (e.g., to iterate segment metadata).
    pub fn manifest(&self) -> parking_lot::RwLockReadGuard<'_, TableManifest> {
        self.manifest.read()
    }

    /// CoW snapshot of the loaded segments map.
    /// Reloads cold volumes first so column data is available.
    /// Does NOT mark volumes as accessed — callers that need eviction
    /// protection should mark the specific volumes they use.
    pub fn segments_snapshot(&self) -> crate::core::Result<Arc<KeyMap<u64, ColdSegment>>> {
        self.ensure_columns();
        let segs = Arc::clone(&*self.segments.read());
        if !segs.values().any(|cs| cs.volume.is_cold()) {
            return Ok(segs);
        }
        // Race with eviction: retry once, then fail closed. Filtering the
        // cold segments out would hand callers a silently smaller table.
        self.ensure_columns();
        let segs = Arc::clone(&*self.segments.read());
        let cold: Vec<u64> = segs
            .iter()
            .filter(|(_, cs)| cs.volume.is_cold())
            .map(|(&id, _)| id)
            .collect();
        if !cold.is_empty() {
            return Err(crate::core::Error::Internal {
                message: format!(
                    "table '{}': cold volume reload failed for segment(s) {:?}; \
                     refusing to serve partial data",
                    self.table_name.read(),
                    cold
                ),
            });
        }
        Ok(segs)
    }

    /// Raw CoW snapshot without ensure_columns. Callers that only need
    /// metadata (row_ids, zone maps) use this to avoid reloading cold volumes.
    pub fn segments_raw(&self) -> Arc<KeyMap<u64, ColdSegment>> {
        Arc::clone(&*self.segments.read())
    }

    /// Whether the live segment map is still `segs`, as a snapshot took it:
    /// no publication replaced it since, at the moment of the call
    pub(crate) fn segments_are(&self, segs: &Arc<KeyMap<u64, ColdSegment>>) -> bool {
        Arc::ptr_eq(&*self.segments.read(), segs)
    }

    /// Reload a single cold volume by segment ID. Returns the loaded volume
    /// if successful. Used by point lookups to avoid reloading all cold volumes.
    /// `Ok(None)` means the segment was removed by concurrent compaction
    /// (the caller may retry with the current manifest or skip it);
    /// `Err` means the cold volume could not be reloaded and the caller
    /// must fail closed rather than serve partial data.
    pub fn ensure_volume(&self, seg_id: u64) -> crate::core::Result<Option<Arc<FrozenVolume>>> {
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::test_failpoints::live_volume_load();
        self.ensure_volume_inner(seg_id, None)
    }

    /// The same reload for a reader that pinned the segment's file. The
    /// reader's handle is what reads it, so a segment the manifest has since
    /// dropped still loads; that segment is not put back in the map, and the
    /// next plain reload still finds it gone.
    pub fn ensure_pinned_volume(
        &self,
        seg_id: u64,
        handle: &Arc<super::writer::VolumeFile>,
    ) -> crate::core::Result<Option<Arc<FrozenVolume>>> {
        self.ensure_volume_inner(seg_id, Some(handle))
    }

    /// The volume's bytes: through the reader's handle when it has one, and
    /// from the segment's own path otherwise.
    fn read_volume_for(
        &self,
        seg_id: u64,
        pinned: Option<&Arc<super::writer::VolumeFile>>,
    ) -> crate::core::Result<Arc<FrozenVolume>> {
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::test_failpoints::volume_load_requested();
        match pinned {
            Some(handle) => handle.load(),
            None => {
                let owner = self
                    .segments
                    .read()
                    .get(&seg_id)
                    .and_then(|cs| cs.file.clone());
                if let Some(owner) = owner {
                    return owner.load();
                }
                let table_dir = self
                    .table_dir()
                    .ok_or_else(|| crate::core::Error::Internal {
                        message: format!(
                            "table '{}': cold segment {} has no volume directory to reload from",
                            self.table_name.read(),
                            seg_id
                        ),
                    })?;
                let filename = format!("vol_{:016x}.vol", seg_id);
                let full_path = table_dir.join(filename);
                super::writer::VolumeFile::shared(&full_path).load()
            }
        }
    }

    fn reload_error(&self, seg_id: u64, e: crate::core::Error) -> crate::core::Error {
        crate::core::Error::Internal {
            message: format!(
                "table '{}': failed to reload cold volume seg={}: {}; \
                 refusing to serve partial data",
                self.table_name.read(),
                seg_id,
                e
            ),
        }
    }

    fn ensure_volume_inner(
        &self,
        seg_id: u64,
        pinned: Option<&Arc<super::writer::VolumeFile>>,
    ) -> crate::core::Result<Option<Arc<FrozenVolume>>> {
        // A segment the manifest has dropped is still readable through a
        // pinned handle, and stays out of the map
        let load_dropped = |this: &Self| -> crate::core::Result<Option<Arc<FrozenVolume>>> {
            let Some(handle) = pinned else {
                return Ok(None);
            };
            let volume = this
                .read_volume_for(seg_id, Some(handle))
                .map_err(|e| this.reload_error(seg_id, e))?;
            volume.mark_accessed();
            Ok(Some(volume))
        };

        // Where the segment stands, read without a guard outliving the look:
        // a file read under the segments lock would hold it across every
        // block of the volume
        enum Stands {
            Loaded(Arc<FrozenVolume>),
            Cold,
            Gone,
        }
        let look = |this: &Self| -> Stands {
            let segs = this.segments.read();
            match segs.get(&seg_id) {
                None => Stands::Gone,
                Some(cs) if !cs.volume.is_cold() => {
                    cs.volume.mark_accessed();
                    Stands::Loaded(Arc::clone(&cs.volume))
                }
                Some(_) => Stands::Cold,
            }
        };

        // Fast path: already loaded (or another thread just loaded it)
        match look(self) {
            Stands::Loaded(volume) => return Ok(Some(volume)),
            Stands::Gone => return load_dropped(self),
            Stands::Cold => {}
        }
        // Serialize reloads to prevent a concurrent stampede on one volume.
        // Second thread re-checks the fast path after acquiring the guard.
        let _guard = self.reloading.lock();
        match look(self) {
            Stands::Loaded(volume) => return Ok(Some(volume)),
            // The reload of a segment no longer in the map touches nothing
            // the guard protects, so it goes without it
            Stands::Gone => {
                drop(_guard);
                return load_dropped(self);
            }
            Stands::Cold => {}
        }
        let volume = self
            .read_volume_for(seg_id, pinned)
            .map_err(|e| self.reload_error(seg_id, e))?;
        volume.mark_accessed();
        let mut segments = self.segments.write();
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::test_failpoints::segment_map_cloned();
        let mut new_map = (**segments).clone();
        // A segment that left the manifest while the file was read: a pinned
        // reader keeps what it read, and without one the caller is told, since
        // the rows live in a newer volume now
        let cs = match new_map.get_mut(&seg_id) {
            None if pinned.is_some() => return Ok(Some(volume)),
            None => return Ok(None),
            Some(cs) => cs,
        };
        if !Arc::ptr_eq(&volume.unique_indices, &cs.volume.unique_indices)
            && !cs.volume.unique_indices.read().is_empty()
        {
            *volume.unique_indices.write() = std::mem::take(&mut *cs.volume.unique_indices.write());
        }
        volume.inherit_row_order(&cs.volume);
        // Put it back for everyone: the entry keeps its mapping and its
        // visibility bitmap, and the next read shares this volume instead of
        // reading the file again
        cs.volume = Arc::clone(&volume);
        let still_cold = new_map.values().any(|cs| cs.volume.is_cold());
        *segments = Arc::new(new_map);
        if !still_cold {
            self.has_cold
                .store(false, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(Some(volume))
    }

    /// Get the manifest for writing (e.g., to allocate segment IDs).
    pub fn manifest_mut(&self) -> parking_lot::RwLockWriteGuard<'_, TableManifest> {
        self.manifest.write()
    }

    /// Recompute visibility bitmaps for all segments.
    /// Called after a batch of `load_volume_for_existing_segment` calls (recovery)
    /// so that the bitmaps reflect the final set of loaded volumes.
    pub fn recompute_visibility(&self) {
        let manifest = self.manifest.read();
        let seg_ids: Vec<u64> = manifest.segments.iter().map(|m| m.segment_id).collect();
        let bounds = segment_bounds(&manifest.segments);
        drop(manifest);
        let mut segments = self.segments.write();
        let mut new_map = (**segments).clone();
        compute_visibility_bitmaps(&seg_ids, &bounds, &mut new_map);
        *segments = Arc::new(new_map);
    }
}

impl std::fmt::Debug for SegmentManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let manifest = self.manifest.read();
        f.debug_struct("SegmentManager")
            .field("table", &self.table_name)
            .field("segments", &manifest.segments.len())
            .field("next_id", &manifest.next_segment_id)
            .field("tombstones", &self.tombstones.read().len())
            .finish()
    }
}

// Helper functions for binary deserialization — return errors on truncation
#[inline]
fn read_u32(data: &[u8], pos: &mut usize) -> std::io::Result<u32> {
    let end = *pos + 4;
    if end > data.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "truncated manifest: expected u32",
        ));
    }
    let v = u32::from_le_bytes([data[*pos], data[*pos + 1], data[*pos + 2], data[*pos + 3]]);
    *pos = end;
    Ok(v)
}

#[inline]
fn read_u64(data: &[u8], pos: &mut usize) -> std::io::Result<u64> {
    let end = *pos + 8;
    if end > data.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "truncated manifest: expected u64",
        ));
    }
    let v = u64::from_le_bytes([
        data[*pos],
        data[*pos + 1],
        data[*pos + 2],
        data[*pos + 3],
        data[*pos + 4],
        data[*pos + 5],
        data[*pos + 6],
        data[*pos + 7],
    ]);
    *pos = end;
    Ok(v)
}

#[inline]
fn read_i64(data: &[u8], pos: &mut usize) -> std::io::Result<i64> {
    let end = *pos + 8;
    if end > data.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "truncated manifest: expected i64",
        ));
    }
    let v = i64::from_le_bytes([
        data[*pos],
        data[*pos + 1],
        data[*pos + 2],
        data[*pos + 3],
        data[*pos + 4],
        data[*pos + 5],
        data[*pos + 6],
        data[*pos + 7],
    ]);
    *pos = end;
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn segment_holding(ids: &[i64], dead: Option<&[u32]>) -> ColdSegment {
        use crate::core::{DataType, Row, SchemaBuilder, Value};
        let schema = SchemaBuilder::new("t")
            .column("id", DataType::Integer, false, true)
            .build();
        let mut builder = super::super::writer::VolumeBuilder::new(&schema);
        for &id in ids {
            builder.add_row(id, &Row::from_values(vec![Value::Integer(id)]));
        }
        let volume = Arc::new(builder.finish().unwrap());
        let visible = dead.map(|dead| Arc::new(bits_without(ids.len(), dead)));
        ColdSegment {
            volume,
            mapping: super::super::writer::ColumnMapping {
                sources: Vec::new(),
                names: Vec::new(),
                is_identity: true,
            },
            schema_version: 0,
            visible,
            dead: dead.map(Arc::from),
            file: None,
            side: None,
            born: None,
        }
    }

    #[test]
    fn an_output_row_is_hidden_by_a_newer_live_copy_and_not_by_a_dead_one() {
        // Output 1 holds 1, 2, 3; segment 2 a dead copy of 2; segment 3 a
        // live copy of 3. An output larger than the newer volumes walks
        // them; a smaller one searches them, their order decided by the build
        let walked: (&[i64], &[i64], &[i64]) = (&[1, 2, 3, 4, 5, 6], &[2, 9], &[3, 20]);
        let searched: (&[i64], &[i64], &[i64]) = (&[1, 2, 3], &[2, 9, 10, 11], &[3, 20, 21, 22]);
        for (output, dead_copy, live_copy) in [walked, searched] {
            let mut segments: crate::common::KeyMap<u64, ColdSegment> = [
                (1, segment_holding(output, None)),
                (2, segment_holding(dead_copy, Some(&[0]))),
                (3, segment_holding(live_copy, None)),
            ]
            .into_iter()
            .collect();
            assert!(segments[&2].volume.meta.row_order.get().is_some());
            let bounds = [(1, (1, 6)), (2, (2, 11)), (3, (3, 22))]
                .into_iter()
                .collect();
            mask_outputs(&[1, 2, 3], &[1], &bounds, &mut segments);
            let visible = segments[&1].visible.as_ref().expect("row 3 is hidden");
            let bit = |pos: usize| visible[pos >> 6] & (1u64 << (pos & 63)) != 0;
            assert!(bit(0) && bit(1), "1 and 2 stay: a dead copy hides nothing");
            assert!(!bit(2), "3 goes behind the newer live copy");
        }
    }

    fn undecided(mut cs: ColdSegment) -> ColdSegment {
        let volume = Arc::get_mut(&mut cs.volume).unwrap();
        Arc::get_mut(&mut volume.meta).unwrap().row_order = std::sync::OnceLock::new();
        cs
    }

    #[test]
    fn tombstones_take_away_only_visible_copies() {
        let mut shadowed = segment_holding(&(0..1000).collect::<Vec<_>>(), None);
        let mut bits = bits_without(1000, &[5]);
        bits[15] |= !((1u64 << 40) - 1);
        shadowed.visible = Some(Arc::new(bits));
        let segments: KeyMap<u64, ColdSegment> = [
            (1, shadowed),
            (2, segment_holding(&[5, 2000, 2001, 2002], None)),
            (3, segment_holding(&[7, 3000, 3001], Some(&[0]))),
            (
                4,
                undecided(segment_holding(&[4000, 4001, 4002, 4003], None)),
            ),
            (5, segment_holding(&[5000, 5001], None)),
        ]
        .into_iter()
        .collect();
        let bounds = [(1, 0, 999), (2, 5, 2002), (3, 7, 3001), (4, 4000, 4003)];
        let visible: usize = segments.values().map(super::visible_positions).sum();
        assert_eq!(
            visible, 1011,
            "bits past a volume's last row count for nothing"
        );
        let walking = |tombstones: &KeyMap<i64, u64>| {
            let before = crate::test_failpoints::count_ids_walked();
            let hits = tombstoned_visible(&segments, tombstones, &bounds);
            (hits, crate::test_failpoints::count_ids_walked() - before)
        };

        let few: KeyMap<i64, u64> = [5, 7, 9_999, 4001, 5001, 50]
            .into_iter()
            .map(|id| (id, 1))
            .collect();
        let (hits, walked) = walking(&few);
        assert_eq!(
            hits, 5,
            "5 and 7 only where visible, 9999 nowhere, 4001 and 5001 walked, 50"
        );
        assert!(same_as_walk(1011 - 5, &segments, &few));
        assert!(segments[&4].volume.meta.row_order.get().is_none());

        let dense: KeyMap<i64, u64> = (0..100).map(|id| (id, 1)).collect();
        let (dense_hits, dense_walked) = walking(&dense);
        assert_eq!(dense_hits, 100);
        assert!(same_as_walk(1011 - 100, &segments, &dense));
        if cfg!(feature = "test-failpoints") {
            assert_eq!(walked, 4 + 3 + 4 + 2, "volume 1 is searched");
            assert_eq!(dense_walked, 1013, "too many tombstones walk every volume");
        }
        assert!(segments[&4].volume.meta.row_order.get().is_none());
    }

    #[test]
    fn a_tombstone_map_mostly_emptied_is_walked_against_not_scanned_per_segment() {
        let segments: KeyMap<u64, ColdSegment> = [
            (1, segment_holding(&(0..1000).collect::<Vec<_>>(), None)),
            (2, segment_holding(&(1000..2000).collect::<Vec<_>>(), None)),
        ]
        .into_iter()
        .collect();
        let bounds = [(1, 0, 999), (2, 1000, 1999)];
        let mut tombstones: KeyMap<i64, u64> = (0..100_000).map(|id| (id, 1)).collect();
        tombstones.retain(|&id, _| id == 5);
        assert!(tombstones.capacity() >= 100_000);
        let before = crate::test_failpoints::count_ids_walked();
        assert_eq!(tombstoned_visible(&segments, &tombstones, &bounds), 1);
        if cfg!(feature = "test-failpoints") {
            assert_eq!(
                crate::test_failpoints::count_ids_walked() - before,
                2000,
                "two walks cost less than scanning the emptied map once per segment"
            );
        }

        let mut sparse: KeyMap<i64, u64> = (0..10_000).map(|id| (id, 1)).collect();
        sparse.clear();
        sparse.insert(30_005, 1);
        let segments: KeyMap<u64, ColdSegment> = [
            (1, segment_holding(&(0..30_000).collect::<Vec<_>>(), None)),
            (
                2,
                segment_holding(&(30_000..31_000).collect::<Vec<_>>(), None),
            ),
        ]
        .into_iter()
        .collect();
        let bounds = [(1, 0, 29_999), (2, 30_000, 30_999)];
        let before = crate::test_failpoints::count_ids_walked();
        assert_eq!(tombstoned_visible(&segments, &sparse, &bounds), 1);
        if cfg!(feature = "test-failpoints") {
            assert_eq!(
                crate::test_failpoints::count_ids_walked() - before,
                1000,
                "a second pass over the sparse map costs more than walking volume 2"
            );
        }
    }

    #[test]
    fn many_small_segments_find_their_ranges_by_search() {
        let segments: KeyMap<u64, ColdSegment> = (0..1024u64)
            .map(|s| {
                let lo = s as i64 * 100;
                (
                    s,
                    segment_holding(&(lo..lo + 100).collect::<Vec<_>>(), None),
                )
            })
            .collect();
        let bounds: Vec<(u64, i64, i64)> = (0..1024u64)
            .map(|s| (s, s as i64 * 100, s as i64 * 100 + 99))
            .collect();
        let tombstones: KeyMap<i64, u64> = [(5, 1)].into_iter().collect();
        let before = crate::test_failpoints::count_bounds_probes();
        assert_eq!(tombstoned_visible(&segments, &tombstones, &bounds), 1);
        if cfg!(feature = "test-failpoints") {
            let probes = crate::test_failpoints::count_bounds_probes() - before;
            assert!(
                probes <= 1024 * 12,
                "{probes} comparisons for 1024 segments"
            );
        }
    }

    #[test]
    fn test_manifest_new() {
        let m = TableManifest::new("test_table");
        assert_eq!(m.table_name.as_str(), "test_table");
        assert!(m.segments.is_empty());
        assert_eq!(m.next_segment_id, 1);
        assert_eq!(m.checkpoint_lsn, 0);
    }

    #[test]
    fn test_manifest_allocate_id() {
        let mut m = TableManifest::new("t");
        assert_eq!(m.allocate_segment_id(), 1);
        assert_eq!(m.allocate_segment_id(), 2);
        assert_eq!(m.allocate_segment_id(), 3);
        assert_eq!(m.next_segment_id, 4);
    }

    #[test]
    fn test_manifest_add_remove_segment() {
        let mut m = TableManifest::new("t");
        m.add_segment(SegmentMeta {
            segment_id: 1,
            file_path: PathBuf::from("vol_001.vol"),
            row_count: 1000,
            min_row_id: 1,
            max_row_id: 1000,
            creation_lsn: 100,
            seal_seq: 0,
            schema_version: 0,
        });
        m.add_segment(SegmentMeta {
            segment_id: 2,
            file_path: PathBuf::from("vol_002.vol"),
            row_count: 500,
            min_row_id: 1001,
            max_row_id: 1500,
            creation_lsn: 200,
            seal_seq: 0,
            schema_version: 0,
        });
        assert_eq!(m.segments.len(), 2);

        m.remove_segments(&[1]);
        assert_eq!(m.segments.len(), 1);
        assert_eq!(m.segments[0].segment_id, 2);
    }

    #[test]
    fn test_manifest_serialize_roundtrip() {
        let mut m = TableManifest::new("my_table");
        m.next_segment_id = 5;
        m.checkpoint_lsn = 42;
        m.table_id = TableId::from_bits(0x0123_4567_89ab_cdef_fedc_ba98_7654_3210);
        let tombstones: KeyMap<i64, u64> = [(10, 0), (20, 3), (30, 0)].into_iter().collect();
        m.add_segment(SegmentMeta {
            segment_id: 1,
            file_path: PathBuf::from("seg_0001.vol"),
            row_count: 10000,
            min_row_id: 1,
            max_row_id: 10000,
            creation_lsn: 10,
            seal_seq: 0,
            schema_version: 3,
        });
        m.add_segment(SegmentMeta {
            segment_id: 3,
            file_path: PathBuf::from("seg_0003.vol"),
            row_count: 5000,
            min_row_id: 10001,
            max_row_id: 15000,
            creation_lsn: 30,
            seal_seq: 0,
            schema_version: 5,
        });

        let data = m.serialize(&tombstones).unwrap();
        let StoredManifest {
            manifest: loaded,
            tombstones: mut loaded_tombstones,
        } = TableManifest::deserialize(&data).unwrap();

        assert_eq!(loaded.table_name.as_str(), "my_table");
        assert_eq!(loaded.table_id, m.table_id);
        assert_eq!(loaded.next_segment_id, 5);
        assert_eq!(loaded.checkpoint_lsn, 42);
        assert_eq!(loaded.segments.len(), 2);
        assert_eq!(loaded.segments[0].segment_id, 1);
        assert_eq!(loaded.segments[0].row_count, 10000);
        assert_eq!(loaded.segments[0].min_row_id, 1);
        assert_eq!(loaded.segments[0].max_row_id, 10000);
        assert_eq!(loaded.segments[0].file_path, PathBuf::from("seg_0001.vol"));
        assert_eq!(loaded.segments[1].segment_id, 3);
        assert_eq!(loaded.segments[1].creation_lsn, 30);
        assert_eq!(loaded.segments[0].schema_version, 3);
        assert_eq!(loaded.segments[1].schema_version, 5);
        loaded_tombstones.sort_unstable();
        assert_eq!(loaded_tombstones, vec![(10, 0), (20, 3), (30, 0)]);
    }

    #[test]
    fn test_manifest_serialize_reserves_once() {
        let mut m = TableManifest::new("t");
        m.column_renames
            .push((SmartString::from("a"), SmartString::from("b")));
        m.dropped_columns.push((SmartString::from("c"), 2));
        let tombstones: KeyMap<i64, u64> = (0..10_000).map(|id| (id, 1)).collect();
        let data = m.serialize(&tombstones).unwrap();
        assert_eq!(
            data.capacity(),
            data.len(),
            "the buffer grew past its reservation"
        );
    }

    #[test]
    fn test_persist_holds_its_mutex_from_capture_to_write() {
        let dir = tempfile::tempdir().unwrap();
        let mgr = Arc::new(SegmentManager::new("t", Some(dir.path().to_path_buf())));
        mgr.add_tombstones(&[1], 1);
        let held = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (hook_mgr, hook_held) = (Arc::clone(&mgr), Arc::clone(&held));
        crate::test_failpoints::after_manifest_captured(move || {
            let locked = hook_mgr.persisting.try_lock().is_none();
            hook_held.store(locked, std::sync::atomic::Ordering::SeqCst);
        });
        mgr.persist_manifest_only().unwrap();
        assert!(
            held.load(std::sync::atomic::Ordering::SeqCst),
            "the persist mutex was free between the capture and the write"
        );
    }

    #[test]
    fn test_manifest_disk_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("manifest.bin");

        let mut m = TableManifest::new("disk_test");
        let tombstones: KeyMap<i64, u64> = [(5, 0), (10, 0)].into_iter().collect();
        m.add_segment(SegmentMeta {
            segment_id: 1,
            file_path: PathBuf::from("vol.vol"),
            row_count: 100,
            min_row_id: 1,
            max_row_id: 100,
            creation_lsn: 0,
            seal_seq: 0,
            schema_version: 0,
        });

        m.write_to_disk(&path, &tombstones).unwrap();
        let mut loaded = TableManifest::read_from_disk(&path).unwrap();

        assert_eq!(loaded.manifest.table_name.as_str(), "disk_test");
        assert_eq!(loaded.manifest.segments.len(), 1);
        loaded.tombstones.sort_unstable();
        assert_eq!(loaded.tombstones, vec![(5, 0), (10, 0)]);
    }

    /// The guard marks the whole interval in which rows are leaving, so a
    /// reader that consults it is told so until the outermost one drops.
    #[test]
    fn test_destruction_guard_marks_the_interval() {
        let mgr = SegmentManager::new("test", None);
        assert!(!mgr.is_destruction_in_progress());
        {
            let _outer = mgr.begin_destruction();
            assert!(mgr.is_destruction_in_progress());
            {
                let _inner = mgr.begin_destruction();
                assert!(mgr.is_destruction_in_progress());
            }
            assert!(
                mgr.is_destruction_in_progress(),
                "the outer guard still holds the interval open"
            );
        }
        assert!(!mgr.is_destruction_in_progress());
    }

    #[test]
    fn test_segment_manager_register_and_query() {
        use crate::core::{DataType, Row, SchemaBuilder, Value};

        let schema = SchemaBuilder::new("test")
            .column("id", DataType::Integer, false, true)
            .build();

        let mut builder = super::super::writer::VolumeBuilder::new(&schema);
        for i in 1..=10i64 {
            builder.add_row(i, &Row::from_values(vec![Value::Integer(i)]));
        }
        let volume = Arc::new(builder.finish().unwrap());

        let mgr = SegmentManager::new("test", None);
        let meta = SegmentMeta {
            segment_id: 1,
            file_path: PathBuf::from("test.vol"),
            row_count: 10,
            min_row_id: 1,
            max_row_id: 10,
            creation_lsn: 0,
            seal_seq: 0,
            schema_version: 0,
        };
        mgr.register_segment(1, volume, meta, None).unwrap();

        assert_eq!(mgr.segment_count(), 1);
        assert_eq!(mgr.total_row_count(), 10);
        assert!(mgr.row_exists(5).unwrap());
        assert!(!mgr.row_exists(11).unwrap());
    }

    fn tombstones_of(mgr: &SegmentManager) -> Vec<(i64, u64)> {
        let mut all: Vec<(i64, u64)> = mgr
            .tombstone_set_arc()
            .iter()
            .map(|(&rid, &seq)| (rid, seq))
            .collect();
        all.sort_unstable();
        all
    }

    #[test]
    fn a_cleanup_that_removes_nothing_leaves_the_shared_map_in_place() {
        let mgr = SegmentManager::new("t", None);
        let ids: Vec<i64> = (1..=1_000).collect();
        mgr.add_tombstones(&ids, 1);
        let snapshot = mgr.tombstone_set_arc();

        let absent: KeySet<i64> = [5_000, 5_001].into_iter().collect();
        mgr.remove_tombstones_for_rows(&absent);
        assert!(
            Arc::ptr_eq(&snapshot, &mgr.tombstone_set_arc()),
            "removing absent ids copied the map"
        );

        mgr.add_tombstones(&ids, 2);
        let restamped = mgr.tombstone_set_arc();
        let applied: Vec<(i64, u64)> = snapshot.iter().map(|(&r, &s)| (r, s)).collect();
        mgr.remove_applied_tombstones(&applied);
        assert!(
            Arc::ptr_eq(&restamped, &mgr.tombstone_set_arc()),
            "a cleanup whose sequences all changed copied the map"
        );
        assert_eq!(mgr.tombstone_count(), 1_000);
    }

    #[test]
    fn a_small_cleanup_visits_its_batch_not_the_map() {
        let mgr = SegmentManager::new("t", None);
        let ids: Vec<i64> = (0..100_000).collect();
        mgr.add_tombstones(&ids, 1);
        let visits = || CLEANUP_VISITS.with(|v| v.get());

        let batch: KeySet<i64> = (0..10).collect();
        let before = visits();
        mgr.remove_tombstones_for_rows(&batch);
        assert!(visits() - before <= 20, "visited {}", visits() - before);

        let applied: Vec<(i64, u64)> = (10..20).map(|rid| (rid, 1)).collect();
        let before = visits();
        mgr.remove_applied_tombstones(&applied);
        assert!(visits() - before <= 20, "visited {}", visits() - before);
        assert_eq!(mgr.tombstone_count(), 100_000 - 20);
    }

    #[test]
    fn a_map_held_alone_is_walked_once() {
        use std::sync::atomic::Ordering::Relaxed;
        let mgr = SegmentManager::new("t", None);
        let ids: Vec<i64> = (0..100_000).collect();
        mgr.add_tombstones(&ids, 1);
        let (last, capacity) = {
            let ts = mgr.tombstone_set_arc();
            (ts.keys().copied().last().unwrap(), ts.capacity())
        };
        let mut targets: KeySet<i64> =
            KeySet::with_capacity_and_hasher(capacity, Default::default());
        targets.insert(last);
        targets.insert(-1);
        let visits = || CLEANUP_VISITS.with(|v| v.get());

        let before = visits();
        mgr.remove_tombstones_for_rows(&targets);
        assert!(
            visits() - before <= 100_000,
            "visited {}",
            visits() - before
        );
        assert_eq!(mgr.tombstone_count(), 99_999);

        let epoch = mgr.count_epoch.load(Relaxed);
        mgr.remove_tombstones_for_rows(&targets);
        assert_eq!(
            mgr.count_epoch.load(Relaxed),
            epoch,
            "a cleanup that removed nothing reset the count"
        );
    }

    #[test]
    fn a_cleanup_keeps_old_views_newer_stamps_and_other_ids() {
        // A small target set walks the targets; a large one walks the map
        for extra in [0_i64, 1_000] {
            let mgr = SegmentManager::new("t", None);
            let ids: Vec<i64> = (1..=10).collect();
            mgr.add_tombstones(&ids, 1);
            let snapshot = mgr.tombstone_set_arc();
            mgr.add_tombstones(&[3], 5);

            let applied: Vec<(i64, u64)> = (1..=4).map(|rid| (rid, snapshot[&rid])).collect();
            mgr.remove_applied_tombstones(&applied);
            let rows: KeySet<i64> = [5, 99].into_iter().chain(200..200 + extra).collect();
            mgr.remove_tombstones_for_rows(&rows);

            let mut expected = vec![(3, 5)];
            expected.extend((6..=10).map(|rid| (rid, 1)));
            assert_eq!(tombstones_of(&mgr), expected, "with {extra} extra targets");
            let mut old: Vec<(i64, u64)> = snapshot.iter().map(|(&r, &s)| (r, s)).collect();
            old.sort_unstable();
            assert_eq!(old, ids.iter().map(|&r| (r, 1)).collect::<Vec<_>>());
        }
    }

    #[test]
    fn test_segment_manager_tombstones() {
        use crate::core::{DataType, Row, SchemaBuilder, Value};

        let schema = SchemaBuilder::new("test")
            .column("id", DataType::Integer, false, true)
            .build();

        let mut builder = super::super::writer::VolumeBuilder::new(&schema);
        for i in 1..=10i64 {
            builder.add_row(i, &Row::from_values(vec![Value::Integer(i)]));
        }
        let volume = Arc::new(builder.finish().unwrap());

        let mgr = SegmentManager::new("test", None);
        mgr.register_segment(
            1,
            volume,
            SegmentMeta {
                segment_id: 1,
                file_path: PathBuf::from("test.vol"),
                row_count: 10,
                min_row_id: 1,
                max_row_id: 10,
                creation_lsn: 0,
                seal_seq: 0,
                schema_version: 0,
            },
            None,
        )
        .unwrap();

        // Tombstone row_id=5 (commit_seq=1)
        mgr.add_tombstones(&[5], 1);
        assert!(!mgr.row_exists(5).unwrap());
        assert!(mgr.row_exists(4).unwrap());
        assert!(mgr.row_exists(6).unwrap());
        assert_eq!(mgr.total_row_count(), 9);
        assert!(mgr.is_tombstoned(5));
        assert!(!mgr.is_tombstoned(4));
    }

    #[test]
    fn test_segment_manager_volumes_newest_first() {
        use crate::core::{DataType, Row, SchemaBuilder, Value};

        let schema = SchemaBuilder::new("test")
            .column("id", DataType::Integer, false, true)
            .build();

        let mgr = SegmentManager::new("test", None);

        for seg_id in [1u64, 3, 2] {
            let mut builder = super::super::writer::VolumeBuilder::new(&schema);
            builder.add_row(
                seg_id as i64,
                &Row::from_values(vec![Value::Integer(seg_id as i64)]),
            );
            let vol = Arc::new(builder.finish().unwrap());
            mgr.register_segment(
                seg_id,
                vol,
                SegmentMeta {
                    segment_id: seg_id,
                    file_path: PathBuf::from(format!("vol_{}.vol", seg_id)),
                    row_count: 1,
                    min_row_id: seg_id as i64,
                    max_row_id: seg_id as i64,
                    creation_lsn: 0,
                    seal_seq: 0,
                    schema_version: 0,
                },
                None,
            )
            .unwrap();
        }

        let newest_first = mgr.get_volumes_newest_first().unwrap();
        assert_eq!(newest_first.len(), 3);
        // get_volumes_newest_first reverses manifest insertion order.
        // Segments were registered as [1, 3, 2], so reversed = [2, 3, 1].
        assert_eq!(newest_first[0].0, 2);
        assert_eq!(newest_first[1].0, 3);
        assert_eq!(newest_first[2].0, 1);
    }

    #[test]
    fn a_recluster_request_opened_during_a_check_stays_open() {
        let mgr = SegmentManager::new("t", None);
        let first = mgr
            .recluster_request()
            .expect("a new manager starts with a request open");
        // The key changes while the check for `first` runs
        mgr.request_recluster();
        mgr.recluster_done(first);
        assert!(
            mgr.recluster_pending(),
            "closing the older request closed the one opened since"
        );
        let second = mgr.recluster_request().unwrap();
        mgr.recluster_done(second);
        assert!(!mgr.recluster_pending());
        // A stale close changes nothing
        mgr.recluster_done(first);
        assert!(!mgr.recluster_pending());
    }

    /// One row per id, `k` walking down as the id walks up, so the
    /// volume is in id order and out of `k` order
    fn descending_k_volume(schema: &crate::core::Schema, rows: i64) -> Arc<FrozenVolume> {
        use crate::core::{Row, Value};
        let mut builder = super::super::writer::VolumeBuilder::new(schema);
        for i in 1..=rows {
            builder.add_row(
                i,
                &Row::from_values(vec![
                    Value::Integer(i),
                    Value::Integer(i),
                    Value::Integer(rows - i),
                ]),
            );
        }
        Arc::new(builder.finish().unwrap())
    }

    fn meta_of(seg_id: u64, rows: i64) -> SegmentMeta {
        SegmentMeta {
            segment_id: seg_id,
            file_path: PathBuf::from(format!("vol_{}.vol", seg_id)),
            row_count: rows as usize,
            min_row_id: 1,
            max_row_id: rows,
            creation_lsn: 0,
            seal_seq: 0,
            schema_version: 0,
        }
    }

    #[test]
    fn a_key_is_checked_through_the_volume_column_mapping() {
        use crate::core::{DataType, SchemaBuilder};
        let sealed_with = SchemaBuilder::new("t")
            .column("id", DataType::Integer, false, true)
            .column("a", DataType::Integer, false, false)
            .column("k", DataType::Integer, false, false)
            .build();
        // `a` was dropped since: k is schema column 1 and volume column 2
        let current = SchemaBuilder::new("t")
            .column("id", DataType::Integer, false, true)
            .column("k", DataType::Integer, false, false)
            .build();
        let mgr = SegmentManager::new("t", None);
        mgr.register_segment(
            1,
            descending_k_volume(&sealed_with, 8),
            meta_of(1, 8),
            Some(&current),
        )
        .unwrap();
        assert_eq!(mgr.known_key_order(1, &[1]), None);
        assert!(
            !mgr.decide_key_order(1, &[1]).unwrap(),
            "the verdict read volume column 1 (ascending a) for schema column 1 (descending k)"
        );
        assert_eq!(mgr.known_key_order(1, &[1]), Some(false));
        // A key column the volume predates orders nothing
        let widened = SchemaBuilder::new("t")
            .column("id", DataType::Integer, false, true)
            .column("k", DataType::Integer, false, false)
            .column("z", DataType::Integer, true, false)
            .build();
        mgr.invalidate_mappings(&widened).unwrap();
        assert!(mgr.decide_key_order(1, &[2]).unwrap());
        assert!(!mgr.decide_key_order(1, &[2, 1]).unwrap());
    }

    #[test]
    fn a_recorded_order_is_kept_by_physical_column_and_read_through_the_mapping() {
        use crate::core::{DataType, Row, SchemaBuilder, Value};
        // Built and sealed as (id, d, k, v), k the key at position 2 and in
        // order; d is dropped afterwards, so the schema's k is at 1 and v at 2
        let sealed_with = SchemaBuilder::new("t")
            .column("id", DataType::Integer, false, true)
            .column("d", DataType::Integer, false, false)
            .column("k", DataType::Integer, false, false)
            .column("v", DataType::Integer, false, false)
            .build();
        let mut builder = super::super::writer::VolumeBuilder::new(&sealed_with);
        for i in 1..=4i64 {
            builder.add_row(
                i,
                &Row::from_values(vec![
                    Value::Integer(i),
                    Value::Integer(0),
                    Value::Integer(i),
                    Value::Integer(5 - i),
                ]),
            );
        }
        let volume = Arc::new(builder.finish().unwrap());
        let mgr = SegmentManager::new("t", None);
        mgr.register_segment(1, volume, meta_of(1, 4), Some(&sealed_with))
            .unwrap();
        // The drop completes before the writer records the order it wrote:
        // the schema's positions have moved, the volume's have not
        let current = SchemaBuilder::new("t")
            .column("id", DataType::Integer, false, true)
            .column("k", DataType::Integer, false, false)
            .column("v", DataType::Integer, false, false)
            .build();
        mgr.record_column_drop("d", 1, None);
        mgr.invalidate_mappings(&current).unwrap();
        mgr.record_key_order(1, &[2]);
        assert_eq!(
            mgr.known_key_order(1, &[1]),
            Some(true),
            "k moved to position 1 and is still the recorded ordered column"
        );
        assert_eq!(
            mgr.known_key_order(1, &[2]),
            None,
            "v at position 2 was never checked; a record by the old key position would claim it"
        );
        assert!(!mgr.decide_key_order(1, &[2]).unwrap());
    }

    #[test]
    fn a_verdict_leaves_with_its_segment() {
        use crate::core::{DataType, SchemaBuilder};
        let schema = SchemaBuilder::new("t")
            .column("id", DataType::Integer, false, true)
            .column("a", DataType::Integer, false, false)
            .column("k", DataType::Integer, false, false)
            .build();
        let mgr = SegmentManager::new("t", None);
        for seg_id in [1u64, 2, 3, 4] {
            mgr.register_segment(
                seg_id,
                descending_k_volume(&schema, 4),
                meta_of(seg_id, 4),
                Some(&schema),
            )
            .unwrap();
            assert!(!mgr.decide_key_order(seg_id, &[2]).unwrap());
        }
        mgr.replace_segments_atomic_multi(
            vec![(5, descending_k_volume(&schema, 4), meta_of(5, 4))],
            &[1],
            None,
            Vec::new(),
        )
        .unwrap();
        mgr.remove_segments(&[2]);
        mgr.replace_segments_atomic_remove_only(&[3]).unwrap();
        mgr.record_key_order(5, &[2]);
        {
            let verdicts = mgr.key_order_verdicts.lock();
            assert!(
                !verdicts.contains_key(&1)
                    && !verdicts.contains_key(&2)
                    && !verdicts.contains_key(&3)
            );
            assert_eq!(verdicts.get(&4).map(|v| v.1), Some(false));
            assert_eq!(verdicts.get(&5).map(|v| v.1), Some(true));
        }
        mgr.clear();
        assert!(mgr.key_order_verdicts.lock().is_empty());
    }

    #[test]
    fn test_segment_manager_clear() {
        let mgr = SegmentManager::new("test", None);
        mgr.manifest.write().add_segment(SegmentMeta {
            segment_id: 1,
            file_path: PathBuf::from("x.vol"),
            row_count: 10,
            min_row_id: 1,
            max_row_id: 10,
            creation_lsn: 0,
            seal_seq: 0,
            schema_version: 0,
        });
        mgr.add_tombstones(&[5], 1);

        assert_eq!(mgr.segment_count(), 1);
        mgr.clear();
        assert_eq!(mgr.segment_count(), 0);
        assert!(mgr.tombstone_set_arc().is_empty());
    }

    static EVICTION_EPOCH_LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

    /// A hot volume of `ids` with a compressed store attached
    fn volume_of(ids: &[i64]) -> Arc<FrozenVolume> {
        use crate::core::{DataType, Row, SchemaBuilder, Value};
        let schema = SchemaBuilder::new("t")
            .column("id", DataType::Integer, false, true)
            .build();
        let mut builder = super::super::writer::VolumeBuilder::new(&schema);
        builder.allow_any_row_order();
        for &id in ids {
            builder.add_row(id, &Row::from_values(vec![Value::Integer(id)]));
        }
        let mut volume = builder.finish().unwrap();
        let (_, store) = crate::storage::volume::io::serialize_v4_public(&volume).unwrap();
        volume.columns.attach_compressed_store(store);
        Arc::new(volume)
    }

    fn meta_for_ids(id: u64, ids: &[i64]) -> SegmentMeta {
        SegmentMeta {
            segment_id: id,
            file_path: PathBuf::from(format!("{id}.vol")),
            row_count: ids.len(),
            min_row_id: *ids.iter().min().unwrap_or(&0),
            max_row_id: *ids.iter().max().unwrap_or(&0),
            creation_lsn: 0,
            seal_seq: 0,
            schema_version: 0,
        }
    }

    fn register_with_dead(mgr: &SegmentManager, id: u64, ids: &[i64], dead: &[u32]) {
        let volume = volume_of(ids);
        let prepared = mgr.prepare_registration(std::slice::from_ref(&volume));
        let dead = (!dead.is_empty()).then(|| Arc::<[u32]>::from(dead));
        let entry = (id, volume, meta_for_ids(id, ids), None, None, dead);
        assert!(mgr
            .register_sealed(vec![entry], prepared, None, None)
            .is_ok());
    }

    fn visible_positions(mgr: &SegmentManager, id: u64) -> Vec<usize> {
        let segs = mgr.segments_raw();
        let cs = &segs[&id];
        (0..cs.volume.meta.row_count)
            .filter(|&i| cs.is_visible(i))
            .collect()
    }

    #[test]
    fn a_dead_copy_stays_folded_through_every_recompute() {
        let mgr = SegmentManager::new("t", None);
        register_with_dead(&mgr, 1, &[1, 2, 3, 4], &[1]);
        assert_eq!(visible_positions(&mgr, 1), vec![0, 2, 3], "registered");
        assert_eq!(mgr.segments_raw()[&1].locate_authoritative(2), None);
        assert_eq!(mgr.segments_raw()[&1].locate_authoritative(3), Some(2));
        mgr.recompute_visibility();
        assert_eq!(visible_positions(&mgr, 1), vec![0, 2, 3], "one segment");
        register_with_dead(&mgr, 2, &[10, 11], &[]);
        mgr.recompute_visibility();
        assert_eq!(visible_positions(&mgr, 1), vec![0, 2, 3], "two segments");
        assert_eq!(visible_positions(&mgr, 2), vec![0, 1]);
    }

    #[test]
    fn a_dead_copy_hides_no_older_copy() {
        let mgr = SegmentManager::new("t", None);
        register_with_dead(&mgr, 1, &[1, 2], &[]);
        register_with_dead(&mgr, 2, &[1, 3], &[0]);
        for stage in ["registered", "recomputed"] {
            assert_eq!(visible_positions(&mgr, 1), vec![0, 1], "{stage}");
            assert_eq!(visible_positions(&mgr, 2), vec![1], "{stage}");
            assert_eq!(mgr.deduped_row_count().unwrap(), 3, "{stage}");
            mgr.recompute_visibility();
        }
    }

    #[test]
    fn a_recompute_masks_each_copy_by_the_newer_ranges_it_shares() {
        for fifth in [[2, 3, 30], [3, 30, 2]] {
            let mgr = SegmentManager::new("t", None);
            register_with_dead(&mgr, 1, &[1, 2, 3, 4, 5], &[]);
            register_with_dead(&mgr, 2, &[4, 5, 6], &[]);
            register_with_dead(&mgr, 3, &[5, 9], &[]);
            register_with_dead(&mgr, 4, &[20, 21], &[]);
            register_with_dead(&mgr, 5, &fifth, &[]);
            register_with_dead(&mgr, 6, &[1], &[0]);
            mgr.recompute_visibility();
            assert_eq!(
                visible_positions(&mgr, 1),
                vec![0],
                "1 kept by a dead copy only, {fifth:?}"
            );
            assert_eq!(
                visible_positions(&mgr, 2),
                vec![0, 2],
                "5 is newer in segment 3, {fifth:?}"
            );
            assert_eq!(visible_positions(&mgr, 3), vec![0, 1]);
            assert_eq!(visible_positions(&mgr, 4), vec![0, 1]);
            assert_eq!(visible_positions(&mgr, 5), vec![0, 1, 2]);
            assert!(visible_positions(&mgr, 6).is_empty());
            assert!(
                mgr.segments_raw()[&4].visible.is_none(),
                "no overlap keeps no bitmap, {fifth:?}"
            );
            assert_eq!(mgr.deduped_row_count().unwrap(), 10);
        }
    }

    #[test]
    fn ranges_that_all_overlap_are_held_as_one_part() {
        let parts = covered(Some((0, 1000)), (0..64).map(|i| (i * 10, i * 10 + 500)));
        assert_eq!(&*parts, &[(0, 1000)], "64 overlapping ranges, one part");
        let apart = covered(
            Some((0, 100)),
            [(0, 9), (11, 20), (50, 400), (200, 300)].into_iter(),
        );
        assert_eq!(&*apart, &[(0, 9), (11, 20), (50, 100)]);
        assert!(covered(None, [(0, 9)].into_iter()).is_empty());
    }

    #[test]
    fn a_recompute_reads_each_row_a_bounded_number_of_times_when_every_range_overlaps() {
        let rows = 256i64;
        for segments in [4i64, 16, 64] {
            for ascending in [true, false] {
                let mgr = SegmentManager::new("t", None);
                for k in 0..segments {
                    let mut ids: Vec<i64> = (0..rows).map(|i| i * segments + k).collect();
                    if !ascending {
                        ids.reverse();
                    }
                    register_with_dead(&mgr, k as u64 + 1, &ids, &[]);
                }
                VISIBILITY_VISITS.with(|v| v.set(0));
                mgr.recompute_visibility();
                let visits = VISIBILITY_VISITS.with(|v| v.get());
                let total = (segments * rows) as usize;
                assert!(
                    visits <= 3 * total,
                    "{segments} interleaved segments of {rows} rows, ascending {ascending}, read {visits} rows"
                );
                assert_eq!(mgr.deduped_row_count().unwrap(), total);
            }
        }
    }

    #[test]
    fn a_published_registration_hands_its_hidden_rows_back() {
        let mgr = SegmentManager::new("t", None);
        register_with_dead(&mgr, 1, &[1, 2, 3], &[]);
        let volume = volume_of(&[2, 3, 4]);
        let prepared = mgr.prepare_registration(std::slice::from_ref(&volume));
        let entry = (2, volume, meta_for_ids(2, &[2, 3, 4]), None, None, None);
        let Ok(published) = mgr
            .register_sealed(vec![entry], prepared, None, None)
            .unwrap()
        else {
            panic!("the registration was stale");
        };
        let hidden: Vec<&Vec<(i64, u32)>> = published.changes.iter().map(|c| &c.3).collect();
        assert_eq!(
            hidden,
            vec![&vec![(2, 1), (3, 2)]],
            "the buffers stay with the caller"
        );
        assert_eq!(visible_positions(&mgr, 1), vec![0]);
    }

    #[test]
    fn a_dead_copy_brings_back_no_copy_that_was_already_hidden() {
        let mgr = SegmentManager::new("t", None);
        register_with_dead(&mgr, 1, &[1, 2], &[0]);
        register_with_dead(&mgr, 2, &[1, 3], &[0]);
        for stage in ["registered", "recomputed"] {
            assert_eq!(visible_positions(&mgr, 1), vec![1], "{stage}");
            assert_eq!(mgr.deduped_row_count().unwrap(), 2, "{stage}");
            mgr.recompute_visibility();
        }
    }

    #[test]
    fn a_removed_segment_takes_its_dead_copies() {
        let mgr = SegmentManager::new("t", None);
        register_with_dead(&mgr, 1, &[1, 2], &[0]);
        assert_eq!(mgr.manifest().dead_copies.len(), 1);
        mgr.remove_segments(&[1]);
        assert!(mgr.manifest().dead_copies.is_empty());
    }

    /// A V6 or V7 manifest of one segment as those versions wrote it: no
    /// entry length, no identity, a CRC-32 IEEE; V7 adds the dead copies
    fn legacy_manifest(version: u32, seg: &SegmentMeta, dead: &[u32]) -> Vec<u8> {
        let mut out = b"STMF".to_vec();
        out.extend_from_slice(&version.to_le_bytes());
        out.extend_from_slice(&2u64.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(b"t");
        out.extend_from_slice(&1u32.to_le_bytes());
        for field in [
            seg.segment_id,
            seg.row_count as u64,
            seg.min_row_id as u64,
            seg.max_row_id as u64,
            seg.creation_lsn,
            seg.seal_seq,
            seg.schema_version,
        ] {
            out.extend_from_slice(&field.to_le_bytes());
        }
        let path = seg.file_path.to_string_lossy();
        out.extend_from_slice(&(path.len() as u32).to_le_bytes());
        out.extend_from_slice(path.as_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        if version == 7 {
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&seg.segment_id.to_le_bytes());
            out.extend_from_slice(&(dead.len() as u32).to_le_bytes());
            for d in dead {
                out.extend_from_slice(&d.to_le_bytes());
            }
        }
        let crc = crc32fast::hash(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    #[test]
    fn v6_and_v7_manifests_read_with_their_crc_and_layout() {
        let seg = meta_for_ids(1, &[1, 2, 3]);
        let v7 = TableManifest::deserialize(&legacy_manifest(7, &seg, &[0, 2]))
            .unwrap()
            .manifest;
        assert_eq!(v7.segments.len(), 1);
        assert_eq!(v7.segments[0].max_row_id, 3);
        assert_eq!(v7.dead_copies.get(&1).map(|d| d.to_vec()), Some(vec![0, 2]));
        assert!(v7.identities.is_empty());
        let v6 = TableManifest::deserialize(&legacy_manifest(6, &seg, &[]))
            .unwrap()
            .manifest;
        assert_eq!((v6.segments.len(), v6.dead_copies.len()), (1, 0));
    }

    #[test]
    fn a_manifest_keeps_file_identities_and_its_dead_copies() {
        let identity = super::super::writer::FileIdentity {
            len: 4096,
            nonce: 0x0123_4567_89ab_cdef,
            table_crc: 0xdead_beef,
        };
        let mut m = TableManifest::new("t");
        m.add_segment(meta_for_ids(1, &[1, 2, 3]));
        m.add_segment(meta_for_ids(2, &[4, 5]));
        m.identities.insert(1, identity);
        m.dead_copies.insert(1, Arc::from(vec![0u32, 2]));
        let bytes = m.serialize(&KeyMap::default()).unwrap();
        assert_eq!(&bytes[4..8], &MANIFEST_VERSION.to_le_bytes());
        let back = TableManifest::deserialize(&bytes).unwrap().manifest;
        assert_eq!(back.identities.get(&1), Some(&identity));
        assert_eq!(back.identities.get(&2), None, "no identity was recorded");
        assert_eq!(back.segments[1].max_row_id, 5);
        assert_eq!(
            back.dead_copies.get(&1).map(|d| d.to_vec()),
            Some(vec![0, 2])
        );
    }

    #[test]
    fn a_v8_manifest_reads_without_a_table_id() {
        let mut m = TableManifest::new("t");
        m.table_id = TableId::from_bits(5);
        m.add_segment(meta_for_ids(1, &[1, 2, 3]));
        let bytes = m.serialize(&KeyMap::default()).unwrap();
        // The id follows the header and the name
        let at = 4 + 4 + 8 + 8 + 4 + 1;
        let mut v8 = bytes[..at].to_vec();
        v8.extend_from_slice(&bytes[at + 16..bytes.len() - 4]);
        v8[4..8].copy_from_slice(&MANIFEST_VERSION_V8.to_le_bytes());
        let crc = crc32c::crc32c(&v8);
        v8.extend_from_slice(&crc.to_le_bytes());
        let back = TableManifest::deserialize(&v8).unwrap().manifest;
        assert_eq!(back.table_id, None);
        assert_eq!(back.segments[0].max_row_id, 3);
    }

    #[test]
    fn a_v8_entry_skips_fields_a_later_writer_appended() {
        let mut m = TableManifest::new("t");
        m.add_segment(meta_for_ids(1, &[1, 2, 3]));
        let bytes = m.serialize(&KeyMap::default()).unwrap();
        // The entry length sits after the header, the name, the table id
        // and the count
        let at = 4 + 4 + 8 + 8 + 4 + 1 + 16 + 4;
        let mut longer = bytes[..bytes.len() - 4].to_vec();
        longer[at..at + 4].copy_from_slice(&((SEGMENT_ENTRY_V8 + 8) as u32).to_le_bytes());
        let path_at = at + 4 + SEGMENT_ENTRY_V8;
        longer.splice(path_at..path_at, [0xAAu8; 8]);
        let crc = crc32c::crc32c(&longer);
        longer.extend_from_slice(&crc.to_le_bytes());
        let back = TableManifest::deserialize(&longer).unwrap().manifest;
        assert_eq!(back.segments[0].file_path, PathBuf::from("1.vol"));
    }

    #[test]
    fn a_manifest_newer_than_this_build_or_with_a_v7_checksum_is_refused() {
        let mut m = TableManifest::new("t");
        m.add_segment(meta_for_ids(1, &[1, 2, 3]));
        let bytes = m.serialize(&KeyMap::default()).unwrap();
        let mut payload = bytes[..bytes.len() - 4].to_vec();
        payload[4..8].copy_from_slice(&(MANIFEST_VERSION + 1).to_le_bytes());
        let crc = crc32c::crc32c(&payload);
        payload.extend_from_slice(&crc.to_le_bytes());
        assert!(TableManifest::deserialize(&payload).is_err());

        let mut ieee = bytes[..bytes.len() - 4].to_vec();
        let crc = crc32fast::hash(&ieee);
        ieee.extend_from_slice(&crc.to_le_bytes());
        assert!(TableManifest::deserialize(&ieee).is_err());
    }

    /// The visibility every segment would get from a computation over the
    /// manager's segments as they stand
    fn reference_visibility(mgr: &SegmentManager) -> Vec<(u64, Option<Vec<u64>>)> {
        let order: Vec<u64> = mgr
            .manifest
            .read()
            .segments
            .iter()
            .map(|m| m.segment_id)
            .collect();
        let bounds = segment_bounds(&mgr.manifest.read().segments);
        let mut map = (*mgr.segments_raw()).clone();
        compute_visibility_bitmaps(&order, &bounds, &mut map);
        order
            .iter()
            .map(|id| (*id, map[id].visible.as_ref().map(|v| (**v).clone())))
            .collect()
    }

    fn published_visibility(mgr: &SegmentManager) -> Vec<(u64, Option<Vec<u64>>)> {
        let order: Vec<u64> = mgr
            .manifest
            .read()
            .segments
            .iter()
            .map(|m| m.segment_id)
            .collect();
        let map = mgr.segments_raw();
        order
            .iter()
            .map(|id| (*id, map[id].visible.as_ref().map(|v| (**v).clone())))
            .collect()
    }

    #[test]
    fn a_publication_prepared_outside_the_locks_is_the_one_computed_under_them() {
        let mgr = SegmentManager::new("publish", None);
        let a: Vec<i64> = (1..=70).collect();
        let b: Vec<i64> = (50..=120).collect();
        mgr.register_segment(1, volume_of(&a), meta_for_ids(1, &a), None)
            .unwrap();
        mgr.register_segment(2, volume_of(&b), meta_for_ids(2, &b), None)
            .unwrap();
        // A is rewritten as C; C keeps A's place, and B still masks the ids
        // it shares with C
        let c: Vec<i64> = (1..=70).collect();
        let outputs = vec![(3, volume_of(&c), meta_for_ids(3, &c))];
        let owners = mgr.output_owners(&outputs, Vec::new());
        let prepared = mgr.prepare_publication(&outputs, &[1], &owners);
        assert!(mgr
            .commit_publication(prepared, &outputs, &[1], None, &owners, true, || {})
            .unwrap()
            .is_ok_and(|fresh| fresh));
        let order: Vec<u64> = mgr
            .manifest
            .read()
            .segments
            .iter()
            .map(|m| m.segment_id)
            .collect();
        assert_eq!(order, vec![3, 2]);
        assert_eq!(published_visibility(&mgr), reference_visibility(&mgr));
        let c_visible = mgr.segments_raw()[&3]
            .visible
            .clone()
            .expect("C overlaps B");
        assert!(c_visible[0] & 1 == 1, "id 1 is C's alone");
        let masked = (0..70)
            .filter(|i| c_visible[i >> 6] & (1u64 << (i & 63)) == 0)
            .count();
        assert_eq!(masked, 21, "ids 50 to 70 are B's");
    }

    /// `volume_of(ids)` written out and read back, its order undecided as a
    /// reopen leaves it until a lookup
    fn reopened_volume_of(dir: &std::path::Path, id: u64, ids: &[i64]) -> Arc<FrozenVolume> {
        let path = crate::storage::volume::io::write_volume_to_disk(dir, "t", id, &volume_of(ids))
            .unwrap();
        Arc::new(crate::storage::volume::io::read_volume_from_disk(&path).unwrap())
    }

    fn register_prepared(mgr: &SegmentManager, id: u64, ids: &[i64]) -> bool {
        let volume = volume_of(ids);
        let prepared = mgr.prepare_registration(std::slice::from_ref(&volume));
        mgr.register_sealed(
            vec![(id, volume, meta_for_ids(id, ids), None, None, None)],
            prepared,
            None,
            None,
        )
        .is_ok()
    }

    #[test]
    fn a_seal_registration_prepared_outside_the_locks_is_the_full_computation() {
        let mgr = SegmentManager::new("register_prepared", None);
        let a: Vec<i64> = (1..=200).collect();
        let b: Vec<i64> = (150..=300).collect();
        let c: Vec<i64> = (1000..=1100).collect();
        mgr.register_segment(1, volume_of(&a), meta_for_ids(1, &a), None)
            .unwrap();
        mgr.register_segment(2, volume_of(&b), meta_for_ids(2, &b), None)
            .unwrap();
        mgr.register_segment(3, volume_of(&c), meta_for_ids(3, &c), None)
            .unwrap();
        // Masks rows of A that B masked already, rows of B, and one of C
        let d: Vec<i64> = (100..=160).chain([1050, 5000]).collect();
        assert!(register_prepared(&mgr, 4, &d), "nothing moved in between");
        assert_eq!(published_visibility(&mgr), reference_visibility(&mgr));
        // A volume in key order holds its ids out of id order
        let e: Vec<i64> = vec![1099, 7, 250, 3, 1001];
        assert!(register_prepared(&mgr, 5, &e));
        assert_eq!(published_visibility(&mgr), reference_visibility(&mgr));
        // Ids no older segment holds change no bitmap
        let f: Vec<i64> = (9000..=9100).collect();
        let before = published_visibility(&mgr);
        assert!(register_prepared(&mgr, 6, &f));
        let mut expected = before;
        expected.push((6, None));
        assert_eq!(published_visibility(&mgr), expected);
        // An older volume smaller than the new one, spanning its range with
        // none of its ids, is walked itself
        let g: Vec<i64> = vec![20_000, 1_000_000];
        mgr.register_segment(7, volume_of(&g), meta_for_ids(7, &g), None)
            .unwrap();
        let h: Vec<i64> = (20_001..=120_000).collect();
        assert!(register_prepared(&mgr, 8, &h));
        assert_eq!(published_visibility(&mgr), reference_visibility(&mgr));
        assert!(mgr.segments_raw()[&7].visible.is_none(), "nothing shared");
    }

    #[test]
    fn many_seal_registrations_prepared_outside_the_locks_track_the_full_computation() {
        let mgr = SegmentManager::new("register_prepared_many", None);
        let dir = tempfile::tempdir().unwrap();
        let mut x: u64 = 0x2545_F491_4F6C_DD1D;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for id in 1..=12u64 {
            let start = (next() % 400) as i64;
            let len = 1 + (next() % 150) as i64;
            let mut ids: Vec<i64> = (start..start + len).filter(|_| next() % 3 != 0).collect();
            if ids.is_empty() {
                ids.push(start);
            }
            if id % 2 == 0 {
                ids.reverse();
            }
            // Some volumes are read back with their order undecided, and every
            // third round the older segments have theirs decided, as a lookup
            // decides it, so both ways of masking are compared
            if id % 3 == 0 {
                for cs in mgr.segments_raw().values() {
                    let _ = cs.volume.row_order();
                }
            }
            if id % 4 == 1 {
                // Loaded as a reopen loads it, so it is older with its order
                // undecided when the next seals register
                let volume = reopened_volume_of(dir.path(), id, &ids);
                mgr.register_segment(id, volume, meta_for_ids(id, &ids), None)
                    .unwrap();
            } else {
                assert!(register_prepared(&mgr, id, &ids));
            }
            assert_eq!(
                published_visibility(&mgr),
                reference_visibility(&mgr),
                "after registration {id}"
            );
        }
    }

    #[test]
    fn a_seal_registration_sorts_no_permutation_for_an_older_volume() {
        let mgr = SegmentManager::new("register_no_permutation", None);
        // A volume in key order holds its ids out of id order, and one read
        // back from its file has its order undecided until a lookup
        let a: Vec<i64> = (1..=300).rev().collect();
        let dir = tempfile::tempdir().unwrap();
        let reopened = reopened_volume_of(dir.path(), 1, &a);
        mgr.register_segment(1, reopened, meta_for_ids(1, &a), None)
            .unwrap();
        let d: Vec<i64> = (100..=110).collect();
        assert!(register_prepared(&mgr, 2, &d));
        assert_eq!(published_visibility(&mgr), reference_visibility(&mgr));
        assert!(
            mgr.segments_raw()[&1].volume.meta.row_order.get().is_none(),
            "the older volume's order is left undecided"
        );
    }

    /// Two segments, and a preparation for ids 50 to 60 made before the
    /// second one masked rows it never saw
    fn stale_registration(name: &str) -> (SegmentManager, Vec<SealedEntry>, PreparedRegistration) {
        let mgr = SegmentManager::new(name, None);
        let a: Vec<i64> = (1..=100).collect();
        mgr.register_segment(1, volume_of(&a), meta_for_ids(1, &a), None)
            .unwrap();
        let d: Vec<i64> = (50..=60).collect();
        let volume = volume_of(&d);
        let prepared = mgr.prepare_registration(std::slice::from_ref(&volume));
        let b: Vec<i64> = vec![55, 70, 200];
        mgr.register_segment(2, volume_of(&b), meta_for_ids(2, &b), None)
            .unwrap();
        let entries = vec![(3, volume, meta_for_ids(3, &d), None, None, None)];
        (mgr, entries, prepared)
    }

    #[test]
    fn a_stale_seal_registration_publishes_nothing_and_is_prepared_again() {
        let (mgr, entries, prepared) = stale_registration("register_prepared_stale");
        let before = published_visibility(&mgr);
        let Err((entries, stale)) = mgr.register_sealed(entries, prepared, None, None).unwrap()
        else {
            panic!("a stale preparation is not published");
        };
        assert_eq!(published_visibility(&mgr), before, "nothing published");
        assert!(
            !stale.changes.is_empty(),
            "the preparation comes back with its bitmaps"
        );
        drop(stale);
        let volumes: Vec<Arc<FrozenVolume>> = entries.iter().map(|e| Arc::clone(&e.1)).collect();
        let prepared = mgr.prepare_registration(&volumes);
        assert!(
            mgr.register_sealed(entries, prepared, None, None).is_ok(),
            "prepared again, it stands"
        );
        assert_eq!(published_visibility(&mgr), reference_visibility(&mgr));
    }

    #[test]
    fn a_replacement_handed_back_runs_nothing_before_it_is_visible() {
        let mgr = SegmentManager::new("replacement_before_visible", None);
        let a: Vec<i64> = (1..=70).collect();
        mgr.register_segment(1, volume_of(&a), meta_for_ids(1, &a), None)
            .unwrap();
        let outputs = vec![(3, volume_of(&a), meta_for_ids(3, &a))];
        let prepared = mgr.prepare_replacement(outputs, &[1], Vec::new());
        let d: Vec<i64> = vec![2, 130];
        mgr.register_segment(4, volume_of(&d), meta_for_ids(4, &d), None)
            .unwrap();
        let ran = std::cell::Cell::new(0);
        let Ok(Err(stale)) = mgr.commit_replacement_with(prepared, None, || ran.set(ran.get() + 1))
        else {
            panic!("a preparation a seal moved under is handed back");
        };
        assert_eq!(ran.get(), 0, "ran for a replacement handed back");
        let (volumes, ids, sides) = (*stale).into_parts();
        let prepared = mgr.prepare_replacement(volumes, &ids, sides);
        assert!(mgr
            .commit_replacement_with(prepared, None, || ran.set(ran.get() + 1))
            .is_ok_and(|done| done.is_ok()));
        assert_eq!(ran.get(), 1, "ran once for the published replacement");
    }

    #[test]
    fn a_publication_prepared_on_a_stale_snapshot_is_computed_under_the_locks() {
        let mgr = SegmentManager::new("publish_stale", None);
        let a: Vec<i64> = (1..=70).collect();
        let b: Vec<i64> = (50..=120).collect();
        mgr.register_segment(1, volume_of(&a), meta_for_ids(1, &a), None)
            .unwrap();
        mgr.register_segment(2, volume_of(&b), meta_for_ids(2, &b), None)
            .unwrap();
        let c: Vec<i64> = (1..=70).collect();
        let outputs = vec![(3, volume_of(&c), meta_for_ids(3, &c))];
        let owners = mgr.output_owners(&outputs, Vec::new());
        let prepared = mgr.prepare_publication(&outputs, &[1], &owners);
        // A seal lands in between: D takes ids 2 and 130 from everyone below
        let d: Vec<i64> = vec![2, 130];
        mgr.register_segment(4, volume_of(&d), meta_for_ids(4, &d), None)
            .unwrap();
        assert!(mgr
            .commit_publication(prepared, &outputs, &[1], None, &owners, true, || {})
            .unwrap()
            .is_ok_and(|fresh| !fresh));
        let order: Vec<u64> = mgr
            .manifest
            .read()
            .segments
            .iter()
            .map(|m| m.segment_id)
            .collect();
        assert_eq!(order, vec![3, 2, 4]);
        assert_eq!(published_visibility(&mgr), reference_visibility(&mgr));
        let c_visible = mgr.segments_raw()[&3]
            .visible
            .clone()
            .expect("C overlaps B and D");
        assert!(c_visible[0] & (1 << 1) == 0, "id 2 is D's");
        assert!(c_visible[0] & 1 == 1, "id 1 is C's");
    }

    #[test]
    fn a_publication_of_nothing_keeps_the_volume_a_seal_added_meanwhile_visible() {
        let mgr = SegmentManager::new("publish_empty", None);
        let a: Vec<i64> = (1..=10).collect();
        mgr.register_segment(1, volume_of(&a), meta_for_ids(1, &a), None)
            .unwrap();
        // Every row of A is gone: the compaction publishes nothing, and a
        // seal lands between its two steps
        let b: Vec<i64> = vec![20, 21];
        let fresh = mgr
            .publish_with(Vec::new(), &[1], None, Vec::new(), |mgr| {
                mgr.register_segment(2, volume_of(&b), meta_for_ids(2, &b), None)
                    .unwrap();
            })
            .unwrap();
        assert!(!fresh);
        assert!(mgr.has_segments(), "the sealed volume is there to read");
        let order: Vec<u64> = mgr
            .manifest
            .read()
            .segments
            .iter()
            .map(|m| m.segment_id)
            .collect();
        assert_eq!(order, vec![2]);
        assert!(mgr.segments_raw().contains_key(&2));
    }

    #[test]
    fn test_eviction_lifecycle() {
        use crate::core::{DataType, Row, SchemaBuilder, Value};

        let schema = SchemaBuilder::new("evict_test")
            .column("id", DataType::Integer, false, true)
            .column("name", DataType::Text, false, false)
            .build();

        let mgr = SegmentManager::new("evict_test", None);

        // Register a volume (simulates seal). VolumeBuilder produces hot (eager) volumes.
        let mut builder = super::super::writer::VolumeBuilder::new(&schema);
        for i in 1..=100i64 {
            builder.add_row(
                i,
                &Row::from_values(vec![Value::Integer(i), Value::from(format!("name_{}", i))]),
            );
        }
        let mut volume = builder.finish().unwrap();
        // Attach compressed store so hot→warm transition works.
        let (_, store) = crate::storage::volume::io::serialize_v4_public(&volume).unwrap();
        volume.columns.attach_compressed_store(store);
        let volume = Arc::new(volume);

        mgr.register_segment(
            1,
            volume,
            SegmentMeta {
                segment_id: 1,
                file_path: PathBuf::from("test.vol"),
                row_count: 100,
                min_row_id: 1,
                max_row_id: 100,
                creation_lsn: 0,
                seal_seq: 0,
                schema_version: 0,
            },
            None,
        )
        .unwrap();

        // Verify: volume starts hot (eager + compressed store).
        {
            let segs = mgr.segments_raw();
            let cs = segs.get(&1).unwrap();
            assert!(cs.volume.columns.is_eager(), "should start hot");
            assert!(
                cs.volume.columns.has_compressed_store(),
                "should have compressed store"
            );
            assert!(!cs.volume.is_warm(), "hot is not warm");
            assert!(!cs.volume.is_cold(), "hot is not cold");
        }

        // Data is correct while hot.
        {
            let vols = mgr.get_volumes_newest_first().unwrap();
            let (_, cs) = &vols[0];
            let row = cs.volume.get_row(0).unwrap();
            assert_eq!(row[0], Value::Integer(1));
        }

        // GLOBAL_EVICTION_EPOCH is process-global: epoch-driving tests
        // must serialize and use base-relative epochs or they corrupt
        // each other's idle-cycle accounting under parallel test runs.
        let _epoch_guard = EVICTION_EPOCH_LOCK.lock();
        let base =
            super::super::writer::GLOBAL_EVICTION_EPOCH.load(std::sync::atomic::Ordering::Relaxed);

        // Helper: mirror engine's evict_idle_volumes behavior.
        // Engine does: fetch_add → GLOBAL.fetch_max → mgr.evict_idle_volumes.
        let run_eviction = |mgr: &SegmentManager, epoch: u64| {
            super::super::writer::GLOBAL_EVICTION_EPOCH
                .fetch_max(base + epoch, std::sync::atomic::Ordering::Relaxed);
            mgr.evict_idle_volumes(base + epoch, false);
        };

        // ── Eviction cycle 0..2: not enough idle cycles, no eviction ──
        for epoch in 0..3u64 {
            run_eviction(&mgr, epoch);
            let segs = mgr.segments_raw();
            let cs = segs.get(&1).unwrap();
            assert!(
                cs.volume.columns.is_eager(),
                "epoch {}: should still be hot (< MIN_IDLE_CYCLES)",
                epoch
            );
        }

        // ── Eviction cycle 3: idle for 3 cycles → hot → warm ──
        run_eviction(&mgr, 3);
        {
            let segs = mgr.segments_raw();
            let cs = segs.get(&1).unwrap();
            assert!(
                cs.volume.is_warm(),
                "epoch 3: should be warm after eviction"
            );
            assert!(
                !cs.volume.columns.is_eager(),
                "epoch 3: warm means not eager"
            );
            assert!(
                cs.volume.columns.has_compressed_store(),
                "epoch 3: warm still has compressed store"
            );
        }

        // Data is correct while warm (decompresses from compressed store).
        {
            let vols = mgr.get_volumes_newest_first().unwrap();
            let (_, cs) = &vols[0];
            let row = cs.volume.get_row(49).unwrap();
            assert_eq!(row[0], Value::Integer(50));
        }

        // ── Mark accessed (simulates a query) → should NOT be evicted ──
        // get_volumes_newest_first marks all volumes.
        let _ = mgr.get_volumes_newest_first();

        // Eviction cycles 4..6: volume was accessed, should stay warm/hot.
        for epoch in 4..7u64 {
            run_eviction(&mgr, epoch);
            let segs = mgr.segments_raw();
            let cs = segs.get(&1).unwrap();
            assert!(
                !cs.volume.is_cold(),
                "epoch {}: actively queried volume should NOT go cold",
                epoch
            );
        }

        // ── Stop querying. After idle cycles: should eventually go cold ──
        // The volume was marked u64::MAX by get_volumes_newest_first and
        // the eviction at epoch 4 reset it to 4. The row read above went
        // through the row's group, not the whole column, so the volume is
        // still warm: at epoch 6 the delta is 2 and it stays, at epoch 7
        // the delta is 3 and warm goes cold
        {
            let segs = mgr.segments_raw();
            let cs = segs.get(&1).unwrap();
            assert!(cs.volume.is_warm(), "epoch 6: delta=2, still warm");
        }
        run_eviction(&mgr, 7);
        {
            let segs = mgr.segments_raw();
            let cs = segs.get(&1).unwrap();
            assert!(
                cs.volume.is_cold(),
                "epoch 7: should be cold after 3 idle cycles"
            );
            assert!(
                !cs.volume.columns.has_compressed_store(),
                "cold has no compressed store"
            );
        }

        // Metadata still accessible on cold volumes.
        assert!(
            mgr.row_exists(50).unwrap(),
            "metadata (row_ids) should work on cold"
        );
        assert_eq!(mgr.total_row_count(), 100);

        // Volume is still in the map (not removed).
        assert_eq!(mgr.segment_count(), 1);
    }

    #[test]
    fn a_rename_moves_the_files_before_the_name_changes() {
        use crate::core::{DataType, Row, SchemaBuilder, Value};
        let dir = tempfile::tempdir().unwrap();
        let schema = SchemaBuilder::new("before")
            .column("id", DataType::Integer, false, true)
            .build();
        let mut builder = super::super::writer::VolumeBuilder::new(&schema);
        for i in 1..=10i64 {
            builder.add_row(i, &Row::from_values(vec![Value::Integer(i)]));
        }
        let volume = builder.finish().unwrap();
        let path =
            crate::storage::volume::io::write_volume_to_disk(dir.path(), "before", 1, &volume)
                .unwrap();
        let mgr = SegmentManager::new("before", Some(dir.path().to_path_buf()));
        mgr.register_segment(
            1,
            Arc::new(crate::storage::volume::io::read_volume_from_disk(&path).unwrap()),
            SegmentMeta {
                segment_id: 1,
                file_path: PathBuf::from("vol_0000000000000001.vol"),
                row_count: 10,
                min_row_id: 1,
                max_row_id: 10,
                creation_lsn: 0,
                seal_seq: 0,
                schema_version: 0,
            },
            None,
        )
        .unwrap();
        assert!(mgr.segments_raw().get(&1).unwrap().volume.is_warm());
        // A reader holds the volume across the move; while the files move
        // the name is still the old one
        let held = Arc::clone(&mgr.segments_raw().get(&1).unwrap().volume);
        mgr.rename_with("after", || {
            assert_eq!(mgr.table_name(), "before");
            super::super::writer::VolumeFile::relocate(
                &dir.path().join("before"),
                &dir.path().join("after"),
                || std::fs::rename(dir.path().join("before"), dir.path().join("after")),
            )
        })
        .unwrap();
        assert_eq!(mgr.table_name(), "after");
        // The reader still holding the volume reads it at its new place,
        // and a reload finds it there too
        assert_eq!(held.get_row(9).unwrap()[0], Value::Integer(10));
        let cold = Arc::new(held.to_cold());
        drop(held);
        drop(cold);
        let reloaded = mgr.ensure_volume(1).unwrap().unwrap();
        assert_eq!(reloaded.get_row(9).unwrap()[0], Value::Integer(10));
        // A failed move leaves the name as it was
        let error = mgr
            .rename_with("elsewhere", || Err(std::io::Error::other("no move")))
            .unwrap_err();
        assert_eq!(error.to_string(), "no move");
        assert_eq!(mgr.table_name(), "after");
    }

    #[test]
    fn a_registration_keeps_its_file_when_a_rename_attempts_to_split_owner_acquisition() {
        use super::super::writer::VolumeFile;
        use std::sync::atomic::{AtomicBool, Ordering};

        let dir = tempfile::tempdir().unwrap();
        let volume = volume_of(&[1, 2]);
        assert!(volume.file_owner().is_none());
        crate::storage::volume::io::write_volume_to_disk(dir.path(), "before", 1, &volume).unwrap();
        let mgr = Arc::new(SegmentManager::new(
            "before",
            Some(dir.path().to_path_buf()),
        ));
        let moved = Arc::new(AtomicBool::new(false));
        let move_table = {
            let mgr = Arc::clone(&mgr);
            let moved = Arc::clone(&moved);
            let before = dir.path().join("before");
            let after = dir.path().join("after");
            move || {
                mgr.rename_with("after", || {
                    VolumeFile::relocate(&before, &after, || std::fs::rename(&before, &after))
                })
                .unwrap();
                moved.store(true, Ordering::Relaxed);
            }
        };
        crate::test_failpoints::after_volume_file_path({
            let mgr = Arc::clone(&mgr);
            let move_table = move_table.clone();
            move || {
                let rename_can_start = mgr.reloading.try_lock().is_some();
                if rename_can_start {
                    move_table();
                }
            }
        });
        mgr.register_segment(
            1,
            Arc::new(volume.to_cold()),
            meta_for_ids(1, &[1, 2]),
            None,
        )
        .unwrap();
        if !moved.load(Ordering::Relaxed) {
            move_table();
        }

        let view = mgr.cold_snapshot();
        let file = view.segs[&1].file.as_ref().unwrap();
        assert!(
            file.path().exists(),
            "the captured owner must follow the file"
        );
        let loaded = mgr.ensure_pinned_volume(1, file).unwrap().unwrap();
        assert_eq!(loaded.get_row(1).unwrap()[0], Value::Integer(2));
    }

    #[test]
    fn test_cold_reload_failure_fails_closed() {
        use crate::core::{DataType, Row, SchemaBuilder, Value};

        let schema = SchemaBuilder::new("cold_fail")
            .column("id", DataType::Integer, false, true)
            .build();

        // No volume_dir: once the volume goes cold there is nowhere to
        // reload it from, which models a reload failure deterministically.
        let mgr = SegmentManager::new("cold_fail", None);
        let mut builder = super::super::writer::VolumeBuilder::new(&schema);
        for i in 1..=100i64 {
            builder.add_row(i, &Row::from_values(vec![Value::Integer(i)]));
        }
        let mut volume = builder.finish().unwrap();
        let (_, store) = crate::storage::volume::io::serialize_v4_public(&volume).unwrap();
        volume.columns.attach_compressed_store(store);
        mgr.register_segment(
            1,
            Arc::new(volume),
            SegmentMeta {
                segment_id: 1,
                file_path: PathBuf::from("cold_fail.vol"),
                row_count: 100,
                min_row_id: 1,
                max_row_id: 100,
                creation_lsn: 0,
                seal_seq: 0,
                schema_version: 0,
            },
            None,
        )
        .unwrap();

        let _epoch_guard = EVICTION_EPOCH_LOCK.lock();
        let base =
            super::super::writer::GLOBAL_EVICTION_EPOCH.load(std::sync::atomic::Ordering::Relaxed);
        let run_eviction = |mgr: &SegmentManager, epoch: u64| {
            super::super::writer::GLOBAL_EVICTION_EPOCH
                .fetch_max(base + epoch, std::sync::atomic::Ordering::Relaxed);
            mgr.evict_idle_volumes(base + epoch, false);
        };
        for epoch in 0..=10u64 {
            run_eviction(&mgr, epoch);
        }
        assert!(
            mgr.segments_raw().get(&1).unwrap().volume.is_cold(),
            "precondition: volume must be cold"
        );

        // Every data-access path must fail closed instead of silently
        // serving a partial (or empty) view of the table.
        assert!(mgr.ensure_volume(1).is_err(), "ensure_volume must fail");
        assert!(
            mgr.get_volumes_newest_first().is_err(),
            "get_volumes_newest_first must fail instead of dropping the segment"
        );
        assert!(
            mgr.segments_snapshot().is_err(),
            "the DML statement snapshot must fail before any mutation"
        );
        let snap = mgr.statement_snapshot();
        assert!(snap.has_cold);
        assert!(
            snap.volume(&mgr, 1, &snap.segs[&1]).is_err(),
            "a statement's read of the cold volume must fail closed too"
        );
    }

    #[test]
    fn a_statement_snapshot_reads_the_cold_flag_with_its_map() {
        let mgr = Arc::new(SegmentManager::new("cold_flag", None));
        let writer = Arc::clone(&mgr);
        let blocked = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let seen = Arc::clone(&blocked);
        // Between the map and the flag, a publication only attempts the
        // write lock: waiting for it under the read guard would deadlock
        crate::test_failpoints::on_cold_map_captured(move || {
            let attempt = std::thread::spawn(move || writer.segments.try_write().is_none());
            seen.store(attempt.join().unwrap(), std::sync::atomic::Ordering::SeqCst);
        });
        let _snap = mgr.statement_snapshot();
        assert!(
            blocked.load(std::sync::atomic::Ordering::SeqCst),
            "no publication lands between the captured map and its cold flag"
        );
    }

    #[test]
    fn test_statement_snapshot_survives_concurrent_compaction() {
        use crate::core::{DataType, Row, SchemaBuilder, Value};

        let schema = SchemaBuilder::new("snap_compact")
            .column("id", DataType::Integer, false, true)
            .build();
        let mgr = SegmentManager::new("snap_compact", None);

        let build_volume = |vals: std::ops::RangeInclusive<i64>| {
            let mut b = super::super::writer::VolumeBuilder::new(&schema);
            for i in vals {
                b.add_row(i, &Row::from_values(vec![Value::Integer(i)]));
            }
            Arc::new(b.finish().unwrap())
        };

        mgr.register_segment(
            1,
            build_volume(1..=10),
            SegmentMeta {
                segment_id: 1,
                file_path: PathBuf::from("s1.vol"),
                row_count: 10,
                min_row_id: 1,
                max_row_id: 10,
                creation_lsn: 0,
                seal_seq: 0,
                schema_version: 0,
            },
            None,
        )
        .unwrap();

        let snap = mgr.statement_snapshot();

        // Background compaction replaces segment 1 with segment 2 while the
        // statement snapshot is live.
        mgr.replace_segments_atomic_multi(
            vec![(
                2,
                build_volume(1..=10),
                SegmentMeta {
                    segment_id: 2,
                    file_path: PathBuf::from("s2.vol"),
                    row_count: 10,
                    min_row_id: 1,
                    max_row_id: 10,
                    creation_lsn: 0,
                    seal_seq: 1,
                    schema_version: 0,
                },
            )],
            &[1],
            None,
            Vec::new(),
        )
        .unwrap();

        // The snapshot must keep serving ITS view: segment 1, one volume.
        // (The live-manifest ordering bug returned zero volumes here.)
        let vols = snap.volumes_newest_first();
        assert_eq!(vols.len(), 1, "snapshot must not lose its segment");
        assert_eq!(vols[0].0, 1);
        assert_eq!(vols[0].1.volume.get_row(0).unwrap()[0], Value::Integer(1));
    }
    #[test]
    fn test_unique_lookup_uses_statement_snapshot_not_live_state() {
        use crate::core::{DataType, Row, SchemaBuilder, Value};

        let schema = SchemaBuilder::new("uniq_snap")
            .column("id", DataType::Integer, false, true)
            .build();
        // No volume_dir: once the live map goes cold, live lookups must
        // fail to reload while the statement snapshot keeps working.
        let mgr = SegmentManager::new("uniq_snap", None);
        let mut b = super::super::writer::VolumeBuilder::new(&schema);
        for i in 1..=10i64 {
            b.add_row(i, &Row::from_values(vec![Value::Integer(i)]));
        }
        let mut volume = b.finish().unwrap();
        let (_, store) = crate::storage::volume::io::serialize_v4_public(&volume).unwrap();
        volume.columns.attach_compressed_store(store);
        mgr.register_segment(
            1,
            Arc::new(volume),
            SegmentMeta {
                segment_id: 1,
                file_path: PathBuf::from("uniq.vol"),
                row_count: 10,
                min_row_id: 1,
                max_row_id: 10,
                creation_lsn: 0,
                seal_seq: 0,
                schema_version: 0,
            },
            None,
        )
        .unwrap();

        let snap = mgr.statement_snapshot();

        let _epoch_guard = EVICTION_EPOCH_LOCK.lock();
        let base =
            super::super::writer::GLOBAL_EVICTION_EPOCH.load(std::sync::atomic::Ordering::Relaxed);
        for e in 0..=10u64 {
            super::super::writer::GLOBAL_EVICTION_EPOCH
                .fetch_max(base + e, std::sync::atomic::Ordering::Relaxed);
            mgr.evict_idle_volumes(base + e, false);
        }
        assert!(
            mgr.segments_raw().get(&1).unwrap().volume.is_cold(),
            "precondition: live map must be cold"
        );

        let target = Value::Integer(5);
        let defaults = [Value::Integer(0)];
        // The statement-snapshot lookup keeps serving its view
        let found = mgr
            .find_row_id_by_values_in(&snap, &[0], &[&target], &defaults)
            .unwrap();
        assert_eq!(found, Some(5), "snapshot lookup must succeed");
    }
}
