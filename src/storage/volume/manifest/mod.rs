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

use std::path::PathBuf;
use std::sync::Arc;

use crate::common::deadline::{Deadline, DeadlineSite, CHARGE_BEAT};
use crate::common::{KeyMap, KeySet};
use parking_lot::RwLock;

use crate::storage::mvcc::version_store::EVERY_WRITE;

use super::{column, row_ids, secondary, writer};

mod fence;
mod lookup;
mod persistence;
mod publication;
mod residency;
mod tombstone_set;
mod tombstones;
mod visibility;

use fence::MapRoom;
pub use fence::SealRead;
pub use persistence::{sync_table_directories, table_dir_named, StoredManifest};
pub use publication::{PreparedRegistration, PreparedReplacement, ReplacementParts};
pub(crate) use publication::{SealRegistration, SealedEntry};
pub use tombstone_set::TombstoneSet;
use tombstone_set::Tombstones;
use visibility::{same_as_walk, tombstoned_visible, visible_positions};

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

use super::group_cache::GroupAsk;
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
/// read, the others null. The groups the decoded group cache holds are taken
/// under one lock for each 32 schema columns and dropped before any misses
/// are decoded, which can evict the cached groups.
fn row_of(
    vol: &FrozenVolume,
    idx: usize,
    mapping: &writer::ColumnMapping,
    needed: Option<&[bool]>,
) -> std::io::Result<crate::core::Row> {
    const RUN: usize = 32;
    let FrozenVolume { columns, meta, .. } = vol;
    let shift = meta.group_shift();
    let local = idx & ((1 << shift) - 1);
    let null = |source: &writer::ColSource| match source {
        writer::ColSource::Volume(column) => Value::Null(columns.data_type(*column)),
        writer::ColSource::Default(value) => Value::Null(value.data_type()),
    };
    let source = |place: usize| match mapping.is_identity {
        true => Ok(place),
        false => match &mapping.sources[place] {
            writer::ColSource::Volume(column) => Ok(*column),
            writer::ColSource::Default(value) => Err(value),
        },
    };
    let width = match mapping.is_identity {
        true => columns.len(),
        false => mapping.sources.len(),
    };
    let mut values: Vec<Value> = Vec::new();
    let mut others = smallvec::SmallVec::<[usize; RUN]>::new();
    let mut asks = smallvec::SmallVec::<[GroupAsk; RUN]>::new();
    for first in (0..width).step_by(RUN) {
        for place in first..width.min(first + RUN) {
            if needed.is_some_and(|needed| needed.get(place) != Some(&true)) {
                continue;
            }
            match source(place) {
                Ok(column)
                    if columns.resident(column).is_none() && meta.row_id_column != Some(column) =>
                {
                    asks.push(GroupAsk {
                        column,
                        place,
                        held: None,
                    });
                }
                _ => others.push(place),
            }
        }
        let mixed = if let Some(store) = columns.compressed_store() {
            match &mut asks[..] {
                [] => false,
                [ask] => {
                    ask.held = Some(store.group_column(ask.column, idx >> shift)?);
                    false
                }
                asks => store.take_held(idx >> shift, asks),
            }
        } else {
            false
        };
        // Filled after the lock: going from it to the next shared count slows other readers
        if first == 0 {
            values = match mapping.is_identity {
                true => (0..width)
                    .map(|column| Value::Null(columns.data_type(column)))
                    .collect(),
                false => mapping.sources.iter().map(null).collect(),
            };
        }
        for place in others.drain(..) {
            values[place] = match source(place) {
                Ok(column) => vol.cell(column, idx)?,
                Err(value) => value.clone(),
            };
        }
        if mixed {
            asks.retain(|ask| match ask.held.take() {
                Some(group) => {
                    values[ask.place] = group.get_value(local);
                    false
                }
                None => true,
            });
        }
        for ask in asks.drain(..) {
            values[ask.place] = match ask.held {
                Some(group) => group.get_value(local),
                None => vol.cell(ask.column, idx)?,
            };
        }
    }
    Ok(crate::core::Row::from_values(values))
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
    TombstoneSet,
);

/// Whether a reader sees the commit with the given sequence
pub(crate) type SeesCommit<'a> = &'a dyn Fn(u64) -> bool;

/// Consistent segment order, visibility and tombstones for cold reads.
/// Captured segments keep their file owners alive across compaction.
pub struct ColdSnapshot {
    pub seg_ids: smallvec::SmallVec<[u64; 4]>,
    pub segs: Arc<KeyMap<u64, ColdSegment>>,
    pub ts: TombstoneSet,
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
}

#[cfg(test)]
thread_local! {
    /// Entries a tombstone cleanup looked at on this thread
    static CLEANUP_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Rows a visibility computation read on this thread
    static VISIBILITY_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Volumes the claims of this thread looked in and ids they read there
    static LOOKED: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

#[inline]
fn count_looked(_volumes: usize, _ids: usize) {
    #[cfg(test)]
    LOOKED.with(|n| n.set((n.get().0 + _volumes, n.get().1 + _ids)));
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
    pub tombstones: TombstoneSet,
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
    /// Committed tombstones: cold row_id → commit_seq (when the tombstone was created).
    /// Built from manifest tombstones on startup, appended to at commit time;
    /// a reader takes a `TombstoneSet` under the lock and reads it without.
    /// The commit_seq enables snapshot isolation: a snapshot sees a tombstone
    /// only when its commit was complete as the snapshot began.
    tombstones: RwLock<Tombstones>,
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
            tombstones: RwLock::new(Tombstones::default()),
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
        let tombstones: Tombstones = tombstones.into_iter().collect();
        let trusted = tombstones.is_empty();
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
            tombstones: RwLock::new(tombstones),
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
        let held = crate::common::time_compat::lock_within(ddl, wait);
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

    /// Segment order, segment map and tombstones of one moment, cold volumes
    /// left cold: a statement reads a cold one through `StatementSnapshot::volume`
    pub fn statement_snapshot(&self) -> StatementSnapshot {
        let room = MapRoom::make();
        let manifest = self.manifest.read();
        let mut seg_ids_newest_first: Vec<u64> =
            manifest.segments.iter().map(|m| m.segment_id).collect();
        seg_ids_newest_first.reverse();
        // The flag is written with the map under the write guard, so read
        // under one read guard it describes this map
        let (segs, has_cold) = self.with_map(room, |segments| {
            let segs = Arc::clone(segments);
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::storage::failpoints::volume::cold_map_captured();
            (
                segs,
                self.has_cold.load(std::sync::atomic::Ordering::Relaxed),
            )
        });
        let tombstones = self.tombstones.read().snapshot();
        drop(manifest);
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::volume::statement_captured();
        StatementSnapshot {
            seg_ids_newest_first,
            segs,
            tombstones,
            has_cold,
            loads: std::cell::RefCell::default(),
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
        let room = MapRoom::make();
        let manifest = self.manifest.read();
        let seg_ids: smallvec::SmallVec<[u64; 4]> = manifest
            .segments
            .iter()
            .rev()
            .map(|m| m.segment_id)
            .collect();
        let segs = self.map(room);
        let ts = self.tombstones.read().snapshot();
        drop(manifest);
        ColdSnapshot { seg_ids, segs, ts }
    }

    /// `cold_snapshot` with each segment's id bounds in place of its id,
    /// newest first, for a lookup of one id that skips the volumes it lies
    /// outside of
    pub fn bounded_cold_snapshot(&self) -> BoundedColdSnapshot {
        let room = MapRoom::make();
        let manifest = self.manifest.read();
        let bounds: Vec<(u64, i64, i64)> = (manifest.segments.iter().rev())
            .map(|m| (m.segment_id, m.min_row_id, m.max_row_id))
            .collect();
        let segs = self.map(room);
        let ts = self.tombstones.read().snapshot();
        drop(manifest);
        (bounds, segs, ts)
    }

    /// Lists the volumes registered now in the empty `ids`, holding none of
    /// them; their number when `ids` has no room, which is not made under
    /// the manifest's lock
    pub(crate) fn list_segment_ids(
        &self,
        ids: &mut smallvec::SmallVec<[u64; 4]>,
    ) -> std::result::Result<(), usize> {
        let manifest = self.manifest.read();
        if manifest.segments.len() > ids.capacity() {
            return Err(manifest.segments.len());
        }
        ids.extend(manifest.segments.iter().map(|m| m.segment_id));
        Ok(())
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
            let room = MapRoom::make();
            let manifest = self.manifest.read();
            let segments = self.map(room);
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
        let volume = self.with_map(MapRoom::make(), |segs| {
            segs.get(&seg_id).map(|cs| Arc::clone(&cs.volume))
        });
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
        let volume = self.with_map(MapRoom::make(), |segs| {
            segs.get(&seg_id).map(|cs| Arc::clone(&cs.volume))
        });
        let Some(volume) = volume else {
            return true;
        };
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::volume::row_id_order_scanned();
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
        SealRead::of(&self.seal_fence)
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

    /// Whether the seal fence is held for a seal, or one waits for it
    #[cfg(feature = "test-failpoints")]
    pub(crate) fn seal_at_fence(&self) -> bool {
        self.seal_fence.try_read().is_none()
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
        let tombstones = self.tombstones.read().snapshot();
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::between_count_captures_reached();
        let segments = self.map(MapRoom::make());
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::count_captured();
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

    /// Get the manifest for reading (e.g., to iterate segment metadata).
    pub fn manifest(&self) -> parking_lot::RwLockReadGuard<'_, TableManifest> {
        self.manifest.read()
    }

    /// Get the manifest for writing (e.g., to allocate segment IDs).
    pub fn manifest_mut(&self) -> parking_lot::RwLockWriteGuard<'_, TableManifest> {
        self.manifest.write()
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

#[cfg(test)]
mod tests;
