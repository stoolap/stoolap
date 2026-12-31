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

use super::visibility::{
    compute_visibility_bitmaps, mask_outputs, segment_bounds, unmask_dead_ids, visibility_changes,
};
use super::*;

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
    pub(super) changes: Vec<VisibilityChange>,
}

/// A segment, the bitmap it had, the one a registration gives it and the
/// (id, position) of each row it hides, sorted by id
pub(super) type VisibilityChange = (u64, Option<Arc<Vec<u64>>>, Arc<Vec<u64>>, Vec<(i64, u32)>);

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
pub(super) struct PreparedPublication {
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

impl SegmentManager {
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
            let room = MapRoom::make();
            let manifest = self.manifest.read();
            let order: Vec<(u64, i64, i64)> = manifest
                .segments
                .iter()
                .map(|m| (m.segment_id, m.min_row_id, m.max_row_id))
                .collect();
            (order, self.map(room))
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
    ) -> crate::core::Result<super::SealRegistration> {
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
            let fresh =
                fresh && !crate::storage::failpoints::volume::seal_registration_forced_stale();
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
        crate::storage::failpoints::volume::seal_generation_moved();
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

    /// Remove all segments and tombstones (for DROP TABLE / TRUNCATE).
    pub fn clear(&self) {
        // The volumes go after the locks, and a TRUNCATE's after its fence
        let _cleared = self.map(MapRoom::make());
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
            crate::storage::failpoints::volume::segments_clearing();
            self.tombstones.write().clear();
        }
        self.key_order_verdicts.lock().clear();
        self.invalidate_count();
        self.has_segments_flag
            .store(false, std::sync::atomic::Ordering::Relaxed);
        self.has_unborn
            .store(false, std::sync::atomic::Ordering::Release);
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::clear_before_generation();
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
    pub(super) fn publish_with(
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
    pub(super) fn output_owners(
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
    pub(super) fn prepare_publication(
        &self,
        new_volumes: &[(u64, Arc<FrozenVolume>, SegmentMeta)],
        old_segment_ids: &[u64],
        owners: &[Owners],
    ) -> PreparedPublication {
        let (snapshot, order, mut bounds, mut map) = {
            let room = MapRoom::make();
            let manifest = self.manifest.read();
            let segments = self.map(room);
            let order: Vec<u64> = manifest.segments.iter().map(|m| m.segment_id).collect();
            let bounds = segment_bounds(&manifest.segments);
            let born = newest_birth(&segments, old_segment_ids);
            let mut map = (*segments).clone();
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
            (segments, order, bounds, map)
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
    pub(super) fn commit_publication(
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
}
