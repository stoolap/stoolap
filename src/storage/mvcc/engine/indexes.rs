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

use super::*;

/// What a backfill pass did: volumes examined, side files built and
/// attached, builds the budget refused, files discarded at publication,
/// builds that failed, and candidates left for a later pass
#[derive(Debug, Default, Clone, Copy)]
pub struct BackfillReport {
    pub examined: usize,
    pub built: usize,
    pub refused: usize,
    pub discarded: usize,
    pub failed: usize,
    pub left: usize,
}

/// The definition of `index` of table `table_name`, as a log record and a
/// backup keep it
pub(super) fn index_metadata(
    index: &dyn Index,
    table_name: &str,
    identity: Option<u64>,
) -> persistence::IndexMetadata {
    persistence::IndexMetadata {
        name: index.name().to_string(),
        table_name: table_name.to_string(),
        column_names: index.column_names().to_vec(),
        column_ids: index.column_ids().to_vec(),
        data_types: index.data_types().to_vec(),
        is_unique: index.is_unique(),
        index_type: index.index_type(),
        hnsw_m: index.hnsw_m(),
        hnsw_ef_construction: index.hnsw_ef_construction(),
        hnsw_ef_search: index.default_ef_search().map(|v| v as u16),
        hnsw_distance_metric: index.hnsw_distance_metric(),
        identity,
    }
}

impl MVCCEngine {
    /// Populate all indexes across all version stores in a single pass per table
    pub(super) fn populate_all_indexes(&self) {
        let stores = self.version_stores.read();
        for store in stores.values() {
            store.populate_all_indexes();
        }
    }

    /// Populate HNSW indexes from cold segment data.
    ///
    /// After WAL replay + populate_all_indexes(), HNSW indexes only contain hot rows.
    /// Cold segment rows must also be added because vector similarity search cannot
    /// fall back to zone maps like B-tree/Hash indexes can.
    ///
    /// Uses newest-first volume ordering with row_id dedup so that when the same
    /// row_id exists in multiple overlapping volumes, only the newest version is
    /// added to the HNSW graph. Also skips row_ids that are in the hot buffer
    /// (already indexed by populate_all_indexes).
    pub(super) fn populate_hnsw_from_segments(&self) -> Result<()> {
        let stores = self.version_stores.read();
        let mgrs = self.segment_managers.read();
        let tables: Vec<_> = stores
            .iter()
            .filter_map(|(name, store)| {
                mgrs.get(name)
                    .map(|mgr| (Arc::clone(store), Arc::clone(mgr)))
            })
            .collect();
        drop(mgrs);
        drop(stores);

        for (store, mgr) in tables {
            // A table no statement reads gets no graph: its volumes may not read
            if mgr.has_segments() && !mgr.is_unavailable() {
                populate_hnsw_from_volumes(&store, &mgr, &store.get_all_indexes())?;
            }
        }
        Ok(())
    }
}

/// Adds the live rows of `mgr`'s volumes that the hot store does not hide
/// to each HNSW index among `indexes`
pub(super) fn populate_hnsw_from_volumes(
    store: &VersionStore,
    mgr: &crate::storage::volume::manifest::SegmentManager,
    indexes: &[Arc<dyn Index>],
) -> Result<()> {
    let hnsw_infos: Vec<(Vec<String>, std::sync::Arc<dyn Index>)> = indexes
        .iter()
        .filter(|idx| idx.index_type() == crate::core::IndexType::Hnsw)
        .filter_map(|idx| {
            let names = idx.column_names();
            if names.is_empty() {
                return None;
            }
            Some((names.to_vec(), std::sync::Arc::clone(idx)))
        })
        .collect();

    if hnsw_infos.is_empty() {
        return Ok(());
    }

    let tombstones = mgr.tombstone_set_arc();
    // Use newest-first ordering so overlapping row_ids resolve to newest version
    let volumes = mgr.get_volumes_newest_first()?;

    // Seed seen set with hot row_ids (already indexed by populate_all_indexes)
    let mut seen: crate::common::KeySet<i64> = store
        .get_all_visible_row_ids((INVALID_TRANSACTION_ID + 1).into())
        .into_iter()
        .collect();

    // Stream directly from volumes into per-index batches.
    // Pre-allocate a reusable buffer to avoid per-row Vec allocations.
    let max_cols = hnsw_infos
        .iter()
        .map(|(names, _)| names.len())
        .max()
        .unwrap_or(0);
    let mut batches: Vec<Vec<(i64, Vec<crate::core::Value>)>> =
        (0..hnsw_infos.len()).map(|_| Vec::new()).collect();
    let mut values_buf: Vec<crate::core::Value> = Vec::with_capacity(max_cols);

    const HNSW_FLUSH_THRESHOLD: usize = 8192;

    for (_, cs) in volumes.iter() {
        let vol = &cs.volume;
        let row_ids = vol.row_ids()?;
        let Some(start) = (0..vol.meta.row_count).find(|&i| {
            let row_id = row_ids.at(i);
            !cs.is_dead(i) && !tombstones.contains_key(&row_id) && !seen.contains(&row_id)
        }) else {
            continue;
        };
        // Each column through the volume's mapping: a column
        // dropped since the seal shifts the ordinals, not the
        // volume
        let mut columns: smallvec::SmallVec<
            [Option<&crate::storage::volume::column::ColumnData>; 16],
        > = smallvec::smallvec![None; vol.columns.len()];
        let physical: Vec<Vec<Option<usize>>> = hnsw_infos
            .iter()
            .map(|(names, _)| {
                names
                    .iter()
                    .map(|name| cs.mapping.volume_column(vol, name))
                    .collect()
            })
            .collect();
        for ci in physical.iter().flatten().flatten() {
            if *ci < columns.len() {
                columns[*ci] = Some(vol.columns.get(*ci)?);
            }
        }
        for (i, row_id) in row_ids.iter().enumerate().skip(start) {
            if cs.is_dead(i) || tombstones.contains_key(&row_id) || !seen.insert(row_id) {
                continue;
            }
            for (batch_idx, _) in hnsw_infos.iter().enumerate() {
                values_buf.clear();
                let mut has_null = false;
                for ci in &physical[batch_idx] {
                    let v = if let Some(Some(col)) = ci.and_then(|ci| columns.get(ci)) {
                        col.get_value(i)
                    } else {
                        crate::core::Value::Null(crate::core::DataType::Null)
                    };
                    if v.is_null() {
                        has_null = true;
                        break;
                    }
                    values_buf.push(v);
                }
                if !has_null {
                    // Move ownership instead of cloning to avoid per-row allocation
                    let owned = std::mem::replace(&mut values_buf, Vec::with_capacity(max_cols));
                    batches[batch_idx].push((row_id, owned));
                }
            }
        }

        // Flush large batches to limit peak memory
        for (idx, (_, index)) in hnsw_infos.iter().enumerate() {
            if batches[idx].len() >= HNSW_FLUSH_THRESHOLD {
                let entry_refs: Vec<(i64, &[crate::core::Value])> = batches[idx]
                    .iter()
                    .map(|(row_id, values)| (*row_id, values.as_slice()))
                    .collect();
                if let Err(e) = index.add_batch_slice(&entry_refs) {
                    eprintln!(
                        "Warning: HNSW index population failed for {}: {}",
                        store.table_name(),
                        e
                    );
                }
                batches[idx].clear();
            }
        }
    }

    // Flush remaining entries
    for (idx, (_, index)) in hnsw_infos.iter().enumerate() {
        if !batches[idx].is_empty() {
            let entry_refs: Vec<(i64, &[crate::core::Value])> = batches[idx]
                .iter()
                .map(|(row_id, values)| (*row_id, values.as_slice()))
                .collect();
            if let Err(e) = index.add_batch_slice(&entry_refs) {
                eprintln!(
                    "Warning: HNSW index population failed for {}: {}",
                    store.table_name(),
                    e
                );
            }
        }
    }
    Ok(())
}

impl MVCCEngine {
    /// After an index of `table_name` is dropped: the side file of every
    /// volume none of whose columns still stands for a current index is
    /// taken out of its segment and discarded, its disk space with it. A
    /// file that still serves another index stays whole until the
    /// volume's next compaction builds it anew
    pub(crate) fn discard_uncovered_side_files(&self, table_name: &str) {
        let name = to_lowercase_cow(table_name);
        let mgr = self.segment_managers.read().get(name.as_ref()).cloned();
        let Some(mgr) = mgr else {
            return;
        };
        let Ok(store) = self.get_version_store(name.as_ref()) else {
            return;
        };
        let current = store.side_index_defs();
        // A segment's file covers a column at the position the volume
        // holds it, through the segment's mapping, not the schema's
        for side in mgr.uncover_where(|segment| {
            !current.iter().any(|def| {
                segment
                    .side_for(
                        def,
                        crate::storage::volume::side_index::Capability::Equality,
                    )
                    .is_some()
            })
        }) {
            crate::storage::volume::secondary::discard_side(side);
        }
    }

    /// The side files no current index stands for, in every table: what
    /// a reopen removes once the log is replayed, the catalog is final and
    /// the volumes' column mappings follow it, since a file a replayed
    /// DROP leaves may be a later CREATE's, and a column dropped before
    /// the checkpoint moves the indexed column's schema position
    pub(super) fn discard_uncovered_side_files_everywhere(&self) {
        let tables: Vec<String> = (self.segment_managers.read().iter())
            .filter(|(_, mgr)| !mgr.is_restricted())
            .map(|(table, _)| table.clone())
            .collect();
        for table in tables {
            self.discard_uncovered_side_files(&table);
        }
    }

    /// Builds side files for up to `limit` volumes the query path cannot
    /// serve although the catalog indexes one of their columns: sealed
    /// before the index existed, refused or failed at seal, written in an
    /// earlier format, which a pass rebuilds in the current one, or built
    /// for an index recreated since. One volume at a time, each table's
    /// candidates oldest first from where the last pass left off, each
    /// admitted into half the builds budget when the ledger is idle,
    /// staged beside its volume, and published under the DDL guard once
    /// it covers every current identity and its segment is still
    /// registered, at the path the segment's file has then. A volume with
    /// no side file at all is built before one whose side file is of an
    /// earlier format. A pass already running, or an engine closing,
    /// makes this one a no-op.
    pub fn backfill_side_files(&self, limit: usize) -> Result<BackfillReport> {
        use crate::storage::volume::secondary::{
            advances, serves_all, side_path_for, stage_side_for, SideBuild, INDEX_BUILDS,
        };
        let mut report = BackfillReport::default();
        if self.closing.load(Ordering::Acquire)
            || self
                .backfill_running
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
        {
            return Ok(report);
        }
        let _guard = AtomicBoolGuard(&self.backfill_running);
        let mut tables: Vec<_> = {
            let stores = self.version_stores.read();
            let mgrs = self.segment_managers.read();
            stores
                .iter()
                .filter_map(|(name, store)| {
                    mgrs.get(name)
                        .filter(|mgr| !mgr.is_restricted())
                        .map(|mgr| (name.clone(), Arc::clone(store), Arc::clone(mgr)))
                })
                .collect()
        };
        tables.sort_by(|a, b| a.0.cmp(&b.0));
        // The physical columns of `defs` a segment holds in their domain,
        // through its captured mapping: an added column the volume has none
        // of, and a dropped one, are no business of its side file
        let wanted_of = |cs: &crate::storage::volume::manifest::ColdSegment,
                         defs: &[crate::storage::volume::side_index::SideIndexDef]|
         -> Vec<crate::storage::volume::side_index::SideTarget> {
            defs.iter()
                .filter_map(|def| {
                    let components = def
                        .components
                        .iter()
                        .map(|component| {
                            let physical = cs.physical_column(component.column as usize)?;
                            let stored = *cs.volume.meta.column_types.get(physical)?;
                            // A side file `side_for` would not read is not built
                            let read = !cs.volume.meta.legacy_timestamps.contains(&physical);
                            (read
                                && crate::storage::volume::side_index::Domain::of(stored)
                                    == Some(component.domain))
                            .then_some((physical, component.domain))
                        })
                        .collect::<Option<_>>()?;
                    Some(crate::storage::volume::side_index::SideTarget {
                        identity: def.identity,
                        kind: def.kind,
                        components,
                    })
                })
                .collect()
        };
        // Every candidate of every table first, so what is left is counted
        // whole: the volumes with no side file, then those with one, each
        // in table then segment order, then the volumes earlier passes
        // could not build, longest waiting first
        let mut work: Vec<(usize, u64, bool)> = Vec::new();
        let mut identities_of: Vec<(Vec<crate::storage::volume::side_index::SideIndexDef>, u64)> =
            Vec::with_capacity(tables.len());
        for (index, (_, store, mgr)) in tables.iter().enumerate() {
            // The identities and the definition they belong to, together
            let (identities, definition) = {
                let _ddl = self.ddl_guard();
                (store.side_index_defs(), mgr.definition_epoch())
            };
            let snapshot = mgr.cold_snapshot();
            let candidates: Vec<(u64, bool)> = if identities.is_empty() {
                Vec::new()
            } else {
                snapshot
                    .seg_ids
                    .iter()
                    .copied()
                    .filter_map(|seg_id| {
                        let cs = snapshot.segs.get(&seg_id)?;
                        let wanted = wanted_of(cs, &identities);
                        // A file of an earlier format is rewritten even when it records every entry
                        let has_side = cs.side.is_some();
                        let served = cs
                            .side
                            .as_ref()
                            .is_some_and(|side| serves_all(side, &wanted));
                        (!wanted.is_empty() && !served).then_some((seg_id, has_side))
                    })
                    .collect()
            };
            work.extend(
                candidates
                    .into_iter()
                    .map(|(id, has_side)| (index, id, has_side)),
            );
            identities_of.push((identities, definition));
        }
        let mut deferred = self.backfill_deferred.lock();
        let candidates: KeySet<(&str, u64)> = work
            .iter()
            .map(|&(index, id, _)| (tables[index].0.as_str(), id))
            .collect();
        deferred.retain(|(table, segment)| candidates.contains(&(table.as_str(), *segment)));
        // A volume's place in the queue, one past it; 0 for one not queued
        let waiting: KeyMap<(&str, u64), usize> = deferred
            .iter()
            .enumerate()
            .map(|(at, (table, segment))| ((table.as_str(), *segment), at + 1))
            .collect();
        work.sort_by_cached_key(|&(index, id, has_side)| {
            let at = waiting.get(&(tables[index].0.as_str(), id));
            (at.copied().unwrap_or(0), has_side, index, id)
        });
        drop(waiting);
        drop(deferred);
        let pending = work.len();
        for (index, seg_id, _) in work {
            if report.examined >= limit || self.closing.load(Ordering::Acquire) {
                break;
            }
            let (name, store, mgr) = &tables[index];
            let (identities, definition) = &identities_of[index];
            // Only into an idle ledger, and only into half of it: the seal
            // keeps the other half. A busy ledger ends the pass; the
            // volumes wait for the next one
            let ledger = INDEX_BUILDS.stats();
            if ledger.charged_bytes != 0 {
                break;
            }
            report.examined += 1;
            // Waits behind the rest until it is built and leaves the candidates
            let mut deferred = self.backfill_deferred.lock();
            deferred.retain(|(table, segment)| !(*segment == seg_id && table == name));
            deferred.push((name.clone(), seg_id));
            drop(deferred);
            let snapshot = mgr.cold_snapshot();
            let Some(cs) = snapshot.segs.get(&seg_id) else {
                report.discarded += 1;
                continue;
            };
            let wanted = wanted_of(cs, identities);
            let volume = match mgr.ensure_volume(seg_id) {
                Ok(Some(volume)) => volume,
                Ok(None) => {
                    report.discarded += 1;
                    continue;
                }
                Err(error) => {
                    eprintln!(
                        "Warning: backfill of volume {seg_id} of {} could not load it: {error}",
                        store.table_name()
                    );
                    report.failed += 1;
                    continue;
                }
            };
            let Some(file) = mgr.file_of(seg_id) else {
                report.discarded += 1;
                continue;
            };
            let path = file.path();
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::mvcc::backfill_volume_loaded();
            let cap = (ledger.budget_bytes / 2) as usize;
            // The captured side file is held through the build: the entries
            // it already holds are copied from it
            let earlier = cs.side.as_deref();
            let mut staged =
                match stage_side_for(&volume, &path, seg_id, &wanted, Some(cap), earlier) {
                    Ok(SideBuild::Built(staged)) => staged,
                    Ok(SideBuild::Refused) => {
                        report.refused += 1;
                        continue;
                    }
                    Ok(SideBuild::Failed) => {
                        report.failed += 1;
                        continue;
                    }
                    Err(error) => {
                        eprintln!(
                            "Warning: backfill of volume {seg_id} of {} could not read it: {error}",
                            store.table_name()
                        );
                        report.failed += 1;
                        continue;
                    }
                };
            drop(volume);
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::mvcc::side_backfilled();
            // Published under the DDL guard: the staged file followed to
            // where the volume's directory is now, a rename included; the
            // identities compared again through the segment's mapping as it
            // is now; the segment must still be registered; the file takes
            // the name of its generation beside the volume, and the file
            // attached before goes once its last holder lets go. Else the
            // staged file goes with its directory
            let _ddl = self.ddl_guard();
            // The volume's file owner knows where a rename moved it, whether
            // or not the segment is still registered, so a discard finds
            // the build directory too
            staged.relocate(&file.path());
            // Built for a definition a column change has since replaced
            if mgr.definition_epoch() != *definition {
                report.discarded += 1;
                #[cfg(feature = "test-failpoints")]
                crate::storage::failpoints::volume::stale_publication_discarded();
                continue;
            }
            let now = mgr.cold_snapshot();
            let current_path = now
                .segs
                .get(&seg_id)
                .and_then(|cs| cs.file.as_ref())
                .map(|f| f.path());
            if self.closing.load(Ordering::Acquire) {
                report.discarded += 1;
                break;
            }
            let Some(cs) = now.segs.get(&seg_id) else {
                report.discarded += 1;
                continue;
            };
            let Some(current_path) = current_path else {
                report.discarded += 1;
                continue;
            };
            let current = store.side_index_defs();
            let still_wanted = wanted_of(cs, &current);
            let covers = match staged.open() {
                Ok(built) => advances(&built, cs.side.as_deref(), &still_wanted),
                Err(_) => false,
            };
            if !covers {
                report.discarded += 1;
                continue;
            }
            let destination = side_path_for(&current_path, staged.generation());
            let side = match staged.publish(&destination, seg_id) {
                Ok(side) => side,
                Err(error) => {
                    eprintln!(
                        "Warning: backfill of volume {seg_id} of {} could not publish: {error}",
                        store.table_name()
                    );
                    report.failed += 1;
                    continue;
                }
            };
            match mgr.attach_side(seg_id, side) {
                Some(before) => {
                    report.built += 1;
                    let mut deferred = self.backfill_deferred.lock();
                    deferred.retain(|(table, segment)| !(*segment == seg_id && table == name));
                    drop(deferred);
                    if let Some(before) = before {
                        before.handle().retire();
                    }
                }
                None => {
                    // The segment left meanwhile, and its volume's handle
                    // takes the side file with it
                    report.discarded += 1;
                }
            }
        }
        report.left = pending - report.examined;
        Ok(report)
    }

    /// One volume of backfill on its own thread, when no pass is running
    /// and the engine is not closing
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn spawn_backfill(self: &Arc<Self>) {
        if self.backfill_running.load(Ordering::Acquire) || self.closing.load(Ordering::Acquire) {
            return;
        }
        let engine = Arc::clone(self);
        std::thread::spawn(move || {
            if let Err(e) = engine.backfill_side_files(1) {
                eprintln!("Warning: side index backfill failed: {}", e);
            }
        });
    }

    /// The identity the catalog issued to `index` on `table`, None when
    /// the table or the index is unknown or the index has none yet
    pub fn index_identity(&self, table: &str, index: &str) -> Option<u64> {
        self.get_version_store(&table.to_lowercase())
            .ok()
            .and_then(|store| store.index_identity(index))
    }
}
