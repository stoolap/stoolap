// Copyright 2026 Stoolap Contributors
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

//! A bulk load written straight into volume files and published by one
//! commit of its own: its rows pass through neither the hot store nor the
//! log, whose record names the files

use super::{MVCCEngine, VersionStore};
use crate::common::{CompactArc, KeySet};
use crate::core::{Error, IndexType, Result, Row, Schema};
use crate::storage::volume::io::{next_volume_id, read_volume_from_disk, VOLUME_EXT};
use crate::storage::volume::manifest::{SealedEntry, SegmentManager, SegmentMeta};
use crate::storage::volume::output::VolumeFileWriter;
use crate::storage::volume::secondary::{build_side_for, retire_side_of, SideFiles};
use crate::storage::volume::side_index::schema_entries;
use crate::storage::volume::writer::{FrozenVolume, VolumeFile};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;

/// Rows per row group, the unit a volume splits at
const ROW_GROUP: usize = 65_536;

/// The rows of one table on their way into volume files, each id above
/// every id before it and every id the table held when the load began
pub struct VolumeLoad {
    table: String,
    store: Arc<VersionStore>,
    mgr: Arc<SegmentManager>,
    schema: CompactArc<Schema>,
    schema_version: u64,
    generation: u64,
    definition: u64,
    destructions: u64,
    dir: PathBuf,
    compress: bool,
    volume_rows: usize,
    writer: Option<(VolumeFileWriter, u64)>,
    rows_in_writer: usize,
    written: Vec<(Arc<FrozenVolume>, PathBuf, u64)>,
    last_id: i64,
    published: bool,
}

impl VolumeLoad {
    /// Whether row id `row_id` may come next
    #[inline]
    pub(crate) fn accepts(&self, row_id: i64) -> bool {
        row_id > self.last_id
    }

    /// Writes the row `row_id`, which `accepts` took
    pub(crate) fn push(&mut self, row_id: i64, row: &Row) -> Result<()> {
        debug_assert!(self.accepts(row_id), "a load's ids rise");
        if self.writer.is_none() {
            let volume_id = next_volume_id();
            let writer = VolumeFileWriter::new(
                &self.dir,
                &self.table,
                volume_id,
                &self.schema,
                self.volume_rows,
                self.compress,
            )?;
            self.writer = Some((writer, volume_id));
        }
        if let Some((writer, _)) = self.writer.as_mut() {
            writer.add_row(row_id, row)?;
        }
        self.last_id = row_id;
        self.rows_in_writer += 1;
        if self.rows_in_writer == self.volume_rows {
            self.finish_volume()?;
        }
        Ok(())
    }

    /// Hands every row written to `insert` in id order, the order they
    /// came in; the files go with the load
    pub(crate) fn drain(mut self, insert: &mut dyn FnMut(Row) -> Result<()>) -> Result<()> {
        self.finish_volume()?;
        for (volume, _, _) in &self.written {
            for at in 0..volume.meta.row_count {
                insert(volume.get_row(at)?)?;
            }
        }
        Ok(())
    }

    /// Closes the volume being written, its file synced
    fn finish_volume(&mut self) -> Result<()> {
        if let Some((writer, volume_id)) = self.writer.take() {
            let (volume, path) = writer.finish()?;
            self.written.push((Arc::new(volume), path, volume_id));
        }
        self.rows_in_writer = 0;
        Ok(())
    }
}

impl Drop for VolumeLoad {
    fn drop(&mut self) {
        if self.published {
            return;
        }
        // An unfinished writer removes its own file
        self.writer = None;
        for (volume, path, _) in self.written.drain(..) {
            drop(volume);
            let _ = std::fs::remove_file(&path);
            retire_side_of(&path);
        }
    }
}

/// Whether `table` may take a load into volumes: none of its constraints
/// or indexes is checked or kept by the hot store alone
fn takes_volume_load(schema: &Schema, store: &VersionStore) -> bool {
    schema.cluster_key.is_empty()
        && schema.foreign_keys.is_empty()
        && schema.pk_column_index().is_some()
        && !store.is_cold_unavailable()
        && store.get_unique_non_pk_index_columns().is_empty()
        && !(store.get_all_indexes().iter()).any(|index| index.index_type() == IndexType::Hnsw)
}

/// The file of volume `segment_id`: in `table`'s directory, else in any
/// table's, a volume id being unique across tables. Only a file that is not
/// there is missing; any other error stops the open before files go
fn find_volume_file(vol_dir: &Path, table: &str, segment_id: u64) -> Result<Option<PathBuf>> {
    let name = format!("vol_{:016x}.{}", segment_id, VOLUME_EXT);
    let present = |path: &Path| match std::fs::metadata(path) {
        Ok(_) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(Error::internal(format!(
            "cannot look for {:?}: {}",
            path, e
        ))),
    };
    let own = vol_dir.join(table).join(&name);
    if present(&own)? {
        return Ok(Some(own));
    }
    let listing = |e: std::io::Error| Error::internal(format!("cannot list {:?}: {}", vol_dir, e));
    let dirs = match std::fs::read_dir(vol_dir) {
        Ok(dirs) => dirs,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(listing(e)),
    };
    for dir in dirs {
        let dir = dir.map_err(listing)?;
        if !dir.file_type().map_err(listing)?.is_dir() {
            continue;
        }
        let path = dir.path().join(&name);
        if present(&path)? {
            return Ok(Some(path));
        }
    }
    Ok(None)
}

/// Whether a segment `mgr` lists holds ids in `lo..=hi` by its bounds
fn bounds_meet(mgr: &SegmentManager, lo: i64, hi: i64) -> bool {
    (mgr.manifest().segments.iter()).any(|s| s.min_row_id <= hi && s.max_row_id >= lo)
}

impl MVCCEngine {
    /// A load of `table` into volumes, or None when the table takes its
    /// rows through the hot store: an in-memory database, a clustered
    /// table, a table with foreign keys, a unique secondary or HNSW index,
    /// a table whose volumes did not load, or a column change in progress
    /// `checked` is the schema the caller checked the rows by: a table
    /// dropped and created again under the name since takes no load
    pub(crate) fn begin_volume_load(
        &self,
        table: &str,
        checked: &CompactArc<Schema>,
    ) -> Result<Option<VolumeLoad>> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::volume_load_beginning();
        let pm = match self.persistence.as_ref() {
            Some(pm) if pm.is_enabled() => pm,
            _ => return Ok(None),
        };
        let table = table.to_lowercase();
        let store = self.get_version_store(&table)?;
        // The handle's schema is its store's, so the same schema is the same
        // table at the same definition
        let schema_version = self.ddl.schema_epoch.load(Ordering::Acquire);
        let schema = store.schema();
        if !CompactArc::ptr_eq(&schema, checked) || !takes_volume_load(&schema, &store) {
            return Ok(None);
        }
        let mgr = self.get_or_create_segment_manager(&table);
        let generation = mgr.schema_generation();
        if generation & 1 != 0 {
            return Ok(None);
        }
        let definition = mgr.definition_epoch();
        let destructions = mgr.destructions_begun();
        let mut floor = store.get_auto_increment_counter();
        floor = floor.max(store.largest_chain_id().unwrap_or(i64::MIN));
        for segment in &mgr.manifest().segments {
            floor = floor.max(segment.max_row_id);
        }
        if let Some(&id) = mgr.tombstone_set_arc().keys().max() {
            floor = floor.max(id);
        }
        let (target, compress) = {
            let config = self.config.read();
            (
                config.persistence.target_volume_rows,
                config.persistence.volume_compression,
            )
        };
        let volume_rows = match target {
            0 => 16 * ROW_GROUP,
            rows => (rows / ROW_GROUP).max(1) * ROW_GROUP,
        };
        Ok(Some(VolumeLoad {
            table,
            store,
            mgr,
            schema,
            schema_version,
            generation,
            definition,
            destructions,
            dir: pm.path().join("volumes"),
            compress,
            volume_rows,
            writer: None,
            rows_in_writer: 0,
            written: Vec::new(),
            last_id: floor,
            published: false,
        }))
    }

    /// Readies `load`'s table for its first volume, before any is written:
    /// its manifest on disk in V9, so a crash leaves a load's uncommitted
    /// files to the removal after the replay, and a build that cannot
    /// replay an attach refuses the database before it removes any file.
    /// Under the guard every record that changes the segments takes, they
    /// reflect every record so far
    pub(crate) fn ready_volume_load(&self, load: &VolumeLoad) -> Result<()> {
        let pm = match self.persistence.as_ref() {
            Some(pm) if pm.is_enabled() => pm,
            _ => return Err(Error::internal("a volume load needs a file database")),
        };
        let manifest = load.dir.join(&load.table).join("manifest.bin");
        let written = || crate::storage::volume::manifest::TableManifest::written_in_v9(&manifest);
        if !written() {
            let _ddl = self.ddl_guard();
            let previous = load.mgr.segments_lsn();
            load.mgr.raise_segments_lsn(pm.current_lsn());
            let persisted = load.mgr.persist_manifest_only();
            // Not written, the position goes back: a later checkpoint would
            // write it, and V9, for a table that took no volume
            if persisted.is_err() || !written() {
                load.mgr.restore_segments_lsn(previous);
            }
            persisted?;
        }
        // What decides is the file: a write that failed or was skipped
        // leaves the next load to write it
        match written() {
            true => Ok(()),
            false => Err(Error::internal(format!(
                "the manifest of table '{}' is not written in V9",
                load.table
            ))),
        }
    }

    /// Publishes `load` by one commit of its own, unless `deadline` refuses
    /// it first; hands it back, nothing published, when the table changed
    /// since the load began or a row came into its id range
    pub(crate) fn publish_volume_load(
        &self,
        mut load: VolumeLoad,
        deadline: &dyn Fn() -> Result<()>,
    ) -> Result<Option<VolumeLoad>> {
        load.finish_volume()?;
        if load.written.is_empty() || self.publish_written(&load, deadline)? {
            load.published = true;
            return Ok(None);
        }
        Ok(Some(load))
    }

    /// The commit of `publish_volume_load`: false when it refused
    fn publish_written(
        &self,
        load: &VolumeLoad,
        deadline: &dyn Fn() -> Result<()>,
    ) -> Result<bool> {
        let pm = match self.persistence.as_ref() {
            Some(pm) if pm.is_enabled() => pm,
            _ => return Ok(false),
        };
        let (store, mgr) = (Arc::clone(&load.store), Arc::clone(&load.mgr));
        // Each volume's side file, built before any fence as a seal builds it
        let identities = {
            let _ddl = self.ddl_guard();
            schema_entries(&store.side_index_defs())
        };
        let mut entries: Vec<SealedEntry> = Vec::with_capacity(load.written.len());
        let (mut lo, mut hi) = (i64::MAX, i64::MIN);
        for (volume, path, volume_id) in &load.written {
            let side = build_side_for(volume, path, *volume_id, &identities)?;
            let file = volume
                .file_owner()
                .unwrap_or_else(|| VolumeFile::shared(path));
            file.remember(volume);
            let (min_row_id, max_row_id) = volume.id_bounds().unwrap_or((0, 0));
            lo = lo.min(min_row_id);
            hi = hi.max(max_row_id);
            let meta = SegmentMeta {
                segment_id: *volume_id,
                file_path: PathBuf::new(),
                row_count: volume.meta.row_count,
                min_row_id,
                max_row_id,
                creation_lsn: 0,
                seal_seq: 0,
                schema_version: load.schema_version,
            };
            entries.push((*volume_id, Arc::clone(volume), meta, Some(file), side, None));
        }
        let volumes: Vec<Arc<FrozenVolume>> = (load.written.iter())
            .map(|(volume, _, _)| Arc::clone(volume))
            .collect();

        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::volume_load_publishing();
        // The last point the statement may still stop at
        deadline()?;
        let (txn_id, _) = self.registry.begin_transaction();
        let ddl = self.ddl_guard();
        // Held as a commit holds it: a checkpoint cuts the log before the
        // attach records or after the volumes are listed
        let commit_fence = self.seal_fence.read();
        let commit_seq = self.registry.start_commit(txn_id);
        let publish = store.begin_publish(commit_seq);
        let refuse = |error: Option<Error>| {
            self.registry.abort_transaction(txn_id);
            error.map_or(Ok(false), Err)
        };
        for (_, _, volume_id) in &load.written {
            let recorded =
                pm.record_volume_attach(txn_id, &load.table, *volume_id, load.schema_version);
            if let Err(error) = recorded {
                return refuse(Some(error));
            }
        }
        // The table and schema the load began on, still taking it, under
        // the DDL guard every table, column, constraint and index change takes
        let same_table = (self.version_stores.read().get(&load.table))
            .is_some_and(|current| Arc::ptr_eq(current, &store))
            && (self.segment_managers.read().get(&load.table))
                .is_some_and(|current| Arc::ptr_eq(current, &mgr))
            && CompactArc::ptr_eq(&store.schema(), &load.schema);
        if !same_table
            || !takes_volume_load(&load.schema, &store)
            || mgr.definition_epoch() != load.definition
            || mgr.check_schema_generation(load.generation).is_err()
        {
            return refuse(None);
        }
        let mut prepared = mgr.prepare_registration(&volumes);
        let mut rounds = 0;
        loop {
            let fence = mgr.acquire_seal_write();
            // A TRUNCATE since may have removed the files
            if mgr.destructions_begun() != load.destructions
                || store.has_chain_in(lo, hi)
                || bounds_meet(&mgr, lo, hi)
            {
                drop(fence);
                return refuse(None);
            }
            for entry in entries.iter_mut() {
                entry.2.seal_seq = commit_seq as u64;
            }
            let schemas = self.schemas.read();
            let schema = schemas.get(&load.table).map(|s| &**s);
            match mgr.register_sealed(
                std::mem::take(&mut entries),
                prepared,
                schema,
                Some(commit_seq),
            ) {
                Ok(Ok(published)) => {
                    drop((schemas, fence));
                    drop(published);
                    break;
                }
                Ok(Err((back, stale))) => {
                    entries = back;
                    drop((schemas, fence));
                    drop(stale);
                    rounds += 1;
                    if rounds == 3 {
                        return refuse(None);
                    }
                    prepared = mgr.prepare_registration(&volumes);
                }
                Err(error) => {
                    drop((schemas, fence));
                    return refuse(Some(error));
                }
            }
        }
        // The DDL guard stays to the manifest: a checkpoint writes no
        // manifest listing the volumes before their marker, and no rename
        // moves their files before the manifest lists them
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::commit_marker_next();
        if let Err(error) = pm.record_commit(txn_id) {
            let ids: Vec<u64> = (load.written.iter()).map(|(_, _, id)| *id).collect();
            mgr.remove_segments(&ids);
            return refuse(Some(error));
        }
        // A point before the commit cannot tell the volumes' rows apart
        // once the commit completes, so it is refused from then on; raised
        // only now, a failed commit leaves the history as it was
        store.raise_history_mark(commit_seq);
        // The segments reflect every record through the marker: no record
        // of this table's segments can come between them under the guard
        mgr.raise_segments_lsn(pm.current_lsn());
        // Committed either way: a manifest not written leaves the attach
        // records to the replay
        if let Err(error) = mgr.persist_manifest_only() {
            eprintln!(
                "Warning: Failed to persist manifest for {} after a load: {}",
                load.table, error
            );
        }
        drop(ddl);
        self.registry.complete_commit(txn_id);
        drop((publish, commit_fence));
        Ok(true)
    }

    /// Attaches the volume `segment_id` of `table`, written under schema
    /// version `schema_version`, that an attach record at `lsn` names,
    /// unless the manifest reflects the record, the volumes loaded already
    /// hold its rows, or a later DROP removed its file. A later RENAME
    /// moved the file to its new name's directory, where it is found by id
    pub(super) fn attach_recovered_volume(
        &self,
        table: &str,
        segment_id: u64,
        schema_version: u64,
        lsn: u64,
    ) -> Result<()> {
        let pm = match self.persistence.as_ref() {
            Some(pm) if pm.is_enabled() => pm,
            _ => return Ok(()),
        };
        self.get_version_store(table)?;
        let reflected =
            (self.segment_managers.read().get(table)).is_some_and(|mgr| lsn <= mgr.segments_lsn());
        if reflected
            || (self.segment_managers.read().values()).any(|mgr| mgr.has_segment(segment_id))
        {
            return Ok(());
        }
        let Some(path) = find_volume_file(&pm.path().join("volumes"), table, segment_id)? else {
            return Ok(());
        };
        let dir = path.parent().map(Path::to_path_buf).unwrap_or_default();
        let mgr = self.get_or_create_segment_manager(table);
        let volume = Arc::new(read_volume_from_disk(&path)?);
        let Some((min_row_id, max_row_id)) = volume.id_bounds() else {
            return Ok(());
        };
        // The load's ids were above every id of the table: a volume listed
        // over them came after it, from a manifest that holds its rows
        if bounds_meet(&mgr, min_row_id, max_row_id) {
            return Ok(());
        }
        let side = SideFiles::in_dir(&dir).open_for(&path, segment_id);
        let file = volume
            .file_owner()
            .unwrap_or_else(|| VolumeFile::shared(&path));
        file.remember(&volume);
        let meta = SegmentMeta {
            segment_id,
            file_path: PathBuf::new(),
            row_count: volume.meta.row_count,
            min_row_id,
            max_row_id,
            creation_lsn: 0,
            seal_seq: lsn,
            schema_version,
        };
        let prepared = mgr.prepare_registration(std::slice::from_ref(&volume));
        let entry = (segment_id, volume, meta, Some(file), side, None);
        let fence = mgr.acquire_seal_write();
        let schemas = self.schemas.read();
        match mgr.register_sealed(
            vec![entry],
            prepared,
            schemas.get(table).map(|s| &**s),
            None,
        )? {
            Ok(_) => {
                drop((schemas, fence));
                // The next manifest written carries the record as reflected
                mgr.raise_segments_lsn(lsn);
                Ok(())
            }
            Err(_) => Err(Error::internal(format!(
                "the volumes of table '{}' changed while recovery attached volume {}",
                table, segment_id
            ))),
        }
    }

    /// Removes each volume file no manifest listed and no replayed attach
    /// took: a seal or compaction output, or a load, that never committed
    pub(super) fn remove_unattached_volumes(&self, unlisted: Vec<(u64, PathBuf)>) {
        if unlisted.is_empty() {
            return;
        }
        let attached: KeySet<u64> = (self.segment_managers.read().values())
            .flat_map(|mgr| {
                (mgr.manifest().segments.iter())
                    .map(|segment| segment.segment_id)
                    .collect::<Vec<_>>()
            })
            .collect();
        for (segment_id, path) in unlisted {
            if !attached.contains(&segment_id) {
                let _ = std::fs::remove_file(&path);
                retire_side_of(&path);
            }
        }
    }
}
