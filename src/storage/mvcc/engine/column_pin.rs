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

//! A table whose manifest holds a rename with no version has each volume
//! written again under the names it is read by, and its history cleared:
//! what it reads stays, and every later change is walked in order

use super::retype::{rewrite_volume, Rewrite, Shared};
use super::VersionStore;
use crate::core::{Error, Result, Schema};
use crate::storage::volume::io::{read_volume_from_disk, verify_volume_file, VolumeCheck};
use crate::storage::volume::manifest::SegmentManager;
use crate::storage::volume::side_index::SideTarget;
use crate::storage::volume::transfer::{Transfer, TypedSink, TRANSFER_BATCH_ROWS};
use crate::storage::volume::writer::{self, ColSource, ColumnMapping, FrozenVolume, TypedCells};
use std::sync::atomic::Ordering;
use std::sync::Arc;

/// Why a table's column names were not pinned
pub(super) enum PinFailure {
    /// Every source read whole through its mapping and an output could not
    /// be written; nothing was published, and the table is as it was
    OutputNotWritten(Error),
    /// A source does not read, or what the manifest lists is not known:
    /// every file is kept
    Unsettled(Error),
}

impl PinFailure {
    /// What the table's restriction says of it
    pub(super) fn reason(&self) -> String {
        let renames = "its column renames were recorded by an older version without their order";
        match self {
            PinFailure::OutputNotWritten(error) => format!(
                "{renames}, and its volumes could not be written again ({error}); the next \
                 open tries again"
            ),
            PinFailure::Unsettled(error) => format!(
                "{renames}, and writing its volumes again was not settled ({error}); no file \
                 was removed, and the next open reads the manifest that is there"
            ),
        }
    }
}

/// Pins `table` when its manifest holds a rename with no version; whether
/// it did. Called at open with the log replayed, before any statement
pub(super) fn pin_column_names(
    shared: &Shared<'_>,
    table: &str,
) -> std::result::Result<bool, PinFailure> {
    let store = shared.version_stores.read().get(table).cloned();
    let mgr = shared.segment_managers.read().get(table).cloned();
    let (Some(store), Some(mgr)) = (store, mgr) else {
        return Ok(false);
    };
    if !mgr.has_unversioned_renames() {
        return Ok(false);
    }
    let schema = store.schema();
    let outputs = prepare(shared, &store, &mgr, &schema)?;

    // From here the manager holds the outputs and the manifest may or may
    // not: a failure leaves the table unsettled, with both sets of files
    mgr.clear_column_history();
    let replaced: Vec<u64> = outputs.iter().map(|output| output.source).collect();
    let mut published = Vec::with_capacity(outputs.len());
    let mut sides = Vec::with_capacity(outputs.len());
    let mut retired = Vec::with_capacity(outputs.len());
    for output in outputs {
        published.push((output.id, output.volume, output.meta));
        sides.push(output.side);
        retired.push((output.source, output.source_volume, output.path));
    }
    if !published.is_empty() {
        mgr.replace_segments_atomic_multi(published, &replaced, Some(&schema), sides)
            .map_err(PinFailure::Unsettled)?;
    }
    mgr.invalidate_mappings(&schema)
        .map_err(PinFailure::Unsettled)?;
    #[cfg(feature = "test-failpoints")]
    crate::storage::failpoints::mvcc::pin_manifest_next();
    #[cfg(feature = "test-failpoints")]
    if crate::storage::failpoints::mvcc::pin_manifest_fails() {
        let failed = Error::internal("failpoint: manifest write failed");
        return Err(PinFailure::Unsettled(failed));
    }
    mgr.persist_manifest_only(shared.persistence.as_ref())
        .map_err(PinFailure::Unsettled)?;
    #[cfg(feature = "test-failpoints")]
    crate::storage::failpoints::mvcc::pin_manifest_written();
    for (source, volume, output) in retired {
        Rewrite::retire_source(source, &volume, &output);
    }
    Ok(true)
}

/// A volume that verified and read whole, with what a rewrite of it reads
struct Source {
    seg_id: u64,
    volume: Arc<FrozenVolume>,
    held: Held,
    mapping: ColumnMapping,
}

/// Every volume of `mgr` written again aside in the manifest's order, none
/// registered; no output is written until every source has read whole
fn prepare(
    shared: &Shared<'_>,
    store: &VersionStore,
    mgr: &SegmentManager,
    schema: &Schema,
) -> std::result::Result<Vec<Rewrite>, PinFailure> {
    let (Some(pm), Some(dir)) = (shared.persistence.as_ref(), mgr.table_dir()) else {
        return Ok(Vec::new());
    };
    let (dropped, renames, metas, identities) = {
        let manifest = mgr.manifest();
        (
            manifest.dropped_columns.clone(),
            manifest.column_renames.clone(),
            manifest.segments.clone(),
            manifest.identities.clone(),
        )
    };
    let version = shared.ddl.schema_epoch.load(Ordering::Acquire);
    let unique: Vec<Vec<usize>> = (store.get_unique_non_pk_index_columns().into_iter())
        .map(|(columns, _)| columns)
        .collect();
    let indexes = store.side_index_defs();
    let snapshot = mgr.cold_snapshot();
    let readable = |seg_id: u64| -> Result<Source> {
        let unread = || Error::internal(format!("volume segment {seg_id} is not loaded"));
        let segment = snapshot.segs.get(&seg_id).ok_or_else(unread)?;
        let volume = mgr.ensure_volume(seg_id)?.ok_or_else(unread)?;
        check_source(&volume, identities.get(&seg_id))?;
        // The mapping every read of the volume goes through
        let mapping = writer::compute_column_mapping_with_drops(
            schema,
            &volume,
            &dropped,
            segment.schema_version,
            &renames,
        )?;
        let (held, mapping) = held_columns(schema, mapping);
        reads_whole(&held.schema, &mapping, seg_id, &volume, |i| {
            segment.is_dead(i)
        })?;
        Ok(Source {
            seg_id,
            volume,
            held,
            mapping,
        })
    };
    let sources = (metas.iter())
        .map(|meta| readable(meta.segment_id))
        .collect::<Result<Vec<Source>>>()
        .map_err(PinFailure::Unsettled)?;

    #[cfg(feature = "test-failpoints")]
    crate::storage::failpoints::mvcc::pin_sources_read();
    // Every source read whole: what fails from here on is an output's,
    // unless the source's file no longer checks on disk
    let mut outputs: Vec<Rewrite> = Vec::with_capacity(sources.len());
    for source in sources {
        let written = (|| {
            let Source {
                seg_id,
                volume,
                held,
                mapping,
            } = source;
            let unique: Vec<Vec<usize>> = (unique.iter())
                .filter_map(|set| set.iter().map(|&c| held.position_of(c)).collect())
                .collect();
            let sides: Vec<SideTarget> = (indexes.iter())
                .filter_map(|def| {
                    let components = (def.components.iter())
                        .map(|c| Some((held.position_of(c.column as usize)?, c.domain)))
                        .collect::<Option<_>>()?;
                    Some(SideTarget {
                        identity: def.identity,
                        kind: def.kind,
                        components,
                    })
                })
                .collect();
            let segment = snapshot.segs.get(&seg_id);
            #[cfg(feature = "test-failpoints")]
            let write_fails = crate::storage::failpoints::mvcc::pin_write_fails();
            #[cfg(not(feature = "test-failpoints"))]
            let write_fails = false;
            let written = match write_fails {
                true => Err(Error::internal("failpoint: volume write failed")),
                false => rewrite_volume(
                    &dir,
                    &held.schema,
                    mapping,
                    (seg_id, &volume),
                    |i| segment.is_some_and(|segment| segment.is_dead(i)),
                    version,
                    metas.iter().find(|meta| meta.segment_id == seg_id),
                    &unique,
                    &sides,
                    pm.volume_compression(),
                ),
            };
            let failed = |error| match check_source(&volume, identities.get(&seg_id)) {
                Ok(()) => PinFailure::OutputNotWritten(error),
                Err(_) => PinFailure::Unsettled(error),
            };
            let output = written.map_err(failed)?;
            // The file as the next open reads it, before it takes a source's place
            if let Err(error) = read_volume_from_disk(&output.path) {
                output.discard();
                return Err(failed(error));
            }
            // Read with no history, the output gives each column what it holds
            let read = writer::compute_column_mapping_with_drops(
                schema,
                &output.volume,
                &[],
                version,
                &[],
            );
            match read {
                Ok(_) if output.nulled.is_empty() => Ok(output),
                Ok(_) => {
                    output.discard();
                    Err(PinFailure::Unsettled(Error::internal(format!(
                        "volume segment {seg_id} holds a time no volume stores"
                    ))))
                }
                Err(error) => {
                    output.discard();
                    Err(PinFailure::Unsettled(error))
                }
            }
        })();
        match written {
            Ok(output) => outputs.push(output),
            Err(failure) => {
                outputs.into_iter().for_each(Rewrite::discard);
                return Err(failure);
            }
        }
    }
    Ok(outputs)
}

/// An error unless every byte of `source`'s file matches what it recorded
fn check_source(source: &FrozenVolume, recorded: Option<&writer::FileIdentity>) -> Result<()> {
    let Some(file) = source.file_owner() else {
        return Ok(());
    };
    match verify_volume_file(&file, recorded) {
        VolumeCheck::Verified { .. } => Ok(()),
        VolumeCheck::Damaged(why) | VolumeCheck::Unreadable(why) | VolumeCheck::Failed(why) => {
            Err(Error::internal(format!("a volume does not read: {why}")))
        }
    }
}

/// Takes a transfer's rows and keeps none
struct Unkept;

impl TypedSink for Unkept {
    fn intern_text(&mut self, _col_idx: usize, _text: &str) -> Result<u32> {
        Ok(0)
    }

    fn append_typed(&mut self, _row_ids: &[i64], _columns: &[TypedCells<'_>]) -> Result<()> {
        Ok(())
    }
}

/// An error unless every row a rewrite of `source` would move reads through
/// `mapping`: the transfer the rewrite runs, with nowhere to write
fn reads_whole(
    schema: &Schema,
    mapping: &ColumnMapping,
    seg_id: u64,
    source: &Arc<FrozenVolume>,
    is_dead: impl Fn(usize) -> bool,
) -> Result<()> {
    let refs: Vec<(i64, usize, usize)> = (source.row_ids()?.iter().enumerate())
        .filter(|(i, _)| !is_dead(*i))
        .map(|(i, row_id)| (row_id, 0, i))
        .collect();
    let inputs = [(seg_id, Arc::clone(source))];
    let mut transfer = Transfer::new(schema, &inputs, std::slice::from_ref(mapping), &refs)?;
    transfer.begin_output();
    for batch in refs.chunks(TRANSFER_BATCH_ROWS) {
        transfer.append(batch, &mut Unkept)?;
    }
    Ok(())
}

/// The columns of a schema that a volume holds, as a schema of their own
struct Held {
    schema: Schema,
    /// By position in `schema`: the column's position in the table's schema
    positions: Vec<usize>,
}

impl Held {
    /// Where the table's column `column` lies in the held schema
    fn position_of(&self, column: usize) -> Option<usize> {
        self.positions.iter().position(|&held| held == column)
    }
}

/// The columns `mapping` reads from the volume, with the mapping that reads
/// them alone. A column the volume holds nothing of is left out of the
/// output, where it reads the schema's DEFAULT as it does now
fn held_columns(schema: &Schema, mapping: ColumnMapping) -> (Held, ColumnMapping) {
    let mut columns = Vec::with_capacity(schema.columns.len());
    let mut positions = Vec::with_capacity(schema.columns.len());
    let mut sources = Vec::with_capacity(schema.columns.len());
    for (position, source) in mapping.sources.into_iter().enumerate() {
        if let ColSource::Volume(_) = source {
            let mut column = schema.columns[position].clone();
            column.id = columns.len();
            columns.push(column);
            positions.push(position);
            sources.push(source);
        }
    }
    let names = columns.iter().map(|c| c.name.as_str().into()).collect();
    let held = Held {
        schema: Schema::new(schema.table_name.clone(), columns),
        positions,
    };
    let mapping = ColumnMapping {
        sources,
        names,
        is_identity: false,
    };
    (held, mapping)
}
