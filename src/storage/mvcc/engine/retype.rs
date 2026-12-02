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

//! A change of a column's type or nullability: with the table closed, every
//! layer takes the new definition, or the change is refused with nothing
//! changed

use super::{
    begin_column_change, close_and_settle, populate_hnsw_from_volumes, refresh_schema,
    to_lowercase_cow, DdlShared, PersistenceManager, TransactionRegistry, VersionStore,
    WALOperationType, ALTER_MODIFY_COLUMN,
};
use crate::common::{CompactArc, SmartString};
use crate::common::{KeyMap, KeySet};
use crate::core::{DataType, Error, Result, Row, Schema, Value};
use crate::storage::mvcc::version_store::HotCast;
use crate::storage::traits::Index;
use crate::storage::volume::manifest::{ColdSnapshot, SegmentManager, SegmentMeta};
use crate::storage::volume::secondary::IndexFile;
use crate::storage::volume::side_index::{kind_for, Component, Domain, SideTarget};
use crate::storage::volume::writer::{self, ColumnMapping, FrozenVolume};
use parking_lot::RwLock;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::Arc;

/// Whether a row passes a CHECK
pub type RowJudge<'a> = &'a dyn Fn(&Row) -> Result<()>;

/// The definition a column takes
pub struct ColumnTypeChange<'a> {
    pub table: &'a str,
    pub column: &'a str,
    pub data_type: DataType,
    pub nullable: bool,
    pub vector_dimensions: u16,
    /// The DEFAULT the column takes, None keeping its own
    pub default: Option<&'a str>,
    /// The CHECK the column takes, None keeping its own and an empty text
    /// leaving it with none
    pub check: Option<&'a str>,
    /// Judges a live row, in the new definition, by the CHECK taken; the
    /// log's replay judges none
    pub judge: Option<RowJudge<'a>>,
}

/// What a change reads and writes of the engine, shared by the engine and
/// a transaction's engine operations
pub(super) struct Shared<'a> {
    pub version_stores: &'a RwLock<KeyMap<String, Arc<VersionStore>>>,
    pub segment_managers: &'a RwLock<KeyMap<String, Arc<SegmentManager>>>,
    pub persistence: &'a Option<PersistenceManager>,
    pub registry: &'a TransactionRegistry,
    pub schemas: &'a RwLock<KeyMap<String, CompactArc<Schema>>>,
    pub ddl: &'a DdlShared,
    /// WAL replay applies the change to the hot rows only, with no record:
    /// the volumes are repaired once the log is replayed
    pub replaying: bool,
    /// The change is replayed from a record of a build whose TIMESTAMP kept
    /// a leap second: a text with second 60 is cast to one
    pub leap_seconds: bool,
}

/// Runs `change` with the DDL guard held: the policy, the close, the cast
/// built and validated, the change's log record, then the publication. A
/// refusal before the record leaves the table as it was
pub(super) fn change_column_type(shared: &Shared<'_>, change: &ColumnTypeChange<'_>) -> Result<()> {
    debug_assert!(shared.ddl.serial.is_locked());
    let name = to_lowercase_cow(change.table);
    let store = shared
        .version_stores
        .read()
        .get(name.as_ref())
        .cloned()
        .ok_or_else(|| Error::TableNotFound(name.to_string()))?;
    let current = store.schema();
    let column = current
        .get_column_index(change.column)
        .ok_or_else(|| Error::ColumnNotFound(change.column.to_string()))?;
    let mut next = Schema::clone(&current);
    next.modify_column(change.column, Some(change.data_type), Some(change.nullable))?;
    next.columns[column].vector_dimensions = change.vector_dimensions;
    if let Some(default) = change.default {
        next.columns[column].default_expr = Some(default.to_string());
    }
    if let Some(check) = change.check {
        next.columns[column].check_expr = (!check.is_empty()).then(|| check.to_string());
    }
    // A volume sealed before the column was added reads its default
    let default = next.columns[column].default_value.take();
    next.columns[column].default_value =
        default.map(|value| value.coerce_to_type_logged(change.data_type, shared.leap_seconds));
    // A change the log replays was taken when it was made; a column that
    // keeps its type keeps the default it holds
    let cast = current.columns[column].data_type != change.data_type;
    if let (false, true, Some(Value::Timestamp(t))) =
        (shared.replaying, cast, &next.columns[column].default_value)
    {
        crate::core::value::timestamp_in_range(*t)?;
    }
    let next = CompactArc::new(next);
    let retyped = current.columns[column].data_type != change.data_type
        || current.columns[column].vector_dimensions != change.vector_dimensions;
    if retyped {
        if !shared.replaying
            && segment_manager(shared, name.as_ref())?
                .is_some_and(|mgr| mgr.has_unversioned_renames())
        {
            return Err(unversioned_renames(change.table));
        }
        check_policy(shared, &store, &current, column, change)?;
    }

    let mut schema_change =
        begin_column_change(shared.segment_managers, shared.persistence, name.as_ref())?;
    let closed = close_and_settle(
        shared.version_stores,
        shared.segment_managers,
        shared.persistence,
        shared.registry,
        name.as_ref(),
    )?;

    // A change of the default or the CHECK alone, judging no row, reads none
    let rowless = !retyped
        && (change.nullable || !current.columns[column].nullable)
        && change.judge.is_none();
    let cast = match rowless {
        true => HotCast::of_schema(CompactArc::clone(&next)),
        false => store.prepare_cast(
            column,
            CompactArc::clone(&next),
            retyped,
            shared.leap_seconds,
        )?,
    };
    let mgr = if shared.replaying {
        None
    } else {
        segment_manager(shared, name.as_ref())?
    };
    let cold = match (&mgr, retyped) {
        (Some(mgr), true) => prepare_cold(shared, &store, mgr, name.as_ref(), &next)?,
        _ => ColdCast::default(),
    };
    #[cfg(feature = "test-failpoints")]
    if !cold.rewrites.is_empty() {
        crate::test_failpoints::retype_outputs_written();
    }
    let checked = validate(
        &store,
        &cast,
        mgr.as_deref(),
        &cold,
        &next,
        column,
        change,
        !rowless,
        !shared.replaying,
    );
    // The new HNSW objects take the sealed rows before anything is decided
    let hnsw: Vec<Arc<dyn Index>> = cast
        .indexes()
        .iter()
        .filter(|(_, index)| index.index_type() == crate::core::IndexType::Hnsw)
        .map(|(_, index)| Arc::clone(index))
        .collect();
    let checked = checked.and_then(|()| match &mgr {
        Some(mgr) if !hnsw.is_empty() => populate_hnsw_from_volumes(&store, mgr, &hnsw),
        _ => Ok(()),
    });
    if let Err(error) = checked {
        cold.discard();
        return Err(error);
    }
    if let Err(error) = record(shared, change) {
        cold.discard();
        if matches!(error, Error::WalOutcomeUnknown { .. }) {
            // The record may replay: the table and its maintenance stay
            // closed until the next open decides
            schema_change.mark_changed();
            closed.keep_closed();
        }
        return Err(error);
    }
    let rewritten = mgr.as_ref().filter(|_| !cold.rewrites.is_empty());
    if let Some(mgr) = rewritten {
        mgr.set_incomplete_change(true);
    }

    store.publish_cast(cast);
    schema_change.mark_changed();
    refresh_schema(
        shared.version_stores,
        shared.schemas,
        shared.ddl,
        name.as_ref(),
    )?;
    if let Some(mgr) = &mgr {
        if let Err(error) = cold.publish(mgr, &next) {
            closed.keep_closed();
            return Err(Error::internal(format!(
                "the change of column '{}' of table '{}' is durable but could not complete: {error}; \
                 the table stays closed until the database reopens",
                change.column, change.table
            )));
        }
        mgr.set_incomplete_change(false);
    }
    drop(closed);
    schema_change.finish();
    Ok(())
}

/// Rewrites, once the log is replayed, the volumes of `table` that hold a
/// column in another type than its schema's (left by a build before the
/// change rewrote them): the table validated in the schema's types, then
/// the manifest written, then the sources retired. A violation fails the
/// open with the table's source files kept
pub(super) fn repair_retyped_volumes(shared: &Shared<'_>, table: &str) -> Result<()> {
    let store = shared.version_stores.read().get(table).cloned();
    let (Some(store), Some(mgr)) = (store, segment_manager(shared, table)?) else {
        return Ok(());
    };
    if !mgr.has_segments() {
        return Ok(());
    }
    let schema = store.schema();
    let cold = prepare_cold(shared, &store, &mgr, table, &schema)?;
    if cold.rewrites.is_empty() {
        return Ok(());
    }
    let heads = store.current_heads();
    for &column in &cold.columns {
        let definition = &schema.columns[column];
        let change = ColumnTypeChange {
            table,
            column: &definition.name,
            data_type: definition.data_type,
            nullable: definition.nullable,
            vector_dimensions: definition.vector_dimensions,
            default: None,
            check: None,
            judge: None,
        };
        let checked = validate(
            &store,
            &heads,
            Some(&mgr),
            &cold,
            &schema,
            column,
            &change,
            true,
            false,
        );
        if let Err(error) = checked {
            cold.discard();
            return Err(Error::internal(format!(
                "table '{table}' cannot open: its volumes, read in the schema's types, \
                 violate a constraint: {error}"
            )));
        }
    }
    cold.publish(&mgr, &schema)
}

/// Refuses `table` when a live row gives a TIMESTAMP column a time an older
/// build stored that no table of this build does: a hot row, a cell of a
/// volume in that build's nanoseconds or in a type the schema casts to
/// TIMESTAMP, or the default a volume reads for a column added after it.
/// It reads and changes nothing
pub(super) fn refuse_unstored_timestamps(shared: &Shared<'_>, table: &str) -> Result<()> {
    use crate::core::value::timestamp_in_range;
    let Some(store) = shared.version_stores.read().get(table).cloned() else {
        return Ok(());
    };
    let schema = store.schema();
    let stamps = schema.columns.iter().map(|column| column.data_type);
    if !stamps.into_iter().any(|kind| kind == DataType::Timestamp) {
        return Ok(());
    }
    let refused = |row_id: i64, column: usize, held: DataType, t| {
        let column = schema.columns[column].name.as_str();
        let why = timestamp_in_range(t).err().map(|e| e.to_string());
        Error::internal(format!(
            "table '{table}' cannot open: row {row_id} {} ({}). This version changes no such \
             value: open the database with the version that wrote it and {}",
            unstored_source(column, held),
            why.unwrap_or_default(),
            mend_unstored(table, column, held)
        ))
    };
    if let Some((row_id, column, held, t)) = store.unstored_timestamp() {
        return Err(refused(row_id, column, held, t));
    }
    let Some(mgr) = segment_manager(shared, table)?.filter(|mgr| mgr.has_segments()) else {
        return Ok(());
    };
    let cold = ColdCast {
        unrepaired: true,
        ..ColdCast::default()
    };
    // The walk reads every row id of the table, so it runs only for a volume with a cell to read
    let snapshot = mgr.cold_snapshot();
    let (dropped, renames) = {
        let manifest = mgr.manifest();
        (
            manifest.dropped_columns.clone(),
            manifest.column_renames.clone(),
        )
    };
    let mut read = false;
    for &seg_id in &snapshot.seg_ids {
        let input = sealed_input(&mgr, &snapshot, &cold, seg_id, &schema, &dropped, &renames)?;
        read |= input.is_some_and(|(volume, mapping, ..)| {
            !StampCells::of(&schema, &volume, &mapping).plan.is_empty()
        });
    }
    if !read {
        return Ok(());
    }
    let mut walked: Option<(Arc<FrozenVolume>, StampCells)> = None;
    let heads = store.current_heads();
    each_sealed_position(&heads, &mgr, &cold, &schema, |input, i, row_id| {
        let (volume, mapping, ..) = input;
        let cells = match &mut walked {
            Some((held, cells)) if Arc::ptr_eq(held, volume) => cells,
            other => {
                let cells = StampCells::of(&schema, volume, mapping);
                &mut other.insert((Arc::clone(volume), cells)).1
            }
        };
        match cells.unstored(volume, i)? {
            Some((column, held, t)) => Err(refused(row_id, column, held, t)),
            None => Ok(()),
        }
    })
}

/// Where a row's time no table stores comes from: a value it holds as
/// `held` in `column`, or, held as NULL, the column's DEFAULT
pub(super) fn unstored_source(column: &str, held: DataType) -> String {
    match held {
        DataType::Null => format!(
            "holds no value of its own in column '{column}', whose DEFAULT this version reads \
             as a time it does not store"
        ),
        _ => format!("gives column '{column}' a time this version does not store"),
    }
}

/// What the version that wrote a row does about the time no table stores
/// that the row gives `column`, where it holds a `held`: an error's last words
pub(super) fn mend_unstored(table: &str, column: &str, held: DataType) -> String {
    match held {
        // A replayed row holds its DEFAULT, which that version may read otherwise, as NULL
        // among others. A statement over the column can change other rows: 0.3.5 truncates a
        // far time to 1970
        DataType::Null | DataType::Timestamp => "give the row a value of its own for the \
                                                 column: what that version reads there, \
                                                 rounded to the microsecond if it is a time"
            .to_string(),
        // That version changed the column's type alone and refuses an UPDATE of such a row
        held => format!(
            "delete the row or change the column back to the type its rows hold, as in ALTER \
             TABLE {table} MODIFY COLUMN {column} {held}"
        ),
    }
}

/// A row that gives a TIMESTAMP column a time no table stores: its id, the
/// column's name, the type the row holds the value in, and the time
pub(crate) type UnstoredRow = (i64, String, DataType, chrono::DateTime<chrono::Utc>);

/// What a row of one volume gives a TIMESTAMP column of the schema
enum StampSource {
    /// The cell of this physical column, in an older build's nanoseconds or
    /// in the other type given, which the schema casts to TIMESTAMP
    Cell(usize, DataType),
    /// The schema's default, a time no table stores
    Default(chrono::DateTime<chrono::Utc>),
}

/// One row group of a volume column, held while its rows are read
enum StampGroup {
    Nanos(Vec<i64>),
    Cells(Arc<crate::storage::volume::column::ColumnData>),
}

/// Reads a volume's rows, in their order, for a TIMESTAMP no table stores,
/// one row group of a column held at a time
struct StampCells {
    /// By schema column: where its value comes from; a TIMESTAMP held in
    /// this build's form is left out, every word of it being stored
    plan: Vec<(usize, StampSource)>,
    /// By plan entry: the group held, with its index
    held: Vec<Option<(usize, StampGroup)>>,
}

impl StampCells {
    fn of(schema: &Schema, volume: &FrozenVolume, mapping: &ColumnMapping) -> Self {
        use crate::storage::volume::writer::ColSource;
        let mut plan = Vec::new();
        for (column, definition) in schema.columns.iter().enumerate() {
            if definition.data_type != DataType::Timestamp {
                continue;
            }
            let physical = match mapping.sources.get(column) {
                _ if mapping.is_identity => column,
                Some(ColSource::Volume(physical)) => *physical,
                Some(ColSource::Default(value)) => {
                    let unstored = crate::core::value::unstored_timestamp(value);
                    plan.extend(unstored.map(|t| (column, StampSource::Default(t))));
                    continue;
                }
                None => continue,
            };
            let Some(&held) = volume.meta.column_types.get(physical) else {
                continue;
            };
            if held != DataType::Timestamp || volume.meta.legacy_timestamps.contains(&physical) {
                plan.push((column, StampSource::Cell(physical, held)));
            }
        }
        let held = plan.iter().map(|_| None).collect();
        Self { plan, held }
    }

    /// The first column for which row `i` gives a time no table stores, with
    /// the type the row holds its value in
    fn unstored(
        &mut self,
        volume: &FrozenVolume,
        i: usize,
    ) -> Result<Option<(usize, DataType, chrono::DateTime<chrono::Utc>)>> {
        use crate::core::value::{timestamp_nanos_fit, unstored_timestamp};
        let group = i >> volume.meta.group_shift();
        let local = i - group * volume.meta.group_rows;
        for ((column, source), held) in self.plan.iter().zip(&mut self.held) {
            let (physical, kind) = match source {
                StampSource::Default(t) => return Ok(Some((*column, DataType::Null, *t))),
                StampSource::Cell(physical, kind) => (*physical, *kind),
            };
            let Some(blocks) = volume.columns.compressed_store() else {
                // A volume held decoded is in this build's form: only a cast is left
                let value = volume.columns.get(physical)?.get_value(i);
                match unstored_timestamp(&value) {
                    Some(t) => return Ok(Some((*column, kind, t))),
                    None => continue,
                }
            };
            if !matches!(held, Some((at, _)) if *at == group) {
                let nanos = blocks.group_nanos(physical, group)?;
                let read = match nanos {
                    Some(nanos) => StampGroup::Nanos(nanos),
                    None => StampGroup::Cells(blocks.group_column(physical, group)?),
                };
                *held = Some((group, read));
            }
            let unstored = match held {
                Some((_, StampGroup::Nanos(cells))) => cells
                    .get(local)
                    .filter(|nanos| !timestamp_nanos_fit(**nanos))
                    .map(|nanos| chrono::DateTime::from_timestamp_nanos(*nanos)),
                Some((_, StampGroup::Cells(cells))) if local < cells.len() => {
                    unstored_timestamp(&cells.get_value(local))
                }
                _ => None,
            };
            if let Some(t) = unstored {
                return Ok(Some((*column, kind, t)));
            }
        }
        Ok(None)
    }
}

/// The first row of `volume`, every one of them taken for live, that gives
/// a TIMESTAMP column of `schema` a time no table stores. For a volume not
/// yet a table's
pub(crate) fn unstored_volume_timestamp(
    schema: &Schema,
    volume: &FrozenVolume,
) -> Result<Option<UnstoredRow>> {
    let mapping = writer::compute_rewrite_mapping(schema, volume, &[], 0, &[])?;
    let mut cells = StampCells::of(schema, volume, &mapping);
    if cells.plan.is_empty() {
        return Ok(None);
    }
    for (i, row_id) in volume.row_ids()?.iter().enumerate() {
        if let Some((column, held, t)) = cells.unstored(volume, i)? {
            return Ok(Some((row_id, schema.columns[column].name.clone(), held, t)));
        }
    }
    Ok(None)
}

/// The change's log record, synced whatever the sync mode: the change is
/// decided by its record being durable. Replay writes none
fn record(shared: &Shared<'_>, change: &ColumnTypeChange<'_>) -> Result<()> {
    if shared.replaying {
        return Ok(());
    }
    let Some(pm) = shared.persistence.as_ref().filter(|pm| pm.is_enabled()) else {
        return Ok(());
    };
    // operation(1), table name length(2) and name, column name length(2)
    // and name, type(1), the dimension(2) of a vector, nullable(1)
    let mut data = vec![ALTER_MODIFY_COLUMN];
    data.extend_from_slice(&(change.table.len() as u16).to_le_bytes());
    data.extend_from_slice(change.table.as_bytes());
    data.extend_from_slice(&(change.column.len() as u16).to_le_bytes());
    data.extend_from_slice(change.column.as_bytes());
    data.push(change.data_type.as_u8());
    if change.data_type == DataType::Vector {
        data.extend_from_slice(&change.vector_dimensions.to_le_bytes());
    }
    data.push(u8::from(change.nullable));
    // Last, and only when one is taken, so a record without them reads as
    // before: which are taken(1), then each one's length(4) and text
    if change.default.is_some() || change.check.is_some() {
        data.push(u8::from(change.default.is_some()) | u8::from(change.check.is_some()) << 1);
        for text in [change.default, change.check].into_iter().flatten() {
            data.extend_from_slice(&(text.len() as u32).to_le_bytes());
            data.extend_from_slice(text.as_bytes());
        }
    }
    pm.record_ddl_operation_synced(change.table, WALOperationType::AlterTable, &data)?;
    Ok(())
}

fn segment_manager(shared: &Shared<'_>, table: &str) -> Result<Option<Arc<SegmentManager>>> {
    Ok(shared.segment_managers.read().get(table).cloned())
}

/// Volumes read through renames that carry no version are not rewritten:
/// which column a name stands for there is not known, and a rewrite would
/// keep a wrong reading for good
fn unversioned_renames(table: &str) -> Error {
    Error::NotSupported(format!(
        "table '{table}' has column renames recorded without a version by a build \
         before 0.4.2, so its volumes cannot be converted to a column's new type \
         safely; recreate the table to change the type"
    ))
}

fn name_dropped_and_reused(table: &str, column: &str) -> Error {
    Error::NotSupported(format!(
        "table '{table}' holds a volume whose column '{column}' turns on a dropped name \
         used again, and a build before 0.4.2 may have recorded that drop in no order \
         against the volume, so the volume cannot be converted to a column's new type \
         safely; recreate the table to change the type"
    ))
}

/// The rules a change of type is checked against before the table closes
fn check_policy(
    shared: &Shared<'_>,
    store: &VersionStore,
    schema: &Schema,
    column: usize,
    change: &ColumnTypeChange<'_>,
) -> Result<()> {
    let refuse = |why: &str| {
        Err(Error::InvalidArgument(format!(
            "cannot change the type of column '{}' of table '{}': {why}",
            change.column, schema.table_name
        )))
    };
    if schema.columns[column].primary_key || schema.pk_column_index() == Some(column) {
        return refuse("it is the primary key");
    }
    if schema
        .foreign_keys
        .iter()
        .any(|fk| fk.column_index == column)
    {
        return refuse("it references another table");
    }
    let table = schema.table_name.to_lowercase();
    let column_name = schema.columns[column].name.to_lowercase();
    let referenced = shared.schemas.read().values().any(|other| {
        other
            .foreign_keys
            .iter()
            .any(|fk| fk.referenced_table == table && fk.referenced_column == column_name)
    });
    if referenced {
        return refuse("a foreign key references it");
    }
    for index in store.get_all_indexes() {
        let on_column = index.column_ids().contains(&(column as i32));
        if on_column
            && index.index_type() == crate::core::IndexType::Hnsw
            && (change.data_type != DataType::Vector || change.vector_dimensions == 0)
        {
            return refuse(&format!(
                "HNSW index '{}' holds only vectors of a known dimension",
                index.name()
            ));
        }
    }
    Ok(())
}

/// A volume rewritten in the new type, written and synced under its final
/// name, not yet registered
struct Rewrite {
    source: u64,
    source_volume: Arc<FrozenVolume>,
    id: u64,
    volume: Arc<FrozenVolume>,
    meta: SegmentMeta,
    side: Option<Arc<IndexFile>>,
    path: PathBuf,
    /// The copies whose cast TIMESTAMP no volume stores, written NULL, by
    /// row id: an error for a copy with authority
    nulled: Vec<(i64, chrono::DateTime<chrono::Utc>)>,
}

/// The volumes of a table that hold the changed column in another type,
/// each rewritten aside, with the history their mappings are read through
#[derive(Default)]
struct ColdCast {
    rewrites: Vec<Rewrite>,
    /// The schema positions some volume held in another type
    columns: Vec<usize>,
    dropped: Vec<(SmartString, u64)>,
    renames: Vec<(SmartString, SmartString)>,
    schema_version: u64,
    /// Nothing is rewritten yet: a volume is read by the mapping a rewrite
    /// reads it by, which takes a column held in another type
    unrepaired: bool,
}

impl ColdCast {
    /// Removes the outputs of a refused change; nothing registered them
    fn discard(self) {
        for rewrite in self.rewrites {
            drop(rewrite.side);
            let _ = std::fs::remove_file(&rewrite.path);
            crate::storage::volume::secondary::retire_side_of(&rewrite.path);
        }
    }

    /// Each output takes its source's place in the segment order, the
    /// manifest is written, and the sources go once their last holder lets
    /// go
    fn publish(self, mgr: &SegmentManager, schema: &Schema) -> Result<()> {
        if self.rewrites.is_empty() {
            return mgr.invalidate_mappings(schema);
        }
        let mut retired = Vec::with_capacity(self.rewrites.len());
        for rewrite in self.rewrites {
            mgr.replace_segments_atomic_multi(
                vec![(rewrite.id, rewrite.volume, rewrite.meta)],
                &[rewrite.source],
                Some(schema),
                vec![rewrite.side],
            )?;
            retired.push((rewrite.source, rewrite.source_volume, rewrite.path));
        }
        mgr.invalidate_mappings(schema)?;
        mgr.persist_manifest_only()?;
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::retype_manifest_written();
        for (source, volume, output) in retired {
            let Some(dir) = output.parent() else {
                continue;
            };
            let path = dir.join(format!("vol_{:016x}.vol", source));
            if !volume.retire_file() {
                crate::storage::volume::writer::VolumeFile::shared(&path).retire();
            }
            crate::storage::volume::secondary::SideFiles::in_dir(dir).retire_for(&path);
        }
        Ok(())
    }

    /// The output that replaces `source`, if the change rewrote it
    fn output_of(&self, source: u64) -> Option<&Rewrite> {
        self.rewrites
            .iter()
            .find(|rewrite| rewrite.source == source)
    }
}

/// Rewrites, aside, every volume of `mgr` that holds a column of `schema` in
/// another type
fn prepare_cold(
    shared: &Shared<'_>,
    store: &VersionStore,
    mgr: &SegmentManager,
    table: &str,
    schema: &Schema,
) -> Result<ColdCast> {
    let Some(pm) = shared.persistence.as_ref() else {
        return Ok(ColdCast::default());
    };
    let Some(dir) = mgr.table_dir() else {
        return Ok(ColdCast::default());
    };
    let (dropped, renames, metas) = {
        let manifest = mgr.manifest();
        (
            manifest.dropped_columns.clone(),
            manifest.column_renames.clone(),
            manifest.segments.clone(),
        )
    };
    let mut cold = ColdCast {
        rewrites: Vec::new(),
        columns: Vec::new(),
        dropped,
        renames,
        schema_version: shared.ddl.schema_epoch.load(Ordering::Acquire),
        unrepaired: false,
    };
    let unique: Vec<Vec<usize>> = store
        .get_unique_non_pk_index_columns()
        .into_iter()
        .map(|(columns, _)| columns)
        .collect();
    // Taken under the old schema: an index whose column the change takes to
    // a type no side file holds covers no output
    let identities: Vec<SideTarget> = store
        .side_index_defs()
        .iter()
        .filter_map(|def| {
            // The rewritten volume holds each column in its new type
            let components: smallvec::SmallVec<[Component; 4]> = def
                .components
                .iter()
                .map(|c| {
                    let domain = Domain::of(schema.columns[c.column as usize].data_type)?;
                    Some(Component { domain, ..*c })
                })
                .collect::<Option<_>>()?;
            Some(SideTarget {
                identity: def.identity,
                kind: kind_for(def.index_type, &components)?,
                components: components
                    .iter()
                    .map(|c| (c.column as usize, c.domain))
                    .collect(),
            })
        })
        .collect();
    let unversioned = mgr.has_unversioned_renames();
    let snapshot = mgr.cold_snapshot();
    for &seg_id in &snapshot.seg_ids {
        let Some(segment) = snapshot.segs.get(&seg_id) else {
            continue;
        };
        let rewritten = (|| -> Result<Option<(Vec<usize>, Rewrite)>> {
            #[cfg(feature = "test-failpoints")]
            if crate::test_failpoints::retype_read_fails() {
                return Err(Error::internal("failpoint: volume read failed"));
            }
            let Some(source) = mgr.ensure_volume(seg_id)? else {
                return Ok(None);
            };
            let retyped = writer::retyped_columns(
                schema,
                &source,
                &cold.dropped,
                segment.schema_version,
                &cold.renames,
            )?;
            if retyped.is_empty() {
                return Ok(None);
            }
            if unversioned {
                return Err(unversioned_renames(table));
            }
            if let Some(column) = writer::reading_turns_on_a_drop(
                schema,
                &source,
                &cold.dropped,
                segment.schema_version,
                &cold.renames,
            ) {
                return Err(name_dropped_and_reused(table, column));
            }
            let rewrite = rewrite_volume(
                &dir,
                schema,
                (seg_id, &source),
                |i| segment.is_dead(i),
                &cold,
                segment.schema_version,
                metas.iter().find(|meta| meta.segment_id == seg_id),
                &unique,
                &identities,
                pm.volume_compression(),
            )?;
            Ok(Some((retyped, rewrite)))
        })();
        match rewritten {
            Ok(Some((retyped, rewrite))) => {
                for column in retyped {
                    if !cold.columns.contains(&column) {
                        cold.columns.push(column);
                    }
                }
                cold.rewrites.push(rewrite);
            }
            Ok(None) => {}
            Err(error) => {
                cold.discard();
                return Err(error);
            }
        }
    }
    Ok(cold)
}

/// One volume rewritten through compaction's transfer, every copy that has
/// authority kept in its physical order, the column cast to `schema`
#[allow(clippy::too_many_arguments)]
fn rewrite_volume(
    table_dir: &std::path::Path,
    schema: &Schema,
    (seg_id, source): (u64, &Arc<FrozenVolume>),
    is_dead: impl Fn(usize) -> bool,
    cold: &ColdCast,
    source_schema_version: u64,
    source_meta: Option<&SegmentMeta>,
    unique: &[Vec<usize>],
    identities: &[SideTarget],
    compress: bool,
) -> Result<Rewrite> {
    let mapping = writer::compute_rewrite_mapping(
        schema,
        source,
        &cold.dropped,
        source_schema_version,
        &cold.renames,
    )?;
    let refs: Vec<(i64, usize, usize)> = source
        .row_ids()?
        .iter()
        .enumerate()
        .filter(|(i, _)| !is_dead(*i))
        .map(|(i, row_id)| (row_id, 0, i))
        .collect();
    let inputs = [(seg_id, Arc::clone(source))];
    let mut transfer =
        crate::storage::volume::transfer::Transfer::new(schema, &inputs, &[mapping], &refs)?;
    transfer.null_unstorable_casts();
    let id = crate::storage::volume::io::next_volume_id();
    let mut output = crate::storage::volume::output::VolumeFileWriter::new(
        table_dir,
        id,
        schema,
        refs.len(),
        compress,
    )?;
    output.allow_any_row_order();
    output.index_unique_sets(unique.to_vec());
    transfer.begin_output();
    for batch in refs.chunks(crate::storage::volume::transfer::TRANSFER_BATCH_ROWS) {
        transfer.append(batch, &mut output)?;
    }
    let (volume, path) = output.finish()?;
    let side =
        match crate::storage::volume::secondary::build_side_for(&volume, &path, id, identities) {
            Ok(side) => side,
            Err(error) => {
                let _ = std::fs::remove_file(&path);
                return Err(error.into());
            }
        };
    let (min_row_id, max_row_id) = volume.id_bounds().unwrap_or((0, 0));
    let meta = SegmentMeta {
        segment_id: id,
        file_path: PathBuf::new(),
        row_count: refs.len(),
        min_row_id,
        max_row_id,
        creation_lsn: source_meta.map_or(0, |meta| meta.creation_lsn),
        seal_seq: source_meta.map_or(0, |meta| meta.seal_seq),
        schema_version: cold.schema_version,
    };
    Ok(Rewrite {
        source: seg_id,
        source_volume: Arc::clone(source),
        id,
        volume: Arc::new(volume),
        meta,
        side,
        path,
        nulled: transfer.take_nulled(),
    })
}

/// NOT NULL, the vector dimension, the stored TIMESTAMP range when
/// `storable`, and every unique index over the column, over the current
/// committed view in the new type: each live row once, its newest copy (the
/// hot store first, then the volumes newest first, read through rewrites)
#[allow(clippy::too_many_arguments)]
fn validate(
    store: &VersionStore,
    cast: &HotCast,
    mgr: Option<&SegmentManager>,
    cold: &ColdCast,
    schema: &Schema,
    column: usize,
    change: &ColumnTypeChange<'_>,
    sealed_too: bool,
    storable: bool,
) -> Result<()> {
    let mut unique = UniqueKeys::new(store, column);
    for (row_id, row) in cast.live_rows() {
        validate_value(row.get(column), change, storable)?;
        unique.insert(row_id, |id| row.get(id).cloned())?;
        if let Some(judge) = change.judge {
            judge(row)?;
        }
    }
    let Some(mgr) = mgr.filter(|_| sealed_too) else {
        return Ok(());
    };
    let mut wanted = unique.columns();
    if !wanted.contains(&column) {
        wanted.push(column);
    }
    // A CHECK reads the row at its columns' own positions
    if change.judge.is_some() {
        wanted = (0..schema.columns.len()).collect();
    }
    each_sealed_row(cast, mgr, cold, schema, &wanted, |row_id, row| {
        if let Some(judge) = change.judge {
            judge(row)?;
        }
        let value = |id: usize| {
            wanted
                .iter()
                .position(|&w| w == id)
                .and_then(|at| row.get(at).cloned())
        };
        validate_value(value(column).as_ref(), change, storable)?;
        unique.insert(row_id, value)
    })
}

/// Refuses a closed table in which a unique index holds two live rows
/// under one key, over a column that an earlier build read from another
/// column of a volume. Each live row is read once, its newest copy, before
/// any volume is rewritten; a table without such a column reads no row
pub(super) fn refuse_keys_another_columns_values_held_apart(
    table: &str,
    store: &VersionStore,
    mgr: &SegmentManager,
) -> Result<()> {
    let (dropped, renames) = {
        let manifest = mgr.manifest();
        (
            manifest.dropped_columns.clone(),
            manifest.column_renames.clone(),
        )
    };
    let indexed = |index: &Arc<dyn Index>| {
        index.is_unique() && index.index_type() != crate::core::IndexType::PrimaryKey
    };
    if renames.is_empty() || !store.get_all_indexes().iter().any(indexed) {
        return Ok(());
    }
    let schema = store.schema();
    let snapshot = mgr.cold_snapshot();
    let mut columns: Vec<usize> = Vec::new();
    for seg_id in &snapshot.seg_ids {
        let Some(segment) = snapshot.segs.get(seg_id) else {
            continue;
        };
        let Some(volume) = mgr.ensure_volume(*seg_id)? else {
            continue;
        };
        columns.extend(writer::columns_read_past_a_rename_away(
            &schema,
            &volume,
            &dropped,
            segment.schema_version,
            &renames,
        ));
    }
    columns.sort_unstable();
    columns.dedup();
    let cold = ColdCast {
        unrepaired: true,
        ..ColdCast::default()
    };
    for column in columns {
        let mut unique = UniqueKeys::new(store, column);
        let wanted = unique.columns();
        if wanted.is_empty() {
            continue;
        }
        let heads = store.current_heads();
        let held = (heads.live_rows())
            .try_for_each(|(row_id, row)| unique.insert(row_id, |id| row.get(id).cloned()))
            .and_then(|()| {
                each_sealed_row(&heads, mgr, &cold, &schema, &wanted, |row_id, row| {
                    unique.insert(row_id, |id| {
                        let at = wanted.iter().position(|&w| w == id)?;
                        row.get(at).cloned()
                    })
                })
            });
        match held {
            Err(Error::UniqueConstraint {
                index,
                value,
                row_id,
                ..
            }) => {
                return Err(Error::internal(format!(
                    "unique index '{}' of table '{}' holds two rows, one of them row {}, \
                     under one key, {:?}: column '{}' reads its own values for rows sealed \
                     before it took its name, and the index was made by a build that read \
                     another column's values there (refusing to open; drop the index with \
                     that build, then create it again or leave it out)",
                    index, table, row_id, value, schema.columns[column].name
                )));
            }
            held => held?,
        }
    }
    Ok(())
}

/// Runs `judge` over each live row of a closed table once, its newest
/// committed copy: the hot rows as they are held, then the sealed rows read
/// through the table's schema
pub(super) fn judge_rows(
    store: &VersionStore,
    mgr: Option<&SegmentManager>,
    judge: RowJudge<'_>,
) -> Result<()> {
    let heads = store.current_heads();
    for (_, row) in heads.live_rows() {
        judge(row)?;
    }
    let Some(mgr) = mgr else {
        return Ok(());
    };
    let schema = store.schema();
    let wanted: Vec<usize> = (0..schema.columns.len()).collect();
    each_sealed_row(
        &heads,
        mgr,
        &ColdCast::default(),
        &schema,
        &wanted,
        |_, row| judge(row),
    )
}

/// Each live sealed row the hot store does not hold, once, its newest copy
/// (the volumes newest first, read through `cold`'s rewrites), as its
/// `wanted` columns of `schema`
fn each_sealed_row(
    cast: &HotCast,
    mgr: &SegmentManager,
    cold: &ColdCast,
    schema: &Schema,
    wanted: &[usize],
    mut each: impl FnMut(i64, &Row) -> Result<()>,
) -> Result<()> {
    let read = |(volume, mapping, _, nulled): &SealedInput<'_>, i: usize, row_id: i64| {
        // A copy with authority never loses its value, at the open's repair too
        if let Ok(at) = nulled.binary_search_by_key(&row_id, |&(id, _)| id) {
            crate::core::value::timestamp_in_range(nulled[at].1)?;
        }
        let row = volume.get_row_mapped_projected(i, mapping, wanted)?;
        each(row_id, &row)
    };
    each_sealed_position(cast, mgr, cold, schema, read)
}

/// `each_sealed_row`'s rows, each as the volume that holds its newest copy,
/// its position there and its id
fn each_sealed_position(
    cast: &HotCast,
    mgr: &SegmentManager,
    cold: &ColdCast,
    schema: &Schema,
    mut each: impl FnMut(&SealedInput<'_>, usize, i64) -> Result<()>,
) -> Result<()> {
    let snapshot = mgr.cold_snapshot();
    let (dropped, renames) = {
        let manifest = mgr.manifest();
        (
            manifest.dropped_columns.clone(),
            manifest.column_renames.clone(),
        )
    };
    let mut seen = KeySet::default();
    for &seg_id in &snapshot.seg_ids {
        let Some(input) = sealed_input(mgr, &snapshot, cold, seg_id, schema, &dropped, &renames)?
        else {
            continue;
        };
        for (i, row_id) in input.0.row_ids()?.iter().enumerate() {
            if input.2.binary_search(&(i as u32)).is_ok()
                || cast.holds(row_id)
                || snapshot.ts.contains_key(&row_id)
                || !seen.insert(row_id)
            {
                continue;
            }
            each(&input, i, row_id)?;
        }
    }
    Ok(())
}

/// A volume as the change will leave it: its rewrite, read whole, or the
/// volume itself read through its mapping, with its copies without authority
/// and the rewrite's copies written NULL
type SealedInput<'c> = (
    Arc<FrozenVolume>,
    ColumnMapping,
    Arc<[u32]>,
    &'c [(i64, chrono::DateTime<chrono::Utc>)],
);

fn sealed_input<'c>(
    mgr: &SegmentManager,
    snapshot: &ColdSnapshot,
    cold: &'c ColdCast,
    seg_id: u64,
    schema: &Schema,
    dropped: &[(SmartString, u64)],
    renames: &[(SmartString, SmartString)],
) -> Result<Option<SealedInput<'c>>> {
    if let Some(rewrite) = cold.output_of(seg_id) {
        let mapping = writer::compute_column_mapping_with_drops(
            schema,
            &rewrite.volume,
            dropped,
            rewrite.meta.schema_version,
            renames,
        )?;
        return Ok(Some((
            Arc::clone(&rewrite.volume),
            mapping,
            Arc::from([]),
            &rewrite.nulled,
        )));
    }
    let Some(segment) = snapshot.segs.get(&seg_id) else {
        return Ok(None);
    };
    let Some(volume) = mgr.ensure_volume(seg_id)? else {
        return Ok(None);
    };
    let mapping_of = match cold.unrepaired {
        true => writer::compute_rewrite_mapping,
        false => writer::compute_column_mapping_with_drops,
    };
    let mapping = mapping_of(schema, &volume, dropped, segment.schema_version, renames)?;
    let dead = segment.dead.clone().unwrap_or_else(|| Arc::from([]));
    Ok(Some((volume, mapping, dead, &[])))
}

/// A unique index's name, its columns, and each key seen with the row
/// holding it
type SeenKeys = (String, Vec<usize>, KeyMap<Vec<Value>, i64>);

/// The keys of each unique index over the changed column, a key seen twice
/// refusing the change
struct UniqueKeys {
    indexes: Vec<SeenKeys>,
}

impl UniqueKeys {
    fn new(store: &VersionStore, column: usize) -> Self {
        let indexes = store
            .get_all_indexes()
            .into_iter()
            .filter(|index| {
                index.is_unique()
                    && index.index_type() != crate::core::IndexType::PrimaryKey
                    && index.column_ids().contains(&(column as i32))
            })
            .map(|index| {
                let columns = index.column_ids().iter().map(|&id| id as usize).collect();
                (index.name().to_string(), columns, KeyMap::default())
            })
            .collect();
        Self { indexes }
    }

    fn columns(&self) -> Vec<usize> {
        let mut columns: Vec<usize> = self
            .indexes
            .iter()
            .flat_map(|(_, columns, _)| columns.iter().copied())
            .collect();
        columns.sort_unstable();
        columns.dedup();
        columns
    }

    /// Takes row `row_id`'s key of every index, `value` reading a column; a
    /// key with a NULL holds nothing
    fn insert(&mut self, row_id: i64, value: impl Fn(usize) -> Option<Value>) -> Result<()> {
        for (name, columns, keys) in &mut self.indexes {
            let key: Option<Vec<Value>> = columns
                .iter()
                .map(|&id| value(id).filter(|value| !value.is_null()))
                .collect();
            let Some(key) = key else {
                continue;
            };
            if let Some(&holder) = keys.get(&key) {
                return Err(Error::UniqueConstraint {
                    index: name.clone(),
                    column: String::new(),
                    value: key.into(),
                    row_id: holder,
                });
            }
            keys.insert(key, row_id);
        }
        Ok(())
    }
}

/// A value of the column in the new type, checked against its definition
/// and, when `storable`, the range a TIMESTAMP is stored in and a vector's
/// finite components: the log's replay keeps a value committed before
fn validate_value(
    value: Option<&Value>,
    change: &ColumnTypeChange<'_>,
    storable: bool,
) -> Result<()> {
    let Some(value) = value.filter(|value| !value.is_null()) else {
        if change.nullable {
            return Ok(());
        }
        return Err(Error::not_null_constraint(change.column));
    };
    if let (true, Value::Timestamp(t)) = (storable, value) {
        crate::core::value::timestamp_in_range(*t)?;
    }
    if change.data_type == DataType::Vector {
        value.check_vector_column(change.column, change.vector_dimensions, storable)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_replayed_change_keeps_a_committed_non_finite_vector() {
        let change = ColumnTypeChange {
            table: "t",
            column: "e",
            data_type: DataType::Vector,
            nullable: true,
            vector_dimensions: 2,
            default: None,
            check: None,
            judge: None,
        };
        let nan = Value::vector(vec![f32::NAN, 1.0]);
        assert!(validate_value(Some(&nan), &change, true).is_err());
        assert!(validate_value(Some(&nan), &change, false).is_ok());
        let short = Value::vector(vec![1.0]);
        assert!(
            validate_value(Some(&short), &change, false).is_err(),
            "the dimension count holds on replay too"
        );
    }
}
