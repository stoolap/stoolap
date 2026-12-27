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

use std::sync::atomic::Ordering;
use std::sync::Arc;

use crate::common::CompactArc;
use crate::core::types::DataType;
use crate::core::{Error, Row, Schema, Value};
use crate::storage::mvcc::arena::Relayout;
use crate::storage::Index;

use super::{
    relayout_history, unpack_arena_idx, IndexEntry, VersionChainEntry, VersionStore,
    VisibilityChecker,
};

/// The table instance and row layout a column position was resolved for:
/// valid only while both are still what the rows are held in
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayoutToken {
    store: u64,
    layout: u64,
}

/// An odd layout is a table closed for a column change: its rows may be
/// read under the schema of that layout, and nothing is written under it
pub(super) fn is_closed(layout: u64) -> bool {
    layout % 2 == 1
}

fn lay_out_values(
    values: &[Value],
    width: usize,
    cut: Option<usize>,
    schema: &Schema,
) -> Option<CompactArc<[Value]>> {
    if values.len() < width {
        let mut moved = Vec::with_capacity(width);
        moved.extend_from_slice(values);
        let absent = schema.columns[values.len()..].iter();
        moved.extend(absent.map(super::table::absent_cell));
        return Some(CompactArc::from(moved));
    }
    match cut {
        Some(at) if values.len() > width && at < values.len() => {
            let mut moved = Vec::with_capacity(width);
            moved.extend_from_slice(&values[..at]);
            moved.extend_from_slice(&values[at + 1..]);
            Some(CompactArc::from(moved))
        }
        _ => None,
    }
}

/// A column type change's cast of the hot rows and of the indexes over the
/// column, built aside from the store while the table is closed and
/// published at once by `publish_cast`
pub struct HotCast {
    schema: CompactArc<Schema>,
    heads: Vec<CastHead>,
    arena: Vec<(usize, CompactArc<[Value]>)>,
    indexes: Vec<(String, Arc<dyn Index>)>,
}

/// A row's newest committed version in the new type, with its history
/// behind it when any of that changed
struct CastHead {
    row_id: i64,
    data: Row,
    deleted: bool,
    changed: bool,
    history: Option<Arc<VersionChainEntry>>,
}

impl HotCast {
    /// A cast that publishes `schema` and leaves every row as it is, for a
    /// change no row's value or validity depends on
    pub fn of_schema(schema: CompactArc<Schema>) -> Self {
        Self {
            schema,
            heads: Vec::new(),
            arena: Vec::new(),
            indexes: Vec::new(),
        }
    }

    /// The rows the hot store holds live, in the new type
    pub fn live_rows(&self) -> impl Iterator<Item = (i64, &Row)> {
        self.heads
            .iter()
            .filter(|head| !head.deleted)
            .map(|head| (head.row_id, &head.data))
    }

    /// Whether the hot store holds a version of `row_id`, live or deleted,
    /// which hides the row's sealed copies
    pub fn holds(&self, row_id: i64) -> bool {
        self.heads
            .binary_search_by_key(&row_id, |head| head.row_id)
            .is_ok()
    }

    /// The new index objects, each taking the place of the one of its name
    pub fn indexes(&self) -> &[(String, Arc<dyn Index>)] {
        &self.indexes
    }
}

impl VersionStore {
    /// Returns the schema (cheap CompactArc clone)
    pub fn schema(&self) -> CompactArc<Schema> {
        self.schema.read().clone()
    }

    /// The schema and the rows' layout that goes with it, read together:
    /// a column change moves the layout while it holds the schema
    pub fn schema_and_layout(&self) -> (CompactArc<Schema>, u64) {
        let schema = self.schema.read();
        (schema.clone(), self.layout.load(Ordering::Acquire))
    }

    /// Returns a mutable reference to the schema (for modifications)
    /// Callers must use CompactArc::make_mut() to get &mut Schema
    pub fn schema_mut(&self) -> parking_lot::RwLockWriteGuard<'_, CompactArc<Schema>> {
        self.schema.write()
    }

    /// The layout the rows are held in, moved by every column added or dropped
    pub fn layout(&self) -> u64 {
        self.layout.load(Ordering::Acquire)
    }

    /// The schema and the token its positions are valid against, read together
    pub fn schema_and_token(&self) -> (CompactArc<Schema>, LayoutToken) {
        let (schema, layout) = self.schema_and_layout();
        (schema, self.token_for(layout))
    }

    /// The token for `layout` of this store
    pub fn token_for(&self, layout: u64) -> LayoutToken {
        LayoutToken {
            store: self.store_id,
            layout,
        }
    }

    /// Positions resolved under `token` read this store's rows only while
    /// the store is open and its rows are still in that layout
    pub fn check_token(&self, token: LayoutToken) -> Result<(), Error> {
        if self.closed.load(Ordering::Acquire)
            || is_closed(token.layout)
            || token != self.token_for(self.layout())
        {
            return Err(Error::SchemaChanged {
                table: self.table_name.to_string(),
            });
        }
        Ok(())
    }

    /// The engine's DDL guard for `what` through a table handle, refused
    /// while the table is system-versioned: the schema is asked under the
    /// guard, as it stands now, whatever the handle was opened with. A
    /// write conflict when another thread holds the guard for 2 s
    pub(crate) fn hold_unversioned(
        &self,
        what: &str,
    ) -> Result<Option<parking_lot::ReentrantMutexGuard<'_, ()>>, Error> {
        const WAIT: std::time::Duration = std::time::Duration::from_secs(2);
        let checker = self.visibility_checker.as_deref();
        let guard = checker.and_then(VisibilityChecker::ddl_guard);
        let held = match guard {
            Some(guard) => Some(
                crate::common::time_compat::lock_within(guard, WAIT).ok_or_else(|| {
                    Error::write_conflict(
                        self.table_name.as_str(),
                        None,
                        None,
                        "another change held the database while a change to the table waited \
                         for it",
                    )
                })?,
            ),
            None => None,
        };
        let schema = self.schema();
        match schema.is_versioned() {
            true => Err(crate::storage::mvcc::engine::versioned_refused(
                &schema.table_name,
                what,
            )),
            false => Ok(held),
        }
    }

    /// Drops `name` with no record and no cold rows to follow, as a
    /// table handle does: close, rebind, publish and open back to back
    pub fn drop_column_at_once(&self, name: &str) -> Result<(), Error> {
        let without = self.close_for_drop(name)?;
        self.rebind_indexes_for_drop();
        self.publish_drop(without);
        self.open_after_drop();
        Ok(())
    }

    /// Adds `column` to the schema and closes the table: the rows follow at
    /// `lay_out_rows`, which opens it, once the change is durable; a change
    /// that fails to record reopens at `reopen_after_refused_add`
    pub fn add_column(&self, column: crate::core::SchemaColumn) -> Result<(), Error> {
        let _history = self.begin_history_event();
        let mut schema = self.schema.write();
        CompactArc::make_mut(&mut *schema).add_column(column)?;
        self.layout.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    /// Opens the table again under `schema` after an added column whose
    /// record the log refused; the rows were never laid out for it
    pub fn reopen_after_refused_add(&self, schema: CompactArc<Schema>) {
        let mut current = self.schema.write();
        *current = schema;
        self.layout.fetch_add(1, Ordering::AcqRel);
    }

    /// Closes the table to drop `name`: the drop is checked on a copy of the
    /// schema, which comes back without the column for `publish_drop`, and
    /// the column's position is noted. The schema and the rows stay as they
    /// are, and nothing is written, until the drop is published
    pub fn close_for_drop(&self, name: &str) -> Result<CompactArc<Schema>, Error> {
        let schema = self.schema.write();
        let at = schema
            .get_column_index(name)
            .ok_or_else(|| Error::ColumnNotFound(name.to_string()))?;
        let mut without = Schema::clone(&schema);
        without.remove_column(name)?;
        *self.pending_cut.lock() = Some(at);
        self.layout.fetch_add(1, Ordering::AcqRel);
        Ok(CompactArc::new(without))
    }

    /// Opens the table again after a drop whose record the log refused
    pub fn reopen_after_refused_drop(&self) {
        let _schema = self.schema.write();
        *self.pending_cut.lock() = None;
        self.layout.fetch_add(1, Ordering::AcqRel);
    }

    /// Takes out the indexes over the column a drop removes and binds the
    /// indexes after it one position down, each keeping its data and
    /// identity, as the key holds are. A reader that trusts an index's order
    /// stands down across the swap, as across a commit's publication
    pub fn rebind_indexes_for_drop(&self) {
        let Some(at) = *self.pending_cut.lock() else {
            return;
        };
        self.key_holds.drop_column(at);
        let at = at as i32;
        let current: Vec<(String, Arc<dyn Index>)> = self
            .indexes
            .read()
            .iter()
            .map(|(name, entry)| (name.clone(), Arc::clone(&entry.index)))
            .collect();
        let mut removed = Vec::new();
        let mut rebound = Vec::new();
        for (name, index) in current {
            let ids = index.column_ids();
            if ids.contains(&at) {
                removed.push(name);
            } else if ids.iter().any(|&id| id > at) {
                let moved: Vec<i32> = ids
                    .iter()
                    .map(|&id| if id > at { id - 1 } else { id })
                    .collect();
                rebound.push((name, index.rebound(index.column_names(), &moved)));
            }
        }
        if removed.is_empty() && rebound.is_empty() {
            return;
        }
        // The removal history keeps no rebinding but a rename's
        self.note_index_removal();
        self.publishing.fetch_add(1, Ordering::SeqCst);
        let taken: Vec<IndexEntry> = {
            let mut indexes = self.indexes.write();
            let taken = removed
                .iter()
                .filter_map(|name| indexes.remove(name))
                .collect();
            for (name, index) in rebound {
                match indexes.get_mut(&name) {
                    Some(entry) => entry.index = index,
                    None => {
                        indexes.insert(name, IndexEntry::new(index));
                    }
                }
            }
            self.note_unique_set(&indexes);
            taken
        };
        self.publish_epoch.fetch_add(1, Ordering::SeqCst);
        self.index_epoch.fetch_add(2, Ordering::SeqCst);
        self.publishing.fetch_sub(1, Ordering::SeqCst);
        drop(taken);
    }

    /// Publishes a drop `close_for_drop` prepared to the hot rows
    pub fn publish_drop(&self, without: CompactArc<Schema>) {
        let cut = self.pending_cut.lock().take();
        self.publish_columns(without, cut);
    }

    /// Publishes `schema` to the hot rows of the closed table: the rows lose
    /// the cells of the column at `cut`, or take the defaults of the columns
    /// at its end they lack, and the schema changes under the one versions
    /// lock. The table stays closed for the cold mappings to follow. The
    /// layout moves on, so no layout stands for two schemas
    pub fn publish_columns(&self, schema: CompactArc<Schema>, cut: Option<usize>) {
        debug_assert!(
            is_closed(self.layout()),
            "columns published on an open table"
        );
        let _history = self.begin_history_event();
        let width = schema.columns.len();
        let padded = CompactArc::clone(&schema);
        self.relayout_rows(
            &|values| lay_out_values(values, width, cut, &padded),
            || {
                *self.schema.write() = schema;
                self.layout.fetch_add(2, Ordering::AcqRel);
            },
        );
    }

    /// Opens the table once its schema, hot rows, index bindings and cold
    /// mappings agree again
    pub fn open_after_drop(&self) {
        let _schema = self.schema.write();
        self.layout.fetch_add(1, Ordering::AcqRel);
    }

    /// Moves every row to the schema's layout: a row narrower than the
    /// schema takes the missing columns' defaults, or NULL; a row wider
    /// loses the cell of the column last dropped. A row is read by
    /// position, so the rows take the layout here rather than each read
    /// knowing the layout a row was written under
    pub fn lay_out_rows(&self) {
        let schema = self.schema();
        let width = schema.columns.len();
        let cut = self.pending_cut.lock().take();
        debug_assert!(is_closed(self.layout()), "rows laid out on an open table");
        // The layout opens with the rows, under the versions lock
        self.relayout_rows(
            &|values| lay_out_values(values, width, cut, &schema),
            || {
                self.layout.fetch_add(1, Ordering::AcqRel);
            },
        );
    }

    /// Rewrites every row `relayout` returns a new layout for: the heads
    /// in the arena and the history behind them, under the one versions
    /// lock. `published` runs under that lock once the heads are moved
    fn relayout_rows(&self, relayout: Relayout<'_>, published: impl FnOnce()) {
        let mut versions = self.versions.write();
        self.arena.relayout(relayout);
        published();
        let row_ids: Vec<i64> = versions.keys().collect();
        for row_id in row_ids {
            let Some(entry) = versions.get_mut(row_id) else {
                continue;
            };
            let head = entry
                .arena_idx
                .and_then(|idx| self.arena.get_arc(idx.get() as usize - 1))
                .or_else(|| relayout(entry.version.data.as_slice()));
            if let Some(head) = head {
                entry.version.data = Row::from_arc(head);
            }
            if let Some(prev) = &entry.prev
                && let Some(moved) = relayout_history(prev, relayout)
            {
                entry.prev = Some(moved);
            }
        }
    }

    /// The newest committed version of every row as it stands, nothing
    /// cast, for a check that reads them with the volumes
    pub fn current_heads(&self) -> HotCast {
        let versions = self.versions.read().clone();
        let heads = versions
            .iter()
            .map(|(&row_id, entry)| CastHead {
                row_id,
                data: entry.version.data.clone(),
                deleted: entry.version.is_deleted(),
                changed: false,
                history: None,
            })
            .collect();
        HotCast {
            schema: self.schema(),
            heads,
            arena: Vec::new(),
            indexes: Vec::new(),
        }
    }

    /// The largest time a row's newest version holds in column `at`
    pub fn largest_timestamp(&self, at: usize) -> Option<chrono::DateTime<chrono::Utc>> {
        let versions = self.versions.read();
        let times = versions
            .iter()
            .filter_map(|(_, e)| match e.version.data.get(at) {
                Some(Value::Timestamp(time)) => Some(*time),
                _ => None,
            });
        times.max()
    }

    /// The first live row that gives a TIMESTAMP column a time no table
    /// stores, with the column, the type the row holds the value in and the
    /// time: one a log or a backup of an older build held
    pub fn unstored_timestamp(
        &self,
    ) -> Option<(i64, usize, DataType, chrono::DateTime<chrono::Utc>)> {
        let schema = self.schema();
        let stamps: Vec<usize> = (0..schema.columns.len())
            .filter(|&at| schema.columns[at].data_type == DataType::Timestamp)
            .collect();
        if stamps.is_empty() {
            return None;
        }
        let versions = self.versions.read();
        let live = versions.iter().filter(|(_, e)| !e.version.is_deleted());
        for (&row_id, entry) in live {
            for &at in &stamps {
                // A row written before the column was added reads its default, holding nothing
                let absent;
                let (value, held) = match entry.version.data.get(at) {
                    Some(value) => (value, value.data_type()),
                    None => {
                        absent = super::table::absent_cell(&schema.columns[at]);
                        (&absent, DataType::Null)
                    }
                };
                if let Some(t) = crate::core::value::unstored_timestamp(value) {
                    return Some((row_id, at, held, t));
                }
            }
        }
        None
    }

    /// Casts column `column` of every retained version to its type in
    /// `schema`, with the new objects of the indexes over it, aside from the
    /// store, the indexes only when `retyped`. The table is closed, so
    /// nothing changes until `publish_cast`. A unique index the cast rows
    /// do not fit refuses the change. `leap_seconds` is
    /// `Value::coerce_to_type_logged`'s
    pub fn prepare_cast(
        &self,
        column: usize,
        schema: CompactArc<Schema>,
        retyped: bool,
        leap_seconds: bool,
    ) -> Result<HotCast, Error> {
        debug_assert!(is_closed(self.layout()), "cast prepared on an open table");
        let target = schema.columns[column].data_type;
        let cast_as = |values: &[Value], hidden: bool| -> Option<CompactArc<[Value]>> {
            let value = values.get(column)?;
            if value.data_type() == target {
                return None;
            }
            let mut moved = values.to_vec();
            moved[column] = match value.coerce_to_type_logged(target, leap_seconds) {
                // A version no current row reads takes NULL, as its sealed copy does
                Value::Timestamp(t) if hidden && !crate::core::value::timestamp_fits(&t) => {
                    Value::Null(target)
                }
                cast => cast,
            };
            Some(CompactArc::from(moved))
        };
        let hide = |values: &[Value]| cast_as(values, true);
        let versions = self.versions.read().clone();
        let mut heads = Vec::with_capacity(versions.len());
        let mut slots = Vec::new();
        {
            let arena = self.arena.read_guard();
            for (&row_id, entry) in versions.iter() {
                let deleted = entry.version.is_deleted();
                let in_arena = unpack_arena_idx(entry.arena_idx)
                    .filter(|&idx| arena.meta().get(idx).is_some_and(|meta| meta.txn_id != 0));
                let moved = match in_arena {
                    Some(idx) => {
                        let moved = cast_as(&arena.data()[idx], deleted);
                        if let Some(moved) = &moved {
                            slots.push((idx, CompactArc::clone(moved)));
                        }
                        moved
                    }
                    None => cast_as(entry.version.data.as_slice(), deleted),
                };
                let history = entry
                    .prev
                    .as_ref()
                    .and_then(|prev| relayout_history(prev, &hide));
                heads.push(CastHead {
                    row_id,
                    changed: moved.is_some() || history.is_some(),
                    data: moved
                        .map(Row::from_arc)
                        .unwrap_or_else(|| entry.version.data.clone()),
                    deleted,
                    history,
                });
            }
        }
        let mut indexes = Vec::new();
        for index in self.get_all_indexes() {
            if !retyped || !index.column_ids().contains(&(column as i32)) {
                continue;
            }
            let meta = crate::storage::mvcc::persistence::IndexMetadata {
                name: index.name().to_string(),
                table_name: self.table_name.to_string(),
                column_names: index.column_names().to_vec(),
                column_ids: index.column_ids().to_vec(),
                data_types: index
                    .column_ids()
                    .iter()
                    .zip(index.data_types())
                    .map(|(&id, &data_type)| {
                        if id == column as i32 {
                            target
                        } else {
                            data_type
                        }
                    })
                    .collect(),
                is_unique: index.is_unique(),
                index_type: index.index_type(),
                hnsw_m: index.hnsw_m(),
                hnsw_ef_construction: index.hnsw_ef_construction(),
                hnsw_ef_search: index.default_ef_search().map(|v| v as u16),
                hnsw_distance_metric: index.hnsw_distance_metric(),
                identity: self.index_identity(index.name()),
            };
            let rebuilt = self
                .index_object(&meta, &schema, heads.len())
                .ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "index '{}' cannot hold column '{}' as {:?}",
                        meta.name, schema.columns[column].name, target
                    ))
                })?;
            let ids: Vec<usize> = meta.column_ids.iter().map(|&id| id as usize).collect();
            let entries: Vec<(i64, Vec<Value>)> = heads
                .iter()
                .filter(|head| !head.deleted)
                .map(|head| {
                    let values = ids
                        .iter()
                        .map(|&id| head.data.get(id).cloned().unwrap_or(Value::Null(target)))
                        .collect();
                    (head.row_id, values)
                })
                .collect();
            let refs: Vec<(i64, &[Value])> = entries
                .iter()
                .map(|(row_id, values)| (*row_id, values.as_slice()))
                .collect();
            rebuilt.add_batch_slice(&refs)?;
            indexes.push((meta.name, rebuilt));
        }
        Ok(HotCast {
            schema,
            heads,
            arena: slots,
            indexes,
        })
    }

    /// Publishes a cast `prepare_cast` built: the rows, their history and
    /// the schema under the one versions lock, then the index objects, a
    /// reader that trusts an index's order standing down across the swap.
    /// The layout moves on, so no layout stands for two schemas
    pub fn publish_cast(&self, cast: HotCast) {
        debug_assert!(is_closed(self.layout()), "cast published on an open table");
        let _history = self.begin_history_event();
        let HotCast {
            schema,
            heads,
            arena,
            indexes,
        } = cast;
        // The history's keys keep the old type: older views leave the indexes
        self.note_index_removal();
        self.publishing.fetch_add(1, Ordering::SeqCst);
        {
            let mut versions = self.versions.write();
            self.arena.replace_rows(arena);
            for head in heads.into_iter().filter(|head| head.changed) {
                if let Some(entry) = versions.get_mut(head.row_id) {
                    entry.version.data = head.data;
                    if let Some(history) = head.history {
                        entry.prev = Some(history);
                    }
                }
            }
            *self.schema.write() = schema;
            self.layout.fetch_add(2, Ordering::AcqRel);
        }
        // The bounds ANALYZE took hold the old values
        *self.zone_maps.write() = None;
        let replaced: Vec<Arc<dyn Index>> = {
            let mut current = self.indexes.write();
            let replaced = indexes
                .into_iter()
                .filter_map(|(name, index)| match current.get_mut(&name) {
                    Some(entry) => Some(std::mem::replace(&mut entry.index, index)),
                    None => {
                        current.insert(name, IndexEntry::new(index));
                        None
                    }
                })
                .collect();
            self.note_unique_set(&current);
            replaced
        };
        self.publish_epoch.fetch_add(1, Ordering::SeqCst);
        self.index_epoch.fetch_add(2, Ordering::SeqCst);
        self.publishing.fetch_sub(1, Ordering::SeqCst);
        drop(replaced);
    }
}
