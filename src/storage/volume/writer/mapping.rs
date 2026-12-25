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

use crate::common::names::eq_names;
use crate::core::{Schema, Value};

use super::FrozenVolume;

/// Source for a single schema column when reading from a frozen volume.
/// Precomputed once per volume per scan, then used for every row.
#[derive(Clone)]
pub enum ColSource {
    /// Schema column maps to this volume column index.
    Volume(usize),
    /// Schema column was added after this volume was sealed.
    /// Use this default value (NULL or DEFAULT from ALTER TABLE).
    Default(Value),
}

/// Precomputed mapping from current schema to a frozen volume's columns.
/// Computed once per volume per scan. Eliminates per-row name lookups.
#[derive(Clone)]
pub struct ColumnMapping {
    /// For each schema column position, how to get the value.
    pub sources: Vec<ColSource>,
    /// The schema's column names, by position, so a column named in a
    /// filter resolves through `sources` rather than by name in the volume,
    /// which may still hold a dropped column of that name, or a renamed
    /// column under its old name. Empty when the names match by position
    pub names: Vec<crate::common::SmartString>,
    /// True when every schema column maps 1:1 to the same volume column
    /// in the same order. When true, callers can skip the mapping and
    /// use get_row()/get_row_projected() directly.
    pub is_identity: bool,
}

impl ColumnMapping {
    /// The volume column a filter's column name stands for under the
    /// schema this mapping was computed for: by name in the volume when
    /// the mapping is the identity, through `sources` otherwise, since the
    /// volume may still hold a dropped column of the same name. None for a
    /// column the volume does not hold
    pub fn volume_column(&self, volume: &FrozenVolume, name: &str) -> Option<usize> {
        if self.names.is_empty() {
            return volume.column_index(name);
        }
        let position = self.names.iter().position(|n| eq_names(n.as_str(), name))?;
        match self.sources.get(position)? {
            ColSource::Volume(v) => Some(*v),
            ColSource::Default(_) => None,
        }
    }
}

/// The drop-list name under which a rename's schema version is kept: a
/// byte no column name can hold, then the rename's ordinal in the rename
/// list. It never matches a column, and it is short whatever the names
pub fn rename_marker(ordinal: usize) -> String {
    format!("\0{ordinal}")
}

/// The drop-list name under which a column added as `name` is kept with
/// the schema version of the add: a volume sealed before it holds no value
/// of the column, whatever column of the name it holds
pub fn add_marker(name: &str) -> String {
    format!("\0+{}", name.to_lowercase())
}

/// The drop-list name under which the log position the manifest's renames
/// and drops reach is kept
pub const DDL_LSN_MARKER: &str = "\0lsn";

/// A change of the schema since a volume was sealed
enum SchemaEvent<'a> {
    Renamed { old: &'a str, new: &'a str },
    Dropped(&'a str),
    Added(&'a str),
}

/// The schema changes made after `volume_schema_version`, newest first,
/// or None when a rename carries no version marker (recorded before the
/// markers existed), in which case the history has no order to walk
fn schema_events_since<'a>(
    volume_schema_version: u64,
    dropped_columns: &'a [(crate::common::SmartString, u64)],
    column_renames: &'a [(crate::common::SmartString, crate::common::SmartString)],
) -> Option<Vec<(u64, usize, SchemaEvent<'a>)>> {
    let mut events = Vec::new();
    for (ordinal, (old, new)) in column_renames.iter().enumerate() {
        let marker = rename_marker(ordinal);
        let (_, version) = dropped_columns
            .iter()
            .find(|(name, _)| name.as_str() == marker)?;
        if *version > volume_schema_version {
            events.push((
                *version,
                ordinal,
                SchemaEvent::Renamed {
                    old: old.as_str(),
                    new: new.as_str(),
                },
            ));
        }
    }
    for (order, (name, version)) in dropped_columns.iter().enumerate() {
        if *version <= volume_schema_version {
            continue;
        }
        if let Some(added) = name.strip_prefix("\0+") {
            events.push((*version, order, SchemaEvent::Added(added)));
        } else if !name.starts_with('\0') {
            events.push((*version, order, SchemaEvent::Dropped(name.as_str())));
        }
    }
    events.sort_by_key(|event| std::cmp::Reverse((event.0, event.1)));
    Some(events)
}

/// The volume column a schema column stands for, or None when the
/// column's identity began after the seal (it was added under the name, a
/// drop ended the identity that carried the name, or the name never
/// reached the volume). The name is walked back through the changes since
/// the seal, newest first: a rename into the name takes the name it had
/// before, an add or a drop of the name ends the walk
fn source_before_changes<'a>(
    name_now: &'a str,
    events: &[(u64, usize, SchemaEvent<'a>)],
    volume: &FrozenVolume,
) -> Option<usize> {
    let mut name = name_now;
    for (_, _, event) in events {
        match event {
            SchemaEvent::Renamed { old, new } if eq_names(new, name) => name = old,
            SchemaEvent::Dropped(gone) | SchemaEvent::Added(gone) if eq_names(gone, name) => {
                return None
            }
            _ => {}
        }
    }
    volume.column_index(name)
}

/// The resolution used before renames carried a version: one rename
/// record back, the renamed column's old slot taking precedence over a
/// column that reuses the name, and a name dropped at or after the seal
/// resolving to nothing
fn source_without_order(
    name_now: &str,
    volume_schema_version: u64,
    dropped_columns: &[(crate::common::SmartString, u64)],
    column_renames: &[(crate::common::SmartString, crate::common::SmartString)],
    volume: &FrozenVolume,
) -> Option<usize> {
    let was_dropped = dropped_columns
        .iter()
        .any(|(d, drop_ver)| d.as_str() == name_now && volume_schema_version <= *drop_ver);
    if was_dropped {
        return None;
    }
    column_renames
        .iter()
        .find(|(_, new)| new.as_str() == name_now)
        .and_then(|(old, _)| volume.column_index(old.as_str()))
        .or_else(|| volume.column_index(name_now))
}

/// Compute column mapping from current schema to a frozen volume.
/// Handles renames (via column_renames fallback) and drops.
/// `volume_schema_version` is the schema epoch when the volume was created.
/// For dropped columns, only volumes created before or at the drop are masked.
/// Callers should use SegmentManager::get_volume_mapping() which caches the result.
/// A column the volume holds in another type than the schema's is an error,
/// never a default
pub fn compute_column_mapping_with_drops(
    schema: &Schema,
    volume: &FrozenVolume,
    dropped_columns: &[(crate::common::SmartString, u64)],
    volume_schema_version: u64,
    column_renames: &[(crate::common::SmartString, crate::common::SmartString)],
) -> crate::core::Result<ColumnMapping> {
    column_mapping(
        schema,
        volume,
        dropped_columns,
        volume_schema_version,
        column_renames,
        false,
    )
}

/// The mapping a type change's rewrite reads a volume through: a column
/// whose physical type differs from its schema type reads its own cells,
/// which the transfer casts
pub fn compute_rewrite_mapping(
    schema: &Schema,
    volume: &FrozenVolume,
    dropped_columns: &[(crate::common::SmartString, u64)],
    volume_schema_version: u64,
    column_renames: &[(crate::common::SmartString, crate::common::SmartString)],
) -> crate::core::Result<ColumnMapping> {
    column_mapping(
        schema,
        volume,
        dropped_columns,
        volume_schema_version,
        column_renames,
        true,
    )
}

/// The columns of `schema` that stand, through the history, for a column of
/// `volume` held in another type, by schema position
pub fn retyped_columns(
    schema: &Schema,
    volume: &FrozenVolume,
    dropped_columns: &[(crate::common::SmartString, u64)],
    volume_schema_version: u64,
    column_renames: &[(crate::common::SmartString, crate::common::SmartString)],
) -> crate::core::Result<Vec<usize>> {
    let mapping = compute_rewrite_mapping(
        schema,
        volume,
        dropped_columns,
        volume_schema_version,
        column_renames,
    )?;
    Ok(mapping
        .sources
        .iter()
        .zip(&schema.columns)
        .enumerate()
        .filter(|(_, (source, column))| match source {
            ColSource::Volume(idx) => volume
                .meta
                .column_types
                .get(*idx)
                .is_some_and(|&physical| physical != column.data_type),
            ColSource::Default(_) => false,
        })
        .map(|(position, _)| position)
        .collect())
}

/// The first column of `schema` whose reading in `volume` turns on a drop's
/// version: a name it held since the seal was also dropped, and the volume
/// holds one of those names. Builds before 0.4.2 restarted the version on
/// reopen, so such a drop is in no known order against the seal
pub fn reading_turns_on_a_drop<'a>(
    schema: &'a Schema,
    volume: &FrozenVolume,
    dropped_columns: &[(crate::common::SmartString, u64)],
    volume_schema_version: u64,
    column_renames: &[(crate::common::SmartString, crate::common::SmartString)],
) -> Option<&'a str> {
    let dropped = |name: &str| {
        dropped_columns
            .iter()
            .any(|(d, _)| eq_names(d.as_str(), name))
    };
    let events = schema_events_since(volume_schema_version, dropped_columns, column_renames)?;
    schema.columns.iter().find_map(|col| {
        let mut name = col.name_lower.as_str();
        let mut turns = dropped(name);
        let mut held = volume.column_index(name).is_some();
        for (_, _, event) in &events {
            if let SchemaEvent::Renamed { old, new } = event
                && eq_names(new, name)
            {
                name = old;
                turns |= dropped(name);
                held |= volume.column_index(name).is_some();
            }
        }
        (turns && held).then_some(col.name.as_str())
    })
}

fn column_mapping(
    schema: &Schema,
    volume: &FrozenVolume,
    dropped_columns: &[(crate::common::SmartString, u64)],
    volume_schema_version: u64,
    column_renames: &[(crate::common::SmartString, crate::common::SmartString)],
    rewrite: bool,
) -> crate::core::Result<ColumnMapping> {
    let mut sources = Vec::with_capacity(schema.columns.len());
    let mut is_identity = schema.columns.len() == volume.columns.len();
    // Track which volume column indices are already claimed. Prevents two
    // schema columns from binding to the same physical column (e.g., after
    // RENAME a→b then ADD COLUMN a, both "b" via rename and "a" via direct
    // match would hit the same old physical column without this guard).
    let mut used_vol_indices = smallvec::SmallVec::<[usize; 16]>::new();
    let events = schema_events_since(volume_schema_version, dropped_columns, column_renames);

    for (pos, col) in schema.columns.iter().enumerate() {
        let vol_idx = match &events {
            Some(events) => source_before_changes(&col.name_lower, events, volume),
            None => source_without_order(
                &col.name_lower,
                volume_schema_version,
                dropped_columns,
                column_renames,
                volume,
            ),
        };
        if let Some(vol_idx) = vol_idx.filter(|idx| !used_vol_indices.contains(idx)) {
            let physical = volume.meta.column_types.get(vol_idx).copied();
            if physical != Some(col.data_type) && !rewrite {
                return Err(crate::core::Error::internal(format!(
                    "column '{}' of table '{}' is held as {:?} in a volume and is {:?} in the schema",
                    col.name, schema.table_name, physical, col.data_type
                )));
            }
            if is_identity && vol_idx != pos {
                is_identity = false;
            }
            used_vol_indices.push(vol_idx);
            sources.push(ColSource::Volume(vol_idx));
        } else {
            // Column not in volume (added after seal, or dropped+re-added)
            is_identity = false;
            if let Some(ref default_val) = col.default_value {
                sources.push(ColSource::Default(default_val.clone()));
            } else {
                sources.push(ColSource::Default(Value::Null(col.data_type)));
            }
        }
    }

    // The names travel with the mapping when a filter's column name may
    // not resolve by name in the volume: the schema differs in shape, or a
    // column was renamed in place (two renames can swap names and leave
    // every column where it was)
    let names_match = is_identity
        && schema
            .columns
            .iter()
            .zip(volume.meta.column_names.iter())
            .all(|(col, name)| eq_names(&col.name, name));
    let names = if names_match {
        Vec::new()
    } else {
        schema
            .columns
            .iter()
            .map(|col| crate::common::SmartString::from(col.name.as_str()))
            .collect()
    };
    Ok(ColumnMapping {
        sources,
        names,
        is_identity,
    })
}
