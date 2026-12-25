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

//! Volume writer: freezes in-memory rows into a column-major frozen volume.
//!
//! The freeze operation takes a set of rows (from the hot buffer or snapshot
//! recovery) and converts them to column-major storage with zone maps and
//! pre-computed aggregate stats. This is done by a background thread during
//! the seal operation.

use crate::core::Value;

use super::column::{self, ColumnData};
use super::{format, group_cache, io, merge, secondary, v5};

mod blocks;
mod builder;
mod file;
mod frozen;
mod lazy;
mod mapping;
mod metadata;
mod unique;

pub(crate) use blocks::SearchTexts;
pub use blocks::{CompressedBlockStore, ScanReads, SharedDict};
pub(crate) use builder::Accumulators;
pub use builder::{TypedCells, VolumeBuilder};
pub(crate) use file::read_exact_at;
pub use file::VolumeFile;
pub use frozen::{FrozenVolume, RowReader};
pub use lazy::{LazyColumns, LazyColumnsIter};
pub use mapping::{
    add_marker, compute_column_mapping_with_drops, compute_rewrite_mapping,
    reading_turns_on_a_drop, rename_marker, retyped_columns, ColSource, ColumnMapping,
    DDL_LSN_MARKER,
};
pub(crate) use metadata::BloomPlace;
pub use metadata::{FileIdentity, LocatorPlace, VolumeBlooms, VolumeMeta};
pub(crate) use unique::{
    sort_unique_entries, unique_cell_hash, unique_entry, unique_key_hash, UniqueEntry,
};
pub use unique::{UniqueCandidates, UniqueIndexes};

/// Global eviction epoch. Updated by MVCCEngine::evict_idle_volumes(),
/// read by VolumeScanner to stamp last_access_epoch correctly.
/// Using a global avoids threading the epoch through every scan path.
pub static GLOBAL_EVICTION_EPOCH: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// The timestamp value the stored word `code` stands for, as
/// `ColumnData::get_value` reads it
pub(crate) fn timestamp_value(code: i64) -> Value {
    Value::Timestamp(crate::core::value::timestamp_of_code(code))
}

/// The row groups of `group_rows` rows each over `columns`, with their
/// zone maps for pruning; none for a volume of one group
pub(crate) fn row_groups_of(
    columns: &[ColumnData],
    row_count: usize,
    group_rows: usize,
) -> Vec<super::column::RowGroupMeta> {
    if row_count <= group_rows {
        return Vec::new();
    }
    (0..row_count)
        .step_by(group_rows)
        .map(|start| {
            let end = (start + group_rows).min(row_count);
            super::column::RowGroupMeta {
                start_idx: start as u32,
                end_idx: end as u32,
                zone_maps: columns
                    .iter()
                    .map(|col| col.zone_map_for_range(start, end))
                    .collect(),
            }
        })
        .collect()
}

/// Positions of `ids` sorted by id
pub(crate) fn row_order_of(ids: &[i64]) -> Box<[u32]> {
    let mut order: Vec<u32> = (0..ids.len() as u32).collect();
    order.sort_unstable_by_key(|&i| ids[i as usize]);
    order.into_boxed_slice()
}
#[cfg(test)]
mod tests;
