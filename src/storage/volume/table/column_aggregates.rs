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

//! SUM, MIN and MAX of one whole column.

use super::*;

/// Adds the cells of `col` at `rows` to a run of `total`, and the magnitudes
/// of FLOAT ones with `MAGNITUDES`
fn add_cells<const MAGNITUDES: bool>(
    total: &mut SumAccumulator,
    col: &super::column::ColumnData,
    rows: impl Iterator<Item = usize>,
    as_float: bool,
) {
    use super::column::ColumnData;
    let add_float = |run: &mut SumAccumulator, v: f64| match MAGNITUDES {
        true => run.add_float_in_run(v),
        false => run.add_float_in_bounded_run(v),
    };
    match col {
        ColumnData::Int64 { values, nulls } if as_float => {
            add_run(total, values, nulls, rows, |run, v| {
                add_float(run, v as f64)
            })
        }
        ColumnData::Int64 { values, nulls } => {
            add_run(total, values, nulls, rows, SumAccumulator::add_int)
        }
        ColumnData::Float64 { values, nulls } => add_run(total, values, nulls, rows, add_float),
        _ => {}
    }
}

/// Adds the cells of `values` at `rows` that are not NULL. Out of line, with
/// the run in a local, so the sum stays in registers
#[inline(never)]
fn add_run<T: Copy>(
    total: &mut SumAccumulator,
    values: &[T],
    nulls: &[bool],
    rows: impl Iterator<Item = usize>,
    add: impl Fn(&mut SumAccumulator, T),
) {
    let mut run = *total;
    for i in rows {
        if !nulls[i] {
            add(&mut run, values[i]);
        }
    }
    *total = run;
}

impl SegmentedTable {
    pub(super) fn sum_column_impl(
        &self,
        col_idx: usize,
        deadline: Deadline,
    ) -> Result<Option<SumAccumulator>> {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::note_read("seg.sum_column");
        // The volume stats count rows a snapshot or a view may not see
        self.newest_across_seals(|generation| {
            let cut = self.read_cut();
            // Resolve column name for per-volume physical index lookup.
            let schema = self.hot.schema();
            // Column resolution uses mapping (handles renames/drops) not col_name.

            // SUM adds INTEGER and FLOAT values only, and a value reads as the
            // type its column declares; over volumes a column of any other
            // type is left to the rows, whose values the sum refuses
            let declared = schema.columns.get(col_idx).map(|c| c.data_type);
            let numbers = matches!(declared, Some(DataType::Integer) | Some(DataType::Float));
            if !numbers && self.segment_mgr.has_segments() {
                return Ok(Some(None));
            }
            let hot_result = self.hot.sum_column(col_idx, deadline)?;
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::volume::hot_and_cold_reads_split();

            if !self.segment_mgr.has_segments() {
                return Ok((!self.seal_moved(generation)).then_some(hot_result));
            }

            // During seal, hot+cold overlap — can't reliably sum
            if self.segment_mgr.seal_overlap() > 0 {
                return Ok(Some(None));
            }

            let Some(mut total) = hot_result else {
                return Ok(Some(None));
            };

            // A seal that began after the first look
            if !numbers {
                return Ok(Some(None));
            }
            let as_float = declared == Some(DataType::Float);

            // The default stands for `rows` values in a schema-evolved volume
            // missing this column (added via ALTER TABLE ADD COLUMN)
            let default_val = self.column_default(col_idx);
            let add_default = |sum: &mut SumAccumulator, rows: u64| match &default_val {
                Value::Integer(v) => {
                    sum.add_parts(*v as i128 * rows as i128, 0.0, false, false, rows)
                }
                Value::Float(v) => {
                    let parts = (0, v * rows as f64, v.abs() * rows as f64);
                    sum.add_bounded_parts(parts, true, !v.is_finite(), rows)
                }
                _ => {}
            };

            // Stats fast path is only safe when there are no tombstones AND no
            // overlapping row_ids between volumes. After UPDATE + seal, tombstones
            // are cleared but overlap remains (two volumes share the same row_id).
            // Compare raw vs deduped count to detect this (cached, O(1)).
            let can_use_stats = self.segment_mgr.is_tombstone_set_empty()
                && !self.segment_mgr.has_dead_copies()
                && !self.segment_mgr.has_pending_tombstones(self.txn_id())
                && self.segment_mgr.total_row_count() == self.segment_mgr.deduped_row_count()?;

            if can_use_stats {
                // Fast path: use pre-computed volume stats, which keep the
                // exact integer part. Use segments_raw (metadata only, no
                // cold volume reload).
                let segs = self.segment_mgr.segments_raw();
                if self.seal_moved(generation) {
                    return Ok(None);
                }
                let mut cold = SumAccumulator::default();
                let mut stats_cover = true;
                for cs in segs.values() {
                    let mapping = &cs.mapping;
                    let phys = if col_idx < mapping.sources.len() {
                        match &mapping.sources[col_idx] {
                            super::writer::ColSource::Volume(vi) => Some(*vi),
                            super::writer::ColSource::Default(_) => None,
                        }
                    } else {
                        None
                    };
                    if let Some(pi) = phys {
                        if !cs.volume.meta.add_stats_sum(pi, as_float, &mut cold) {
                            stats_cover = false;
                            break;
                        }
                    } else {
                        add_default(&mut cold, cs.volume.meta.row_count as u64);
                    }
                }
                if stats_cover {
                    total.merge(&cold);
                    self.check_cold()?;
                    return Ok(Some(Some(total)));
                }
            }

            // Tombstones exist: scan columnar data with dedup (avoids full Row materialization)
            let mut hot_skip: KeySet<i64> =
                KeySet::with_capacity_and_hasher(10_000, Default::default());
            let (tombstones_arc, volumes) = self.cold_view(&mut hot_skip, false)?;
            if self.seal_moved(generation) {
                return Ok(None);
            }

            let hidden =
                Self::hidden_in(tombstones_arc, hot_skip, volumes.iter().map(|(_, cs)| cs));

            for (_, cs) in volumes.iter() {
                let vol = &cs.volume;
                let shown = ShownRows(self.shown_rows(cs, &hidden, &cut, deadline)?);
                let mut start = None;
                for mut rows in row_groups(0..vol.meta.row_count) {
                    deadline.charge(DeadlineSite::StorageAggregate, rows.len())?;
                    start = rows.find(|&i| shown.has(i));
                    if start.is_some() {
                        break;
                    }
                }
                let Some(start) = start else {
                    continue;
                };
                let mapping = &cs.mapping;
                let phys = if col_idx < mapping.sources.len() {
                    match &mapping.sources[col_idx] {
                        super::writer::ColSource::Volume(vi) => Some(*vi),
                        super::writer::ColSource::Default(_) => None,
                    }
                } else {
                    None
                };
                let column = phys.map(|pi| vol.columns.get(pi)).transpose()?;
                // The volume's bounds stand for its rows' magnitudes; without
                // them the rows add their own
                let bound = phys
                    .and_then(|pi| vol.meta.stats.columns.get(pi))
                    .filter(|stats| !stats.unbounded())
                    .map(|stats| stats.magnitude_bound());
                if let (true, Some(bound)) = (as_float, bound) {
                    total.add_bounded_parts((0, 0.0, bound), false, false, 0);
                }
                for rows in row_groups(start..vol.meta.row_count) {
                    deadline.charge(DeadlineSite::StorageAggregate, rows.len())?;
                    let cells = rows.clone().filter(|&i| shown.has(i));
                    match column {
                        Some(col) if as_float && bound.is_none() => {
                            add_cells::<true>(&mut total, col, cells, as_float)
                        }
                        Some(col) => add_cells::<false>(&mut total, col, cells, as_float),
                        None => cells.for_each(|_| add_default(&mut total, 1)),
                    }
                    total.settle_run(|| match column {
                        Some(
                            col @ crate::storage::volume::column::ColumnData::Float64 {
                                values, ..
                            },
                        ) => rows
                            .clone()
                            .any(|i| shown.has(i) && !col.is_null(i) && !values[i].is_finite()),
                        _ => false,
                    });
                }
            }
            self.check_cold()?;
            Ok(Some(Some(total)))
        })
    }

    pub(super) fn min_column_impl(
        &self,
        col_idx: usize,
        deadline: Deadline,
    ) -> Result<Option<Option<Value>>> {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::note_read("seg.min_column");
        self.newest_across_seals(|generation| {
            let cut = self.read_cut();
            let hot_result = self.hot.min_column(col_idx, deadline)?;
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::volume::hot_and_cold_reads_split();

            if !self.segment_mgr.has_segments() {
                return Ok((!self.seal_moved(generation)).then_some(hot_result));
            }

            if self.segment_mgr.seal_overlap() > 0 || !self.bounds_order(Some(col_idx)) {
                return Ok(Some(None));
            }

            let Some(hot_min) = hot_result else {
                return Ok(Some(None));
            };

            // Column resolution uses mapping (handles renames/drops) not col_name.
            let default_val = self.column_default(col_idx);
            let has_non_null_default = !default_val.is_null();

            let can_use_stats = self.segment_mgr.is_tombstone_set_empty()
                && !self.segment_mgr.has_dead_copies()
                && !self.segment_mgr.has_pending_tombstones(self.txn_id())
                && self.segment_mgr.total_row_count() == self.segment_mgr.deduped_row_count()?;

            // A stats pass cut short leaves the minimum of the volumes it read
            let mut overall_min = hot_min;
            if can_use_stats {
                // Fast path: use pre-computed volume stats (zone map min)
                let segs = self.segment_mgr.segments_raw();
                if self.seal_moved(generation) {
                    return Ok(None);
                }
                let mut stats_cover = true;
                for cs in segs.values() {
                    let vol = &cs.volume;
                    let mapping = &cs.mapping;
                    let phys = if col_idx < mapping.sources.len() {
                        match &mapping.sources[col_idx] {
                            super::writer::ColSource::Volume(vi) => Some(*vi),
                            super::writer::ColSource::Default(_) => None,
                        }
                    } else {
                        None
                    };
                    let vol_min = if let Some(pi) = phys {
                        let Some(least) = vol.meta.stats_min(pi) else {
                            stats_cover = false;
                            break;
                        };
                        least
                    } else if has_non_null_default && vol.meta.row_count > 0 {
                        Some(&default_val)
                    } else {
                        None
                    };
                    if let Some(vm) = vol_min {
                        match &overall_min {
                            None => overall_min = Some(vm.clone()),
                            Some(current) => {
                                if let Ok(std::cmp::Ordering::Less) = vm.compare(current) {
                                    overall_min = Some(vm.clone());
                                }
                            }
                        }
                    }
                }
                if stats_cover {
                    self.check_cold()?;
                    return Ok(Some(Some(overall_min)));
                }
            }

            // Scan columnar data with dedup (typed direct access, no Value
            // alloc). Zone maps prune the volumes that cannot hold a better
            // candidate: the visible minimum is at least the zone minimum
            let mut hot_skip: KeySet<i64> =
                KeySet::with_capacity_and_hasher(10_000, Default::default());
            let (tombstones_arc, volumes) = self.cold_view(&mut hot_skip, false)?;
            if self.seal_moved(generation) {
                return Ok(None);
            }
            let hidden =
                Self::hidden_in(tombstones_arc, hot_skip, volumes.iter().map(|(_, cs)| cs));

            for (_, cs) in volumes.iter() {
                let vol = &cs.volume;
                let mapping = &cs.mapping;
                let phys = if col_idx < mapping.sources.len() {
                    match &mapping.sources[col_idx] {
                        super::writer::ColSource::Volume(vi) => Some(*vi),
                        super::writer::ColSource::Default(_) => None,
                    }
                } else {
                    None
                };

                // Zone-map pruning: skip this volume if its min cannot beat current best
                if let Some(ref current_best) = overall_min
                    && let Some(pi) = phys
                    && pi < vol.meta.zone_maps.len()
                {
                    let zm = &vol.meta.zone_maps[pi];
                    if !zm.min.is_null()
                        && let Ok(std::cmp::Ordering::Greater | std::cmp::Ordering::Equal) =
                            zm.min.compare(current_best)
                    {
                        // Volume's min >= current best: no row in this volume
                        // can improve the result. If column is missing (phys=None)
                        // we still need to check default below.
                        continue;
                    }
                }

                let row_ids = vol.row_ids()?;
                let shown = ShownRows(self.shown_rows(cs, &hidden, &cut, deadline)?);
                // Typed direct scan: compare on primitive types to avoid Value alloc
                if let Some(pi) = phys {
                    let col = vol.columns.get(pi)?;
                    match col {
                        crate::storage::volume::column::ColumnData::Int64 { values, nulls } => {
                            let mut best_i64 = match &overall_min {
                                Some(Value::Integer(v)) => Some(*v),
                                None => None,
                                _ => {
                                    // Type mismatch: fall through to generic path
                                    self.min_column_scan_generic(
                                        row_ids,
                                        &shown,
                                        col,
                                        &mut overall_min,
                                        deadline,
                                    )?;
                                    continue;
                                }
                            };
                            for rows in row_groups(0..vol.meta.row_count) {
                                deadline.charge(DeadlineSite::StorageAggregate, rows.len())?;
                                for i in rows {
                                    if nulls[i] || !shown.has(i) {
                                        continue;
                                    }
                                    let v = values[i];
                                    if best_i64.is_none() || v < best_i64.unwrap_or(i64::MAX) {
                                        best_i64 = Some(v);
                                    }
                                }
                            }
                            if let Some(v) = best_i64 {
                                overall_min = Some(Value::Integer(v));
                            }
                        }
                        crate::storage::volume::column::ColumnData::Float64 { values, nulls } => {
                            let mut best_f64 = match &overall_min {
                                Some(Value::Float(v)) => Some(*v),
                                None => None,
                                _ => {
                                    self.min_column_scan_generic(
                                        row_ids,
                                        &shown,
                                        col,
                                        &mut overall_min,
                                        deadline,
                                    )?;
                                    continue;
                                }
                            };
                            for rows in row_groups(0..vol.meta.row_count) {
                                deadline.charge(DeadlineSite::StorageAggregate, rows.len())?;
                                for i in rows {
                                    if nulls[i] || !shown.has(i) {
                                        continue;
                                    }
                                    let v = values[i];
                                    if best_f64.is_none_or(|b| compare_floats(v, b).is_lt()) {
                                        best_f64 = Some(v);
                                    }
                                }
                            }
                            if let Some(v) = best_f64 {
                                overall_min = Some(Value::Float(v));
                            }
                        }
                        crate::storage::volume::column::ColumnData::TimestampWords {
                            values,
                            nulls,
                        } => {
                            let mut best_nanos: Option<i64> = match &overall_min {
                                Some(Value::Timestamp(dt)) => {
                                    Some(crate::core::value::timestamp_code(dt).unwrap_or(i64::MAX))
                                }
                                None => None,
                                _ => {
                                    self.min_column_scan_generic(
                                        row_ids,
                                        &shown,
                                        col,
                                        &mut overall_min,
                                        deadline,
                                    )?;
                                    continue;
                                }
                            };
                            for rows in row_groups(0..vol.meta.row_count) {
                                deadline.charge(DeadlineSite::StorageAggregate, rows.len())?;
                                for i in rows {
                                    if nulls[i] || !shown.has(i) {
                                        continue;
                                    }
                                    let v = values[i];
                                    if best_nanos.is_none() || v < best_nanos.unwrap_or(i64::MAX) {
                                        best_nanos = Some(v);
                                    }
                                }
                            }
                            if let Some(code) = best_nanos {
                                overall_min = Some(super::writer::timestamp_value(code));
                            }
                        }
                        _ => {
                            // Dictionary, Boolean, Bytes: use generic get_value path
                            self.min_column_scan_generic(
                                row_ids,
                                &shown,
                                col,
                                &mut overall_min,
                                deadline,
                            )?;
                        }
                    }
                } else if has_non_null_default {
                    // Column missing from this volume (ALTER TABLE ADD COLUMN):
                    // every visible row has the default value
                    let has_visible = self.shows_any_row(cs, row_ids, &hidden, &cut, deadline)?;
                    if has_visible {
                        match &overall_min {
                            None => overall_min = Some(default_val.clone()),
                            Some(current) => {
                                if let Ok(std::cmp::Ordering::Less) = default_val.compare(current) {
                                    overall_min = Some(default_val.clone());
                                }
                            }
                        }
                    }
                }
            }
            self.check_cold()?;
            Ok(Some(Some(overall_min)))
        })
    }

    pub(super) fn max_column_impl(
        &self,
        col_idx: usize,
        deadline: Deadline,
    ) -> Result<Option<Option<Value>>> {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::note_read("seg.max_column");
        self.newest_across_seals(|generation| {
            let cut = self.read_cut();
            let hot_result = self.hot.max_column(col_idx, deadline)?;
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::volume::hot_and_cold_reads_split();

            if !self.segment_mgr.has_segments() {
                return Ok((!self.seal_moved(generation)).then_some(hot_result));
            }

            if self.segment_mgr.seal_overlap() > 0 || !self.bounds_order(Some(col_idx)) {
                return Ok(Some(None));
            }

            let Some(hot_max) = hot_result else {
                return Ok(Some(None));
            };

            // Column resolution uses mapping (handles renames/drops) not col_name.
            let default_val = self.column_default(col_idx);
            let has_non_null_default = !default_val.is_null();

            let can_use_stats = self.segment_mgr.is_tombstone_set_empty()
                && !self.segment_mgr.has_dead_copies()
                && !self.segment_mgr.has_pending_tombstones(self.txn_id())
                && self.segment_mgr.total_row_count() == self.segment_mgr.deduped_row_count()?;

            // A stats pass cut short leaves the maximum of the volumes it read
            let mut overall_max = hot_max;
            if can_use_stats {
                // Fast path: use pre-computed volume stats (zone map max)
                // Use segments_raw (metadata only, no cold volume reload).
                let segs = self.segment_mgr.segments_raw();
                if self.seal_moved(generation) {
                    return Ok(None);
                }
                let mut stats_cover = true;
                for cs in segs.values() {
                    let vol = &cs.volume;
                    let mapping = &cs.mapping;
                    let phys = if col_idx < mapping.sources.len() {
                        match &mapping.sources[col_idx] {
                            super::writer::ColSource::Volume(vi) => Some(*vi),
                            super::writer::ColSource::Default(_) => None,
                        }
                    } else {
                        None
                    };
                    let vol_max = if let Some(pi) = phys {
                        let Some(greatest) = vol.meta.stats_max(pi) else {
                            stats_cover = false;
                            break;
                        };
                        greatest
                    } else if has_non_null_default && vol.meta.row_count > 0 {
                        Some(&default_val)
                    } else {
                        None
                    };
                    if let Some(vm) = vol_max {
                        match &overall_max {
                            None => overall_max = Some(vm.clone()),
                            Some(current) => {
                                if let Ok(std::cmp::Ordering::Greater) = vm.compare(current) {
                                    overall_max = Some(vm.clone());
                                }
                            }
                        }
                    }
                }
                if stats_cover {
                    self.check_cold()?;
                    return Ok(Some(Some(overall_max)));
                }
            }

            // See min_column: same zone-map + typed scan strategy for MAX.
            let mut hot_skip: KeySet<i64> =
                KeySet::with_capacity_and_hasher(10_000, Default::default());
            let (tombstones_arc, volumes) = self.cold_view(&mut hot_skip, false)?;
            if self.seal_moved(generation) {
                return Ok(None);
            }
            let hidden =
                Self::hidden_in(tombstones_arc, hot_skip, volumes.iter().map(|(_, cs)| cs));

            for (_, cs) in volumes.iter() {
                let vol = &cs.volume;
                let mapping = &cs.mapping;
                let phys = if col_idx < mapping.sources.len() {
                    match &mapping.sources[col_idx] {
                        super::writer::ColSource::Volume(vi) => Some(*vi),
                        super::writer::ColSource::Default(_) => None,
                    }
                } else {
                    None
                };

                // Zone-map pruning: skip this volume if its max cannot beat current best
                if let Some(ref current_best) = overall_max
                    && let Some(pi) = phys
                    && pi < vol.meta.zone_maps.len()
                {
                    let zm = &vol.meta.zone_maps[pi];
                    // The zone map leaves NaN out, and a NaN would beat it
                    if !zm.max.is_null()
                        && vol.meta.nan_count(pi) == Some(0)
                        && let Ok(std::cmp::Ordering::Less | std::cmp::Ordering::Equal) =
                            zm.max.compare(current_best)
                    {
                        // Volume's max <= current best: no row can improve result
                        continue;
                    }
                }

                let row_ids = vol.row_ids()?;
                let shown = ShownRows(self.shown_rows(cs, &hidden, &cut, deadline)?);
                // Typed direct scan: compare on primitive types to avoid Value alloc
                if let Some(pi) = phys {
                    let col = vol.columns.get(pi)?;
                    match col {
                        crate::storage::volume::column::ColumnData::Int64 { values, nulls } => {
                            let mut best_i64 = match &overall_max {
                                Some(Value::Integer(v)) => Some(*v),
                                None => None,
                                _ => {
                                    self.max_column_scan_generic(
                                        row_ids,
                                        &shown,
                                        col,
                                        &mut overall_max,
                                        deadline,
                                    )?;
                                    continue;
                                }
                            };
                            for rows in row_groups(0..vol.meta.row_count) {
                                deadline.charge(DeadlineSite::StorageAggregate, rows.len())?;
                                for i in rows {
                                    if nulls[i] || !shown.has(i) {
                                        continue;
                                    }
                                    let v = values[i];
                                    if best_i64.is_none() || v > best_i64.unwrap_or(i64::MIN) {
                                        best_i64 = Some(v);
                                    }
                                }
                            }
                            if let Some(v) = best_i64 {
                                overall_max = Some(Value::Integer(v));
                            }
                        }
                        crate::storage::volume::column::ColumnData::Float64 { values, nulls } => {
                            let mut best_f64 = match &overall_max {
                                Some(Value::Float(v)) => Some(*v),
                                None => None,
                                _ => {
                                    self.max_column_scan_generic(
                                        row_ids,
                                        &shown,
                                        col,
                                        &mut overall_max,
                                        deadline,
                                    )?;
                                    continue;
                                }
                            };
                            for rows in row_groups(0..vol.meta.row_count) {
                                deadline.charge(DeadlineSite::StorageAggregate, rows.len())?;
                                for i in rows {
                                    if nulls[i] || !shown.has(i) {
                                        continue;
                                    }
                                    let v = values[i];
                                    if best_f64.is_none_or(|b| compare_floats(v, b).is_gt()) {
                                        best_f64 = Some(v);
                                    }
                                }
                            }
                            if let Some(v) = best_f64 {
                                overall_max = Some(Value::Float(v));
                            }
                        }
                        crate::storage::volume::column::ColumnData::TimestampWords {
                            values,
                            nulls,
                        } => {
                            let mut best_nanos: Option<i64> = match &overall_max {
                                Some(Value::Timestamp(dt)) => {
                                    Some(crate::core::value::timestamp_code(dt).unwrap_or(i64::MIN))
                                }
                                None => None,
                                _ => {
                                    self.max_column_scan_generic(
                                        row_ids,
                                        &shown,
                                        col,
                                        &mut overall_max,
                                        deadline,
                                    )?;
                                    continue;
                                }
                            };
                            for rows in row_groups(0..vol.meta.row_count) {
                                deadline.charge(DeadlineSite::StorageAggregate, rows.len())?;
                                for i in rows {
                                    if nulls[i] || !shown.has(i) {
                                        continue;
                                    }
                                    let v = values[i];
                                    if best_nanos.is_none() || v > best_nanos.unwrap_or(i64::MIN) {
                                        best_nanos = Some(v);
                                    }
                                }
                            }
                            if let Some(code) = best_nanos {
                                overall_max = Some(super::writer::timestamp_value(code));
                            }
                        }
                        _ => {
                            // Dictionary, Boolean, Bytes: use generic get_value path
                            self.max_column_scan_generic(
                                row_ids,
                                &shown,
                                col,
                                &mut overall_max,
                                deadline,
                            )?;
                        }
                    }
                } else if has_non_null_default {
                    let has_visible = self.shows_any_row(cs, row_ids, &hidden, &cut, deadline)?;
                    if has_visible {
                        match &overall_max {
                            None => overall_max = Some(default_val.clone()),
                            Some(current) => {
                                if let Ok(std::cmp::Ordering::Greater) =
                                    default_val.compare(current)
                                {
                                    overall_max = Some(default_val.clone());
                                }
                            }
                        }
                    }
                }
            }
            self.check_cold()?;
            Ok(Some(Some(overall_max)))
        })
    }
}
