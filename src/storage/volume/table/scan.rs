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
/// The comparisons of the conditions `where_expr` asks before the first that
/// can fail, None when none can: a row a dictionary leaves out by them is
/// one the filter ends at before any error is raised
pub(super) fn before_any_failure<'a>(
    where_expr: Option<&'a dyn Expression>,
    comparisons: &[(&str, crate::core::Operator, &Value)],
) -> Option<Vec<(&'a str, crate::core::Operator, &'a Value)>> {
    let expr = where_expr.filter(|expr| expr.can_fail())?;
    if !comparisons
        .iter()
        .any(|&(_, op, value)| super::scanner::dictionary_text_key(op, value).is_some())
    {
        return Some(Vec::new());
    }
    Some(expr.get_and_operands().map_or_else(Vec::new, |children| {
        children
            .iter()
            .take_while(|child| !child.can_fail())
            .flat_map(|child| child.collect_comparisons())
            .collect()
    }))
}

/// Times a count without a view is taken from the two layers' counts before
/// it counts the rows: each try waits for no commit
pub(super) const ROW_COUNT_TRIES: usize = 8;

impl SegmentedTable {
    /// Up to `limit` visible rows past `offset` that `where_expr` keeps, the
    /// hot ones first, read by `access`
    pub(super) fn limited_cold_and_hot_unordered(
        &self,
        where_expr: Option<&dyn Expression>,
        limit: usize,
        offset: usize,
        access: ScanAccess<'_>,
        deadline: Deadline,
    ) -> Result<RowVec> {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::note_read("seg.collect_rows_with_limit_unordered");
        let hot_rows = |hot: &dyn Table, target: usize, offset: usize| {
            hot.collect_access_rows_with_limit_unordered(
                access, where_expr, target, offset, deadline,
            )
        };
        if let Some(result) = self.unsealed(|hot| hot_rows(hot, limit, offset)) {
            return result;
        }

        let target = limit + offset;
        let fallible = where_expr.is_some_and(|expr| expr.can_fail());

        // The hot rows are read before the cold view is taken, so a seal
        // landing between them would show its rows twice
        self.settled_across_seals(|| {
            let cut = self.read_cut();
            // Unordered: hot rows first with early termination.
            // Only scan up to `target` hot rows — avoids O(hot_rows) for small LIMITs.
            let hot_rows = hot_rows(&*self.hot, target, 0)?;
            if hot_rows.len() >= target {
                return Ok(hot_rows.into_iter().skip(offset).take(limit).collect());
            }
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::storage::failpoints::volume::hot_rows_taken();

            // Need cold rows. Build hot_skip and scan with early termination.
            // Optimization: avoid materializing rows that fall within the offset.
            // Hot rows already collected cover some of the offset+limit range.
            // For the cold scan, track a skip counter to avoid get_row() for offset rows.
            let hot_count = hot_rows.len();
            let cold_skip = offset.saturating_sub(hot_count);
            // Short of the target, the hot read returned every hot row it
            // shows: those, not the hot store's ids, hide their sealed copies
            let mut hot_skip: KeySet<i64> =
                KeySet::with_capacity_and_hasher(hot_count, Default::default());
            for &(id, _) in &hot_rows {
                hot_skip.insert(id);
            }
            let mut result: RowVec = if hot_count > offset {
                hot_rows.into_iter().skip(offset).collect()
            } else {
                RowVec::new()
            };
            let remaining = limit.saturating_sub(result.len()) + cold_skip;

            self.segment_mgr
                .check_schema_generation(self.schema_generation)?;
            let view = self.born_snapshot(&cut);
            self.segment_mgr
                .check_schema_generation(self.schema_generation)?;
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::storage::failpoints::volume::cold_volumes_taken();
            self.segment_mgr
                .insert_pending_tombstones_into(self.pending(), &mut hot_skip);
            let hidden = HiddenRows::new(view.ts.clone(), hot_skip);
            let sees = cut.shows_each(self.view.as_ref());

            let mut collected = 0usize;
            let mut cold_skipped = 0usize;

            // Zone-map + bloom filter setup for pruning.
            let comparisons = where_expr
                .map(|e| e.collect_comparisons())
                .unwrap_or_default();
            let asks = self.reach_asks(&comparisons)?;

            'outer: for (seg_id, cs) in view.volumes() {
                let vol = &cs.volume;
                // The rows a read of the filter reads, decided before the
                // volume's data is touched
                let Some(reach) = self.volume_reach(cs, &asks)? else {
                    continue;
                };
                let mut walk = reach.walk.as_deref().map(start_walk).transpose()?.flatten();

                // Load cold volume on demand after pruning.
                let loaded;
                let vol: &Arc<FrozenVolume> = if vol.is_cold() {
                    if walk.is_some() {
                        super::secondary::READS.count(&super::secondary::READS.reloads, 1);
                    }
                    loaded = match self.load_volume_of_view(&view, seg_id)? {
                        Some(v) => v,
                        None => continue,
                    };
                    &loaded
                } else {
                    vol.mark_accessed();
                    vol
                };

                let walking = walk.is_some();
                let Some((start, end)) = Self::reach_range(cs, vol, (&reach, walking), &asks)?
                else {
                    continue;
                };
                let positions = reach.positions;
                let mut reader = super::writer::RowReader::new(Arc::clone(vol));
                let row_ids = vol.row_ids()?;
                let indexed = walk.is_some();
                let named = indexed || positions.is_some();
                let mut served = 0u64;
                let (mut listed, mut plain) = (0usize, start);
                let mut window = ShownWindow::default();
                // The walk or the positions name the rows one by one; else the
                // runs of the range not hidden, asked for some at a time
                let mut next_run = |wanted: usize| -> Result<Option<std::ops::Range<usize>>> {
                    let next = if let Some(walk) = walk.as_mut() {
                        walk.next_position().map_err(side_read_failed)?
                    } else if let Some(positions) = positions.as_ref() {
                        listed += 1;
                        positions.get(listed - 1).copied()
                    } else {
                        return window.next_run(&mut plain, end, wanted, |window, rows| {
                            deadline.charge(DeadlineSite::StorageRead, rows.len())?;
                            window.ask((&hidden, sees), row_ids, rows);
                            Ok(())
                        });
                    };
                    if next.is_some() {
                        deadline.charge(DeadlineSite::StorageRead, 1)?;
                    }
                    Ok(next.map(|i| i..i + 1))
                };
                while let Some(run) = next_run(remaining - collected)? {
                    for i in run {
                        let row_id = row_ids.at(i);
                        if !cs.is_visible(i) || named && hidden.hides(row_id, sees) {
                            continue;
                        }
                        // For rows with a WHERE clause, we must evaluate the filter
                        // even during the skip phase to get correct offset counting.
                        if where_expr.is_some() {
                            let row = reader.row(i, &cs.mapping)?;
                            if let Some(expr) = where_expr
                                && !passes(expr, fallible, &row)?
                            {
                                continue;
                            }
                            // Skip without storing if still in offset range
                            if cold_skipped < cold_skip {
                                cold_skipped += 1;
                            } else {
                                result.push((row_id, row));
                            }
                        } else {
                            // No WHERE: skip without materializing the row
                            if cold_skipped < cold_skip {
                                cold_skipped += 1;
                            } else {
                                let row = reader.row(i, &cs.mapping)?;
                                result.push((row_id, row));
                            }
                        }
                        if indexed {
                            served += 1;
                        }
                        collected += 1;
                        if collected >= remaining {
                            super::secondary::READS.count(&super::secondary::READS.rows, served);
                            break 'outer;
                        }
                    }
                }
                super::secondary::READS.count(&super::secondary::READS.rows, served);
            }

            Ok(result)
        })
    }

    /// The hot rows `where_expr` keeps, read by `access`
    pub(super) fn hot_rows(
        &self,
        where_expr: Option<&dyn Expression>,
        access: ScanAccess<'_>,
        deadline: Deadline,
    ) -> Result<RowVec> {
        self.hot.collect_access_rows(access, where_expr, deadline)
    }

    /// Every visible row `where_expr` keeps, the cold ones and the hot ones,
    /// the hot ones read by `access`, charging `deadline` per row read
    pub(super) fn collect_cold_and_hot(
        &self,
        where_expr: Option<&dyn Expression>,
        access: ScanAccess<'_>,
        deadline: Deadline,
    ) -> Result<RowVec> {
        let hot_only = |hot: &dyn Table| hot.collect_access_rows(access, where_expr, deadline);
        if let Some(result) = self.unsealed(hot_only) {
            return result;
        }

        self.across_seals(|generation| {
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::storage::failpoints::volume::merged_read_began();
            // Scan hot FIRST to get a consistent snapshot. The skip set is
            // derived from actual hot results, not a separate B-tree read.
            // This prevents the race where remove_moved_rows runs between
            // building the skip set and scanning hot.
            let cut = self.read_cut();
            let hot_rows = self.hot_rows(where_expr, access, deadline)?;

            let mut skip: KeySet<i64> =
                KeySet::with_capacity_and_hasher(hot_rows.len(), Default::default());
            for &(id, _) in &hot_rows {
                skip.insert(id);
            }
            self.segment_mgr
                .insert_pending_tombstones_into(self.pending(), &mut skip);

            let Some(mut all_rows) =
                self.collect_cold_rows(where_expr, skip, generation, None, &cut, deadline)?
            else {
                return Ok(None);
            };
            for entry in hot_rows {
                all_rows.push(entry);
            }
            Ok(Some(all_rows))
        })
    }

    /// How many rows `collect_cold_and_hot(None, Seq)` returns: the hot
    /// rows, and the sealed rows counted by their ids, no row built for them
    pub(super) fn count_cold_and_hot(&self, deadline: Deadline) -> Result<usize> {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::note_read("seg.count_cold_and_hot");
        if let Some(result) = self.unsealed(|hot| {
            hot.collect_access_rows(ScanAccess::Seq, None, deadline)
                .map(|r| r.len())
        }) {
            return result;
        }

        self.across_seals(|generation| {
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::storage::failpoints::volume::merged_read_began();
            let cut = self.read_cut();
            let hot_rows = self.hot_rows(None, ScanAccess::Seq, deadline)?;

            let mut skip: KeySet<i64> =
                KeySet::with_capacity_and_hasher(hot_rows.len(), Default::default());
            for &(id, _) in &hot_rows {
                skip.insert(id);
            }
            self.segment_mgr
                .insert_pending_tombstones_into(self.pending(), &mut skip);

            let Some(cold) = self.count_cold_rows(skip, generation, &cut, deadline)? else {
                return Ok(None);
            };
            Ok(Some(cold + hot_rows.len()))
        })
    }

    /// The sealed rows `collect_cold_rows(None, ..)` returns, counted from
    /// the volumes' row ids; None when a seal moved past `generation`
    fn count_cold_rows(
        &self,
        hot_skip: KeySet<i64>,
        generation: u64,
        cut: &CommitCut,
        deadline: Deadline,
    ) -> Result<Option<usize>> {
        self.segment_mgr
            .check_schema_generation(self.schema_generation)?;
        let view = self.born_snapshot(cut);
        self.segment_mgr
            .check_schema_generation(self.schema_generation)?;
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::volume::merged_read_collected();
        if self.seal_moved(generation) {
            return Ok(None);
        }
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::volume::cold_volumes_taken();

        let volumes: Vec<_> = view.volumes().collect();
        let hidden = Self::hidden_in(view.ts.clone(), hot_skip, volumes.iter().map(|&(_, cs)| cs));
        let count_volume = |(_, cs): &(u64, &super::manifest::ColdSegment)| -> Result<usize> {
            let shown_rows = ShownRows(self.shown_rows(cs, &hidden, cut, deadline)?);
            let mut shown = 0;
            for rows in row_groups(0..cs.volume.row_ids()?.len()) {
                deadline.charge(DeadlineSite::StorageRead, rows.len())?;
                shown += rows.filter(|&i| shown_rows.has(i)).count();
            }
            Ok(shown)
        };
        #[cfg(feature = "parallel")]
        if volumes.len() >= 4 {
            use rayon::prelude::*;
            return volumes
                .par_iter()
                .map(count_volume)
                .sum::<Result<usize>>()
                .map(Some);
        }
        volumes
            .iter()
            .map(count_volume)
            .sum::<Result<usize>>()
            .map(Some)
    }

    /// One round of `get_active_row_ids` across seals: the ids this handle
    /// shows, hot and sealed; `TIMED` charges `deadline` a run of sealed
    /// rows at a time
    #[inline(always)]
    pub(super) fn active_ids_round<const TIMED: bool>(
        &self,
        generation: u64,
        deadline: Deadline,
    ) -> Result<Option<Vec<i64>>> {
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::volume::merged_read_began();
        let cut = self.read_cut();
        let hot_ids = self.hot.get_active_row_ids(deadline)?;

        if !self.segment_mgr.has_segments() {
            return Ok(Some(hot_ids));
        }

        // Build hot_skip from hot row_ids + pending tombstones.
        // Committed tombstones are kept as a shared set (no clone).
        let volumes = self.born_volumes(self.segment_mgr.get_volumes_newest_first()?, &cut);
        let tombstones = self.segment_mgr.tombstone_set();
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::volume::merged_read_collected();
        if self.seal_moved(generation) {
            return Ok(None);
        }
        let mut hot_skip: KeySet<i64> =
            KeySet::with_capacity_and_hasher(10_000, Default::default());
        for id in &hot_ids {
            hot_skip.insert(*id);
        }
        self.segment_mgr
            .insert_pending_tombstones_into(self.pending(), &mut hot_skip);

        let mut ids = Vec::new();
        for (_, cs) in volumes.iter() {
            let vol = &cs.volume;
            if TIMED {
                let row_ids = vol.row_ids()?;
                for start in (0..row_ids.len()).step_by(CHARGE_BEAT) {
                    let end = (start + CHARGE_BEAT).min(row_ids.len());
                    deadline.charge(DeadlineSite::StorageRead, end - start)?;
                    for (i, id) in (start..).zip(row_ids.iter_range(start..end)) {
                        if self.shows_cold_row(cs, i, id, &tombstones, &hot_skip, &cut) {
                            ids.push(id);
                        }
                    }
                }
            } else {
                for (i, id) in vol.row_ids()?.iter().enumerate() {
                    if self.shows_cold_row(cs, i, id, &tombstones, &hot_skip, &cut) {
                        ids.push(id);
                    }
                }
            }
        }
        ids.extend(hot_ids);
        Ok(Some(ids))
    }

    /// [`Self::active_ids_round`] charged, compiled apart so the untimed
    /// loop holds no charge
    #[inline(never)]
    pub(super) fn active_ids_round_timed(
        &self,
        generation: u64,
        deadline: Deadline,
    ) -> Result<Option<Vec<i64>>> {
        self.active_ids_round::<true>(generation, deadline)
    }

    /// Adds to `result` the rows of the sealed `volume` this handle shows
    /// whose column `col_idx`, `default` where the volume lacks it, holds
    /// `value`; `TIMED` charges `deadline` a run of rows at a time, those
    /// looked at for the first shown one included
    #[inline(always)]
    fn partition_rows_of<const TIMED: bool>(
        &self,
        (seg_id, cs): &(u64, super::manifest::ColdSegment),
        (col_idx, partition_value, default_val): (usize, &Value, &Value),
        (tombstones, hot_skip, cut): (&TombstoneSet, &KeySet<i64>, &CommitCut),
        result: &mut RowVec,
        deadline: Deadline,
    ) -> Result<()> {
        let wants_null = partition_value.is_null();
        let vol = &cs.volume;
        let mapping = &cs.mapping;
        // Resolve partition column through mapping (handles DROP COLUMN ordinal shifts)
        let phys_col = if col_idx < mapping.sources.len() {
            match &mapping.sources[col_idx] {
                super::writer::ColSource::Volume(idx) => Some(*idx),
                super::writer::ColSource::Default(_) => None,
            }
        } else {
            None
        };
        // Skip volume if missing column and default doesn't match target
        if phys_col.is_none() && default_val != partition_value {
            return Ok(());
        }
        // Zone-map prune on partition column (metadata, works for cold)
        if let Some(zone) = phys_col.and_then(|pc| vol.meta.zone_maps.get(pc)) {
            let may_hold = if wants_null {
                zone.null_count > 0
            } else {
                zone.may_contain_eq(
                    partition_value,
                    phys_col.and_then(|pc| vol.meta.nan_count(pc)) != Some(0),
                )
            };
            if !may_hold {
                return Ok(());
            }
        }
        let row_ids = vol.row_ids()?;
        let shown = |i: usize| {
            cs.is_visible(i)
                && !self.is_row_tombstoned(tombstones, row_ids.at(i), cut)
                && !hot_skip.contains(&row_ids.at(i))
        };
        let rows = vol.meta.row_count;
        let first = if TIMED {
            let mut first = None;
            for from in (0..rows).step_by(CHARGE_BEAT) {
                let to = (from + CHARGE_BEAT).min(rows);
                deadline.charge(DeadlineSite::StorageRead, to - from)?;
                first = (from..to).find(|&i| shown(i));
                if first.is_some() {
                    break;
                }
            }
            first
        } else {
            (0..rows).find(|&i| shown(i))
        };
        let Some(start) = first else {
            return Ok(());
        };
        // Load cold volume on demand after pruning, through the file
        // the view captured
        let loaded;
        let vol: &Arc<FrozenVolume> = if vol.is_cold() {
            loaded = match self.load_captured(*seg_id, cs.file.as_ref())? {
                Some(v) => v,
                None => return Ok(()),
            };
            &loaded
        } else {
            vol.mark_accessed();
            vol
        };

        let column = phys_col.map(|pc| vol.columns.get(pc)).transpose()?;
        let mut reader = super::writer::RowReader::new(Arc::clone(vol));
        let mut unpaid = 0usize;
        for (i, rid) in row_ids.iter().enumerate().skip(start) {
            if TIMED {
                unpaid += 1;
                if unpaid == CHARGE_BEAT {
                    unpaid = 0;
                    deadline.charge(DeadlineSite::StorageRead, CHARGE_BEAT)?;
                }
            }
            if !cs.is_visible(i) {
                continue;
            }
            if self.is_row_tombstoned(tombstones, rid, cut) || hot_skip.contains(&rid) {
                continue;
            }
            let matches = if let Some(col) = column {
                if col.is_null(i) {
                    wants_null
                } else {
                    &col.get_value(i) == partition_value
                }
            } else {
                // Missing column → all rows have default, already checked match above
                true
            };
            if matches {
                let row = reader.row(i, mapping)?;
                result.push((rid, row));
            }
        }
        if TIMED {
            deadline.charge(DeadlineSite::StorageRead, unpaid)?;
        }
        Ok(())
    }

    /// One round of `get_rows_for_partition_value` across seals: the rows,
    /// hot and sealed, whose column `partition.0` holds `partition.1`;
    /// `TIMED` charges `deadline` a run of rows at a time
    #[inline(always)]
    pub(super) fn partition_round<const TIMED: bool>(
        &self,
        generation: u64,
        (column_name, partition_value): (&str, &Value),
        deadline: Deadline,
    ) -> Result<Option<Option<RowVec>>> {
        let cut = self.read_cut();
        if !self.segment_mgr.has_segments() {
            let hot =
                self.hot
                    .get_rows_for_partition_value(column_name, partition_value, deadline)?;
            return Ok((!self.seal_moved(generation)).then_some(hot));
        }

        if self.segment_mgr.seal_overlap() > 0 {
            return Ok(Some(None));
        }

        let schema = self.hot.schema();
        let col_idx = match schema.column_index_map().get(&column_name.to_lowercase()) {
            Some(&idx) => idx,
            None => return Ok(Some(None)),
        };

        // Get hot rows for this partition value; a hot side that cannot
        // answer, with local writes among others, leaves it to the scan
        let Some(mut result) =
            self.hot
                .get_rows_for_partition_value(column_name, partition_value, deadline)?
        else {
            return Ok(Some(None));
        };

        // Build hot_skip: hot row_ids + tombstones + pending tombstones
        // Lazy: prune by zone maps on the partition column before loading cold volumes.
        let mut hot_skip: KeySet<i64> =
            KeySet::with_capacity_and_hasher(10_000, Default::default());
        let (tombstones_arc, volumes) = self.cold_view(&mut hot_skip, true)?;
        if self.seal_moved(generation) {
            return Ok(None);
        }

        let default_val = self.column_default(col_idx);
        let key = (col_idx, partition_value, &default_val);
        let skip = (&tombstones_arc, &hot_skip, &cut);
        for volume in volumes.iter() {
            self.partition_rows_of::<TIMED>(volume, key, skip, &mut result, deadline)?;
        }

        self.check_cold()?;
        Ok(Some(Some(result)))
    }

    /// [`Self::partition_round`] charged, compiled apart so the untimed
    /// loop holds no charge
    #[inline(never)]
    pub(super) fn partition_round_timed(
        &self,
        generation: u64,
        partition: (&str, &Value),
        deadline: Deadline,
    ) -> Result<Option<Option<RowVec>>> {
        self.partition_round::<true>(generation, partition, deadline)
    }

    /// Get a fast approximate row count across all segments.
    /// Does NOT deduplicate overlapping row_ids. Use for hints only.
    pub(super) fn segment_row_count_hint(&self) -> usize {
        self.segment_mgr.total_row_count()
    }

    /// Create lazy segment scanners for a read query, applying zone map pruning
    /// and binary search on sorted columns for range predicates.
    ///
    /// Uses the per-row visibility bitmap on each ColdSegment for inter-volume
    /// dedup. The caller-provided `hot_skip` (hot row_ids and pending tombstones)
    /// is passed to every scanner unchanged — no per-volume accumulation needed.
    /// Committed tombstones are shared via Arc (no clone per volume).
    ///
    /// The `hot_skip` MUST be derived from actual hot scan results (not a
    /// separate B-tree read) to prevent the seal race.
    /// Cold scanners over the segments, then the hot rows
    pub(super) fn scan_cold_and_hot(
        &self,
        column_indices: &[usize],
        needed: Option<&[bool]>,
        where_expr: Option<&dyn Expression>,
        access: ScanAccess<'_>,
        deadline: Deadline,
    ) -> Result<Box<dyn Scanner>> {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::note_read("seg.scan_cold_and_hot");
        let unsealed = self
            .unsealed(|hot| hot.scan_access(access, column_indices, None, where_expr, deadline));
        if let Some(result) = unsealed {
            return result;
        }
        self.across_seals(|generation| {
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::storage::failpoints::volume::merged_read_began();

            // Collect hot rows FIRST to get a consistent snapshot of hot row_ids.
            // The skip set for cold scanners is derived from these actual results,
            // preventing the race where remove_moved_rows runs between building
            // the skip set and hot scanner execution (which would lose rows).
            let cut = self.read_cut();
            let hot_rows = self.hot_rows(where_expr, access, deadline)?;

            let mut skip: KeySet<i64> =
                KeySet::with_capacity_and_hasher(hot_rows.len(), Default::default());
            for &(id, _) in &hot_rows {
                skip.insert(id);
            }
            self.segment_mgr
                .insert_pending_tombstones_into(self.pending(), &mut skip);

            // Create lazy cold scanners with the skip set (no eager collection).
            // This avoids O(total_cold_rows) memory allocation that was making
            // ALL queries slow during checkpoint.
            let Some(cold_scanners) = self.create_segment_scanners_filtered(
                column_indices,
                needed,
                where_expr,
                skip,
                generation,
                cut,
                deadline,
            )?
            else {
                return Ok(None);
            };

            // Chain: cold scanners (lazy, streamed) + hot rows (already collected)
            let hot_scanner = Box::new(RowVecScanner::new(hot_rows)) as Box<dyn Scanner>;
            let mut sources: Vec<Box<dyn Scanner>> = cold_scanners;
            sources.push(hot_scanner);

            Ok(Some(
                Box::new(super::scanner::MergingScanner::new(sources)) as Box<dyn Scanner>
            ))
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn create_segment_scanners_filtered(
        &self,
        column_indices: &[usize],
        needed: Option<&[bool]>,
        where_expr: Option<&dyn Expression>,
        hot_skip: KeySet<i64>,
        generation: u64,
        cut: CommitCut,
        deadline: Deadline,
    ) -> Result<Option<Vec<Box<dyn Scanner>>>> {
        let comparisons = where_expr
            .map(|e| e.collect_comparisons())
            .unwrap_or_default();

        self.segment_mgr
            .check_schema_generation(self.schema_generation)?;
        // Capture once; load only volumes that survive metadata pruning.
        let view = self.born_snapshot(&cut);
        self.segment_mgr
            .check_schema_generation(self.schema_generation)?;
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::volume::merged_read_collected();
        if self.seal_moved(generation) {
            return Ok(None);
        }
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::volume::cold_volumes_taken();
        if view.seg_ids.is_empty() {
            return Ok(Some(Vec::new()));
        }

        // Shared by the scanners of all volumes, no copy for each
        let hidden = HiddenRows::new(view.ts.clone(), hot_skip);
        let hidden = (!hidden.is_empty()).then(|| Arc::new(hidden));

        let asks = self.reach_asks(&comparisons)?;
        let mut scanners_reverse: Vec<Box<dyn Scanner>> = Vec::with_capacity(view.seg_ids.len());

        for (seg_id, cs) in view.volumes() {
            let vol = &cs.volume;
            let Some(reach) = self.volume_reach(cs, &asks)? else {
                continue;
            };
            let positioned = reach.walk.is_some() || reach.positions.is_some();
            // Load cold volume on demand after zone-map/bloom pruning.
            let loaded;
            let vol = if vol.is_cold() {
                if reach.walk.is_some() {
                    super::secondary::READS.count(&super::secondary::READS.reloads, 1);
                }
                loaded = match self.load_volume_of_view(&view, seg_id)? {
                    Some(v) => v,
                    None => continue,
                };
                &loaded
            } else {
                vol
            };
            let Some((start, end)) = Self::reach_range(cs, vol, (&reach, false), &asks)? else {
                continue;
            };
            let VolumeReach {
                walk: plan,
                positions,
                ..
            } = reach;
            #[cfg(feature = "test-failpoints")]
            if !positioned {
                crate::storage::failpoints::volume::VolumeRowsLeft::here()
                    .add(end.saturating_sub(start));
            }

            // VolumeScanner constructor calls mark_accessed. A side walk's
            // range is the one a refused reader scans
            let mut scanner = if positions.is_none() && (start > 0 || end < vol.meta.row_count) {
                VolumeScanner::with_range(
                    Arc::clone(vol),
                    column_indices.to_vec(),
                    start,
                    end,
                    None,
                )
            } else {
                VolumeScanner::new(Arc::clone(vol), column_indices.to_vec(), None)
            }?;
            // Inter-volume dedup is handled by the per-volume visibility bitmap.
            // A volume read by position takes no part in what marks save
            let scanned = if positioned { 0 } else { end - start };
            if let Some(hidden) = &hidden {
                hidden.will_read(&vol.meta.row_ids, scanned);
                scanner.set_hidden_rows(hidden);
            }
            scanner.set_visibility_bitmap(cs.visible.clone());
            scanner.view = self.view.clone();
            scanner.cut = cut.clone();
            scanner.deadline = deadline;
            let current_schema = self.hot.schema();
            // From the captured segment: a retired volume's mapping is no
            // longer in the live map, which answers with an identity one
            if !cs.mapping.is_identity || !cs.mapping.names.is_empty() {
                scanner.set_column_mapping(cs.mapping.clone());
            }
            if let Some(needed) = needed {
                scanner.set_needed_cols(needed);
            }
            // The walk's positions replace the range and the filter's
            // dictionary pre-scan, which is why it is set first; the filter
            // itself still runs on every row
            if let Some(plan) = plan {
                scanner.set_side_plan(*plan);
            }
            if let Some(positions) = positions {
                scanner.set_positions(positions);
            }

            if let Some(expr) = where_expr {
                let filter = expr.with_aliases(&Default::default());
                let mut prepared = filter;
                prepared.prepare_for_schema(current_schema);
                scanner.set_filter(prepared);
            }
            scanners_reverse.push(Box::new(scanner) as Box<dyn Scanner>);
        }

        // Reverse so oldest segments come first (consistent iteration order)
        scanners_reverse.reverse();
        Ok(Some(scanners_reverse))
    }

    /// Collect rows from segments into a RowVec, with zone map pruning
    /// and binary search on sorted columns.
    ///
    /// Uses the per-row visibility bitmap on each ColdSegment for inter-volume
    /// dedup. The caller-provided `hot_skip` (hot row_ids and pending tombstones)
    /// filters rows that are shadowed by the hot buffer.
    ///
    /// The `hot_skip` MUST be derived from actual hot scan results (not a separate
    /// B-tree read) to avoid races with concurrent `remove_moved_rows`.
    pub(super) fn collect_cold_rows(
        &self,
        where_expr: Option<&dyn Expression>,
        hot_skip: KeySet<i64>,
        generation: u64,
        at: Option<&ReadPoint>,
        cut: &CommitCut,
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::note_read("seg.collect_cold_rows");
        self.segment_mgr
            .check_schema_generation(self.schema_generation)?;
        // A filter evaluates by column position and rejects every row until
        // it is prepared for the schema; callers hand it over as written
        let prepared = where_expr.map(|expr| {
            let mut prepared = expr.clone_box();
            prepared.prepare_for_schema(self.hot.schema());
            prepared
        });
        let where_expr = prepared.as_deref();
        let comparisons = where_expr
            .map(|e| e.collect_comparisons())
            .unwrap_or_default();

        // Capture once; load only volumes that survive metadata pruning.
        let view = self.born_snapshot(cut);
        self.segment_mgr
            .check_schema_generation(self.schema_generation)?;
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::volume::merged_read_collected();
        if self.seal_moved(generation) {
            return Ok(None);
        }
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::volume::cold_volumes_taken();

        let tombstones_arc = &view.ts;

        let total: usize = view.volumes().map(|(_, cs)| cs.volume.meta.row_count).sum();
        let mut rows = RowVec::with_capacity(total.min(64_000));

        // Pre-filter volumes using zone-map metadata BEFORE parallel dispatch.
        // This avoids rayon scheduling overhead for volumes that would be pruned.
        let bloom_hashes = Self::precompute_bloom_hashes(&comparisons);
        let mut pruned_volumes = Vec::with_capacity(view.seg_ids.len());
        for volume in view.volumes() {
            if comparisons.is_empty()
                || !Self::prune_volume(
                    &volume.1.volume,
                    &volume.1.mapping,
                    &comparisons,
                    &bloom_hashes,
                    false,
                )?
                .0
            {
                pruned_volumes.push(volume);
            }
        }
        let hot_skip_ref = &hot_skip;
        let tombstones_ref = tombstones_arc;
        let fallible = where_expr.is_some_and(|expr| expr.can_fail());

        // Per-volume row collection closure. Returns Some(vol_rows) or None if pruned.
        let asks = self.reach_asks(&comparisons)?;
        #[cfg(feature = "test-failpoints")]
        let rows_left = crate::storage::failpoints::volume::VolumeRowsLeft::here();
        let process_volume =
            |(seg_id, cs): &(u64, &super::manifest::ColdSegment)| -> Result<Option<RowVec>> {
                // The rows a read of the filter reads, decided before the
                // volume's data is touched
                let Some(reach) = self.volume_reach(cs, &asks)? else {
                    return Ok(None);
                };
                let mut walk = reach.walk.as_deref().map(start_walk).transpose()?.flatten();
                let positioned = walk.is_some() || reach.positions.is_some();
                // Load cold volume on demand after zone-map/bloom pruning.
                let loaded;
                let vol = if cs.volume.is_cold() {
                    if walk.is_some() {
                        super::secondary::READS.count(&super::secondary::READS.reloads, 1);
                    }
                    loaded = match self.load_volume_of_view(&view, *seg_id)? {
                        Some(v) => v,
                        None => return Ok(None),
                    };
                    &loaded
                } else {
                    cs.volume.mark_accessed();
                    &cs.volume
                };
                let walking = walk.is_some();
                let Some((start, end)) = Self::reach_range(cs, vol, (&reach, walking), &asks)?
                else {
                    return Ok(None);
                };
                let positions = reach.positions;
                #[cfg(feature = "test-failpoints")]
                if !positioned {
                    rows_left.add(end.saturating_sub(start));
                }

                let mut start = start;

                let store = vol.columns.compressed_store();
                // A side walk names the rows, so the dictionary is not searched
                let searched = if walk.is_some() {
                    &[][..]
                } else {
                    &comparisons[..]
                };
                // Through the mapping: the volume may hold a dropped or
                // renamed column under this name
                let dict_filters = super::scanner::dictionary_asks(
                    vol,
                    store,
                    searched,
                    (deadline, DeadlineSite::StorageRead),
                    |name| cs.mapping.volume_column(vol, name),
                )?
                .unwrap_or_else(|| {
                    start = end;
                    Vec::new()
                });

                if start >= end {
                    return Ok(None);
                }

                // From the captured segment, not the live map
                let mapping = &cs.mapping;

                // The rows that pass the dictionary filters, found in one pass
                // over the raw ids; None walks the whole range
                let mut candidates: Vec<usize> = Vec::new();
                // The walk or the positions name the rows; the dictionary
                // filters, which would load their columns whole, are left to
                // the row filter then
                let filters: smallvec::SmallVec<[super::column::DictFilter<'_>; 4]> = if positioned
                {
                    smallvec::SmallVec::new()
                } else {
                    dict_filters
                        .iter()
                        .map(|&(col_idx, expected)| {
                            vol.columns.get(col_idx).map(|col| (col, start, expected))
                        })
                        .collect::<std::io::Result<_>>()?
                };
                let prefiltered = !positioned
                    && !filters.is_empty()
                    && super::column::ColumnData::dict_matching_offsets(
                        &filters,
                        end - start,
                        &mut candidates,
                    )
                    .is_some();
                let indexed = walk.is_some();
                let mut reader = super::writer::RowReader::new(Arc::clone(vol));
                let mut next_row = {
                    let mut pos = 0usize;
                    let mut plain = start;
                    move || -> Result<Option<usize>> {
                        if let Some(walk) = walk.as_mut() {
                            walk.next_position().map_err(|error| {
                                crate::core::Error::internal(format!(
                                    "side index read failed: {error}"
                                ))
                            })
                        } else if let Some(positions) = positions.as_ref() {
                            let next = positions.get(pos).copied();
                            pos += 1;
                            Ok(next)
                        } else if prefiltered {
                            let Some(offset) = candidates.get(pos) else {
                                return Ok(None);
                            };
                            pos += 1;
                            Ok(Some(start + *offset))
                        } else if plain < end {
                            plain += 1;
                            Ok(Some(plain - 1))
                        } else {
                            Ok(None)
                        }
                    }
                };

                let row_ids = vol.row_ids()?;
                let mut vol_rows = RowVec::new();
                while let Some(i) = next_row()? {
                    deadline.charge(DeadlineSite::StorageRead, 1)?;
                    let row_id = row_ids.at(i);
                    let shown = match at {
                        // At a historical point a tombstone counts once the point sees it
                        Some(point) => {
                            cs.is_visible(i)
                                && !tombstones_ref
                                    .get(&row_id)
                                    .is_some_and(|seq| point.sees(seq as i64))
                                && !hot_skip_ref.contains(&row_id)
                        }
                        None => {
                            self.shows_cold_row(cs, i, row_id, tombstones_ref, hot_skip_ref, cut)
                        }
                    };
                    if !shown {
                        continue;
                    }

                    if !prefiltered && !dict_filters.is_empty() {
                        let mut matches = true;
                        for &(col, _, expected_id) in &filters {
                            if col.is_null(i) || col.get_dict_id(i) != expected_id {
                                matches = false;
                                break;
                            }
                        }
                        if !matches {
                            continue;
                        }
                    }

                    let row = reader.row(i, mapping)?;
                    if let Some(expr) = where_expr
                        && !passes(expr, fallible, &row)?
                    {
                        continue;
                    }
                    vol_rows.push((row_id, row));
                }
                if indexed {
                    super::secondary::READS
                        .count(&super::secondary::READS.rows, vol_rows.len() as u64);
                }
                Ok(Some(vol_rows))
            };

        // Parallel or sequential volume processing.
        // Only use rayon when enough non-pruned volumes justify the scheduling overhead.
        let _total_cold_rows: usize = pruned_volumes
            .iter()
            .map(|(_, cs)| cs.volume.meta.row_count)
            .sum();
        #[cfg(feature = "parallel")]
        let per_volume_rows: Vec<Option<RowVec>> =
            if pruned_volumes.len() >= 4 && _total_cold_rows >= 100_000 {
                use rayon::prelude::*;
                pruned_volumes
                    .par_iter()
                    .map(&process_volume)
                    .collect::<Result<_>>()?
            } else {
                pruned_volumes
                    .iter()
                    .map(process_volume)
                    .collect::<Result<_>>()?
            };
        #[cfg(not(feature = "parallel"))]
        let per_volume_rows: Vec<Option<RowVec>> = pruned_volumes
            .iter()
            .map(process_volume)
            .collect::<Result<_>>()?;

        for vol_rows in per_volume_rows.into_iter().rev().flatten() {
            for entry in vol_rows {
                rows.push(entry);
            }
        }
        Ok(Some(rows))
    }

    pub(super) fn collect_access_rows_with_limit_impl(
        &self,
        access: ScanAccess<'_>,
        where_expr: Option<&dyn Expression>,
        limit: usize,
        offset: usize,
    ) -> Result<RowVec> {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::note_read("seg.collect_rows_with_limit");
        if let Some(result) = self
            .unsealed(|hot| hot.collect_access_rows_with_limit(access, where_expr, limit, offset))
        {
            return result;
        }

        let target = limit + offset;
        let fallible = where_expr.is_some_and(|expr| expr.can_fail());

        // The cold view is taken before the hot rows are read, so a seal
        // landing between them would leave its rows in neither
        self.settled_across_seals(|| {
            // The volumes are read before the hot rows, so without a view a
            // commit publishing here in between could show a row in both;
            // such a read takes the path that reads the hot rows first
            let quiet = (!self.reads_back_in_time()).then(|| self.hot.publish_epoch_if_quiet());
            let none = Deadline::NONE;
            if quiet == Some(None) {
                return self
                    .limited_cold_and_hot_unordered(where_expr, limit, offset, access, none);
            }
            let cut = self.read_cut();
            // Lazy: no ensure_columns. Phase 1 uses metadata only; Phase 2
            // loads cold volumes on demand after pruning.
            self.segment_mgr
                .check_schema_generation(self.schema_generation)?;
            let view = self.born_snapshot(&cut);
            self.segment_mgr
                .check_schema_generation(self.schema_generation)?;
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::storage::failpoints::volume::cold_volumes_taken();
            if view.seg_ids.is_empty() {
                return self
                    .hot
                    .collect_access_rows_with_limit(access, where_expr, limit, offset);
            }

            // Phase 1: Build authority map (row_id → volume index).
            // Iterates cold row_ids newest-first so newer volumes win dedup.
            // Collect hot row_ids from actual hot scan results to prevent the
            // seal race (remove_moved_rows between check and hot scan).
            let tombstones_arc = &view.ts;
            let mut hot_skip: KeySet<i64> =
                KeySet::with_capacity_and_hasher(10_000, Default::default());
            self.hot.collect_hot_row_ids_into(&mut hot_skip);
            self.segment_mgr
                .insert_pending_tombstones_into(self.pending(), &mut hot_skip);

            let total_cold_rows: usize =
                view.volumes().map(|(_, cs)| cs.volume.meta.row_count).sum();
            let mut authority: KeyMap<i64, usize> = KeyMap::with_capacity_and_hasher(
                total_cold_rows.min(500_000) * 8 / 7 + 16,
                Default::default(),
            );
            for (nf_idx, seg_id) in view.seg_ids.iter().enumerate() {
                let Some(cs) = view.segs.get(seg_id) else {
                    continue;
                };
                for (pos, rid) in cs.volume.row_ids()?.iter().enumerate() {
                    if cs.is_dead(pos)
                        || hot_skip.contains(&rid)
                        || self.is_row_tombstoned(tombstones_arc, rid, &cut)
                    {
                        continue;
                    }
                    authority.entry(rid).or_insert(nf_idx);
                }
            }

            // Phase 2: Iterate oldest-first, materialize only authoritative
            // rows, stop as soon as we have `target` matches.
            let mut cold_rows = RowVec::with_capacity(target.min(1024));

            let comparisons = where_expr
                .map(|e| e.collect_comparisons())
                .unwrap_or_default();
            let asks = self.reach_asks(&comparisons)?;

            'done: for (nf_idx, seg_id) in view.seg_ids.iter().enumerate().rev() {
                let Some(cs) = view.segs.get(seg_id) else {
                    continue;
                };
                let vol = &cs.volume;
                // The rows a read of the filter reads, decided before the
                // volume's data is touched; the authority map keeps deciding
                // which copy of a row is read. The executor calls again with a
                // larger offset, so the walk's positions are sorted first: the
                // order is the scan's whatever the admission decides per call
                let Some(reach) = self.volume_reach(cs, &asks)? else {
                    continue;
                };
                let candidates: Option<(Vec<u32>, super::secondary::Reservation)> = match reach
                    .walk
                    .as_deref()
                {
                    None => None,
                    Some(plan) => match start_walk(plan)? {
                        // The positions are admitted beside the reader and
                        // charged as long as they live; refused, the scan
                        // reads the same order
                        Some(mut walk) => match super::secondary::INDEX_PAGES
                            .try_reserve(plan.candidates() as usize * std::mem::size_of::<u32>())
                        {
                            Some(held) => {
                                let mut positions = Vec::with_capacity(plan.candidates() as usize);
                                while let Some(i) = walk.next_position().map_err(|error| {
                                    crate::core::Error::internal(format!(
                                        "side index read failed: {error}"
                                    ))
                                })? {
                                    positions.push(i as u32);
                                }
                                positions.sort_unstable();
                                Some((positions, held))
                            }
                            None => {
                                super::secondary::READS.count(&super::secondary::READS.refused, 1);
                                None
                            }
                        },
                        None => None,
                    },
                };

                // Load cold volume on demand after pruning.
                let loaded;
                let vol: &Arc<FrozenVolume> = if vol.is_cold() {
                    if candidates.is_some() {
                        super::secondary::READS.count(&super::secondary::READS.reloads, 1);
                    }
                    loaded = match self.load_volume_of_view(&view, *seg_id)? {
                        Some(v) => v,
                        None => continue,
                    };
                    &loaded
                } else {
                    vol.mark_accessed();
                    vol
                };

                let indexed = candidates.is_some();
                let Some((start, end)) = Self::reach_range(cs, vol, (&reach, indexed), &asks)?
                else {
                    continue;
                };
                let unique = reach.positions;
                let mut reader = super::writer::RowReader::new(Arc::clone(vol));
                let row_ids = vol.row_ids()?;
                let mut served = 0u64;
                let mut at = 0usize;
                // A built unique index's positions, sorted already, or the
                // walk's; else every position of the range in turn
                let mut next_position = move || -> Option<usize> {
                    let position = match (unique.as_ref(), candidates.as_ref()) {
                        (Some(positions), _) => positions.get(at).copied(),
                        (None, Some((positions, _))) => positions.get(at).map(|&p| p as usize),
                        (None, None) => (start + at < end).then_some(start + at),
                    };
                    at += 1;
                    position
                };

                while let Some(i) = next_position() {
                    let rid = row_ids.at(i);
                    if authority.get(&rid) != Some(&nf_idx) {
                        continue;
                    }
                    let row = reader.row(i, &cs.mapping)?;
                    if let Some(expr) = where_expr
                        && !passes(expr, fallible, &row)?
                    {
                        continue;
                    }
                    if indexed {
                        served += 1;
                    }
                    cold_rows.push((rid, row));
                    if cold_rows.len() >= target {
                        super::secondary::READS.count(&super::secondary::READS.rows, served);
                        break 'done;
                    }
                }
                super::secondary::READS.count(&super::secondary::READS.rows, served);
            }

            // Phase 3: If cold didn't fill the target, materialize hot rows
            // for the remainder only.
            if cold_rows.len() < target {
                let remaining = target - cold_rows.len();
                let hot_rows = self
                    .hot
                    .collect_access_rows_with_limit(access, where_expr, remaining, 0)?;
                cold_rows.extend(hot_rows);
            }
            if quiet.is_some_and(|quiet| quiet != self.hot.publish_epoch_if_quiet()) {
                return self
                    .limited_cold_and_hot_unordered(where_expr, limit, offset, access, none);
            }

            Ok(cold_rows.into_iter().skip(offset).take(limit).collect())
        })
    }
}
