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

//! Rows in the order of one indexed column, hot and sealed rows merged.

use super::*;

impl SegmentedTable {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn collect_rows_ordered_by_index_impl(
        &self,
        column_name: &str,
        ascending: bool,
        nulls_first: bool,
        limit: usize,
        offset: usize,
        columns_read: Option<&[bool]>,
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        if let Some(result) = self.unsealed(|hot| {
            hot.collect_rows_ordered_by_index(
                column_name,
                ascending,
                nulls_first,
                limit,
                offset,
                None,
                deadline,
            )
        }) {
            return result;
        }

        // The merge path reads the newest committed state: a snapshot, or a
        // view that misses a commit, takes the full scan + sort path
        if self.snapshot.is_some() {
            return Ok(None);
        }

        // Only optimize when ORDER BY column is the INTEGER PRIMARY KEY.
        // For PK, row_id order == value order, so we can merge sorted sources.
        let schema = self.hot.schema().clone();
        let Some(pk_idx) = schema.pk_column_index() else {
            return Ok(None);
        };
        let pk_col = &schema.columns[pk_idx];
        if pk_col.name_lower != column_name.to_lowercase() {
            return Ok(None);
        }

        let needed = limit.saturating_add(offset);
        if needed == 0 {
            return Ok(Some(RowVec::new()));
        }

        self.newest_across_seals(|generation| {
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::storage::failpoints::volume::merged_read_began();
            let cut = self.read_cut();
            // 1. Collect hot rows in PK order. Only materialize `needed` rows
            //    (not all hot rows). The skip set uses row IDs only (no materialization).
            let hot_rows = match self.hot.collect_rows_ordered_by_index(
                column_name,
                ascending,
                nulls_first,
                needed,
                0,
                None,
                deadline,
            )? {
                Some(rows) => rows,
                None => {
                    // Local changes prevent ordered iteration — fall back to collect + sort.
                    let mut rows = self
                        .hot
                        .collect_access_rows(ScanAccess::Seq, None, deadline)?;
                    if ascending {
                        rows.sort_unstable_by_key(|&(id, _)| id);
                    } else {
                        rows.sort_unstable_by_key(|entry| std::cmp::Reverse(entry.0));
                    }
                    rows.truncate(needed);
                    rows
                }
            };

            // 2. Build skip set from ALL hot row IDs (no Row materialization).
            //    Hot rows shadow cold rows regardless of whether they're in the merge set.
            let mut skip: KeySet<i64> =
                KeySet::with_capacity_and_hasher(10_000, Default::default());
            self.hot.collect_hot_row_ids_into(&mut skip);
            self.segment_mgr
                .insert_pending_tombstones_into(self.pending(), &mut skip);
            let tombstones_arc = self.segment_mgr.tombstone_set();

            // 3. Get volumes (oldest first — segment_id ascending order).
            //    We need column data for materialization, so use ensure_columns path.
            let volumes = self.newest_born(self.segment_mgr.get_volumes_newest_first()?);
            // volumes is oldest-first after the reverse inside get_volumes_newest_first.
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::storage::failpoints::volume::merged_read_collected();
            if self.seal_moved(generation) {
                return Ok(None);
            }

            // 4. K-way merge using per-source cursors.
            //    Sources: hot_rows (already sorted) + each volume's row_ids (sorted ascending).
            //    For DESC, we iterate each source from the end.

            // Pre-compute column mappings for each volume.
            struct VolSource<'a> {
                row_ids: &'a RowIds,
                /// Positions in id order when the ids themselves are not
                order: Option<&'a [u32]>,
                cursor: usize,
                /// The id at the cursor in merge order, None past the end
                head: Option<i64>,
                /// The ids of the positions next in merge order, 64 at a time
                /// once `heads` reached 16 and when the ids ascend
                ahead: GroupRowIds,
                heads: usize,
                mapping: super::writer::ColumnMapping,
                visible: Option<Arc<Vec<u64>>>,
                /// Holds the groups the merge reads from this volume
                reader: super::writer::RowReader,
            }

            impl VolSource<'_> {
                /// The physical position of the k-th row in id order
                fn position(&self, k: usize) -> usize {
                    self.order.map_or(k, |order| order[k] as usize)
                }

                /// The id at the cursor in merge order, None past the end
                #[inline(always)]
                fn read_head(&mut self, ascending: bool) -> Option<i64> {
                    let len = self.row_ids.len();
                    let k = if ascending {
                        (self.cursor < len).then_some(self.cursor)?
                    } else {
                        self.cursor.checked_sub(1)?
                    };
                    self.heads += 1;
                    if self.order.is_some() || self.heads < 16 {
                        return Some(self.row_ids.at(self.position(k)));
                    }
                    if !self.ahead.holds(k) {
                        let positions = match ascending {
                            true => k..(k + 64).min(len),
                            false => k.saturating_sub(63)..k + 1,
                        };
                        self.ahead.load(self.row_ids, positions);
                    }
                    Some(self.ahead.at(k))
                }
            }

            let mut vol_sources: Vec<VolSource> = Vec::with_capacity(volumes.len());
            for (_, cs) in volumes.iter() {
                // Filter out empty or fully-skipped volumes early via zone-map on row_id range.
                let vol = &cs.volume;
                if vol.meta.row_count == 0 {
                    continue;
                }
                let mapping = cs.mapping.clone();
                let mut source = VolSource {
                    row_ids: vol.row_ids()?,
                    order: vol.row_order(),
                    cursor: if ascending { 0 } else { vol.meta.row_count },
                    head: None,
                    ahead: GroupRowIds::default(),
                    heads: 0,
                    mapping,
                    visible: cs.visible.clone(),
                    reader: super::writer::RowReader::new(Arc::clone(&cs.volume)),
                };
                source.head = source.read_head(ascending);
                vol_sources.push(source);
            }

            let mut result = RowVec::with_capacity(needed.min(1024));
            let mut skipped = 0usize;
            let mut hot_cursor: usize = 0;

            let sees = cut.shows_each(self.view.as_ref());
            loop {
                if result.len() >= limit {
                    break;
                }
                deadline.charge(DeadlineSite::StorageRead, 1)?;

                // Find the source with the next row_id to emit.
                // For ASC: smallest row_id. For DESC: largest row_id.
                let mut best_row_id: Option<i64> = None;
                // 0 = hot, 1..=num_vol = vol_sources[idx-1]
                let mut best_source: usize = usize::MAX;

                // Check hot source
                if hot_cursor < hot_rows.len() {
                    let (rid, _) = &hot_rows[hot_cursor];
                    best_row_id = Some(*rid);
                    best_source = 0;
                }

                // Check each volume source
                for (vi, vs) in vol_sources.iter().enumerate() {
                    let Some(rid) = vs.head else {
                        continue;
                    };

                    let dominated = match best_row_id {
                        None => false,
                        Some(best) => {
                            if ascending {
                                best <= rid
                            } else {
                                best >= rid
                            }
                        }
                    };
                    if !dominated {
                        best_row_id = Some(rid);
                        best_source = vi + 1;
                    }
                }

                // No more rows from any source.
                if best_source == usize::MAX {
                    break;
                }

                if best_source == 0 {
                    // Hot source — row is already materialized and visible.
                    let (rid, row) = hot_rows[hot_cursor].clone();
                    hot_cursor += 1;
                    // Hot rows don't need tombstone/skip checks — they ARE the authoritative version.
                    if skipped < offset {
                        skipped += 1;
                    } else {
                        result.push((rid, row));
                    }
                } else {
                    // Volume source
                    let vs = &mut vol_sources[best_source - 1];
                    let k = if ascending {
                        let i = vs.cursor;
                        vs.cursor += 1;
                        i
                    } else {
                        vs.cursor -= 1;
                        vs.cursor
                    };
                    let idx = vs.position(k);
                    let Some(rid) = vs.head else {
                        break;
                    };
                    vs.head = vs.read_head(ascending);

                    // Visibility check: inter-volume dedup bitmap
                    if let Some(ref bits) = vs.visible
                        && (bits[idx >> 6] >> (idx & 63)) & 1 == 0
                    {
                        continue;
                    }

                    // Skip if hot shadows this row or if tombstoned
                    if skip.contains(&rid) {
                        continue;
                    }
                    if tombstones_arc.get(&rid).is_some_and(sees) {
                        continue;
                    }

                    // Materialize the row
                    let row = vs
                        .reader
                        .row_needed(idx, Some(rid), &vs.mapping, columns_read)?;

                    if skipped < offset {
                        skipped += 1;
                    } else {
                        result.push((rid, row));
                    }
                }
            }

            self.check_cold()?;
            Ok(Some(Some(result)))
        })
    }
}
